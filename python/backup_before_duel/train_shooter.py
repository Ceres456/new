"""슈터 커리큘럼 PPO 학습 / 추론.

학습 (Unity 인스펙터 timeScale=10 권장):
    python -u train_shooter.py
이어서 학습:
    python -u train_shooter.py --resume
추론 (1배속으로 보기):
    python -u train_shooter.py --play --level 3

커리큘럼: 봇 레벨 0→3. 최근 N판 승률이 기준 이상이면 다음 레벨로 승급하고,
승급 시점의 모델을 shooter_lvl{레벨}.pt 로 저장한다 (나중에 쉬움/보통/어려움 난이도로 사용).
Ctrl+C 또는 Unity 연결 끊김(ConnectionError) 시 shooter_latest.pt 에 저장하고 종료한다.

실험 관리: --run-name 이름 을 주면 models/<이름>/ 에 모델, logs/<이름>.csv 에 학습 곡선이 저장된다.
    python -u train_shooter.py --run-name A_base --random-map --total-steps 1000000
비교 실험 예:
    --start-level 3                커리큘럼 없이 처음부터 레벨 3
    --wasted-penalty 0             헛발 벌점 제거
    --mix-levels 0 1 2 3           판마다 봇 레벨을 무작위로 섞어 학습 (승급 없음, 엄폐물 항상 켬)
    --terrain [--height-obs]       높이 지형(단 + 경사로)에서 학습 (--height-obs 는 상태에 높이 정보 추가)
    --maps 1 --map-obs             고정 맵 1 (진영 A/B 교대)에서 학습, 상태에 절대 위치/진영/맵 번호 추가
"""
import argparse
import csv
import os
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from shooter_env import ShooterEnv
from train_ppo import ActorCritic

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_ROOT = os.path.join(ROOT, "models")
LOG_DIR = os.path.join(ROOT, "logs")
MAX_LEVEL = 3
CSV_FIELDS = ["time_s", "update", "steps", "level", "level_winrate", "winrate_50", "avg_return",
              "hits_dealt", "hits_taken", "accuracy", "shots_per_ep",
              "win", "lose", "draw", "timeout", "std", "dec_per_s"]


def model_dir(run_name):
    """실험 이름이 있으면 models/<이름>/ 에 저장해서 실험끼리 모델이 덮어쓰이지 않게 한다"""
    return os.path.join(MODELS_ROOT, run_name) if run_name else MODELS_ROOT


def save(model, opt, steps, level, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "steps": steps, "level": level}, path)
    print(f"모델 저장: {path} (레벨 {level}, 총 {steps} 스텝)", flush=True)


def train(args):
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
    mdir = model_dir(args.run_name)
    latest = os.path.join(mdir, "shooter_latest.pt")

    # ---- 학습 곡선 CSV (보고서 그래프용)
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, f"{args.run_name or 'default'}.csv")
    new_log = not (args.resume and os.path.exists(log_path))
    log_f = open(log_path, "w" if new_log else "a", newline="", encoding="utf-8")
    log = csv.DictWriter(log_f, fieldnames=CSV_FIELDS)
    if new_log:
        log.writeheader()
    print(f"로그 CSV: {log_path}\n모델 폴더: {mdir}", flush=True)
    t_start = time.time()

    SD, AD = ShooterEnv.state_dim(args.height_obs, args.map_obs), ShooterEnv.ACTION_DIM
    model = ActorCritic(SD, AD, hidden=args.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    total_steps, level = 0, args.start_level
    if args.resume and os.path.exists(latest):
        ck = torch.load(latest)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        total_steps, level = ck.get("steps", 0), ck.get("level", level)
        print(f"이어서 학습: 레벨 {level}, {total_steps} 스텝")

    env = ShooterEnv(max_steps=args.max_steps, wasted_shot_penalty=args.wasted_penalty,
                     explore_bonus=args.explore_bonus, terrain=args.terrain, height_obs=args.height_obs,
                     map_obs=args.map_obs)
    N = args.rollout
    S, A = np.zeros((N, SD), np.float32), np.zeros((N, AD), np.float32)
    LOGP, R, V = np.zeros(N, np.float32), np.zeros(N, np.float32), np.zeros(N, np.float32)
    DONE, NEXT_V = np.zeros(N, np.float32), np.zeros(N, np.float32)

    results = deque(maxlen=args.promote_window)      # 현재 레벨에서의 최근 승패
    rets, dealt, taken = deque(maxlen=50), deque(maxlen=50), deque(maxlen=50)
    shots = deque(maxlen=50)                         # 판마다 발사 횟수 (명중률 계산용)
    reasons = deque(maxlen=50)
    ep_ret = ep_dealt = ep_taken = ep_shots = 0.0
    eps_at_level, update = 0, 0

    mix = args.mix_levels
    if mix:
        level = MAX_LEVEL       # 승급 없음 (체크포인트에는 3으로 기록)

    def pick_map():
        """--maps 가 있으면 판마다 맵과 에이전트 진영을 무작위로 뽑는다 (없으면 기존 환경)"""
        if not args.maps:
            return None, None
        return int(np.random.choice(args.maps)), int(np.random.choice(args.sides))

    def do_reset():
        m, sd = pick_map()
        if mix:     # 판마다 상대 레벨을 섞는다. 엄폐물은 항상 켬 (evaluate.py 기본 조건과 동일)
            return env.reset(bot_level=int(np.random.choice(mix)), obstacles=True, speed=args.speed,
                             random_map=args.random_map, map_id=m, side=sd)
        return env.reset(bot_level=level, obstacles=level >= args.cover_level, speed=args.speed,
                         random_map=args.random_map, map_id=m, side=sd)

    try:
        state = do_reset()
        print(f"학습 시작: " + (f"봇 레벨 무작위 섞기 {mix}" if mix else f"봇 레벨 {level}"), flush=True)
        while total_steps < args.total_steps:
            t0 = time.time()
            for i in range(N):
                s = torch.as_tensor(state, dtype=torch.float32)
                with torch.no_grad():
                    d = model.dist(s)
                    a = d.sample()
                    LOGP[i] = d.log_prob(a).sum().item()
                    V[i] = model.value(s).item()
                S[i], A[i] = state, a.numpy()

                state, reward, done = env.step(a.numpy())
                R[i] = reward
                ep_ret += reward
                ep_dealt += env.prev["hitsDealt"]
                ep_taken += env.prev["hitsTaken"]
                ep_shots += env.fired
                total_steps += 1

                if done:
                    if env.truncated:       # 시간 초과는 진짜 종료가 아님 → 가치로 부트스트랩
                        with torch.no_grad():
                            NEXT_V[i] = model.value(torch.as_tensor(state, dtype=torch.float32)).item()
                    else:
                        NEXT_V[i] = 0.0
                    DONE[i] = 1.0
                    results.append(env.done_reason == "win")
                    reasons.append(env.done_reason)
                    rets.append(ep_ret); dealt.append(ep_dealt); taken.append(ep_taken); shots.append(ep_shots)
                    ep_ret = ep_dealt = ep_taken = ep_shots = 0.0
                    eps_at_level += 1

                    # ---- 승급 판정
                    if (level < MAX_LEVEL and len(results) >= args.promote_window
                            and np.mean(results) >= args.promote_winrate):
                        p = os.path.join(mdir, f"shooter_lvl{level}.pt")
                        save(model, opt, total_steps, level, p)
                        print(f">>> 승급! 레벨 {level} → {level + 1}  (승률 {np.mean(results):.0%}, {eps_at_level}판)", flush=True)
                        level += 1
                        results.clear()
                        eps_at_level = 0
                    state = do_reset()
                else:
                    DONE[i] = 0.0
                    NEXT_V[i] = np.nan
            with torch.no_grad():
                last_v = model.value(torch.as_tensor(state, dtype=torch.float32)).item()
            fps = N / (time.time() - t0)

            # ---- GAE
            for i in range(N):
                if DONE[i] == 0.0:
                    NEXT_V[i] = V[i + 1] if i + 1 < N else last_v
            adv, gae = np.zeros(N, np.float32), 0.0
            for i in reversed(range(N)):
                delta = R[i] + args.gamma * NEXT_V[i] - V[i]
                gae = delta + args.gamma * args.lam * (1.0 - DONE[i]) * gae
                adv[i] = gae
            ret = adv + V

            # ---- PPO 업데이트
            tS, tA = torch.as_tensor(S), torch.as_tensor(A)
            tLOGP, tADV, tRET = torch.as_tensor(LOGP), torch.as_tensor(adv), torch.as_tensor(ret)
            tADV = (tADV - tADV.mean()) / (tADV.std() + 1e-8)
            for _ in range(args.epochs):
                idx = torch.randperm(N)
                for st in range(0, N, args.batch):
                    b = idx[st:st + args.batch]
                    d = model.dist(tS[b])
                    ratio = (d.log_prob(tA[b]).sum(-1) - tLOGP[b]).exp()
                    pg = -torch.min(ratio * tADV[b], ratio.clamp(1 - args.clip, 1 + args.clip) * tADV[b]).mean()
                    vloss = (model.value(tS[b]) - tRET[b]).pow(2).mean()
                    ent = d.entropy().sum(-1).mean()
                    loss = pg + 0.5 * vloss - args.ent * ent
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    opt.step()

            update += 1
            wr = np.mean(results) if results else float("nan")
            n_shots = sum(shots)
            acc = sum(dealt) / n_shots if n_shots else float("nan")     # 명중률 = 맞힌 수 / 발사 수 (최근 50판)
            cnt = {k: sum(r == k for r in reasons) for k in ("win", "lose", "draw", "timeout")}
            print(f"[upd {update:4d}] lvl {'mix' if mix else level}  steps {total_steps:8d}  승률({len(results)}/{args.promote_window}) {wr:4.0%}  "
                  f"ret {np.mean(rets) if rets else float('nan'):+.2f}  맞힘 {np.mean(dealt) if dealt else 0:.2f}/"
                  f"맞음 {np.mean(taken) if taken else 0:.2f}  명중률 {acc:.0%}({sum(dealt):.0f}/{n_shots:.0f})  W{cnt['win']} L{cnt['lose']} D{cnt['draw']} T{cnt['timeout']}  "
                  f"std {model.log_std.exp().mean().item():.2f}  {fps:.0f} dec/s", flush=True)
            n_eps = max(len(reasons), 1)
            log.writerow({
                "time_s": round(time.time() - t_start), "update": update, "steps": total_steps, "level": level,
                "level_winrate": round(float(wr), 4) if results else "",
                "winrate_50": round(cnt["win"] / n_eps, 4),
                "avg_return": round(float(np.mean(rets)), 4) if rets else "",
                "hits_dealt": round(float(np.mean(dealt)), 4) if dealt else "",
                "hits_taken": round(float(np.mean(taken)), 4) if taken else "",
                "accuracy": round(float(acc), 4) if n_shots else "",
                "shots_per_ep": round(float(np.mean(shots)), 3) if shots else "",
                "win": cnt["win"], "lose": cnt["lose"], "draw": cnt["draw"], "timeout": cnt["timeout"],
                "std": round(model.log_std.exp().mean().item(), 4), "dec_per_s": round(fps),
            })
            log_f.flush()
            if update % args.save_every == 0:
                save(model, opt, total_steps, level, latest)
        print("학습 완료")
    except ConnectionError as e:
        print(f"\n연결 끊김: {e}")
    except KeyboardInterrupt:
        print("\nCtrl+C 중단")
    finally:
        save(model, opt, total_steps, level, latest)
        log_f.close()
        env.close()


def play(args):
    path = args.model or os.path.join(model_dir(args.run_name), "shooter_latest.pt")
    ck = torch.load(path)
    model = ActorCritic(ShooterEnv.state_dim(args.height_obs, args.map_obs), ShooterEnv.ACTION_DIM, hidden=args.hidden)
    model.load_state_dict(ck["model"])
    model.eval()
    env = ShooterEnv(max_steps=args.max_steps, terrain=args.terrain, height_obs=args.height_obs, map_obs=args.map_obs)
    wins = tot_shots = tot_hits = 0
    try:
        for ep in range(1, args.episodes + 1):
            state = env.reset(bot_level=args.level, obstacles=not args.no_obstacles, speed=1.0,
                              random_map=args.random_map,
                              map_id=int(np.random.choice(args.maps)) if args.maps else None,
                              side=int(np.random.choice(args.sides)) if args.maps else None)
            done, total, shots, hits = False, 0.0, 0, 0
            while not done:
                with torch.no_grad():
                    a = model.actor(torch.as_tensor(state, dtype=torch.float32)).numpy()   # 평균 행동
                state, r, done = env.step(a)
                total += r
                shots += env.fired
                hits += env.prev["hitsDealt"]
            wins += env.done_reason == "win"
            tot_shots += shots
            tot_hits += hits
            acc = f"{hits / shots:.0%}" if shots else "-"
            tot_acc = f"{tot_hits / tot_shots:.0%}" if tot_shots else "-"
            print(f"[play {ep}] {env.done_reason}, steps={env.steps}, return={total:+.2f}, "
                  f"명중률 {acc}({hits}/{shots}), 누적 {tot_acc}  (승 {wins}/{ep})")
    except (ConnectionError, KeyboardInterrupt) as e:
        print(f"중단: {e!r}")
    finally:
        env.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--play", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--run-name", default="", help="실험 이름. models/<이름>/ 과 logs/<이름>.csv 에 저장 (비우면 models/ 와 logs/default.csv)")
    ap.add_argument("--random-map", action="store_true", help="판마다 엄폐물 배치를 무작위로 (학습/--play 공통)")
    ap.add_argument("--wasted-penalty", type=float, default=0.03, help="겨누지 않고 쏜 발사의 추가 벌점 (0이면 끔)")
    ap.add_argument("--explore-bonus", type=float, default=0.0,
                    help="상대가 안 보일 때 처음 가 보는 격자 칸에 주는 탐색 보상 (0이면 끔, 예: 0.02)")
    ap.add_argument("--terrain", action="store_true",
                    help="높이 지형(단 + 경사로) 켜기. 엄폐물은 지형을 피해 무작위 배치됨 (학습/--play 공통)")
    ap.add_argument("--height-obs", action="store_true",
                    help="상태에 높이 2개를 덧붙임 (43→45차원). --play 에서 이 옵션으로 학습한 모델을 쓸 땐 똑같이 줄 것")
    ap.add_argument("--maps", type=int, nargs="+", default=None,
                    help="고정 맵 번호 목록 (예: --maps 1). 판마다 이 중 하나를 뽑는다. 켜면 엄폐물/무작위 지형은 꺼지고 스폰이 진영별로 고정됨")
    ap.add_argument("--sides", type=int, nargs="+", default=[0, 1],
                    help="고정 맵에서 에이전트가 맡을 진영 후보 (0 = A 고지대, 1 = B 저지대). 기본: 판마다 둘 중 무작위 (진영 교대)")
    ap.add_argument("--map-obs", action="store_true",
                    help="상태에 고정 맵 정보(절대 위치, 진영, 맵 번호)와 높이를 덧붙임 (50차원). --maps 와 함께 쓸 것")
    ap.add_argument("--seed", type=int, default=None, help="신경망 초기화/샘플링 시드 (Unity 쪽 난수는 고정되지 않음)")
    ap.add_argument("--model", default=None, help="--play 에 쓸 모델 경로 (기본: 실험 폴더의 shooter_latest.pt)")
    ap.add_argument("--level", type=int, default=3, help="--play 상대 봇 레벨")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--no-obstacles", action="store_true", help="--play 에서 엄폐물 끄기")
    ap.add_argument("--start-level", type=int, default=0)
    ap.add_argument("--cover-level", type=int, default=2, help="이 레벨부터 엄폐물 켬")
    ap.add_argument("--mix-levels", type=int, nargs="+", default=None,
                    help="판마다 이 목록에서 봇 레벨을 무작위로 뽑음 (커리큘럼 없음). 예: --mix-levels 0 1 2 3")
    ap.add_argument("--promote-window", type=int, default=50, help="승급 판정에 쓰는 최근 판 수")
    ap.add_argument("--promote-winrate", type=float, default=0.8)
    ap.add_argument("--total-steps", type=int, default=3_000_000)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--speed", type=float, default=0.0, help="학습 시 timeScale (0=인스펙터 값)")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--rollout", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.005)
    ap.add_argument("--save-every", type=int, default=10)
    args = ap.parse_args()
    play(args) if args.play else train(args)
