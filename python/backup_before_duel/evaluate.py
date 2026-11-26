"""최종 평가: 여러 모델을 레벨 0~3 봇과 각각 N판씩 붙여서 승률표를 만든다 (보고서용).

    python -u evaluate.py --models A=models/A_base/shooter_latest.pt C=models/C_nocurr/shooter_latest.pt --episodes 50
    python -u evaluate.py --models A=models/A_base/shooter_latest.pt --random-map --levels 3

--models 는 "이름=경로" 목록 (이름을 생략하면 파일 이름을 씀).
행동은 학습 때의 무작위성 없이 가장 확률 높은 행동(평균)만 쓴다. Unity는 --speed 배속으로 돌린다.
결과: 표(터미널) + CSV(eval_results.csv). 승률에는 95% 신뢰구간(Wilson)을 같이 낸다.
"""
import argparse
import csv
import math
import os
import time

import torch

from shooter_env import ShooterEnv
from train_ppo import ActorCritic


def wilson(wins, n, z=1.96):
    """승률의 95% 신뢰구간 (표본이 작을 때도 쓸 수 있는 Wilson 구간)"""
    if n == 0:
        return float("nan"), float("nan")
    p = wins / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def parse_models(items):
    out = []
    for it in items:
        if "=" in it:
            name, path = it.split("=", 1)
        else:
            path = it
            name = os.path.basename(os.path.dirname(path)) or os.path.basename(path)
        out.append((name, path))
    return out


def load_model(path, hidden):
    """모델의 입력 차원을 저장된 가중치에서 읽는다: 43 = 기본, 45 = 높이 관측, 50 = 고정 맵 관측.
    반환: (모델, height_obs, map_obs)"""
    sd = torch.load(path)["model"]
    sdim = sd["actor.0.weight"].shape[1]
    model = ActorCritic(sdim, ShooterEnv.ACTION_DIM, hidden=hidden)
    model.load_state_dict(sd)
    model.eval()
    map_obs = sdim == ShooterEnv.state_dim(True, True)
    return model, sdim == ShooterEnv.state_dim(True), map_obs


def run_episodes(env, model, level, args, map_id=None, side=None):
    res = {"win": 0, "lose": 0, "draw": 0, "timeout": 0}
    shots = hits = steps = taken = high = 0
    for _ in range(args.episodes):
        state = env.reset(bot_level=level, obstacles=not args.no_obstacles, speed=args.speed,
                          random_map=args.random_map, map_id=map_id, side=side)
        done = False
        while not done:
            with torch.no_grad():
                a = model.actor(torch.as_tensor(state, dtype=torch.float32)).numpy()
            state, _, done = env.step(a)
            shots += env.fired
            hits += env.prev["hitsDealt"]
            taken += env.prev["hitsTaken"]
            high += env.prev.get("py", 1.0) >= 2.0       # 이 결정 시점에 단(고지대) 위에 있었는지
        res[env.done_reason] += 1
        steps += env.steps
    n = args.episodes
    lo, hi = wilson(res["win"], n)
    return {
        "episodes": n, **res, "winrate": res["win"] / n, "ci_low": lo, "ci_high": hi,
        "accuracy": hits / shots if shots else float("nan"),
        "shots_per_ep": shots / n, "hits_taken_per_ep": taken / n,
        "avg_steps": steps / n,
        "high_frac": high / max(steps, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="이름=경로 목록")
    ap.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--episodes", type=int, default=50, help="모델·레벨 조합마다 판 수")
    ap.add_argument("--speed", type=float, default=10.0, help="Unity timeScale (평가 속도)")
    ap.add_argument("--random-map", action="store_true", help="판마다 엄폐물 무작위 배치")
    ap.add_argument("--no-obstacles", action="store_true")
    ap.add_argument("--terrain", action="store_true",
                    help="높이 지형(단 + 경사로)에서 평가. 43차원 모델(A/C/E)도 그대로 넣을 수 있다 (높이 정보 없이 지형에 던져 보기)")
    ap.add_argument("--maps", type=int, nargs="+", default=None,
                    help="고정 맵 번호 목록. 주면 맵 x 진영 조합마다 따로 평가한다 (예: --maps 1)")
    ap.add_argument("--sides", type=int, nargs="+", default=[0, 1], help="평가할 에이전트 진영 (0 = A, 1 = B)")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_results.csv"))
    args = ap.parse_args()

    models = [(name, *load_model(path, args.hidden)) for name, path in parse_models(args.models)]
    combos = [(m, sd) for m in args.maps for sd in args.sides] if args.maps else [(None, None)]
    env = ShooterEnv(max_steps=args.max_steps, terrain=args.terrain)
    rows = []
    t0 = time.time()
    try:
        for name, model, height_obs, map_obs in models:
            env.height_obs, env.map_obs = height_obs, map_obs      # 모델 입력 차원에 맞춰 상태 구성을 바꾼다
            for m, sd in combos:
              for level in args.levels:
                r = run_episodes(env, model, level, args, map_id=m, side=sd)
                r.update(model=name, level=level, random_map=int(args.random_map), obstacles=int(not args.no_obstacles),
                         terrain=int(args.terrain), map=m or 0, side=sd if m else "")
                rows.append(r)
                tag = f" 맵{m} 진영{'AB'[sd]}" if m else ""
                print(f"[{name:>12}]{tag} 레벨 {level}: 승 {r['win']}/{r['episodes']} = {r['winrate']:.0%} "
                      f"(95% CI {r['ci_low']:.0%}~{r['ci_high']:.0%})  명중률 {r['accuracy']:.0%}  "
                      f"판당 발사 {r['shots_per_ep']:.1f} 피격 {r['hits_taken_per_ep']:.2f}  "
                      f"평균 {r['avg_steps']:.0f}결정  고지대 체류 {r['high_frac']:.0%}  ({time.time() - t0:.0f}s)", flush=True)
    except (ConnectionError, KeyboardInterrupt) as e:
        print(f"중단: {e!r}")
    finally:
        env.close()
        if rows:
            fields = ["model", "level", "random_map", "obstacles", "terrain", "map", "side", "episodes", "win", "lose", "draw", "timeout",
                      "winrate", "ci_low", "ci_high", "accuracy", "shots_per_ep", "hits_taken_per_ep", "avg_steps", "high_frac"]
            with open(args.out, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                for r in rows:
                    w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in fields})
            print(f"\n결과 저장: {args.out}")
            print("\n| 모델 | 맵/진영 | 레벨 | 승률 | 95% CI | 명중률 | 판당 발사 | 판당 피격 |")
            print("|---|---|---|---|---|---|---|---|")
            for r in rows:
                where = f"{r['map']}/{'AB'[r['side']]}" if r["map"] else "-"
                print(f"| {r['model']} | {where} | {r['level']} | {r['winrate']:.0%} ({r['win']}/{r['episodes']}) | "
                      f"{r['ci_low']:.0%}~{r['ci_high']:.0%} | {r['accuracy']:.0%} | "
                      f"{r['shots_per_ep']:.1f} | {r['hits_taken_per_ep']:.2f} |")


if __name__ == "__main__":
    main()
