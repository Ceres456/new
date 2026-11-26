"""PPO 학습 / 추론 (PyTorch, 연속 행동).

학습:  python -u train_ppo.py                 (Unity 인스펙터 timeScale=10 권장)
이어서: python -u train_ppo.py --resume
추론:  python -u train_ppo.py --play          (reset의 speed=1로 1배속 관찰)

Ctrl+C 또는 Unity 연결 끊김(ConnectionError) 시 모델을 저장하고 종료한다.
"""
import argparse
import os
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from unity_env import UnityEnv

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ppo_ball.pt")


class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden=64):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.5))

    def dist(self, s):
        mean = self.actor(s)
        return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean))

    def value(self, s):
        return self.critic(s).squeeze(-1)


def save(model, opt, total_steps, path=MODEL_PATH):
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "steps": total_steps}, path)
    print(f"모델 저장: {path} (총 {total_steps} 스텝)", flush=True)


def train(args):
    model = ActorCritic(UnityEnv.STATE_DIM, UnityEnv.ACTION_DIM)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    total_steps = 0
    if args.resume and os.path.exists(MODEL_PATH):
        ckpt = torch.load(MODEL_PATH)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        total_steps = ckpt.get("steps", 0)
        print(f"이어서 학습: {MODEL_PATH} ({total_steps} 스텝)")

    env = UnityEnv(max_steps=args.max_steps)
    N = args.rollout
    S = np.zeros((N, UnityEnv.STATE_DIM), np.float32)
    A = np.zeros((N, UnityEnv.ACTION_DIM), np.float32)
    LOGP = np.zeros(N, np.float32)
    R = np.zeros(N, np.float32)
    V = np.zeros(N, np.float32)
    DONE = np.zeros(N, np.float32)      # 진짜 종료(부트스트랩 안 함)
    NEXT_V = np.zeros(N, np.float32)    # 각 스텝 다음 상태의 가치

    returns_hist = deque(maxlen=20)
    reasons_hist = deque(maxlen=50)
    ep_ret = 0.0
    update = 0
    try:
        state = env.reset(speed=args.speed, obstacles=not args.no_obstacles)
        while total_steps < args.total_steps:
            # ---------------- 롤아웃 수집
            t0 = time.time()
            for i in range(N):
                s = torch.as_tensor(state, dtype=torch.float32)
                with torch.no_grad():
                    d = model.dist(s)
                    a = d.sample()
                    LOGP[i] = d.log_prob(a).sum().item()
                    V[i] = model.value(s).item()
                S[i], A[i] = state, a.numpy()

                state, reward, done = env.step(a.numpy())   # env 안에서 -1~1로 clip
                R[i] = reward
                ep_ret += reward
                total_steps += 1

                if done:
                    # 시간 초과는 진짜 종료가 아니므로 마지막 상태 가치로 부트스트랩
                    if env.truncated:
                        with torch.no_grad():
                            NEXT_V[i] = model.value(torch.as_tensor(state, dtype=torch.float32)).item()
                    else:
                        NEXT_V[i] = 0.0
                    DONE[i] = 1.0
                    returns_hist.append(ep_ret)
                    reasons_hist.append(env.done_reason)
                    ep_ret = 0.0
                    state = env.reset(speed=args.speed, obstacles=not args.no_obstacles)
                else:
                    DONE[i] = 0.0
                    NEXT_V[i] = np.nan   # 아래에서 V[i+1]로 채움
            with torch.no_grad():
                last_v = model.value(torch.as_tensor(state, dtype=torch.float32)).item()
            fps = N / (time.time() - t0)

            # ---------------- GAE
            for i in range(N):
                if DONE[i] == 0.0:
                    NEXT_V[i] = V[i + 1] if i + 1 < N else last_v
            adv = np.zeros(N, np.float32)
            gae = 0.0
            for i in reversed(range(N)):
                delta = R[i] + args.gamma * NEXT_V[i] - V[i]
                gae = delta + args.gamma * args.lam * (1.0 - DONE[i]) * gae
                adv[i] = gae
            ret = adv + V

            # ---------------- PPO 업데이트
            tS, tA = torch.as_tensor(S), torch.as_tensor(A)
            tLOGP, tADV, tRET = torch.as_tensor(LOGP), torch.as_tensor(adv), torch.as_tensor(ret)
            tADV = (tADV - tADV.mean()) / (tADV.std() + 1e-8)
            for _ in range(args.epochs):
                idx = torch.randperm(N)
                for start in range(0, N, args.batch):
                    b = idx[start:start + args.batch]
                    d = model.dist(tS[b])
                    logp = d.log_prob(tA[b]).sum(-1)
                    ratio = (logp - tLOGP[b]).exp()
                    pg = -torch.min(ratio * tADV[b],
                                    ratio.clamp(1 - args.clip, 1 + args.clip) * tADV[b]).mean()
                    vloss = (model.value(tS[b]) - tRET[b]).pow(2).mean()
                    ent = d.entropy().sum(-1).mean()
                    loss = pg + 0.5 * vloss - args.ent * ent
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    opt.step()

            update += 1
            avg = np.mean(returns_hist) if returns_hist else float("nan")
            reach = sum(r == "reached" for r in reasons_hist) / max(len(reasons_hist), 1)
            print(f"[upd {update:4d}] steps {total_steps:8d}  avg_ret(20) {avg:+.3f}  "
                  f"reach(50) {reach:4.0%}  std {model.log_std.exp().mean().item():.3f}  "
                  f"{fps:.0f} steps/s", flush=True)
            if update % args.save_every == 0:
                save(model, opt, total_steps)

        print("학습 완료")
    except ConnectionError as e:
        print(f"\n연결 끊김: {e}")
    except KeyboardInterrupt:
        print("\nCtrl+C 중단")
    finally:
        save(model, opt, total_steps)
        env.close()


def play(args):
    model = ActorCritic(UnityEnv.STATE_DIM, UnityEnv.ACTION_DIM)
    model.load_state_dict(torch.load(MODEL_PATH)["model"])
    model.eval()
    env = UnityEnv(max_steps=args.max_steps)
    try:
        for ep in range(1, args.episodes + 1):
            state = env.reset(speed=1.0, obstacles=not args.no_obstacles)   # 1배속으로 보기
            total, done = 0.0, False
            while not done:
                with torch.no_grad():
                    a = model.actor(torch.as_tensor(state, dtype=torch.float32)).numpy()  # 평균 행동
                state, r, done = env.step(a)
                total += r
            print(f"[play {ep}] {env.done_reason}, steps={env.steps}, return={total:+.3f}")
    except (ConnectionError, KeyboardInterrupt) as e:
        print(f"중단: {e!r}")
    finally:
        env.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--play", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--episodes", type=int, default=10, help="--play 에피소드 수")
    ap.add_argument("--total-steps", type=int, default=500_000)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--speed", type=float, default=0.0, help="학습 시 timeScale (0=인스펙터 값)")
    ap.add_argument("--no-obstacles", action="store_true")
    ap.add_argument("--rollout", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--save-every", type=int, default=10)
    args = ap.parse_args()
    play(args) if args.play else train(args)
