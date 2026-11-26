"""슈터 통신 확인용: 무작위 행동으로 몇 에피소드 실행 (표준 라이브러리만 사용).

    python -u test_shooter_random.py --episodes 3 --bot-level 1 --speed 1
"""
import argparse
import math
import random
import time

from shooter_env import ShooterEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--bot-level", type=int, default=1, choices=[0, 1, 2, 3])
    ap.add_argument("--speed", type=float, default=1.0, help="Time.timeScale (0=인스펙터 값)")
    ap.add_argument("--no-obstacles", action="store_true")
    args = ap.parse_args()

    env = ShooterEnv(max_steps=args.max_steps)
    try:
        for ep in range(1, args.episodes + 1):
            state = env.reset(bot_level=args.bot_level, obstacles=not args.no_obstacles, speed=args.speed)
            assert len(state) == env.STATE_DIM, f"STATE_DIM 불일치: {len(state)} != {env.STATE_DIM}"
            assert all(math.isfinite(x) for x in state), "상태에 NaN/inf"
            print(f"[ep {ep}] 상태 {len(state)}차원, 첫 상태(앞 12개): {[round(x, 2) for x in state[:12]]}")

            total, shots, t0 = 0.0, 0, time.time()
            while True:
                action = [random.uniform(-1, 1), random.uniform(-1, 1), random.uniform(-1, 1), random.uniform(-1, 1)]
                shots += action[3] > 0
                state, reward, done = env.step(action)
                total += reward
                if abs(reward) > 0.5 and not done:
                    print(f"  step {env.steps:3d}  이벤트 보상 {reward:+.3f} "
                          f"(hitsDealt={env.prev['hitsDealt']}, hitsTaken={env.prev['hitsTaken']})")
                if done:
                    break
            dt = time.time() - t0
            o = env.prev
            print(f"[ep {ep}] 종료: {env.done_reason}, 내 체력 {o['hp']:.0f} / 상대 체력 {o['ehp']:.0f}, "
                  f"steps={env.steps}, return={total:+.3f}, {env.steps / max(dt, 1e-6):.0f} dec/s")
    except (ConnectionError, KeyboardInterrupt) as e:
        print(f"중단: {e!r}")
    finally:
        env.close()
        print("종료")


if __name__ == "__main__":
    main()
