"""통신 확인용: 무작위 행동으로 몇 에피소드 실행 (표준 라이브러리만 사용).

    python -u test_random.py --episodes 3 --speed 1
"""
import argparse
import random
import time

from unity_env import UnityEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--speed", type=float, default=1.0, help="Time.timeScale (0=인스펙터 값)")
    ap.add_argument("--no-obstacles", action="store_true")
    args = ap.parse_args()

    env = UnityEnv(max_steps=args.max_steps)
    try:
        for ep in range(1, args.episodes + 1):
            state = env.reset(speed=args.speed, obstacles=not args.no_obstacles)
            print(f"[ep {ep}] 초기 상태: {[round(x, 3) for x in state]}")
            total, t0 = 0.0, time.time()
            while True:
                action = [random.uniform(-1, 1), random.uniform(-1, 1)]
                state, reward, done = env.step(action)
                total += reward
                if env.steps % 50 == 0:
                    print(f"  step {env.steps:4d}  reward {reward:+.4f}  state {[round(x, 2) for x in state]}")
                if done:
                    break
            dt = time.time() - t0
            print(f"[ep {ep}] 종료: {env.done_reason}, steps={env.steps}, return={total:+.3f}, "
                  f"{env.steps / max(dt, 1e-6):.0f} steps/s")
    except (ConnectionError, KeyboardInterrupt) as e:
        print(f"중단: {e!r}")
    finally:
        env.close()
        print("종료")


if __name__ == "__main__":
    main()
