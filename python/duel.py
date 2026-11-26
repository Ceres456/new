"""모델 대 모델 대전 평가: 저장된 두 모델 A, B를 직접 붙인다.

    python -u duel.py --a M12=models/M12_mix/shooter_latest.pt --b NOOBS=models/M12_noobs/shooter_latest.pt --maps 1 2 --episodes 100 --out duel_M12_noobs.csv
    눈으로 보기 (1배속, 몇 판만):
    python -u duel.py --a M12=... --b NOOBS=... --maps 1 --episodes 4 --speed 1

공정성: 맵을 주면 (맵, A의 진영) 조합마다 --episodes 판을 하고, 그 안에서 A가 파랑/빨강을 번갈아 맡는다.
승률은 'A 승 / 전체'와 '승부가 난 판 중 A 승' 두 가지를 낸다. 신뢰구간은 Wilson 95%.
같은 모델끼리(--a X --b X) 돌리면 A:B와 파랑:빨강이 비슷하게 나와야 정상이다 (연결 점검용).
행동은 기본이 평균 행동(evaluate.py와 동일), --stochastic이면 학습 때처럼 분포에서 뽑는다.
"""
import argparse
import csv
import os
import time

from duel_env import DuelEnv, act
from evaluate import load_model, parse_models, wilson

FIELDS = ["model_a", "model_b", "map", "a_side", "episodes", "a_win", "b_win", "draw", "timeout",
          "a_winrate", "a_ci_low", "a_ci_high", "a_decisive", "decisive_ci_low", "decisive_ci_high",
          "a_win_as_blue", "a_win_as_red", "blue_win", "red_win",
          "a_accuracy", "b_accuracy", "a_shots_per_ep", "b_shots_per_ep", "avg_steps"]

COUNT_KEYS = ["episodes", "a_win", "b_win", "draw", "timeout", "a_win_as_blue", "a_win_as_red",
              "blue_win", "red_win", "a_shots", "b_shots", "a_hits", "b_hits", "steps"]


def run_condition(env, a, b, args, map_id, a_side):
    """a, b = (model, height_obs, map_obs). 반환: 합산할 수 있는 개수들"""
    c = dict.fromkeys(COUNT_KEYS, 0)
    for ep in range(args.episodes):
        a_blue = ep % 2 == 0
        (blue, b_h, b_m), (red, r_h, r_m) = (a, b) if a_blue else (b, a)
        env.height_obs, env.map_obs = b_h, b_m
        blue_side = None if map_id is None else (a_side if a_blue else 1 - a_side)
        state = env.reset(opp_obs=(r_h, r_m), obstacles=not args.no_obstacles, speed=args.speed,
                          random_map=args.random_map, map_id=map_id, side=blue_side)
        done = False
        shots = [0, 0]      # [파랑, 빨강]
        hits = [0, 0]
        while not done:
            red_cd = env.prev["ecd"]
            state, _, done = env.step(act(blue, state, args.stochastic), act(red, env.opp_state, args.stochastic))
            shots[0] += env.fired
            shots[1] += env.prev["ecd"] > red_cd
            hits[0] += env.prev["hitsDealt"]
            hits[1] += env.prev["hitsDealt2"]
        reason = env.done_reason            # 파랑 기준
        c["episodes"] += 1
        c["steps"] += env.steps
        i, j = (0, 1) if a_blue else (1, 0)
        c["a_shots"] += shots[i]; c["b_shots"] += shots[j]
        c["a_hits"] += hits[i]; c["b_hits"] += hits[j]
        if reason in ("draw", "timeout"):
            c[reason] += 1
            continue
        blue_won = reason == "win"
        c["blue_win" if blue_won else "red_win"] += 1
        if blue_won == a_blue:
            c["a_win"] += 1
            c["a_win_as_blue" if a_blue else "a_win_as_red"] += 1
        else:
            c["b_win"] += 1
    return c


def make_row(c, name_a, name_b, map_id, a_side):
    n, decisive = c["episodes"], c["a_win"] + c["b_win"]
    lo, hi = wilson(c["a_win"], n)
    dlo, dhi = wilson(c["a_win"], decisive)
    nan = float("nan")
    row = {k: c[k] for k in FIELDS if k in c}
    row.update(
        model_a=name_a, model_b=name_b, map=map_id, a_side=a_side,
        a_winrate=c["a_win"] / n, a_ci_low=lo, a_ci_high=hi,
        a_decisive=c["a_win"] / decisive if decisive else nan, decisive_ci_low=dlo, decisive_ci_high=dhi,
        a_accuracy=c["a_hits"] / c["a_shots"] if c["a_shots"] else nan,
        b_accuracy=c["b_hits"] / c["b_shots"] if c["b_shots"] else nan,
        a_shots_per_ep=c["a_shots"] / n, b_shots_per_ep=c["b_shots"] / n, avg_steps=c["steps"] / n,
    )
    return row


def where(row):
    if row["map"] == "all":
        return "전체"
    if not row["map"]:
        return "-"
    return f"{row['map']}/A={'AB'[row['a_side']]}"


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="이름=경로")
    ap.add_argument("--b", required=True, help="이름=경로")
    ap.add_argument("--maps", type=int, nargs="+", default=None, help="고정 맵 번호 목록 (없으면 평지)")
    ap.add_argument("--episodes", type=int, default=100, help="조건(맵 x A의 진영)마다 판 수. 짝수 권장")
    ap.add_argument("--speed", type=float, default=10.0, help="Unity timeScale (눈으로 볼 때는 1)")
    ap.add_argument("--random-map", action="store_true", help="평지에서 판마다 엄폐물 무작위 배치")
    ap.add_argument("--terrain", action="store_true", help="무작위 높이 지형에서 대전")
    ap.add_argument("--no-obstacles", action="store_true")
    ap.add_argument("--stochastic", action="store_true", help="행동을 분포에서 뽑기")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--out", default=os.path.join(here, "duel_results.csv"))
    args = ap.parse_args()

    (name_a, path_a), (name_b, path_b) = parse_models([args.a, args.b])
    a = load_model(path_a, args.hidden)       # (model, height_obs, map_obs)
    b = load_model(path_b, args.hidden)
    combos = [(m, sd) for m in args.maps for sd in (0, 1)] if args.maps else [(None, None)]

    env = DuelEnv(max_steps=args.max_steps, terrain=args.terrain)
    rows = []
    total = dict.fromkeys(COUNT_KEYS, 0)
    t0 = time.time()
    try:
        for m, sd in combos:
            c = run_condition(env, a, b, args, m, sd)
            for k in COUNT_KEYS:
                total[k] += c[k]
            r = make_row(c, name_a, name_b, m or 0, sd if m else "")
            rows.append(r)
            print(f"[{name_a} vs {name_b}] {where(r)}: {name_a} 승 {r['a_win']} / {name_b} 승 {r['b_win']} / "
                  f"무 {r['draw']} / 시간초과 {r['timeout']}  ({time.time() - t0:.0f}s)", flush=True)
    except (ConnectionError, KeyboardInterrupt) as e:
        print(f"중단: {e!r}")
    finally:
        env.close()
        if rows:
            if len(rows) > 1:
                rows.append(make_row(total, name_a, name_b, "all", ""))
            with open(args.out, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                for r in rows:
                    w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
            print(f"\n결과 저장: {args.out}")
            print(f"\n| 맵/진영 | {name_a} 승 | {name_b} 승 | 무 | 시간초과 | 승부 난 판 중 {name_a} (95% CI) | "
                  f"명중률 {name_a} / {name_b} |")
            print("|---|---|---|---|---|---|---|")
            for r in rows:
                share = (f"{r['a_decisive']:.0%} ({r['decisive_ci_low']:.0%}~{r['decisive_ci_high']:.0%})"
                         if r["a_win"] + r["b_win"] else "-")
                print(f"| {where(r)} | {r['a_win']} | {r['b_win']} | {r['draw']} | {r['timeout']} | {share} | "
                      f"{r['a_accuracy']:.0%} / {r['b_accuracy']:.0%} |")
            print(f"\n색 편향 확인: 파랑 승 {total['blue_win']} / 빨강 승 {total['red_win']}  "
                  f"({name_a}: 파랑일 때 {total['a_win_as_blue']}승, 빨강일 때 {total['a_win_as_red']}승)")


if __name__ == "__main__":
    main()
