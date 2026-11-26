"""학습 곡선 그래프 (보고서용). logs/*.csv 를 읽어 여러 실험을 한 그래프에 겹쳐 그린다.

    python plot_logs.py A_base B_lstm C_nocurriculum
    python plot_logs.py A_base C_nocurriculum --smooth 10 --out report_curves.png

인자는 실험 이름(= logs/<이름>.csv) 또는 CSV 경로. 결과는 PNG로 저장된다.
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")                      # 창 없이 파일로 저장
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(ROOT, "logs")

plt.rcParams["font.family"] = ["Malgun Gothic", "sans-serif"]    # Windows 한글 폰트
plt.rcParams["axes.unicode_minus"] = False


def load(name):
    path = name if name.lower().endswith(".csv") else os.path.join(LOG_DIR, f"{name}.csv")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"빈 로그: {path}")
    return rows


def col(rows, key):
    """(steps, 값) 리스트. 값이 빈 칸인 행은 건너뜀"""
    xs, ys = [], []
    for r in rows:
        if r.get(key, "") != "":
            xs.append(float(r["steps"]))
            ys.append(float(r[key]))
    return xs, ys


def smooth(ys, k):
    if k <= 1:
        return ys
    out = []
    for i in range(len(ys)):
        w = ys[max(0, i - k + 1):i + 1]
        out.append(sum(w) / len(w))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="실험 이름 또는 CSV 경로")
    ap.add_argument("--smooth", type=int, default=5, help="이동 평균 창 (업데이트 수)")
    ap.add_argument("--out", default=os.path.join(ROOT, "learning_curves.png"))
    args = ap.parse_args()

    panels = [
        ("winrate_50", "승률 (최근 50판)", (0, 1.02)),
        ("avg_return", "평균 보상 (최근 50판)", None),
        ("accuracy", "명중률 (맞힌 수/발사 수)", (0, 1.02)),
        ("hits_taken", "판당 피격 횟수", None),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for run in args.runs:
        rows = load(run)
        label = os.path.splitext(os.path.basename(run))[0]
        for ax, (key, title, ylim) in zip(axes.flat, panels):
            xs, ys = col(rows, key)
            if xs:
                ax.plot(xs, smooth(ys, args.smooth), label=label, linewidth=1.6)
            ax.set_title(title)
            ax.set_xlabel("학습 스텝 (결정 수)")
            if ylim:
                ax.set_ylim(*ylim)
            ax.grid(alpha=0.3)

        # 레벨 승급 시점을 첫 번째 패널에 점선으로 표시 (실험이 1개일 때만 깔끔)
        if len(args.runs) == 1:
            prev = None
            for r in rows:
                lv = int(r["level"])
                if prev is not None and lv > prev:
                    axes[0, 0].axvline(float(r["steps"]), color="gray", linestyle=":", linewidth=1)
                    axes[0, 0].text(float(r["steps"]), 0.03, f"Lv{lv}", fontsize=8, color="gray")
                prev = lv
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
