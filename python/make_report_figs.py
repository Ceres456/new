"""보고서용 추가 그림. logs/*.csv 와 eval_*.csv 를 읽어 report_assets/ 에 PNG로 저장한다.

    python make_report_figs.py
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "report_assets")
plt.rcParams["font.family"] = ["Malgun Gothic", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


def read(*names):
    rows = []
    for n in names:
        with open(os.path.join(ROOT, n), newline="", encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    return rows


def rate(rows):
    return 100 * sum(int(r["win"]) for r in rows) / sum(int(r["episodes"]) for r in rows)


def fig_maps():
    rows = read("eval_M12.csv", "eval_M12_noobs.csv", "eval_S_selfplay.csv")
    models = [("E", "E (평지 학습, 43차원)", "#9AA5B1"), ("M12", "M50 (맵 학습, 50차원)", "#4C78A8"),
              ("M12_noobs", "M45 (맵 학습, 45차원)", "#1F3A5F"), ("S_selfplay", "S (M45 + 자가 대전)", "#E07B39")]
    conds = [("1", "0"), ("1", "1"), ("2", "0"), ("2", "1")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    panels = [(["맵1 A", "맵1 B", "맵2 A", "맵2 B"], [lambda r, c=c: (r["map"], r["side"]) == c for c in conds],
               "맵/진영별 (레벨 0~3 합산, 400판)"),
              (["레벨 0", "레벨 1", "레벨 2", "레벨 3"], [lambda r, v=v: r["level"] == v for v in "0123"],
               "봇 레벨별 (맵/진영 합산, 400판)")]
    for ax, (labels, filters, title) in zip(axes, panels):
        for k, (key, name, color) in enumerate(models):
            ys = [rate([r for r in rows if r["model"] == key and f(r)]) for f in filters]
            ax.bar([i + (k - 1.5) * 0.2 for i in range(4)], ys, 0.2, label=name, color=color)
        ax.set_xticks(range(4), labels)
        ax.set_ylim(0, 105)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("승률 (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(OUT, "fig_maps.png"), dpi=150)


def fig_selfplay():
    rows = read(os.path.join("logs", "S_selfplay.csv"))

    def series(key, scale):
        pts = [(float(r["steps"]), float(r[key]) * scale) for r in rows if r[key] != ""]
        ys = [p[1] for p in pts]
        sm = [sum(ys[max(0, i - 9):i + 1]) / len(ys[max(0, i - 9):i + 1]) for i in range(len(ys))]
        return [p[0] for p in pts], sm

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for key, name, color in [("vs_init_winrate", "시작 모델(M45) 상대", "#1F3A5F"),
                             ("vs_snap_winrate", "과거의 자신 상대", "#E07B39"),
                             ("vs_bot_winrate", "레벨 3 봇 상대", "#54A24B")]:
        axes[0].plot(*series(key, 100), label=name, color=color, linewidth=1.6)
    axes[0].set_title("상대별 승률 (최근 50판, %)")
    axes[0].set_ylim(0, 105)
    axes[0].legend()
    axes[1].plot(*series("timeout", 2), color="#B04A4A", linewidth=1.6)      # 최근 50판 중 판수 → %
    axes[1].set_title("시간 초과 비율 (최근 50판, %)")
    axes[1].set_ylim(0, 60)
    for ax in axes:
        ax.set_xlabel("학습 스텝 (결정 수)")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_selfplay.png"), dpi=150)


def fig_standoff():
    im = Image.open(os.path.join(OUT, "standoff_map1.png"))
    im.crop((290, 70, 1300, 690)).save(os.path.join(OUT, "fig_standoff.png"))


if __name__ == "__main__":
    fig_maps()
    fig_selfplay()
    fig_standoff()
    print("저장:", OUT)
