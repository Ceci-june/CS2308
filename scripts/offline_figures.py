"""Vẽ biểu đồ từ results/offline/*.csv (chạy sau offline_bootstrap.py và offline_llm_hypotheses.py).

    python -X utf8 scripts/offline_figures.py

Cần matplotlib==3.10.7. Thanh sai là khoảng tin cậy 95% bootstrap theo pair_id.
Số đầy đủ và khoảng tin cậy nằm trong các CSV cùng thư mục.
Ghi results/offline/figures/*.png và results/offline/langpairs_track4.csv.
"""

from __future__ import annotations

from collections import defaultdict
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MultipleLocator, ScalarFormatter
import numpy as np

from dico_common import RESULTS, decode, load_pool, probs_path, read_probs, write_csv

OUT = RESULTS / "offline"
FIG = OUT / "figures"
INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e4e3de"
COLOR = {"xlmr": "#2a78d6", "deberta": "#eb6834", "ensemble": "#1baf7a", "llm": "#eda100",
         "base": "#8a8982"}
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 15, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.facecolor": "white", "legend.frameon": False})


PHENOMENA_VI = {"SAME_CONTENT": "Chỉ khác hư từ, số ít/nhiều", "SUBSET": "Tập con từ", "SYNONYM": "Đồng nghĩa",
                "NUMBER_QUANT": "Khác số, lượng từ", "HYPERNYM": "Thượng/hạ danh", "OTHER_relation": "Khác nghĩa"}


def load(name: str) -> list[dict]:
    with (OUT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


SYS = load("bootstrap_systems.csv")


def get(track: int, system: str, metric: str = "weighted_f1", scope: str = "all") -> tuple[float, float, float] | None:
    for r in SYS:
        if r["track"] == str(track) and r["system"] == system and r["metric"] == metric and r["scope"] == scope:
            return float(r["point"]), float(r["ci_lo"]), float(r["ci_hi"])
    return None


def num(v: float, digits: int) -> str:
    """Số thập phân dấu phẩy."""
    return f"{v:.{digits}f}".replace(".", ",")


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), ScalarFormatter):
                axis.set_major_formatter(FuncFormatter(lambda v, _: num(v, 1)))
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_tn2() -> None:
    items = [("Luật", "rule", None, "base", (0, 14), "center"),
             ("Zero-shot NLI", "zs_nli_sym", None, "base", (-12, -6), "right"),
             ("LLM 4 lựa chọn", "llm_zs_sym", "llm_zs", "llm", (-12, 10), "right"),
             ("LLM 4 lựa chọn + 8 ví dụ", "llm_fs8_sym", "llm_fs8", "llm", (-14, -30), "right"),
             ("LLM hỏi tách Yes/No", "llm_yn_sym", None, "llm", (-12, 6), "right"),
             ("XLM-R", "xlmr_sym", "xlmr", "xlmr", (12, -8), "left"),
             ("DeBERTa", "deberta_sym", "deberta", "deberta", (-62, -8), "right"),
             ("Ensemble", "ensemble_sym", None, "ensemble", (0, 12), "center")]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.add_patch(Rectangle((0.72, 0.36), 0.31, 0.2, color="#eef2ff", zorder=0))
    ax.text(0.875, 0.375, "Nhất quán nhưng sai nhiều", ha="center", color=MUTED, fontsize=15)
    for lab, s, before, c, off, ha in items:
        x, y = get(1, s, "soft_cons")[0], get(1, s)[0]
        if before:
            x0, y0 = get(1, before, "soft_cons")[0], get(1, before)[0]
            ax.annotate("", xy=(x, y), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="-|>", color=COLOR[c], lw=1.6, alpha=0.75, shrinkA=4, shrinkB=6))
            ax.plot(x0, y0, "o", ms=9, mfc="white", mec=COLOR[c], mew=2)
        ax.plot(x, y, "o", ms=11, color=COLOR[c])
        ax.annotate(lab, (x, y), textcoords="offset points", xytext=off, ha=ha, fontsize=16)
    ax.set_xlabel("SoftCons", fontsize=18)
    ax.set_ylabel("Weighted F1", fontsize=18)
    ax.tick_params(labelsize=18)
    ax.set_xlim(0.2, 1.03)
    ax.set_ylim(0.36, 0.92)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=9, mfc="white", mec=MUTED, mew=2, label="Trước đối xứng hóa"),
                       Line2D([], [], marker="o", ls="", ms=11, color=MUTED, label="Sau đối xứng hóa")],
              loc="upper left", fontsize=15)
    save(fig, "fig_tn2_soft_vs_f1.png")


def fig_tn3_main() -> None:
    series = [("DeBERTa + bản dịch", "deberta_sym", "deberta"), ("Ensemble", "ensemble_sym", "ensemble"), ("LLM đọc thẳng", "llm_yn_sym", "llm")]
    w = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for k, (lab, s, c) in enumerate(series):
        xs = [i - 0.4 + w * (k + 0.5) for i in range(4)]
        vals = [get(t, s)[0] for t in (1, 2, 3, 4)]
        bars = ax.bar(xs, vals, width=w - 0.02, color=COLOR[c], label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, num(v, 2), ha="center", va="bottom", fontsize=17, color=INK)
    ax.set_xticks(range(4), ["Tiếng Anh", "Tây Ban Nha", "Basque", "Khác ngôn ngữ"], fontsize=18)
    ax.set_ylim(0, 1)
    ax.yaxis.set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.14), fontsize=17)
    save(fig, "fig_tn3_main.png")


def langpairs() -> None:
    """Accuracy từng hướng ngôn ngữ Track 4, bootstrap theo pair_id, 2000 lượt, seed 2027."""
    pool = load_pool(4)
    systems = {"deberta_sym": ("deberta-v3-large-nli-tf457-mt", "sym"), "llm_yn_sym": ("llm-qwen3-8b-yn", "sym")}
    pred = {n: {r["instance_id"]: decode(r, m) for r in read_probs(probs_path(run, 4, "cv"))} for n, (run, m) in systems.items()}
    dirs = ("en-es", "es-en", "en-eu", "eu-en", "es-eu", "eu-es")
    pids = sorted({r["pair_id"] for r in pool})
    idx = {p: i for i, p in enumerate(pids)}
    rng = np.random.default_rng(2027)
    W = np.stack([np.bincount(rng.integers(0, len(pids), len(pids)), minlength=len(pids)) for _ in range(2000)]).astype(float)
    rows = []
    for n in systems:
        for d in dirs:
            total, hit = np.zeros(len(pids)), np.zeros(len(pids))
            for r in pool:
                if f"{r['text1_lang']}-{r['text2_lang']}" == d:
                    k = idx[r["pair_id"]]
                    total[k] += 1
                    hit[k] += pred[n][r["instance_id"]] == r["label"]
            boot = W @ hit / (W @ total)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append({"system": n, "direction": d, "rows": int(total.sum()), "accuracy": f"{hit.sum() / total.sum():.4f}",
                         "ci_lo": f"{lo:.4f}", "ci_hi": f"{hi:.4f}"})
    write_csv(OUT / "langpairs_track4.csv", list(rows[0]), rows)


def fig_tn5() -> None:
    rows = defaultdict(dict)
    for r in load("h3_accuracy.csv"):
        if r["group"] in PHENOMENA_VI:
            rows[r["group"]][r["system"]] = (float(r["accuracy"]), float(r["ci_lo"]), float(r["ci_hi"]))
    groups = sorted(rows, key=lambda g: rows[g]["deberta_sym"][0])
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for y, g in enumerate(groups):
        for s, c, d in (("xlmr_sym", "xlmr", -0.14), ("deberta_sym", "deberta", 0.14)):
            v = rows[g][s]
            ax.errorbar(v[0], y + d, xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="o", ms=11, color=COLOR[c], capsize=3, lw=1.8)
    ax.set_yticks(range(len(groups)), [PHENOMENA_VI[g] for g in groups], fontsize=18)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=18)
    ax.set_xlabel("Accuracy", fontsize=18)
    ax.set_xlim(0.53, 0.95)
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=11, color=COLOR["xlmr"], label="XLM-R"),
                       Line2D([], [], marker="o", ls="", ms=11, color=COLOR["deberta"], label="DeBERTa NLI")],
              ncol=2, loc="upper center", bbox_to_anchor=(0.4, 1.13), fontsize=17)
    save(fig, "fig_tn5_phenomena.png")


def main() -> None:
    fig_tn2()
    fig_tn3_main()
    langpairs()
    fig_tn5()
    print(f"Đã ghi {FIG}")


if __name__ == "__main__":
    main()
