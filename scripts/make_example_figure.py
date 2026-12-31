"""Vẽ 2 hình ví dụ minh họa bài toán: 4 nhãn; đảo chiều và đa ngôn ngữ. Ví dụ lấy từ dữ liệu dev và README của ban tổ chức.

    python -X utf8 scripts/make_example_figure.py results/offline/figures

Ghi fig_example_labels.png và fig_example_reverse_lang.png vào thư mục đã cho.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
BLUE, INK, MUTED, LINE, TINT = "#2F6BFF", "#1F2937", "#6B7280", "#C9D3E6", "#EEF3FF"
OUT = Path(sys.argv[1])
UNIT = 13 / 14  # inch mỗi đơn vị vẽ


def canvas(height):
    fig, ax = plt.subplots(figsize=(14 * UNIT, height * UNIT))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, size=15):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=TINT, ec=LINE, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK)


def arrow(ax, a, b, style="-|>", color=BLUE, ls="-", lw=2.4):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=20, color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0))


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)


def fig_labels():
    fig, ax = canvas(4.9)
    cards = [
        ("EQUIVALENCE", "A và B cùng nghĩa", "A youthful male child", "A young boy", "<|-|>"),
        ("FORWARD_ENTAILMENT", "A suy ra B, không ngược lại", "Everyone is hungry", "Someone is hungry", "-|>"),
        ("BACKWARD_ENTAILMENT", "B suy ra A, không ngược lại", "Video", "Security video", "<|-"),
        ("NEGATIVE_OTHER", "Gần giống, liên quan, đối lập\nhoặc không liên quan", "on the grass", "by a tree", None),
    ]
    w, gap = 3.32, 0.2
    for i, (label, meaning, a, b, style) in enumerate(cards):
        x = 0.08 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0.05), w, 4.8, boxstyle="round,pad=0,rounding_size=0.1", fc="white", ec=LINE, lw=1.1))
        ax.text(x + w / 2, 4.4, label, ha="center", va="center", fontsize=15, weight="bold", color=BLUE, family="Consolas")
        box(ax, x + 0.15, 3.15, w - 0.3, 0.75, a)
        box(ax, x + 0.15, 1.3, w - 0.3, 0.75, b)
        cx = x + w / 2
        if style:
            arrow(ax, (cx, 3.15), (cx, 2.05), style=style)
        else:
            arrow(ax, (cx, 3.15), (cx, 2.05), style="-", color=MUTED, ls=(0, (3, 3)), lw=1.6)
            ax.text(cx, 2.6, "×", ha="center", va="center", fontsize=22, color=MUTED, weight="bold", bbox=dict(fc="white", ec="none", pad=1))
        ax.text(x + w / 2, 0.65, meaning, ha="center", va="center", fontsize=13, color=MUTED, linespacing=1.15)
    save(fig, "fig_example_labels.png")


def fig_reverse_lang():
    fig, ax = canvas(4.9)
    ax.text(0.08, 4.6, "Đảo chiều: Nhãn đổi theo", fontsize=18, weight="bold", color=INK, va="center")
    for y, tag, left, right, style, label in [
        (2.75, "(A, B)", "Several people", "People", "-|>", "FORWARD"),
        (1.05, "(B, A)", "People", "Several people", "<|-", "BACKWARD"),
    ]:
        ax.text(0.08, y + 0.4, tag, fontsize=15, color=MUTED, va="center")
        box(ax, 0.85, y, 2.0, 0.8, left)
        arrow(ax, (2.85, y + 0.4), (3.6, y + 0.4), style=style)
        box(ax, 3.6, y, 2.0, 0.8, right)
        ax.text(5.72, y + 0.4, label, fontsize=15, color=BLUE, weight="bold", va="center", family="Consolas")
    ax.plot([7.08, 7.08], [0.2, 4.8], color=LINE, lw=1)
    ax.text(7.3, 4.6, "Đa ngôn ngữ: Nhãn giữ nguyên", fontsize=18, weight="bold", color=INK, va="center")
    rows = [("Anh", "Several people", "People"), ("Tây Ban Nha", "Varias personas", "Personas"),
            ("Basque", "Hainbat pertsona", "Pertsonak"), ("Trộn", "Several people", "Pertsonak")]
    for i, (name, a, b) in enumerate(rows):
        y = 3.3 - i * 1.0
        ax.text(7.3, y + 0.35, name, fontsize=13, color=INK, va="center")
        box(ax, 8.75, y, 2.1, 0.7, a, size=13)
        arrow(ax, (10.85, y + 0.35), (11.25, y + 0.35), lw=2)
        box(ax, 11.25, y, 1.3, 0.7, b, size=13)
        ax.text(12.62, y + 0.35, "FORWARD", fontsize=13, color=BLUE, weight="bold", va="center", family="Consolas")
    save(fig, "fig_example_reverse_lang.png")


fig_labels()
fig_reverse_lang()
