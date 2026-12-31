"""Thống kê dữ liệu train/dev của 4 track, chỉ từ *_participant_labeled.csv (không đọc reference.csv).

Ghi bảng markdown vào results/dataset_stats.md.

Cách chạy (từ thư mục source):
    python scripts/dataset_stats.py
"""

from __future__ import annotations

import csv
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "organizers" / "final_data"
OUT = ROOT / "results" / "dataset_stats.md"

LABELS = ("EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER")
TRACK_NAME = {1: "EN", 2: "ES", 3: "EU", 4: "MIX"}


def load(split: str, track: int) -> list[dict]:
    path = DATA / split / f"dico_nli_{split}_track{track}_participant_labeled.csv"
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def direction(row: dict) -> str:
    return f"{row['text1_lang']}-{row['text2_lang']}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    lines: list[str] = []

    def out(text: str = "") -> None:
        lines.append(text)

    data = {(s, t): load(s, t) for s in ("train", "dev") for t in (1, 2, 3, 4)}

    out("# Thống kê dữ liệu DiCo-NLI (train/dev)\n")
    out("Đếm từ `*_participant_labeled.csv`, sinh bằng `scripts/dataset_stats.py`.\n")

    out("## Kích thước và số cặp nguồn\n")
    out("| Track | Split | Dòng | Cặp nguồn (`pair_id`) | Dòng/cặp nguồn | Dòng `__original` | Dòng `__flipped` |")
    out("|---|---|---:|---:|---:|---:|---:|")
    for t in (1, 2, 3, 4):
        for s in ("train", "dev"):
            rows = data[(s, t)]
            pairs = {r["pair_id"] for r in rows}
            orig = sum(r["instance_id"].endswith("__original") for r in rows)
            flip = sum(r["instance_id"].endswith("__flipped") for r in rows)
            out(f"| {t} ({TRACK_NAME[t]}) | {s} | {len(rows)} | {len(pairs)} | {len(rows)/len(pairs):.2f} | {orig} | {flip} |")

    out("\n## Phân bố nhãn\n")
    out("| Track | Split | " + " | ".join(LABELS) + " |")
    out("|---|---|" + "---:|" * len(LABELS))
    for t in (1, 2, 3, 4):
        for s in ("train", "dev"):
            rows = data[(s, t)]
            c = Counter(r["label"] for r in rows)
            n = len(rows)
            out(f"| {t} | {s} | " + " | ".join(f"{c[l]} ({100*c[l]/n:.1f}%)" for l in LABELS) + " |")

    out("\n## Track 4 (MIX): các hướng ngôn ngữ\n")
    out("| Hướng (text1-text2) | train | dev |")
    out("|---|---:|---:|")
    dirs = sorted({direction(r) for r in data[("train", 4)]})
    ctr = {s: Counter(direction(r) for r in data[(s, 4)]) for s in ("train", "dev")}
    for d in dirs:
        out(f"| {d} | {ctr['train'][d]} | {ctr['dev'][d]} |")

    out("\n## Chia theo cặp nguồn: train và dev có chung `pair_id` không\n")
    out("| Track | Số `pair_id` chung train ∩ dev |")
    out("|---|---:|")
    for t in (1, 2, 3, 4):
        tr = {r["pair_id"] for r in data[("train", t)]}
        dv = {r["pair_id"] for r in data[("dev", t)]}
        out(f"| {t} | {len(tr & dv)} |")

    out("\n## Độ dài cụm (số từ tách theo khoảng trắng)\n")
    out("| Track | Split | Trung bình text1 | Trung bình text2 | Lớn nhất |")
    out("|---|---|---:|---:|---:|")
    for t in (1, 2, 3, 4):
        for s in ("train", "dev"):
            rows = data[(s, t)]
            l1 = [len(r["text1"].split()) for r in rows]
            l2 = [len(r["text2"].split()) for r in rows]
            out(f"| {t} | {s} | {statistics.mean(l1):.2f} | {statistics.mean(l2):.2f} | {max(l1 + l2)} |")

    text = "\n".join(lines) + "\n"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
