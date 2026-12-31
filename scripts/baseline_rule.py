"""Mô hình luật tập con từ (chạy trên CPU, vài giây).

Mỗi cặp (A, B) được xếp vào một nhóm theo tập từ: A ⊂ B, A ⊃ B, A = B, khác. Xác suất 4 nhãn của mỗi
nhóm học từ phần train (đếm + làm mượt Laplace). Cột r_* là xác suất của chính mô hình cho (B, A),
nên decode "sym" (đối xứng hóa) dùng được. Đây là mốc sàn.

    python scripts/baseline_rule.py            # ghi results/probs/rule-subset/track{1-4}_{cv,dev}.csv
    python scripts/evaluate.py rule-subset
"""

from __future__ import annotations

import re
from collections import Counter

from dico_common import LABELS, TRACKS, cv_splits, load_split, write_probs

RUN = "rule-subset"
TOKEN = re.compile(r"\w+|'s")


def bucket(text1: str, text2: str) -> str:
    a, b = set(TOKEN.findall(text1.lower())), set(TOKEN.findall(text2.lower()))
    if a == b:
        return "eq"
    if a < b:
        return "sub"
    if a > b:
        return "sup"
    return "other"


def fit(rows: list[dict]) -> dict[str, list[float]]:
    count = Counter((bucket(r["text1"], r["text2"]), r["label"]) for r in rows)
    table = {}
    for g in ("eq", "sub", "sup", "other"):
        c = [count[(g, lab)] + 1 for lab in LABELS]
        table[g] = [x / sum(c) for x in c]
    return table


def predict(table: dict, rows: list[dict], fold: str) -> list[dict]:
    return [{"instance_id": r["instance_id"], "fold": fold,
             "p": table[bucket(r["text1"], r["text2"])],
             "r": table[bucket(r["text2"], r["text1"])]} for r in rows]


def main() -> None:
    for track in TRACKS:
        oof = []
        for k, train, test in cv_splits(track):
            oof += predict(fit(train), test, str(k))
        print(write_probs(RUN, track, "cv", oof))
        print(write_probs(RUN, track, "dev", predict(fit(load_split("train", track)), load_split("dev", track), "dev")))


if __name__ == "__main__":
    main()
