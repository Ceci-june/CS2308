"""Gán nhóm hiện tượng bề mặt cho mỗi cặp nguồn Track 1 (EN), train + dev.

Chỉ nhìn text1/text2 của chiều __original (không nhìn nhãn), một nhóm mỗi pair_id, xét theo thứ tự ưu tiên:
    NEGATION        một bên có từ phủ định, bên kia không
    NUMBER_QUANT    tập số / lượng từ của hai bên khác nhau
    SAME_CONTENT    cùng tập từ nội dung (chỉ khác hư từ, thứ tự, số ít/nhiều)
    SUBSET          từ nội dung bên này nằm trọn trong bên kia
    PARTIAL_OVERLAP chung ít nhất một từ nội dung, mỗi bên có từ riêng
    NO_OVERLAP      không chung từ nội dung nào
Hai nhóm cuối được duyệt thêm quan hệ từ vựng (SYNONYM / HYPERNYM / OTHER) ở bước duyệt.

Ghi results/phenomena/rule_labels.csv và chia results/phenomena/review/chunk_<k>.csv (không có nhãn gold)
để duyệt.

Cách chạy (từ thư mục source):
    python scripts/phenomena.py           # gán nhóm, chia phần duyệt
    python scripts/phenomena.py --merge   # ghép kết quả duyệt (xem merge())
"""

from __future__ import annotations

import re
import sys
from collections import Counter

from dico_common import RESULTS, load_pool, read_csv, write_csv

OUT = RESULTS / "phenomena"
N_CHUNKS = 5

NEGATION = {"no", "not", "n't", "never", "without", "none", "nobody", "nothing", "nowhere", "neither", "nor"}
NUMBER_WORDS = {
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty",
    "forty", "fifty", "hundred", "hundreds", "thousand", "thousands", "million", "millions", "billion",
    "dozen", "dozens", "half", "first", "second", "third", "single", "double", "pair", "couple",
    "all", "every", "each", "both", "some", "many", "few", "several", "most", "much", "more", "less",
    "everyone", "everybody", "someone", "somebody", "anyone", "everything", "something", "multiple",
}
STOP = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "and", "or", "by", "from", "into", "onto",
    "is", "are", "was", "were", "be", "been", "being", "has", "have", "had", "'s", "s", "its", "it", "this",
    "that", "these", "those", "as", "his", "her", "their", "there", "while",
}
TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|n't")


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower().replace("’", "'"))


def norm(tok: str) -> str:
    """Bỏ số nhiều đơn giản để 'dog' và 'dogs', 'battery' và 'batteries' tính là một từ."""
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def quantity(toks: list[str]) -> set[str]:
    return {t for t in toks if t.isdigit() or t in NUMBER_WORDS}


def content(toks: list[str]) -> set[str]:
    return {norm(t) for t in toks if t not in STOP and t not in NEGATION and t not in NUMBER_WORDS}


def classify(text1: str, text2: str) -> str:
    t1, t2 = tokens(text1), tokens(text2)
    if any(t in NEGATION for t in t1) != any(t in NEGATION for t in t2):
        return "NEGATION"
    if quantity(t1) != quantity(t2):
        return "NUMBER_QUANT"
    c1, c2 = content(t1), content(t2)
    if c1 == c2:
        return "SAME_CONTENT"
    if c1 < c2 or c2 < c1:
        return "SUBSET"
    if c1 & c2:
        return "PARTIAL_OVERLAP"
    return "NO_OVERLAP"


def merge() -> None:
    """Ghép kết quả duyệt thành results/phenomena/phenomena_track1.csv.

    Lượt 1 (review/out_<k>.csv): duyệt nhóm và quan hệ, nhưng chunk_<k> cắt theo thứ tự file nên mỗi phần
    gần như chỉ một nhãn gold; quan hệ lượt 1 vì vậy có thể bị mồi theo ngữ cảnh. Nhóm lấy từ lượt 1.
    Lượt 2 (review/rel_out_<k>.csv): chỉ quan hệ, các cặp chồng lấn được xáo trộn.
    Lượt 3 (review/rel3_out_<k>.csv): chỉ các cặp lượt 1 và 2 khác nhau, xáo trộn, không cho xem nhãn trước,
    kèm độ chắc chắn và note lý do. Quan hệ cuối = đa số 3 lượt; cả 3 khác nhau thì lấy lượt 3 (agreement 1/3).
    """
    rule = {r["pair_id"]: r for r in read_csv(OUT / "rule_labels.csv")}
    r1 = {r["pair_id"]: r for k in range(N_CHUNKS) for r in read_csv(OUT / "review" / f"out_{k}.csv")}
    r2 = {r["pair_id"]: r["relation"] for path in sorted((OUT / "review").glob("rel_out_*.csv"))
          for r in read_csv(path)}
    r3 = {r["pair_id"]: r for path in sorted((OUT / "review").glob("rel3_out_*.csv")) for r in read_csv(path)}
    assert set(r1) == set(rule), "lượt 1 thiếu hoặc thừa pair_id"
    rows = []
    for pid, r in rule.items():
        group = r1[pid]["final_group"]
        row = {"pair_id": pid, "rule_group": r["rule_group"], "group": group, "group_note": r1[pid]["note"],
               "relation": "-", "relation_agreement": "-", "relation_round1": "-", "relation_round2": "-",
               "relation_round3": "-", "relation_confidence": "-", "relation_note": ""}
        if group in ("PARTIAL_OVERLAP", "NO_OVERLAP"):
            a, b = r1[pid]["relation"], r2[pid]
            row.update(relation_round1=a, relation_round2=b)
            if a == b:
                row.update(relation=a, relation_agreement="2/2")
            else:
                c = r3[pid]
                assert c["relation"] in ("SYNONYM", "HYPERNYM", "OTHER"), f"{pid}: thiếu quan hệ lượt 3"
                row.update(relation=c["relation"], relation_round3=c["relation"],
                           relation_agreement="2/3" if c["relation"] in (a, b) else "1/3",
                           relation_confidence=c["confidence"], relation_note=c["note"])
        rows.append(row)
    write_csv(OUT / "phenomena_track1.csv", list(rows[0]), rows)

    changed = sum(r["group"] != r["rule_group"] for r in rows)
    ov = [r for r in rows if r["relation"] != "-"]
    print(f"{len(rows)} cặp; nhóm sửa so với luật: {changed} ({100 * changed / len(rows):.1f}%)")
    print(f"Quan hệ: {len(ov)} cặp chồng lấn; đồng thuận "
          + ", ".join(f"{k} {v}" for k, v in sorted(Counter(r["relation_agreement"] for r in ov).items()))
          + "; lượt 3 độ chắc chắn " + ", ".join(
              f"{k} {v}" for k, v in Counter(r["relation_confidence"] for r in ov if r["relation_round3"] != "-").items()))
    for g, n in Counter(r["group"] for r in rows).most_common():
        print(f"  {g:16s} {n:5d}")
    print("  " + "  ".join(f"{k} {v}" for k, v in Counter(r["relation"] for r in ov).most_common()))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if "--merge" in sys.argv:
        merge()
        return
    rows =[r for r in load_pool(1) if r["instance_id"].endswith("__original")]
    labeled = [{"pair_id": r["pair_id"], "split": r["split"], "text1": r["text1"], "text2": r["text2"],
                "label": r["label"], "rule_group": classify(r["text1"], r["text2"])} for r in rows]
    write_csv(OUT / "rule_labels.csv", list(labeled[0]), labeled)

    # File duyệt không có nhãn gold và split, để người duyệt chỉ dựa vào hai cụm.
    review = [{k: r[k] for k in ("pair_id", "text1", "text2", "rule_group")} for r in labeled]
    size = -(-len(review) // N_CHUNKS)
    for k in range(N_CHUNKS):
        write_csv(OUT / "review" / f"chunk_{k}.csv", list(review[0]), review[k * size:(k + 1) * size])

    print(f"{len(labeled)} cặp nguồn, {N_CHUNKS} phần duyệt, mỗi phần tối đa {size} cặp")
    groups = Counter(r["rule_group"] for r in labeled)
    for g, n in groups.most_common():
        by_label = Counter(r["label"] for r in labeled if r["rule_group"] == g)
        print(f"  {g:16s} {n:5d}  " + "  ".join(f"{lab[:3]} {c}" for lab, c in by_label.most_common()))


if __name__ == "__main__":
    main()
