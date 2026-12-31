"""Phân tích ngữ liệu DiCo-NLI để chọn phương pháp (Track 1 EN; bản dịch Track 2-3).

Chỉ đọc *_participant_labeled.csv, nhóm hiện tượng (results/phenomena/), cache dịch NLLB và file xác suất CV.
Không dùng reference.csv hay reverse_pair_id; quan hệ cặp đảo chiều suy từ instance_id (__original/__flipped).

Ghi results/corpus_analysis.md.

Cách chạy (từ thư mục source):
    python scripts/corpus_analysis.py
"""

from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict

from dico_common import LABELS, RESULTS, SHORT, decode, load_pool, probs_path, read_csv, read_probs

OUT_MD = RESULTS / "corpus_analysis.md"
SH = dict(zip(LABELS, SHORT))
SURFACE = {"SUBSET", "SAME_CONTENT", "NUMBER_QUANT", "NEGATION"}
SYSTEMS = {"DeBERTa+ĐXH": ("deberta-v3-large-nli-tf457", "sym")}


def dist(labels: list[str]) -> str:
    c = Counter(labels)
    return " · ".join(f"{SH[k]} {100 * c[k] / len(labels):.0f}%" for k in LABELS)


def table(header: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def nwords(text: str) -> int:
    return len(text.split())


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    pool = {1: load_pool(1), 2: load_pool(2), 3: load_pool(3)}
    rows = pool[1]
    orig = [r for r in rows if r["instance_id"].endswith("__original")]
    flipped = {r["pair_id"] for r in rows if r["instance_id"].endswith("__flipped")}
    by_id = {r["instance_id"]: r for r in rows}
    phen = {r["pair_id"]: r for r in read_csv(RESULTS / "phenomena" / "phenomena_track1.csv")}
    pred = {n: {r["instance_id"]: decode(r, m) for r in read_probs(probs_path(run, 1, "cv"))}
            for n, (run, m) in SYSTEMS.items()}

    md = ["# Phân tích ngữ liệu DiCo-NLI\n",
          "Sinh bằng `scripts/corpus_analysis.py`. Track 1 (EN), train + dev: "
          f"{len(orig)} cặp nguồn, {len(rows)} dòng (kể cả chiều đảo). "
          "Mục 1–3 chỉ nhìn dữ liệu; mục 4 thêm dự đoán CV của mô hình để đo điểm mất do dịch.\n"]

    # 1. Cấu trúc
    md.append("## 1. Cấu trúc dữ liệu\n")
    neg = {r["pair_id"] for r in orig if r["label"] == "NEGATIVE_OTHER"}
    has_flip_nonneg = sum(1 for r in orig if (r["pair_id"] in flipped) == (r["pair_id"] not in neg))
    swap = sum(1 for p in flipped
               if (lambda o, f: o["text1"] == f["text2"] and o["text2"] == f["text1"])(
                   by_id[f"{p}__en-en__original"], by_id[f"{p}__en-en__flipped"]))
    pids = {t: {r["pair_id"] for r in pool[t]} for t in (1, 2, 3)}
    same_label = sum(1 for r in orig
                     if all(by_id_t.get(r["pair_id"]) == r["label"] for by_id_t in
                            ({x["pair_id"]: x["label"] for x in pool[t] if x["instance_id"].endswith("__original")}
                             for t in (2, 3))))
    md += table(["Quan sát", "Kết quả"], [
        ["Có bản đảo chiều ⇔ nhãn không phải NEGATIVE_OTHER", f"{has_flip_nonneg}/{len(orig)} cặp"],
        ["Bản đảo = đổi chỗ text1/text2 của bản gốc", f"{swap}/{len(flipped)} cặp"],
        ["Track 1, 2, 3 dùng chung tập pair_id", "có" if pids[1] == pids[2] == pids[3] else "không"],
        ["Cùng pair_id thì cùng nhãn ở EN, ES, EU", f"{same_label}/{len(orig)} cặp"],
    ])
    md.append("\nHệ quả: (a) mọi cặp EQ/FWD/BWD có sẵn chiều đảo nên mô hình có thể tự kiểm tra hai chiều "
              "(đối xứng hóa); (b) chỉ cần biết dòng có bản đảo hay không là đoán đúng NEG 100%: đây là lỗ hổng của cách "
              "dựng dữ liệu, nhóm không khai thác; (c) Track 2–3 là bản dịch của Track 1 nên dịch ngược sang EN "
              "là hướng tự nhiên.")

    # 2. Giải được bằng bề mặt chữ đến đâu
    md.append("\n## 2. Bao nhiêu cặp giải được bằng bề mặt chữ\n")
    md.append("Nhóm hiện tượng gán bằng luật + Claude Haiku duyệt (`results/phenomena/README.md`).\n")
    groups = defaultdict(list)
    for r in orig:
        p = phen[r["pair_id"]]
        g = p["group"] if p["relation"] == "-" else f"{p['group']}/{p['relation']}"
        groups[g].append(r["label"])
    md += table(["Nhóm", "Cặp", "Tỉ lệ", "Phân bố nhãn gold"],
                [[g, len(v), f"{100 * len(v) / len(orig):.1f}%", dist(v)]
                 for g, v in sorted(groups.items(), key=lambda x: -len(x[1]))])
    surf = sum(len(v) for g, v in groups.items() if g.split("/")[0] in SURFACE)
    md.append(f"\nNhóm bề mặt (tập con, chỉ khác hư từ, số/lượng từ, phủ định): {surf}/{len(orig)} "
              f"({100 * surf / len(orig):.0f}%). Nhóm cần quan hệ từ vựng (đồng nghĩa, thượng/hạ danh, khác "
              f"nghĩa): {len(orig) - surf} ({100 * (len(orig) - surf) / len(orig):.0f}%).")
    sub = [r for r in orig if phen[r["pair_id"]]["group"] == "SUBSET"]
    md.append(f"\nTrong nhóm tập con ({len(sub)} cặp), {dist([r['label'] for r in sub])}: cụm có thêm từ "
              "thường cụ thể hơn, nên luật 'cụm ngắn hơn ⇒ hướng entailment' đúng phần lớn nhưng không hết "
              "(EQ và NEG vẫn có).")

    # 3. Bất đối xứng độ dài
    md.append("\n## 3. Bất đối xứng độ dài và hướng entailment\n")
    md.append("Mọi dòng (gốc + đảo). FWD = text1 suy ra text2.\n")
    by_len = defaultdict(list)
    for r in rows:
        d = nwords(r["text1"]) - nwords(r["text2"])
        by_len["text1 ngắn hơn" if d < 0 else "bằng nhau" if d == 0 else "text1 dài hơn"].append(r["label"])
    md += table(["Độ dài", "Dòng", "Phân bố nhãn gold"],
                [[k, len(by_len[k]), dist(by_len[k])] for k in ("text1 ngắn hơn", "bằng nhau", "text1 dài hơn")])
    agree = sum(1 for r in rows if (r["label"] == "BACKWARD_ENTAILMENT" and nwords(r["text1"]) < nwords(r["text2"]))
                or (r["label"] == "FORWARD_ENTAILMENT" and nwords(r["text1"]) > nwords(r["text2"])))
    n_dir = sum(1 for r in rows if r["label"] in ("FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"))
    md.append(f"\nTrong {n_dir} dòng FWD/BWD, cụm dài hơn là cụm suy ra cụm kia ở {agree} dòng "
              f"({100 * agree / n_dir:.0f}%). Độ dài là tín hiệu mạnh cho hướng, nhưng không phân biệt được "
              "entailment với EQ/NEG: khi hai cụm lệch độ dài vẫn có khoảng 25% EQ và 10% NEG.")

    # Nguồn dữ liệu: không tách được tin cậy
    md.append("\nGhi chú: PhrasIS lấy cụm từ tiêu đề báo và chú thích ảnh, nhưng dữ liệu không ghi nguồn. Đã thử tách "
              "bằng heuristic (tên riêng, Title Case) nhưng sai nhiều vì tiêu đề báo cũng hay viết thường "
              "(vd `missiles` / `ballistic missiles`), nên không phân tích theo nguồn.")

    # 4. Bản dịch
    md.append("\n## 4. Bản dịch ES/EU → EN (NLLB-200-distilled-600M) và điểm mất do dịch\n")
    mt = {(r["lang"], r["src"]): r["en"] for r in read_csv(RESULTS / "mt" / "nllb-200-distilled-600M.csv")}
    en_by = {(r["pair_id"], r["instance_id"].rsplit("__", 1)[1]): r for r in rows}
    deb_en = pred["DeBERTa+ĐXH"]
    rows5 = []
    for t, lang in ((2, "es"), (3, "eu")):
        mt_pred = {r["instance_id"]: decode(r, "sym")
                   for r in read_probs(probs_path("deberta-v3-large-nli-tf457-mt", t, "cv"))}
        exact, para = [], []
        for r in pool[t]:
            e = en_by[(r["pair_id"], r["instance_id"].rsplit("__", 1)[1])]
            same = all(mt[(lang, r[f"text{k}"])].strip().lower() == e[f"text{k}"].strip().lower() for k in "12")
            (exact if same else para).append((r, e))
        for name, mem in (("dịch khớp nguyên văn EN", exact), ("dịch khác EN", para)):
            acc_mt = sum(mt_pred[r["instance_id"]] == r["label"] for r, _ in mem) / len(mem)
            acc_en = sum(deb_en[e["instance_id"]] == e["label"] for _, e in mem) / len(mem)
            rows5.append([lang.upper(), name, len(mem), f"{acc_en:.3f}", f"{acc_mt:.3f}", f"{acc_mt - acc_en:+.3f}"])
    md += table(["Ngôn ngữ", "Nhóm dòng", "Dòng", "Acc DeBERTa trên EN gốc", "Acc DeBERTa trên bản dịch", "Chênh"],
                rows5)
    md.append("\nCùng mô hình, cùng cặp, chỉ khác đầu vào (EN gốc hay bản dịch). Dòng dịch khớp nguyên văn "
              "là đối chứng: chênh ở đó gần 0 thì phần mất điểm nằm ở các dòng dịch lệch.")

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
