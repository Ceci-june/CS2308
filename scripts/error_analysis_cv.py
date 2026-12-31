"""Phân tích lỗi Track 1 trên dự đoán out-of-fold (CV 5 fold, train+dev) của XLM-R, DeBERTa và ensemble.

Gồm: điểm scorer của ban tổ chức, precision/recall theo nhãn, ma trận nhầm, độ dài cụm, loại mất nhất quán ở cặp đảo
chiều, độ chính xác theo nhóm hiện tượng (results/phenomena/), so sánh XLM-R với DeBERTa, và đối xứng hóa sửa được gì.
Gold lấy từ *_participant_labeled.csv; reference.csv chỉ vào scorer.

Ghi results/error_analysis_cv.md và results/error_analysis_cv_examples.csv.

Cách chạy (từ thư mục source):
    python scripts/error_analysis_cv.py
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict

from dico_common import LABELS, RESULTS, SHORT, decode, load_pool, probs_path, read_csv, read_probs, score, write_csv

TRACK = 1
OUT_MD = RESULTS / "error_analysis_cv.md"
OUT_CSV = RESULTS / "error_analysis_cv_examples.csv"
PHEN_FINAL = RESULTS / "phenomena" / "phenomena_track1.csv"
PHEN_RULE = RESULTS / "phenomena" / "rule_labels.csv"

# tên hiển thị -> (run, decode)
SYSTEMS = {
    "XLM-R": ("xlmr-large", "argmax"),
    "XLM-R+ĐXH": ("xlmr-large", "sym"),
    "DeBERTa": ("deberta-v3-large-nli-tf457", "argmax"),
    "DeBERTa+ĐXH": ("deberta-v3-large-nli-tf457", "sym"),
    "Ensemble+ĐXH": ("post-dx-avg", "argmax"),  # file này đã là trung bình hai mô hình sau ĐXH
}
SH = dict(zip(LABELS, SHORT))
REVERSE = {"EQUIVALENCE": "EQUIVALENCE", "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
           "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT"}
CATS = ("đúng cả hai chiều", "nhất quán nhưng sai nhãn", "cùng một nhãn ở hai chiều",
        "một chiều bị đẩy sang NEG", "không nhất quán, loại khác")


def pair_cat(go: str, gf: str, po: str, pf: str) -> str:
    if po == go and pf == gf:
        return CATS[0]
    if po in REVERSE and pf == REVERSE[po]:
        return CATS[1]
    if po == pf:
        return CATS[2]
    if "NEGATIVE_OTHER" in (po, pf):
        return CATS[3]
    return CATS[4]


def length_bin(r: dict) -> str:
    n = max(len(r["text1"].split()), len(r["text2"].split()))
    return "1-2" if n <= 2 else "3-4" if n <= 4 else "5+"


def load_phenomena() -> tuple[dict[str, str], str]:
    """pair_id -> nhóm (nhóm chồng lấn kèm quan hệ từ vựng nếu đã duyệt)."""
    if PHEN_FINAL.is_file():
        out = {}
        for r in read_csv(PHEN_FINAL):
            g = r["group"]
            out[r["pair_id"]] = f"{g}/{r['relation']}" if r["relation"] not in ("", "-") else g
        return out, "đã duyệt"
    return {r["pair_id"]: r["rule_group"] for r in read_csv(PHEN_RULE)}, "chỉ luật, chưa duyệt"


def table(header: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    gold = {r["instance_id"]: r for r in load_pool(TRACK)}
    pred: dict[str, dict[str, str]] = {}
    for name, (run, mode) in SYSTEMS.items():
        rows = read_probs(probs_path(run, TRACK, "cv"))
        pred[name] = {r["instance_id"]: decode(r, mode) for r in rows}
        assert set(pred[name]) == set(gold), f"{name}: id không khớp gold"
    names = list(SYSTEMS)
    ids = sorted(gold)
    phen, phen_src = load_phenomena()
    ok = {n: {i: pred[n][i] == gold[i]["label"] for i in ids} for n in names}

    md = ["# Phân tích lỗi Track 1 trên CV 5 fold (train+dev)\n",
          f"Sinh bằng `scripts/error_analysis_cv.py`. {len(ids)} dòng, mỗi dòng do mô hình không train trên "
          "cặp đó dự đoán (out-of-fold). ĐXH (đối xứng hóa) = trung bình p(A,B) với đảo nhãn của p(B,A). "
          "Ensemble = trung bình xác suất XLM-R và DeBERTa rồi ĐXH.\n"]

    # 1. Điểm tổng
    md.append("## 1. Điểm tổng (scorer của ban tổ chức)\n")
    rows = []
    for n in names:
        s = score(TRACK, pred[n])
        acc = sum(ok[n].values()) / len(ids)
        rows.append([n, f"{s['weighted_f1']:.4f}", f"{s['soft_cons']:.4f}", f"{s['hard_cons']:.4f}", f"{acc:.4f}"])
    md += table(["Hệ thống", "W-F1", "SoftCons", "HardCons", "Accuracy"], rows)

    # 2. Theo nhãn
    md.append("\n## 2. Precision / recall theo nhãn\n")
    rows = []
    for lab in LABELS:
        row = [f"{SH[lab]} ({sum(gold[i]['label'] == lab for i in ids)})"]
        for n in names:
            tp = sum(1 for i in ids if gold[i]["label"] == lab and pred[n][i] == lab)
            pp = sum(1 for i in ids if pred[n][i] == lab)
            gp = sum(1 for i in ids if gold[i]["label"] == lab)
            row.append(f"{tp / pp:.2f} / {tp / gp:.2f}")
        rows.append(row)
    md += table(["Nhãn (số dòng)"] + [f"{n} P / R" for n in names], rows)
    for n in ("DeBERTa+ĐXH", "Ensemble+ĐXH"):
        md.append(f"\nMa trận nhầm {n} (hàng = gold, cột = dự đoán):\n")
        conf = Counter((gold[i]["label"], pred[n][i]) for i in ids)
        md += table(["gold \\ pred"] + list(SHORT), [[SH[g]] + [conf[(g, p)] for p in LABELS] for g in LABELS])
        errs = Counter({k: v for k, v in conf.items() if k[0] != k[1]})
        tot = sum(errs.values())
        md.append(f"\nLỗi {tot}/{len(ids)}. Nhầm nhiều nhất: " + "; ".join(
            f"{SH[g]} → {SH[p]} {c} ({100 * c / tot:.0f}%)" for (g, p), c in errs.most_common(4)))

    # 3. Độ dài
    md.append("\n## 3. Accuracy theo độ dài cụm dài hơn (số từ)\n")
    bins = defaultdict(list)
    for i in ids:
        bins[length_bin(gold[i])].append(i)
    md += table(["Độ dài", "Dòng"] + names,
                [[b, len(bins[b])] + [f"{sum(ok[n][i] for i in bins[b]) / len(bins[b]):.3f}" for n in names]
                 for b in ("1-2", "3-4", "5+")])

    # 4. Cặp đảo chiều
    pairs = []  # (pair_id, id original, id flipped)
    for i in ids:
        if i.endswith("__original") and gold[i]["label"] in REVERSE:
            f = i.replace("__original", "__flipped")
            pairs.append((gold[i]["pair_id"], i, f))
    cat = {n: {p: pair_cat(gold[o]["label"], gold[f]["label"], pred[n][o], pred[n][f]) for p, o, f in pairs}
           for n in names}
    md.append(f"\n## 4. Loại mất nhất quán ({len(pairs)} cặp đảo chiều)\n")
    md += table(["Loại"] + names,
                [[c] + [f"{100 * sum(v == c for v in cat[n].values()) / len(pairs):.1f}%" for n in names]
                 for c in CATS])
    for n in ("XLM-R", "DeBERTa"):
        same = Counter(pred[n][o] for p, o, f in pairs if cat[n][p] == CATS[2])
        md.append(f"\n{n}, nhãn của loại 'cùng một nhãn ở hai chiều': "
                  + ", ".join(f"{SH[k]} {v}" for k, v in same.most_common()))

    # 5. Nhóm hiện tượng
    md.append(f"\n## 5. Accuracy theo nhóm hiện tượng ({phen_src})\n")
    md.append("Nhóm gán theo cặp nguồn (results/phenomena/), hai chiều cùng nhóm.\n")
    groups = defaultdict(list)
    for i in ids:
        groups[phen[gold[i]["pair_id"]]].append(i)
    rows = []
    for g in sorted(groups, key=lambda g: -len(groups[g])):
        mem = groups[g]
        dist = Counter(gold[i]["label"] for i in mem)
        rows.append([g, len(mem), " ".join(f"{SH[k]} {100 * v / len(mem):.0f}%" for k, v in dist.most_common())]
                    + [f"{sum(ok[n][i] for i in mem) / len(mem):.3f}" for n in names])
    md += table(["Nhóm", "Dòng", "Phân bố gold"] + names, rows)

    # 6. So sánh XLM-R+ĐXH với DeBERTa+ĐXH
    a, b = "XLM-R+ĐXH", "DeBERTa+ĐXH"
    md.append(f"\n## 6. So sánh {a} với {b} (theo dòng)\n")
    cell = {i: ("cả hai đúng" if ok[a][i] and ok[b][i] else f"chỉ {a} đúng" if ok[a][i]
                else f"chỉ {b} đúng" if ok[b][i] else "cả hai sai") for i in ids}
    kinds = ["cả hai đúng", f"chỉ {a} đúng", f"chỉ {b} đúng", "cả hai sai"]
    md += table(["Ô", "Dòng", "Tỉ lệ", f"Ensemble đúng"],
                [[k, sum(cell[i] == k for i in ids), f"{100 * sum(cell[i] == k for i in ids) / len(ids):.1f}%",
                  f"{sum(ok['Ensemble+ĐXH'][i] for i in ids if cell[i] == k)}"] for k in kinds])
    md.append("\nTheo nhóm hiện tượng (số dòng mỗi ô):\n")
    md += table(["Nhóm"] + kinds,
                [[g] + [sum(cell[i] == k for i in groups[g]) for k in kinds]
                 for g in sorted(groups, key=lambda g: -len(groups[g]))])
    both_wrong = Counter((gold[i]["label"], pred[b][i]) for i in ids if cell[i] == "cả hai sai")
    md.append("\nÔ 'cả hai sai', gold → dự đoán DeBERTa+ĐXH nhiều nhất: " + "; ".join(
        f"{SH[g]} → {SH[p]} {c}" for (g, p), c in both_wrong.most_common(5)))

    # 7. Đối xứng hóa sửa được gì
    md.append("\n## 7. Đối xứng hóa sửa được gì (cặp đảo chiều: loại trước → sau)\n")
    for base in ("XLM-R", "DeBERTa"):
        after = f"{base}+ĐXH"
        trans = Counter((cat[base][p], cat[after][p]) for p, _, _ in pairs)
        md.append(f"\n**{base}** (chỉ các cặp đổi loại):\n")
        md += table(["Trước ĐXH", "Sau ĐXH", "Số cặp"],
                    [[x, y, c] for (x, y), c in trans.most_common() if x != y])
        fixed = sum(1 for i in ids if not ok[base][i] and ok[after][i])
        broke = sum(1 for i in ids if ok[base][i] and not ok[after][i])
        md.append(f"\nTheo dòng: sai → đúng {fixed}, đúng → sai {broke}. "
                  f"Dòng NEG (không có chiều đảo): sai → đúng "
                  f"{sum(1 for i in ids if gold[i]['label'] == 'NEGATIVE_OTHER' and not ok[base][i] and ok[after][i])}, "
                  f"đúng → sai "
                  f"{sum(1 for i in ids if gold[i]['label'] == 'NEGATIVE_OTHER' and ok[base][i] and not ok[after][i])}")

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    examples = [{"instance_id": i, "pair_id": gold[i]["pair_id"], "group": phen[gold[i]["pair_id"]],
                 "text1": gold[i]["text1"], "text2": gold[i]["text2"], "gold": SH[gold[i]["label"]],
                 "cell": cell[i], **{n: SH[pred[n][i]] for n in names}}
                for i in ids if not all(ok[n][i] for n in names)]
    write_csv(OUT_CSV, list(examples[0]), examples)
    print("\n".join(md))


if __name__ == "__main__":
    main()
