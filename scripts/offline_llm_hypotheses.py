"""Rà giả thuyết H1, H2, H3 về LLM (Track 1, CV, chỉ đọc file xác suất).

H1: W-F1 LLM zero-shot thấp hơn DeBERTa fine-tune, chủ yếu do NEGATIVE_OTHER -> tách chênh W-F1 theo nhãn.
H2: SoftCons LLM (từng chiều độc lập, chưa đối xứng hóa) thấp hơn encoder, do thiên lệch vị trí và thứ tự hai cụm.
H3: khoảng cách LLM-encoder hẹp hơn ở đồng nghĩa và thượng/hạ danh, rộng hơn ở tập con từ và NEG.

Nhóm hiện tượng gom như error_analysis_cv.py (group, kèm relation với nhóm chồng lấn). Đây là nhãn nhiễu:
do luật + Claude Haiku gán, không có người kiểm (results/phenomena/README.md).
Khoảng tin cậy: bootstrap ghép cặp theo pair_id, 2000 lượt, seed 2027, percentile 95%.

    python -X utf8 scripts/offline_llm_hypotheses.py

Ghi results/offline/h1_f1_by_label.csv, h2_order_bias.csv, h3_accuracy.csv, h3_gaps.csv, h3_contrasts.csv,
h3_by_label.csv.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from dico_common import LABELS, RESULTS, SHORT, decode, load_pool, probs_path, read_csv, read_probs, write_csv
from error_analysis_cv import load_phenomena, PHEN_FINAL
from offline_bootstrap import _gold, _scorer

OUT = RESULTS / "offline"
TRACK = 1
DRAWS, SEED = 2000, 2027
SYSTEMS = {"llm_yn": ("llm-qwen3-8b-yn", "sym"), "llm_zs_sym": ("llm-qwen3-8b-zs", "sym"),
           "llm_zs": ("llm-qwen3-8b-zs", "argmax"), "xlmr_sym": ("xlmr-large", "sym"),
           "deberta_sym": ("deberta-v3-large-nli-tf457", "sym")}
GAPS = [("deberta_sym", "llm_yn"), ("deberta_sym", "llm_zs_sym"), ("xlmr_sym", "llm_yn"), ("xlmr_sym", "llm_zs_sym")]
H3_NARROW = ("SYNONYM", "HYPERNYM")
H3_WIDE = ("SUBSET", "NEG_gold", "NEG_group_NO_OVERLAP_OTHER", "NEGATION_group")


def fmt(x: float) -> str:
    return f"{x:.4f}"


def ci(values: np.ndarray) -> tuple[str, str]:
    lo, hi = np.percentile(values, [2.5, 97.5])
    return fmt(lo), fmt(hi)


def h1(gold_rows: dict, preds: dict) -> None:
    """Chênh W-F1 = tổng theo nhãn của (tỉ trọng nhãn x chênh F1 nhãn), dùng report của scorer của ban tổ chức."""
    _scorer()   # đưa thư mục ban tổ chức vào sys.path
    from evaluation_functions.metrics import compute_classification_report
    gold = _gold(TRACK)
    rows = []
    for enc, llm in (("deberta", "llm_zs"), ("deberta_sym", "llm_zs_sym"), ("deberta_sym", "llm_yn"), ("deberta_sym", "llm_fs8_sym")):
        ra = compute_classification_report(gold, preds[enc])
        rb = compute_classification_report(gold, preds[llm])
        total = ra.weighted_f1 - rb.weighted_f1
        for lab, short in zip(LABELS, SHORT):
            a, b = ra.per_label[lab], rb.per_label[lab]
            part = a.support / len(gold) * (a.f1 - b.f1)
            rows.append({"encoder": enc, "llm": llm, "label": short, "support": a.support,
                         "f1_encoder": fmt(a.f1), "f1_llm": fmt(b.f1),
                         "recall_encoder": fmt(a.recall), "recall_llm": fmt(b.recall),
                         "precision_encoder": fmt(a.precision), "precision_llm": fmt(b.precision),
                         "contribution": fmt(part), "share_of_gap": fmt(part / total), "wf1_gap": fmt(total)})
    write_csv(OUT / "h1_f1_by_label.csv", list(rows[0]), rows)


def h2(preds: dict) -> None:
    """Thiên lệch vị trí đáp án và thứ tự hai cụm của zs/fs8, đo trên từng thứ tự đáp án."""
    ids = sorted(preds["llm_zs"])
    gold = _gold(TRACK)
    rows = []
    positions = {"fwd": LABELS, "rev": tuple(reversed(LABELS))}
    for run in ("llm-qwen3-8b-zs", "llm-qwen3-8b-fs8"):
        od = read_csv(probs_path(run, TRACK, "cv").with_name("track1_cv_orders.csv"))
        by = defaultdict(dict)
        for d in od:
            lab = max(LABELS, key=lambda x: float(d[f"p_{x}"]))
            by[(d["instance_id"], d["dir"])][d["order"]] = lab
        # chiều p: input đúng (text1, text2)
        for order in ("fwd", "rev"):
            lab = {i: by[(i, "p")][order] for i in ids}
            acc = sum(lab[i] == gold[i].label for i in ids) / len(ids)
            pos = Counter(positions[order].index(lab[i]) + 1 for i in ids)
            rows.append({"run": run, "stat": f"acc_order_{order}", "value": fmt(acc)})
            for k in (1, 2, 3, 4):
                rows.append({"run": run, "stat": f"position_{k}_share_order_{order}", "value": fmt(pos[k] / len(ids))})
        agree = sum(by[(i, "p")]["fwd"] == by[(i, "p")]["rev"] for i in ids) / len(ids)
        rows.append({"run": run, "stat": "two_orders_same_label", "value": fmt(agree)})
        # p của cùng input khi đảo hai cụm: decode trên p và r trong file gộp hai thứ tự
        probs = {r["instance_id"]: r for r in read_probs(probs_path(run, TRACK, "cv"))}
        same = Counter()
        for i in ids:
            a = LABELS[int(np.argmax(probs[i]["p"]))]
            b = LABELS[int(np.argmax(probs[i]["r"]))]
            same[(a, b)] += 1
        for (a, b), n in same.most_common():
            if a == b or (a, b) in (("FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"), ("BACKWARD_ENTAILMENT", "FORWARD_ENTAILMENT")):
                rows.append({"run": run, "stat": f"swap_inputs_{a}_{b}", "value": fmt(n / len(ids))})
    # yn: SoftCons thiếu chỉ vì NEG? scorer tính NEG là không nhất quán; r_* là đảo nhãn của p_*.
    pair_rows = defaultdict(list)
    for i in ids:
        if gold[i].reverse_pair_id:
            pair_rows[gold[i].pair_id].append(i)
    for name in ("llm_yn", "llm_zs", "llm_zs_sym", "deberta", "deberta_sym", "xlmr", "xlmr_sym"):
        p = preds[name]
        n = len(pair_rows)
        neg = sum(any(p[i] == "NEGATIVE_OTHER" for i in v) for v in pair_rows.values())
        rows.append({"run": name, "stat": "reversible_pairs_with_NEG_prediction", "value": fmt(neg / n)})
    write_csv(OUT / "h2_order_bias.csv", ["run", "stat", "value"], rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pool = {r["instance_id"]: r for r in load_pool(TRACK)}
    ids = sorted(pool)
    all_systems = {**SYSTEMS, "deberta": ("deberta-v3-large-nli-tf457", "argmax"), "xlmr": ("xlmr-large", "argmax"),
                   "llm_fs8_sym": ("llm-qwen3-8b-fs8", "sym")}
    preds = {n: {r["instance_id"]: decode(r, m) for r in read_probs(probs_path(run, TRACK, "cv"))}
             for n, (run, m) in all_systems.items()}
    h1(pool, preds)
    h2(preds)

    phen, src = load_phenomena()
    assert src == "đã duyệt"
    meta = {r["pair_id"]: r for r in read_csv(PHEN_FINAL)}
    pids = sorted({pool[i]["pair_id"] for i in ids})
    pidx = {p: k for k, p in enumerate(pids)}
    names = list(SYSTEMS)
    n_rows = np.zeros(len(pids))
    correct = np.zeros((len(names), len(pids)))
    labels = {}
    for i in ids:
        k = pidx[pool[i]["pair_id"]]
        n_rows[k] += 1
        labels[pool[i]["pair_id"]] = pool[i]["label"] if pool[i]["label"] != "BACKWARD_ENTAILMENT" else "FORWARD_ENTAILMENT"
        for s, n in enumerate(names):
            correct[s, k] += preds[n][i] == pool[i]["label"]
    # nhãn gộp theo cặp: EQ, ENT (FWD/BWD), NEG
    lab_of = np.array([{"EQUIVALENCE": "EQ", "FORWARD_ENTAILMENT": "ENT", "NEGATIVE_OTHER": "NEG"}[labels[p]] for p in pids])
    rel = np.array([meta[p]["relation"] for p in pids])
    grp = np.array([meta[p]["group"] for p in pids])
    agree = np.array([meta[p]["relation_agreement"] for p in pids])
    fine = np.array([phen[p] for p in pids])

    masks = {"SYNONYM": rel == "SYNONYM", "HYPERNYM": rel == "HYPERNYM", "OTHER_relation": rel == "OTHER",
             "SUBSET": grp == "SUBSET", "SAME_CONTENT": grp == "SAME_CONTENT", "NUMBER_QUANT": grp == "NUMBER_QUANT",
             "NEG_gold": lab_of == "NEG", "NEG_group_NO_OVERLAP_OTHER": fine == "NO_OVERLAP/OTHER",
             "NEGATION_group": grp == "NEGATION", "ALL": np.ones(len(pids), bool),
             "SYNONYM_agree2of2": (rel == "SYNONYM") & (agree == "2/2"),
             "HYPERNYM_agree2of2": (rel == "HYPERNYM") & (agree == "2/2")}
    for g in sorted(set(fine)):
        masks.setdefault(f"fine:{g}", fine == g)

    rng = np.random.default_rng(SEED)
    W = np.stack([np.bincount(rng.integers(0, len(pids), len(pids)), minlength=len(pids)) for _ in range(DRAWS)]).astype(float)

    def acc_boot(mask: np.ndarray, s: int) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            return (W[:, mask] @ correct[s, mask]) / (W[:, mask] @ n_rows[mask])

    def acc_point(mask: np.ndarray, s: int) -> float:
        return correct[s, mask].sum() / n_rows[mask].sum()

    acc_rows, gap_rows, boots = [], [], {}
    for g, mask in masks.items():
        dist = Counter(lab_of[mask])
        row_base = {"group": g, "pairs": int(mask.sum()), "rows": int(n_rows[mask].sum()),
                    "pct_EQ": fmt(dist["EQ"] / mask.sum()), "pct_ENT": fmt(dist["ENT"] / mask.sum()),
                    "pct_NEG": fmt(dist["NEG"] / mask.sum())}
        for s, n in enumerate(names):
            b = acc_boot(mask, s)
            boots[(g, n)] = b
            lo, hi = ci(b[np.isfinite(b)])
            acc_rows.append({**row_base, "system": n, "accuracy": fmt(acc_point(mask, s)), "ci_lo": lo, "ci_hi": hi})
        for enc, llm in GAPS:
            d = boots[(g, enc)] - boots[(g, llm)]
            lo, hi = ci(d[np.isfinite(d)])
            boots[(g, enc, llm)] = d
            gap_rows.append({**row_base, "encoder": enc, "llm": llm,
                             "gap": fmt(acc_point(mask, names.index(enc)) - acc_point(mask, names.index(llm))),
                             "ci_lo": lo, "ci_hi": hi})
    write_csv(OUT / "h3_accuracy.csv", list(acc_rows[0]), acc_rows)
    write_csv(OUT / "h3_gaps.csv", list(gap_rows[0]), gap_rows)

    # Hiệu của hai khoảng cách: dương nghĩa là nhóm "rộng" đúng là rộng hơn nhóm "hẹp", như H3 dự đoán.
    con = []
    for enc, llm in GAPS:
        point = {g: acc_point(masks[g], names.index(enc)) - acc_point(masks[g], names.index(llm)) for g in masks}
        for narrow in H3_NARROW:
            for wide in H3_WIDE:
                if wide == "NEGATION_group":
                    continue   # 3 cặp, không đủ để so
                d = boots[(wide, enc, llm)] - boots[(narrow, enc, llm)]
                lo, hi = ci(d[np.isfinite(d)])
                verdict = "đúng H3" if float(lo) > 0 else "ngược H3" if float(hi) < 0 else "không phân biệt được"
                con.append({"encoder": enc, "llm": llm, "narrow": narrow, "wide": wide,
                            "gap_narrow": fmt(point[narrow]), "gap_wide": fmt(point[wide]),
                            "wide_minus_narrow": fmt(point[wide] - point[narrow]), "ci_lo": lo, "ci_hi": hi,
                            "verdict": verdict})
    write_csv(OUT / "h3_contrasts.csv", list(con[0]), con)

    # Kiểm nhiễu theo nhãn: quan hệ tương quan mạnh với nhãn gold, nên tách gap theo nhãn trong từng nhóm.
    lab_rows = []
    for g in ("SYNONYM", "HYPERNYM", "OTHER_relation", "SUBSET", "SAME_CONTENT", "NUMBER_QUANT"):
        for lab in ("EQ", "ENT", "NEG"):
            mask = masks[g] & (lab_of == lab)
            if mask.sum() < 20:
                continue
            row = {"group": g, "gold": lab, "pairs": int(mask.sum())}
            for s, n in enumerate(names):
                row[n] = fmt(acc_point(mask, s))
            for enc, llm in GAPS:
                d = acc_boot(mask, names.index(enc)) - acc_boot(mask, names.index(llm))
                lo, hi = ci(d[np.isfinite(d)])
                row[f"gap_{enc}_{llm}"] = fmt(acc_point(mask, names.index(enc)) - acc_point(mask, names.index(llm)))
                row[f"gap_{enc}_{llm}_ci"] = f"{lo}..{hi}"
            lab_rows.append(row)
    write_csv(OUT / "h3_by_label.csv", list(lab_rows[0]), lab_rows)
    print(f"Đã ghi {OUT}")


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    main()
