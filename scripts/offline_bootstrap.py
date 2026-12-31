"""Bootstrap ghép cặp theo pair_id cho W-F1, SoftCons, HardCons (chỉ cần file xác suất, không cần GPU).

Mỗi lượt lấy lại có hoàn lại các pair_id (cả 2 chiều, ở Track 4 cả 6 hướng ngôn ngữ của pair_id đi cùng nhau),
mọi hệ thống trong một track dùng chung một lượt lấy mẫu nên chênh giữa hai hệ thống là chênh ghép cặp.
Mỗi lượt gọi đúng compute_classification_report và compute_consistency_report của scorer của ban tổ chức
(hai hàm mà compute_evaluation ghép lại); id được gắn thêm số thứ tự để một pair_id lặp lại vẫn tính nhiều lần.

Trước khi tính, điểm gốc của từng hệ thống phải khớp results/results.csv đến 4 chữ số (score_check.csv).
Có dòng lệch thì dừng, không ghi kết quả bootstrap.

    python -X utf8 scripts/offline_bootstrap.py [--draws 2000] [--seed 2027] [--workers 12]

Ghi results/offline/score_check.csv, bootstrap_systems.csv, bootstrap_diffs.csv.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from dico_common import PROBS_DIR, RESULTS, RESULTS_CSV, _gold, _scorer, decode, load_folds, probs_path, read_csv, \
    read_probs, score, write_csv

OUT = RESULTS / "offline"
METRICS = ("weighted_f1", "soft_cons", "hard_cons", "accuracy")
XLMR_DIRECT = {1: "xlmr-large", 2: "xlmr-large-tf457", 3: "xlmr-large-tf457", 4: "xlmr-large-tf457"}
DEBERTA = {1: "deberta-v3-large-nli-tf457", 2: "deberta-v3-large-nli-tf457-mt", 3: "deberta-v3-large-nli-tf457-mt",
           4: "deberta-v3-large-nli-tf457-mt"}
RAW_RUN = "deberta-v3-large-raw-tf457"
# Fold XLM-R đọc thẳng học được (chọn sau khi xem acc từng fold).
LEARNED = {1: (0, 1, 2, 3, 4), 2: (0, 1, 3), 3: (0, 1, 2, 4), 4: (1, 2, 3, 4)}
def systems_of(track: int) -> dict[str, tuple[str, str]]:
    """tên -> (run, decode)."""
    out = {"rule": ("rule-subset", "argmax"),
           "zs_nli_sym": ("zs-deberta-v3-large-nli", "sym"),
           "llm_zs": ("llm-qwen3-8b-zs", "argmax"), "llm_zs_sym": ("llm-qwen3-8b-zs", "sym"),
           "llm_yn": ("llm-qwen3-8b-yn", "argmax"), "llm_yn_sym": ("llm-qwen3-8b-yn", "sym"),
           "xlmr": (XLMR_DIRECT[track], "argmax"), "xlmr_sym": (XLMR_DIRECT[track], "sym"),
           "deberta": (DEBERTA[track], "argmax"), "deberta_sym": (DEBERTA[track], "sym"),
           "ensemble_sym": ("post-dx-avg", "sym")}
    if track == 1:
        out["llm_fs8"] = ("llm-qwen3-8b-fs8", "argmax")
        out["llm_fs8_sym"] = ("llm-qwen3-8b-fs8", "sym")
        if probs_path(RAW_RUN, 1, "cv").is_file():
            out["debraw"] = (RAW_RUN, "argmax")
            out["debraw_sym"] = (RAW_RUN, "sym")
    return out


def diffs_of(track: int, names: set[str]) -> list[tuple[str, str, str]]:
    """(a, b, nhóm): chênh = a - b."""
    wanted = [("deberta_sym", "xlmr_sym", "DeBERTa so XLM-R"),
              ("ensemble_sym", "deberta_sym", "ensemble so DeBERTa"),
              ("ensemble_sym", "xlmr_sym", "ensemble so XLM-R"),
              ("deberta_sym", "deberta", "sau so trước đối xứng hóa"),
              ("xlmr_sym", "xlmr", "sau so trước đối xứng hóa"),
              ("llm_zs_sym", "llm_zs", "sau so trước đối xứng hóa"),
              ("llm_yn_sym", "llm_yn", "sau so trước đối xứng hóa"),
              ("llm_fs8_sym", "llm_fs8", "sau so trước đối xứng hóa"),
              ("llm_yn_sym", "llm_zs_sym", "LLM yn so zs"),
              ("llm_yn_sym", "llm_zs", "LLM yn so zs"),
              ("llm_fs8_sym", "llm_zs_sym", "LLM fs8 so zs"),
              ("deberta_sym", "llm_yn_sym", "encoder so LLM"),
              ("xlmr_sym", "llm_yn_sym", "encoder so LLM"),
              ("deberta", "llm_zs", "encoder so LLM (chưa đối xứng hóa)"),
              ("xlmr", "llm_zs", "encoder so LLM (chưa đối xứng hóa)"),
              ("deberta_sym", "llm_zs_sym", "encoder so LLM"),
              ("xlmr_sym", "llm_zs_sym", "encoder so LLM"),
              ("llm_yn_sym", "zs_nli_sym", "LLM so zero-shot NLI"),
              ("debraw_sym", "deberta_sym", "DeBERTa gốc so bản đã học NLI"),
              ("debraw", "deberta", "DeBERTa gốc so bản đã học NLI"),
              ("debraw_sym", "debraw", "sau so trước đối xứng hóa")]
    return [w for w in wanted if w[0] in names and w[1] in names]


def scopes_of(track: int, names: set[str]) -> dict[str, tuple[int, ...]]:
    """Phạm vi fold. 'all' là chính; các phạm vi khác chỉ để đọc XLM-R tách khỏi fold collapse."""
    out = {"all": (0, 1, 2, 3, 4)}
    if track in (2, 3, 4):
        out["xlmr_learned"] = LEARNED[track]
    if track == 2:
        out["xlmr_noncollapse"] = (0, 1, 2, 3)   # giữ fold 2 (acc 0.68, yếu nhưng không kẹt)
    return out


# ---------- worker: mỗi tiến trình tự nạp dữ liệu một track ----------

_S: dict = {}


def _init(track: int, folds: tuple[int, ...]) -> None:
    gold = _gold(track)
    fold_of = load_folds()
    systems = systems_of(track)
    preds = {name: {r["instance_id"]: decode(r, mode) for r in read_probs(probs_path(run, track, "cv"))}
             for name, (run, mode) in systems.items()}
    pairs = build_groups(gold, fold_of, folds)
    _, _, _ = _scorer()
    _S.update(preds=preds, pair_rows=pairs[0], pair_rev=pairs[1], names=list(systems))


def build_groups(gold, fold_of, folds):
    """Mỗi pair_id: danh sách (id, GoldInstance) và danh sách cặp đảo chiều (giống build_reversible_pairs)."""
    from evaluation_functions.validation import build_reversible_pairs
    keep = {i: g for i, g in gold.items() if fold_of[g.pair_id] in folds}
    rows: dict[str, list] = {}
    for i, g in keep.items():
        rows.setdefault(g.pair_id, []).append((i, g))
    revs: dict[str, list] = {p: [] for p in rows}
    for p in build_reversible_pairs(keep):
        revs[keep[p.first_id].pair_id].append(p)
    pids = sorted(rows)
    return [rows[p] for p in pids], [revs[p] for p in pids]


def _draw(idx: np.ndarray) -> np.ndarray:
    """Một lượt: trả mảng (hệ thống, chỉ số)."""
    from evaluation_functions.metrics import compute_classification_report, compute_consistency_report
    from evaluation_functions.schemas import ReversiblePair
    gold, pairs = {}, []
    for j, pi in enumerate(idx):
        for i, g in _S["pair_rows"][pi]:
            gold[(j, i)] = g
        for p in _S["pair_rev"][pi]:
            pairs.append(ReversiblePair((j, p.first_id), (j, p.second_id), p.first_label, p.second_label))
    out = np.zeros((len(_S["names"]), len(METRICS)))
    for s, name in enumerate(_S["names"]):
        pred_all = _S["preds"][name]
        pred = {k: pred_all[k[1]] for k in gold}
        cl = compute_classification_report(gold, pred)
        co = compute_consistency_report(pairs, pred, max_pair_errors=0)
        out[s] = cl.weighted_f1, co.soft_cons, co.hard_cons, cl.accuracy
    return out


def bootstrap(track: int, folds: tuple[int, ...], draws: int, seed: int, workers: int) -> tuple[list[str], np.ndarray, int]:
    _init(track, folds)
    n_pairs = len(_S["pair_rows"])
    names = list(_S["names"])
    # Lượt không lấy lại (mỗi cặp đúng một lần) phải ra đúng điểm của compute_evaluation.
    identity, point = _draw(np.arange(n_pairs)), point_scores(track, folds)
    for s, name in enumerate(names):
        if any(abs(identity[s, k] - point[name][m]) > 1e-12 for k, m in enumerate(METRICS)):
            raise SystemExit(f"Track {track}, {name}: nhánh bootstrap lệch compute_evaluation")
    rng = np.random.default_rng(seed)
    all_idx = [rng.integers(0, n_pairs, n_pairs) for _ in range(draws)]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(track, folds)) as ex:
        res = list(ex.map(_draw, all_idx, chunksize=max(1, draws // (workers * 8))))
    return names, np.stack(res), n_pairs


def point_scores(track: int, folds: tuple[int, ...]) -> dict[str, dict[str, float]]:
    """Điểm gốc bằng compute_evaluation (dico_common.score), như evaluate.py."""
    gold, fold_of = _gold(track), load_folds()
    out = {}
    for name, (run, mode) in systems_of(track).items():
        pred = {r["instance_id"]: decode(r, mode) for r in read_probs(probs_path(run, track, "cv"))
                if fold_of[gold[r["instance_id"]].pair_id] in folds}
        s = score(track, pred)
        s["accuracy"] = sum(pred[i] == gold[i].label for i in pred) / len(pred)
        out[name] = s
    return out


def check_against_log(points: dict[int, dict[str, dict[str, float]]]) -> tuple[list[dict], int]:
    log = {(r["run"], r["decode"], r["track"]): r for r in read_csv(RESULTS_CSV) if r["mode"] == "cv"}
    rows, bad = [], 0
    for track, per in points.items():
        for name, s in per.items():
            run, mode = systems_of(track)[name]
            ref = log.get((run, mode, str(track)))
            row = {"track": track, "system": name, "run": run, "decode": mode}
            for m in ("weighted_f1", "soft_cons", "hard_cons"):
                row[m] = f"{s[m]:.4f}"
                row[f"{m}_log"] = ref[m] if ref else ""
            if ref is None:
                row["status"] = "không có dòng trong results.csv"
            elif all(row[m] == row[f"{m}_log"] for m in ("weighted_f1", "soft_cons", "hard_cons")):
                row["status"] = "khớp"
            else:
                row["status"] = "LỆCH"
                bad += 1
            rows.append(row)
    return rows, bad


def check_gold_labels(track: int) -> None:
    """Nhãn trong *_participant_labeled.csv phải trùng reference.csv mà scorer đọc."""
    from dico_common import load_pool
    gold = _gold(track)
    pool = load_pool(track)
    if len(pool) != len(gold) or any(gold[r["instance_id"]].label != r["label"] for r in pool):
        raise SystemExit(f"Track {track}: nhãn participant_labeled khác reference")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    for t in (1, 2, 3, 4):
        check_gold_labels(t)
    points_all = {t: point_scores(t, (0, 1, 2, 3, 4)) for t in (1, 2, 3, 4)}
    check, bad = check_against_log(points_all)
    write_csv(OUT / "score_check.csv", list(check[0]), check)
    for row in check:
        if row["status"] != "khớp":
            print(row)
    if bad:
        raise SystemExit(f"{bad} hệ thống lệch results.csv: không chạy bootstrap")
    print(f"Điểm gốc: {sum(r['status'] == 'khớp' for r in check)} khớp, "
          f"{sum(r['status'].startswith('không') for r in check)} không có dòng log, 0 lệch", flush=True)

    sys_rows, diff_rows = [], []
    for t in (1, 2, 3, 4):
        names0 = set(systems_of(t))
        for scope, folds in scopes_of(t, names0).items():
            names, boot, n_pairs = bootstrap(t, folds, args.draws, args.seed, args.workers)
            point = point_scores(t, folds)
            print(f"track {t} {scope} folds {folds}: {n_pairs} cặp, {boot.shape}", flush=True)
            for s, name in enumerate(names):
                run, mode = systems_of(t)[name]
                for k, m in enumerate(METRICS):
                    lo, hi = np.percentile(boot[:, s, k], [2.5, 97.5])
                    sys_rows.append({"track": t, "scope": scope, "folds": "".join(map(str, folds)), "system": name,
                                     "run": run, "decode": mode, "metric": m, "point": f"{point[name][m]:.4f}",
                                     "ci_lo": f"{lo:.4f}", "ci_hi": f"{hi:.4f}", "n_pairs": n_pairs})
            for a, b, grp in diffs_of(t, names0):
                ia, ib = names.index(a), names.index(b)
                for k, m in enumerate(METRICS):
                    d = boot[:, ia, k] - boot[:, ib, k]
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    diff_rows.append({"track": t, "scope": scope, "folds": "".join(map(str, folds)), "group": grp,
                                      "a": a, "b": b, "metric": m,
                                      "diff": f"{point[a][m] - point[b][m]:.4f}", "ci_lo": f"{lo:.4f}",
                                      "ci_hi": f"{hi:.4f}", "excludes_zero": bool(lo > 0 or hi < 0),
                                      "n_pairs": n_pairs})
    write_csv(OUT / "bootstrap_systems.csv", list(sys_rows[0]), sys_rows)
    write_csv(OUT / "bootstrap_diffs.csv", list(diff_rows[0]), diff_rows)
    print(f"Đã ghi {OUT}", flush=True)


if __name__ == "__main__":
    main()
