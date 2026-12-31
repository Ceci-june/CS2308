"""Khung đánh giá chung: đường dẫn, đọc dữ liệu, fold, file xác suất, chấm điểm.

Chỉ dùng thư viện chuẩn. Mô hình đọc dữ liệu từ *_participant_labeled.csv;
reference.csv chỉ được đọc trong score() để đưa vào scorer của ban tổ chức.

File xác suất (giao diện giữa các tầng), một dòng mỗi instance:
    instance_id, fold, p_EQ, p_FWD, p_BWD, p_NEG [, r_EQ, r_FWD, r_BWD, r_NEG]
- p_*: xác suất mô hình cho input (text1, text2).
- r_*: xác suất chính mô hình đó cho input đảo (text2, text1), do mô hình tự chạy (không tra cặp
  trong file). Có r_* thì decode "sym" (đối xứng hóa) dùng được.
- fold: 0..4 (dự đoán out-of-fold trên train+dev) hoặc "dev" (train trên train, đoán dev).
"""

from __future__ import annotations

import csv
import os
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Có thể đổi đường dẫn bằng biến môi trường, vd khi chạy trên Kaggle.
ORGANIZERS = Path(os.environ.get("DICO_ORGANIZERS", ROOT / "data" / "organizers"))
DATA = ORGANIZERS / "final_data"
RESULTS = Path(os.environ.get("DICO_RESULTS", ROOT / "results"))
FOLDS_FILE = Path(os.environ.get("DICO_FOLDS", ROOT / "results" / "folds.csv"))
PROBS_DIR = RESULTS / "probs"
RESULTS_CSV = RESULTS / "results.csv"

TRACKS = (1, 2, 3, 4)
N_FOLDS = 5
FOLD_SEED = 2027

LABELS = ("EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER")
SHORT = ("EQ", "FWD", "BWD", "NEG")
# Phép đảo nhãn theo chỉ số trong LABELS: EQ->EQ, FWD<->BWD, NEG->NEG (NEG không có phép đảo trong
# scorer, giữ nguyên để gộp xác suất).
REV_INDEX = (0, 2, 1, 3)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_split(split: str, track: int) -> list[dict[str, str]]:
    """Dòng của *_participant_labeled.csv, thêm cột 'split'."""
    rows = read_csv(DATA / split / f"dico_nli_{split}_track{track}_participant_labeled.csv")
    for row in rows:
        row["split"] = split
    return rows


def load_pool(track: int) -> list[dict[str, str]]:
    """Train + dev của một track, dùng cho CV."""
    return load_split("train", track) + load_split("dev", track)


def apply_mt(rows: list[dict[str, str]], cache: Path) -> list[dict[str, str]]:
    """Translate-test: thay text ES/EU bằng bản dịch EN (cột en) trong cache của translate_mt.py.

    Text EN giữ nguyên; cụm thiếu trong cache thì báo lỗi, không lặng lẽ để nguyên văn.
    """
    en = {(r["lang"], r["src"]): r["en"] for r in read_csv(cache)}
    out = []
    for row in rows:
        row = dict(row)
        for k in ("1", "2"):
            if row[f"text{k}_lang"] != "en":
                row[f"text{k}"] = en[(row[f"text{k}_lang"], row[f"text{k}"])]
        out.append(row)
    return out


# ---------- fold ----------

def make_folds() -> list[dict[str, str]]:
    """Chia pair_id của train+dev thành N_FOLDS fold, phân tầng theo nhãn của chiều original.

    pair_id dùng chung cho cả 4 track nên một fold ứng với cùng các cặp nguồn ở mọi track.
    """
    label_of: dict[str, tuple[str, str]] = {}
    for row in load_pool(1):
        if row["instance_id"].endswith("__original"):
            label_of[row["pair_id"]] = (row["label"], row["split"])
    rng = random.Random(FOLD_SEED)
    out = []
    for label in LABELS:
        pids = sorted(p for p, (lab, _) in label_of.items() if lab == label)
        rng.shuffle(pids)
        for i, pid in enumerate(pids):
            out.append({"pair_id": pid, "split": label_of[pid][1], "fold": str(i % N_FOLDS)})
    out.sort(key=lambda r: r["pair_id"])
    return out


def load_folds() -> dict[str, int]:
    if not FOLDS_FILE.is_file():
        raise SystemExit(f"Chưa có {FOLDS_FILE}; chạy: python scripts/make_folds.py")
    return {r["pair_id"]: int(r["fold"]) for r in read_csv(FOLDS_FILE)}


def cv_splits(track: int):
    """Sinh (fold, train_rows, test_rows) cho CV trên train+dev."""
    folds = load_folds()
    pool = load_pool(track)
    for k in range(N_FOLDS):
        yield k, [r for r in pool if folds[r["pair_id"]] != k], [r for r in pool if folds[r["pair_id"]] == k]


# ---------- file xác suất ----------

P_COLS = [f"p_{s}" for s in SHORT]
R_COLS = [f"r_{s}" for s in SHORT]


def probs_path(run: str, track: int, mode: str) -> Path:
    return PROBS_DIR / run / f"track{track}_{mode}.csv"


def write_probs(run: str, track: int, mode: str, rows: list[dict]) -> Path:
    """rows: dict có instance_id, fold, p (list 4 số) và tùy chọn r (list 4 số)."""
    has_r = all(r.get("r") is not None for r in rows)
    out = []
    for r in rows:
        d = {"instance_id": r["instance_id"], "fold": r["fold"]}
        d.update({c: f"{v:.6f}" for c, v in zip(P_COLS, r["p"])})
        if has_r:
            d.update({c: f"{v:.6f}" for c, v in zip(R_COLS, r["r"])})
        out.append(d)
    path = probs_path(run, track, mode)
    write_csv(path, ["instance_id", "fold"] + P_COLS + (R_COLS if has_r else []), out)
    return path


def read_probs(path: Path) -> list[dict]:
    rows = []
    for d in read_csv(path):
        r = {"instance_id": d["instance_id"], "fold": d["fold"], "p": [float(d[c]) for c in P_COLS]}
        if R_COLS[0] in d and d[R_COLS[0]] != "":
            r["r"] = [float(d[c]) for c in R_COLS]
        rows.append(r)
    return rows


# ---------- giải mã ----------

def symmetrize(p: list[float], r: list[float]) -> list[float]:
    """Đối xứng hóa: trung bình p(A,B) với Rev(p(B,A))."""
    return [(p[i] + r[REV_INDEX[i]]) / 2 for i in range(4)]


def decode(row: dict, mode: str = "argmax") -> str:
    p = row["p"]
    if mode == "sym":
        if "r" not in row:
            raise SystemExit("decode sym cần cột r_* trong file xác suất")
        p = symmetrize(p, row["r"])
    return LABELS[max(range(4), key=lambda i: p[i])]


# ---------- chấm điểm (scorer của ban tổ chức) ----------

def _scorer():
    if str(ORGANIZERS) not in sys.path:
        sys.path.insert(0, str(ORGANIZERS))
    from evaluation_functions.io import read_reference_file
    from evaluation_functions.metrics import compute_evaluation
    from evaluation_functions.validation import validate_reference_records
    return read_reference_file, validate_reference_records, compute_evaluation


_GOLD_CACHE: dict[int, dict] = {}


def _gold(track: int) -> dict:
    """Gold train+dev của một track, chỉ dùng trong scorer."""
    if track not in _GOLD_CACHE:
        read_reference_file, validate_reference_records, _ = _scorer()
        records = []
        for split in ("train", "dev"):
            records += read_reference_file(DATA / split / f"dico_nli_{split}_track{track}_reference.csv")
        _GOLD_CACHE[track] = validate_reference_records(records)
    return _GOLD_CACHE[track]


def score(track: int, predicted: dict[str, str]) -> dict:
    """Chấm tập dự đoán (instance_id -> nhãn) trên đúng các instance được đoán.

    Fold chứa trọn cặp nguồn nên mọi cặp đảo chiều đều nằm cùng tập con.
    """
    _, _, compute_evaluation = _scorer()
    gold_all = _gold(track)
    gold = {i: gold_all[i] for i in predicted}
    report = compute_evaluation(gold, predicted)
    return {"weighted_f1": report.weighted_f1, "soft_cons": report.soft_cons, "hard_cons": report.hard_cons}


def score_probs(track: int, rows: list[dict], decode_mode: str) -> dict:
    """Điểm gộp mọi dòng, kèm độ lệch chuẩn Weighted F1 giữa các fold (nếu có nhiều fold)."""
    predicted = {r["instance_id"]: decode(r, decode_mode) for r in rows}
    result = score(track, predicted)
    folds = sorted({r["fold"] for r in rows})
    if len(folds) > 1:
        per_fold = [score(track, {r["instance_id"]: predicted[r["instance_id"]] for r in rows if r["fold"] == k})
                    for k in folds]
        result["f1_fold_std"] = statistics.pstdev(s["weighted_f1"] for s in per_fold)
    return result
