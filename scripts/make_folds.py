"""Tạo results/folds.csv: chia pair_id của train+dev thành 5 fold cố định.

Chạy một lần, commit file kết quả; mọi thí nghiệm dùng chung file này. Không chạy lại trừ khi
dữ liệu của ban tổ chức đổi (script dừng nếu file đã có, dùng --force để ghi đè).

    python scripts/make_folds.py
"""

from __future__ import annotations

import argparse
from collections import Counter

from dico_common import FOLDS_FILE, N_FOLDS, load_pool, make_folds, write_csv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if FOLDS_FILE.is_file() and not args.force:
        raise SystemExit(f"{FOLDS_FILE} đã có; dùng --force nếu thật sự muốn chia lại")

    rows = make_folds()
    write_csv(FOLDS_FILE, ["pair_id", "split", "fold"], rows)

    fold_of = {r["pair_id"]: r["fold"] for r in rows}
    print(f"{len(rows)} pair_id -> {FOLDS_FILE}")
    for track in (1, 4):
        pool = load_pool(track)
        missing = {r["pair_id"] for r in pool} - set(fold_of)
        assert not missing, f"track {track}: {len(missing)} pair_id không có fold"
        count = Counter((fold_of[r["pair_id"]], r["label"]) for r in pool)
        print(f"track {track}: số dòng mỗi fold theo nhãn")
        for k in map(str, range(N_FOLDS)):
            print(f"  fold {k}: " + ", ".join(f"{lab[:3]} {count[(k, lab)]}" for lab in
                  ("EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER")))


if __name__ == "__main__":
    main()
