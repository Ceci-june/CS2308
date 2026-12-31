"""Chấm một lần chạy từ file xác suất và ghi vào results/results.csv.

    python scripts/evaluate.py <run>                       # mọi track/mode có trong results/probs/<run>/
    python scripts/evaluate.py <run> --decode sym          # đối xứng hóa bằng cột r_*
    python scripts/evaluate.py <run> --note "..." --no-log # chỉ in, không ghi results.csv

Mode "cv": out-of-fold trên train+dev (dùng để chọn mô hình). Mode "dev": train trên train, đoán dev. Macro chỉ tính khi đủ 4 track.
"""

from __future__ import annotations

import argparse
import datetime as dt

from dico_common import PROBS_DIR, RESULTS_CSV, TRACKS, probs_path, read_csv, read_probs, score_probs, write_csv

LOG_FIELDS = ["date", "run", "mode", "decode", "track", "weighted_f1", "soft_cons", "hard_cons", "f1_fold_std", "note"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run")
    parser.add_argument("--decode", choices=["argmax", "sym"], default="argmax")
    parser.add_argument("--note", default="")
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args()

    if not (PROBS_DIR / args.run).is_dir():
        raise SystemExit(f"Không có {PROBS_DIR / args.run}")

    log = []
    today = dt.date.today().isoformat()
    for mode in ("cv", "dev"):
        per_track = {}
        for track in TRACKS:
            path = probs_path(args.run, track, mode)
            if path.is_file():
                per_track[track] = score_probs(track, read_probs(path), args.decode)
        if not per_track:
            continue
        print(f"\n{args.run} | mode {mode} | decode {args.decode}")
        print(f"  {'track':<6}{'W-F1':>8}{'Soft':>8}{'Hard':>8}{'F1 std':>9}")
        rows = [(str(t), s) for t, s in per_track.items()]
        if len(per_track) == len(TRACKS):
            rows.append(("macro", {k: sum(s[k] for s in per_track.values()) / len(TRACKS)
                                   for k in ("weighted_f1", "soft_cons", "hard_cons")}))
        for name, s in rows:
            std = f"{s['f1_fold_std']:.4f}" if "f1_fold_std" in s else ""
            print(f"  {name:<6}{s['weighted_f1']:>8.4f}{s['soft_cons']:>8.4f}{s['hard_cons']:>8.4f}{std:>9}")
            log.append({"date": today, "run": args.run, "mode": mode, "decode": args.decode, "track": name,
                        "weighted_f1": f"{s['weighted_f1']:.4f}", "soft_cons": f"{s['soft_cons']:.4f}",
                        "hard_cons": f"{s['hard_cons']:.4f}", "f1_fold_std": std, "note": args.note})

    if not log:
        raise SystemExit(f"Không có file track*_cv.csv / track*_dev.csv trong {PROBS_DIR / args.run}")
    if not args.no_log:
        old = read_csv(RESULTS_CSV) if RESULTS_CSV.is_file() else []
        write_csv(RESULTS_CSV, LOG_FIELDS, old + log)
        print(f"\nĐã ghi {len(log)} dòng vào {RESULTS_CSV}")


if __name__ == "__main__":
    main()
