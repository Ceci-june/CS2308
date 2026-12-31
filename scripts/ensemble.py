"""Ensemble: trung bình xác suất của hai encoder rồi đối xứng hóa, trên file xác suất CV, không train lại.

Track 1: DeBERTa và XLM-R cùng đọc tiếng Anh gốc. Track 2–4: DeBERTa đọc bản dịch, XLM-R đọc thẳng.

    python scripts/ensemble.py                    # cả 4 track, ghi results/probs/post-dx-avg/
    python scripts/evaluate.py post-dx-avg --decode sym --no-log
"""

from __future__ import annotations

import sys

from dico_common import REV_INDEX, TRACKS, decode, probs_path, read_probs, score, symmetrize, write_probs

RUN = "post-dx-avg"
MODELS = {1: ("deberta-v3-large-nli-tf457", "xlmr-large"),
          2: ("deberta-v3-large-nli-tf457-mt", "xlmr-large-tf457"),
          3: ("deberta-v3-large-nli-tf457-mt", "xlmr-large-tf457"),
          4: ("deberta-v3-large-nli-tf457-mt", "xlmr-large-tf457")}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    for track in TRACKS:
        members = [{r["instance_id"]: r for r in read_probs(probs_path(m, track, "cv"))} for m in MODELS[track]]
        rows = []
        for i in sorted(members[0]):
            p, r = ([sum(m[i][k][c] for m in members) / len(members) for c in range(4)] for k in ("p", "r"))
            q = symmetrize(p, r)
            rows.append({"instance_id": i, "fold": members[0][i]["fold"], "p": q, "r": [q[c] for c in REV_INDEX]})
        path = write_probs(RUN, track, "cv", rows)
        predicted = {r["instance_id"]: decode(r, "sym") for r in read_probs(path)}   # chấm từ file như evaluate.py
        print(f"track {track}: " + ", ".join(f"{k} {v:.4f}" for k, v in score(track, predicted).items()))


if __name__ == "__main__":
    main()
