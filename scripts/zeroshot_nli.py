"""Zero-shot NLI: dùng nguyên checkpoint NLI 3 nhãn, ghép 4 nhãn DiCo từ entailment hai chiều.

e1 = P(entail | text1 -> text2), e2 = P(entail | text2 -> text1):
    EQ = e1*e2, FWD = e1*(1-e2), BWD = (1-e1)*e2, NEG = (1-e1)*(1-e2)
Không train, nên không có rò rỉ: xuất cả mode "cv" (fold lấy từ folds.csv, chỉ để chấm trên cùng tập
với các mô hình khác) và "dev". r_* tính bằng cùng công thức cho input đảo.

    python scripts/zeroshot_nli.py --track 1
    python scripts/zeroshot_nli.py --track 4 --mt results/mt/nllb-200-distilled-600M.csv   # ES/EU dịch sang EN
    python scripts/evaluate.py zs-deberta-v3-large-nli
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from dico_common import apply_mt, load_folds, load_pool, load_split, write_probs

DEFAULT_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"


def compose(e1: float, e2: float) -> list[float]:
    return [e1 * e2, e1 * (1 - e2), (1 - e1) * e2, (1 - e1) * (1 - e2)]


@torch.no_grad()
def entail_probs(model, tok, pairs: list[tuple[str, str]], batch_size: int) -> dict[tuple[str, str], float]:
    idx = next(i for i, name in model.config.id2label.items() if name.lower().startswith("entail"))
    out = {}
    start = time.time()
    for s in range(0, len(pairs), batch_size):
        chunk = pairs[s:s + batch_size]
        enc = tok([a for a, _ in chunk], [b for _, b in chunk], padding=True, truncation=True, max_length=64,
                  return_tensors="pt")
        probs = torch.softmax(model(**enc).logits.float(), dim=-1)[:, idx].tolist()
        out.update(zip(chunk, probs))
        if (s // batch_size) % 20 == 0:
            print(f"  {s + len(chunk)}/{len(pairs)} cặp, {time.time() - start:.0f}s", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--track", type=int, default=1, choices=[1, 2, 3, 4])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--run", default="zs-deberta-v3-large-nli")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--mt", type=Path, default=None, help="cache bản dịch của translate_mt.py (track 2–4)")
    args = parser.parse_args()
    mt = (lambda rows: apply_mt(rows, args.mt)) if args.mt else (lambda rows: rows)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).eval()
    print(f"{args.model}: id2label {model.config.id2label}", flush=True)

    pool = mt(load_pool(args.track))
    pairs = sorted({(r["text1"], r["text2"]) for r in pool} | {(r["text2"], r["text1"]) for r in pool})
    e = entail_probs(model, tok, pairs, args.batch_size)

    def row(r: dict, fold: str) -> dict:
        e1, e2 = e[(r["text1"], r["text2"])], e[(r["text2"], r["text1"])]
        return {"instance_id": r["instance_id"], "fold": fold, "p": compose(e1, e2), "r": compose(e2, e1)}

    folds = load_folds()
    print(write_probs(args.run, args.track, "cv", [row(r, str(folds[r["pair_id"]])) for r in pool]))
    print(write_probs(args.run, args.track, "dev", [row(r, "dev") for r in mt(load_split("dev", args.track))]))


if __name__ == "__main__":
    main()
