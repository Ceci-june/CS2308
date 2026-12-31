"""Translate-test: dịch các cụm ES/EU (track 2, 3, 4; train+dev) sang EN, mỗi cụm một lần, lưu cache.

Mỗi chuỗi nguồn chỉ dịch một lần nên cùng một cụm luôn ra cùng bản dịch, (A,B) và (B,A) vẫn khớp nhau.
Cache giữ cả bản dịch thô (en_raw) và bản đã làm sạch (en, xem clean()): bỏ dấu chấm cuối mà nguồn không có;
cụm chỉ gồm số/dấu thì giữ nguyên, không dịch; bản dịch dài bất thường (nghi bịa, vd "15" -> cả một điều luật)
thì dùng lại nguyên văn nguồn.
Chạy lại thì chỉ dịch các cụm chưa có trong cache. Mô hình và version thư viện ghi vào <cache>.meta.json.

    python scripts/translate_mt.py --limit 40          # dịch thử 40 cụm mỗi ngôn ngữ
    python scripts/translate_mt.py                     # dịch hết, ra results/mt/<tên mô hình>.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from importlib.metadata import version

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from dico_common import RESULTS, load_pool

DEFAULT_MODEL = "facebook/nllb-200-distilled-600M"
NLLB_CODE = {"es": "spa_Latn", "eu": "eus_Latn"}
NUMERIC = re.compile(r"^[\d\s.,%:/+-]+$")
WORD = re.compile(r"\w+")


def clean(src: str, raw: str) -> str:
    if NUMERIC.match(src):
        return src
    en = raw.strip()
    if en.endswith(".") and not src.rstrip().endswith("."):
        en = en[:-1].rstrip()
    if len(WORD.findall(en)) > 2 * len(WORD.findall(src)) + 3:
        return src
    return en


def source_phrases() -> dict[str, list[str]]:
    by_lang: dict[str, set[str]] = {"es": set(), "eu": set()}
    for track in (2, 3, 4):
        for row in load_pool(track):
            for k in ("1", "2"):
                lang = row[f"text{k}_lang"]
                if lang in by_lang:
                    by_lang[lang].add(row[f"text{k}"])
    return {lang: sorted(s) for lang, s in by_lang.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, default=None, help="chỉ dịch N cụm đầu mỗi ngôn ngữ (dịch thử)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--beams", type=int, default=4)
    args = parser.parse_args()

    out = RESULTS / "mt" / f"{args.model.split('/')[-1]}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    done: dict[tuple[str, str], str] = {}
    if out.is_file():
        with out.open(encoding="utf-8", newline="") as f:
            done = {(r["lang"], r["src"]): r.get("en_raw", r["en"]) for r in csv.DictReader(f)}

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model).eval()
    eng = tok.convert_tokens_to_ids("eng_Latn")
    start = time.time()
    for lang, phrases in source_phrases().items():
        todo = [p for p in phrases[:args.limit] if (lang, p) not in done and not NUMERIC.match(p)]
        for p in phrases[:args.limit]:
            if NUMERIC.match(p):
                done[(lang, p)] = p
        tok.src_lang = NLLB_CODE[lang]
        print(f"{lang}: {len(todo)} cụm cần dịch", flush=True)
        for s in range(0, len(todo), args.batch_size):
            chunk = todo[s:s + args.batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True)
            with torch.no_grad():
                gen = model.generate(**enc, forced_bos_token_id=eng, num_beams=args.beams, max_new_tokens=48)
            for src, en in zip(chunk, tok.batch_decode(gen, skip_special_tokens=True)):
                done[(lang, src)] = en.strip()
            if (s // args.batch_size) % 10 == 0:
                print(f"  {lang} {s + len(chunk)}/{len(todo)}, {time.time() - start:.0f}s", flush=True)
            # Ghi sau mỗi batch: dừng giữa chừng vẫn giữ phần đã dịch.
            with out.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["lang", "src", "en_raw", "en"])
                w.writerows((lg, src, raw, clean(src, raw)) for (lg, src), raw in sorted(done.items()))
    meta = {"model": args.model, "beams": args.beams, "max_new_tokens": 48, "n": len(done),
            "versions": {p: version(p) for p in ("torch", "transformers", "tokenizers", "sentencepiece")},
            "seconds": round(time.time() - start)}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Xong: {len(done)} cụm -> {out}", flush=True)


if __name__ == "__main__":
    main()
