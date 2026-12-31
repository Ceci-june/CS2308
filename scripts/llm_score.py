"""Hỏi LLM instruct (không fine-tune) nhãn 4 lớp cho từng dòng, xuất file xác suất theo giao diện của khung.

Mỗi dòng hỏi độc lập (không đưa cặp đảo vào prompt). Mô hình không sinh văn bản:
đọc logit của token đáp án đầu tiên ("1".."4") sau chat template (Qwen3: enable_thinking=False), softmax trên 4 token
đó. Hỏi cả (text1, text2) -> p_* và (text2, text1) -> r_* như train_cls.py, mỗi chiều với hai thứ tự đáp án
(xuôi, ngược) rồi lấy trung bình để giảm thiên lệch vị trí. Xác suất từng thứ tự ghi riêng vào
<run>/track<N>_cv_orders.csv để đo thiên lệch.

Biến thể (--variant):
- zs: prompt 4 lựa chọn ở trên.
- yn: hỏi tách hai câu có/không, "A có suy ra B?" và "B có suy ra A?" (cùng một mẫu, đảo hai cụm), đọc logit
  "Yes"/"No"; ghép p(EQ) = y1*y2, p(FWD) = y1*(1-y2), p(BWD) = (1-y1)*y2, p(NEG) = (1-y1)*(1-y2). Hai thứ tự
  "Yes or No" / "No or Yes". Cặp đảo dùng chung hai câu hỏi nên r_* đúng bằng đảo nhãn của p_* (nhất quán theo
  cách dựng). Biến thể chẩn đoán thêm sau khi xem kết quả zs (mô hình không phân biệt chiều).
- fs8: như zs, thêm 8 ví dụ (2 mỗi nhãn) trước câu hỏi; dòng thuộc fold k chỉ thấy ví dụ lấy ngẫu nhiên
  (seed cố định) từ fold khác k, nên không lộ cặp đang hỏi.

    python scripts/llm_score.py --run llm-qwen3-8b-zs --model Qwen/Qwen3-8B --revision <sha> --track 1
    python scripts/llm_score.py --run llm-pilot --model Qwen/Qwen3-1.7B --track 1 --limit 10   # thử định dạng

--limit N: chỉ N dòng đầu (theo instance_id) của fold 0, để thử định dạng và đo thời gian.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from dico_common import LABELS, PROBS_DIR, load_folds, load_pool, write_csv, write_probs

SYSTEM = "You are an expert annotator of semantic relations between short phrases."
INTRO = ("You will see two short phrases, A and B, taken from image captions or news headlines.\n"
         "Choose the relation that holds between them.")
OPTION = {
    "EQUIVALENCE": "Equivalent: A and B mean the same thing. Each one implies the other.",
    "FORWARD_ENTAILMENT": ("A implies B, but B does not imply A: everything A describes is also described by B,\n"
                           "   and A is more specific or adds information.\n"
                           "   Example: A = \"Everyone is hungry\", B = \"Someone is hungry\"."),
    "BACKWARD_ENTAILMENT": ("B implies A, but A does not imply B: everything B describes is also described by A,\n"
                            "   and B is more specific or adds information.\n"
                            "   Example: A = \"Someone is hungry\", B = \"Everyone is hungry\"."),
    "NEGATIVE_OTHER": ("Other: neither phrase implies the other. This includes phrases that are similar\n"
                       "   but not equivalent, related, contrasting, or unrelated."),
}
# Thứ tự đáp án: xuôi và ngược, để đo và khử thiên lệch vị trí.
ORDERS = {
    "fwd": ("EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"),
    "rev": ("NEGATIVE_OTHER", "BACKWARD_ENTAILMENT", "FORWARD_ENTAILMENT", "EQUIVALENCE"),
}
ANSWERS = ("1", "2", "3", "4")
YN_ORDERS = {"fwd": ("Yes", "No"), "rev": ("No", "Yes")}
YN_RULE = ("Phrase A implies phrase B if, whenever A is true, B must also be true:\n"
           "everything A describes is also described by B.")
FS_PER_LABEL, FS_SEED = 2, 2027


def user_prompt(a: str, b: str, order: tuple[str, ...], shots: list[dict] | None = None) -> str:
    options = "\n".join(f"{n}. {OPTION[lab]}" for n, lab in zip(ANSWERS, order))
    examples = ""
    if shots:
        num = {lab: n for n, lab in zip(ANSWERS, order)}
        examples = "Examples:\n\n" + "\n\n".join(
            f"Phrase A: \"{s['text1']}\"\nPhrase B: \"{s['text2']}\"\nAnswer: {num[s['label']]}" for s in shots
        ) + "\n\nNow classify these phrases.\n"
    return (f"{INTRO}\n\n{options}\n\n{examples}Phrase A: \"{a}\"\nPhrase B: \"{b}\"\n\n"
            "Answer with the number of the relation only.")


def yn_prompt(a: str, b: str, order: tuple[str, str]) -> str:
    return (f"{INTRO.splitlines()[0]}\n{YN_RULE}\n\nPhrase A: \"{a}\"\nPhrase B: \"{b}\"\n\n"
            f"Does phrase A imply phrase B? Answer {order[0]} or {order[1]} only.")


def render(tok, content: str) -> str:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]
    # enable_thinking chỉ có tác dụng với template Qwen3; template khác bỏ qua biến này.
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


@torch.no_grad()
def score(model, tok, texts: list[str], answer_ids: list[int], batch_size: int) -> tuple[list[list[float]], list[float]]:
    """Xác suất (chuẩn hóa trên 4 đáp án) và tổng xác suất gốc của 4 token đáp án (kiểm định dạng)."""
    probs: list[list[float] | None] = [None] * len(texts)
    mass: list[float] = [0.0] * len(texts)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # gom prompt cùng độ dài, ít pad
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        logits = model(**enc).logits[:, -1, :].float()
        full = torch.softmax(logits, dim=-1)[:, answer_ids]
        p = torch.softmax(logits[:, answer_ids], dim=-1)
        for j, i in enumerate(idx):
            probs[i] = p[j].tolist()
            mass[i] = full[j].sum().item()
    return probs, mass


def score_yn(model, tok, rows, answer_ids, batch_size, detail, t0) -> list[dict]:
    """Biến thể yn: P(Yes) cho "A suy ra B" và "B suy ra A", trung bình hai thứ tự Yes/No, ghép thành 4 nhãn."""
    yes = {}
    for q, (k1, k2) in (("ab", ("text1", "text2")), ("ba", ("text2", "text1"))):
        for name, order in YN_ORDERS.items():
            texts = [render(tok, yn_prompt(r[k1], r[k2], order)) for r in rows]
            probs, mass = score(model, tok, texts, answer_ids, batch_size)  # cột 0 = "Yes", cột 1 = "No"
            for r, pr, m in zip(rows, probs, mass):
                yes.setdefault((r["instance_id"], q), []).append(pr[0])
                detail.append({"instance_id": r["instance_id"], "question": q, "order": name, "mass": f"{m:.4f}",
                               "p_yes": f"{pr[0]:.6f}"})
            print(f"  {q}/{name}: {len(texts)} prompt, tổng xác suất Yes/No TB {sum(mass) / len(mass):.3f}, "
                  f"{time.time() - t0:.0f}s", flush=True)
    out = []
    for r in rows:
        y1, y2 = (sum(v) / len(v) for v in (yes[(r["instance_id"], "ab")], yes[(r["instance_id"], "ba")]))
        p = [y1 * y2, y1 * (1 - y2), (1 - y1) * y2, (1 - y1) * (1 - y2)]  # thứ tự LABELS: EQ, FWD, BWD, NEG
        out.append({"instance_id": r["instance_id"], "fold": r["fold"], "p": p, "r": [p[0], p[2], p[1], p[3]]})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default=None, help="commit hash trên Hugging Face, ghim version mô hình")
    parser.add_argument("--track", type=int, default=1, choices=[1, 2, 3, 4])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--variant", choices=["zs", "yn", "fs8"], default="zs")
    args = parser.parse_args()

    folds = load_folds()
    rows = sorted(load_pool(args.track), key=lambda r: r["instance_id"])
    for r in rows:
        r["fold"] = str(folds[r["pair_id"]])
    shots = {}
    if args.variant == "fs8":  # chọn trước khi cắt --limit; mỗi fold một bộ ví dụ lấy từ các fold khác
        for k in sorted({r["fold"] for r in rows}):
            rng = random.Random(FS_SEED + int(k))
            pick = [s for lab in LABELS for s in
                    rng.sample([r for r in rows if r["fold"] != k and r["label"] == lab], FS_PER_LABEL)]
            rng.shuffle(pick)
            shots[k] = pick
    if args.limit:
        rows = [r for r in rows if r["fold"] == "0"][:args.limit]

    cuda = torch.cuda.is_available()
    # bf16 khi GPU hỗ trợ (GB10); T4 không có bf16 nên dùng fp16; CPU (chỉ để thử định dạng) dùng fp32.
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if cuda else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    answer_ids = []
    for a in (YN_ORDERS["fwd"] if args.variant == "yn" else ANSWERS):
        ids = tok.encode(a, add_special_tokens=False)
        assert len(ids) == 1, f"đáp án {a!r} không phải một token: {ids}"
        answer_ids.append(ids[0])
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, torch_dtype=dtype, device_map="auto" if cuda else None)
    model.eval()
    device = f"{torch.cuda.get_device_name(0)} x{torch.cuda.device_count()}" if cuda else "cpu"
    print(f"{args.run} | {args.model}@{args.revision} | track {args.track} | {len(rows)} dòng | {device} | {dtype}",
          flush=True)

    out_dir = PROBS_DIR / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = render(tok, yn_prompt("<text1>", "<text2>", YN_ORDERS["fwd"]) if args.variant == "yn" else
                    user_prompt("<text1>", "<text2>", ORDERS["fwd"], shots.get(rows[0]["fold"])))
    (out_dir / "prompt_example.txt").write_text(sample, encoding="utf-8")
    print("---- prompt (thứ tự xuôi) ----\n" + sample + "\n----", flush=True)

    t0 = time.time()
    detail, agg = [], {}
    directions = () if args.variant == "yn" else (("p", ("text1", "text2")), ("r", ("text2", "text1")))
    for direction, (k1, k2) in directions:
        for name, order in ORDERS.items():
            texts = [render(tok, user_prompt(r[k1], r[k2], order, shots.get(r["fold"]))) for r in rows]
            probs, mass = score(model, tok, texts, answer_ids, args.batch_size)
            for r, pr, m in zip(rows, probs, mass):
                by_label = {lab: pr[n] for n, lab in enumerate(order)}
                vec = [by_label[lab] for lab in LABELS]
                agg.setdefault((r["instance_id"], direction), []).append(vec)
                detail.append({"instance_id": r["instance_id"], "dir": direction, "order": name, "mass": f"{m:.4f}",
                               **{f"p_{lab}": f"{v:.6f}" for lab, v in zip(LABELS, vec)}})
            print(f"  {direction}/{name}: {len(texts)} prompt, tổng xác suất 4 đáp án TB {sum(mass) / len(mass):.3f}, "
                  f"{time.time() - t0:.0f}s", flush=True)

    mean = lambda vs: [sum(v[i] for v in vs) / len(vs) for i in range(len(LABELS))]  # noqa: E731
    if args.variant == "yn":
        out = score_yn(model, tok, rows, answer_ids, args.batch_size, detail, t0)
    else:
        out = [{"instance_id": r["instance_id"], "fold": r["fold"], "p": mean(agg[(r["instance_id"], "p")]),
                "r": mean(agg[(r["instance_id"], "r")])} for r in rows]
    path = write_probs(args.run, args.track, "cv", out)
    write_csv(out_dir / f"track{args.track}_cv_orders.csv", list(detail[0]), detail)

    pred = Counter(LABELS[max(range(4), key=lambda i: o["p"][i])] for o in out)
    gold = {r["instance_id"]: r["label"] for r in rows}
    acc = sum(LABELS[max(range(4), key=lambda i: o["p"][i])] == gold[o["instance_id"]] for o in out) / len(out)
    info = {"args": vars(args), "seconds": round(time.time() - t0, 1), "rows": len(rows),
            "pred_distribution": dict(pred), "accuracy_argmax": round(acc, 4), "device": device, "dtype": str(dtype),
            "torch": torch.__version__, "transformers": __import__("transformers").__version__}
    (out_dir / f"track{args.track}_run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n",
                                                              encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False), flush=True)
    print(f"Đã ghi {path}", flush=True)


if __name__ == "__main__":
    main()
