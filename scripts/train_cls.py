"""Fine-tune encoder phân loại 4 nhãn, xuất file xác suất theo giao diện của khung.

Siêu tham số mặc định khớp starter kit của ban tổ chức (AdamW eps 1e-6, wd 0.01, warmup 10% tuyến tính,
clip 1.0, dropout 0.1, pad cố định max_length, FP32) để so được với các lần chạy kit trước.
Chọn mô hình ở epoch cuối, không nhìn fold đang đoán. Mỗi dòng đoán cả (text1, text2) -> p_*
và (text2, text1) -> r_*, để decode "sym" (đối xứng hóa) dùng được.

    python scripts/train_cls.py --run xlmr-large --model xlm-roberta-large --track 1 --folds 0 1 2 3 4
    python scripts/train_cls.py --run xlmr-large --model xlm-roberta-large --track 2 --folds dev

--folds: số 0..4 (train trên các fold còn lại của train+dev) hoặc "dev" (train trên train, đoán dev).
Cần GPU (nhóm chạy trên Kaggle, Tesla T4) hoặc TPU. Trên TPU dùng
--device xla (torch_xla, 1 lõi); pad cố định max_length nên đồ thị chỉ biên dịch lại ở batch cuối.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from dico_common import LABELS, PROBS_DIR, apply_mt, cv_splits, load_split, write_probs

LABEL_ID = {lab: i for i, lab in enumerate(LABELS)}
XLA = False


def sync() -> None:
    """Trên TPU, cắt đồ thị sau mỗi bước để XLA biên dịch và chạy."""
    if XLA:
        import torch_xla.core.xla_model as xm
        xm.mark_step()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def encode(tok, first: list[str], second: list[str], max_length: int) -> dict:
    return tok(first, second, padding="max_length", truncation="only_second", max_length=max_length, return_tensors="pt")


def train_one(args, train_rows: list[dict], device, monitor_rows: list[dict] | None = None) -> tuple:
    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    config = AutoConfig.from_pretrained(args.model, num_labels=len(LABELS), hidden_dropout_prob=args.dropout,
                                        attention_probs_dropout_prob=args.dropout)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, config=config,
                                                               ignore_mismatched_sizes=True).to(device)
    enc = encode(tok, [r["text1"] for r in train_rows], [r["text2"] for r in train_rows], args.max_length)
    labels = torch.tensor([LABEL_ID[r["label"]] for r in train_rows])
    n = len(train_rows)
    steps_per_epoch = (n + args.batch_size - 1) // args.batch_size
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.999), eps=1e-6)
    total = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total * args.warmup), total)
    losses, epoch_acc = [], []
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(n)
        epoch_loss = torch.zeros((), device=device)
        for s in range(steps_per_epoch):
            idx = order[s * args.batch_size:(s + 1) * args.batch_size]
            batch = {k: v[idx].to(device) for k, v in enc.items()}
            out = model(**batch, labels=labels[idx].to(device))
            optimizer.zero_grad()
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            sync()
            # Cộng dồn trên thiết bị, đọc về một lần mỗi epoch (.item() mỗi bước làm TPU chậm hẳn).
            epoch_loss += out.loss.detach()
        losses.append(round(epoch_loss.item() / steps_per_epoch, 4))
        msg = f"    epoch {epoch + 1}/{args.epochs} loss {losses[-1]}"
        if monitor_rows:
            # Chỉ để xem đường học (cần bao nhiêu epoch), không dùng để chọn checkpoint: luôn lấy epoch cuối.
            p = predict(model, tok, [r["text1"] for r in monitor_rows], [r["text2"] for r in monitor_rows], args, device)
            epoch_acc.append(round(sum(LABELS[int(np.argmax(pp))] == r["label"] for pp, r in zip(p, monitor_rows))
                                   / len(monitor_rows), 4))
            msg += f" acc {epoch_acc[-1]}"
        print(msg, flush=True)
    return model, tok, losses, epoch_acc


@torch.no_grad()
def predict(model, tok, first: list[str], second: list[str], args, device) -> list[list[float]]:
    model.eval()
    probs = []
    for s in range(0, len(first), args.eval_batch_size):
        batch = {k: v.to(device) for k, v in
                 encode(tok, first[s:s + args.eval_batch_size], second[s:s + args.eval_batch_size], args.max_length).items()}
        logits = model(**batch).logits
        sync()
        probs += torch.softmax(logits.float(), dim=-1).cpu().tolist()
    return probs


def run_fold(args, fold: str, train_rows: list[dict], test_rows: list[dict], device) -> tuple[list[dict], dict]:
    start = time.time()
    print(f"  fold {fold}: train {len(train_rows)}, đoán {len(test_rows)}", flush=True)
    model, tok, losses, epoch_acc = train_one(args, train_rows, device, test_rows)
    t1, t2 = [r["text1"] for r in test_rows], [r["text2"] for r in test_rows]
    p = predict(model, tok, t1, t2, args, device)
    r = predict(model, tok, t2, t1, args, device)
    rows = [{"instance_id": row["instance_id"], "fold": fold, "p": pp, "r": rr} for row, pp, rr in zip(test_rows, p, r)]
    # Chỉ để theo dõi (phát hiện collapse), không dùng để chọn mô hình.
    pred = [LABELS[int(np.argmax(pp))] for pp in p]
    acc = sum(a == row["label"] for a, row in zip(pred, test_rows)) / len(test_rows)
    info = {"fold": fold, "losses": losses, "epoch_acc": epoch_acc, "acc": round(acc, 4), "pred_dist": dict(Counter(pred)),
            "minutes": round((time.time() - start) / 60, 1)}
    print(f"  fold {fold}: acc {info['acc']}, phân bố đoán {info['pred_dist']}, {info['minutes']} phút", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows, info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--track", type=int, required=True, choices=[1, 2, 3, 4])
    parser.add_argument("--folds", nargs="+", required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--wd", type=float, default=0.01)
    parser.add_argument("--warmup", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "xla"], default="auto")
    parser.add_argument("--mt", type=Path, default=None, help="cache bản dịch của translate_mt.py (translate-test)")
    args = parser.parse_args()
    mt = (lambda rows: apply_mt(rows, args.mt)) if args.mt else (lambda rows: rows)

    global XLA
    if args.device == "xla":
        import torch_xla.core.xla_model as xm
        XLA, device = True, xm.xla_device()
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{args.run} | {args.model} | track {args.track} | folds {args.folds} | {device}", flush=True)
    infos = []
    cv_folds = [f for f in args.folds if f != "dev"]
    if cv_folds:
        oof = []
        for k, train_rows, test_rows in cv_splits(args.track):
            if str(k) in cv_folds:
                rows, info = run_fold(args, str(k), mt(train_rows), mt(test_rows), device)
                oof += rows
                infos.append(info)
                # Ghi sau mỗi fold: phiên Kaggle bị ngắt giữa chừng vẫn giữ được các fold đã xong.
                write_probs(args.run, args.track, "cv", oof)
    if "dev" in args.folds:
        rows, info = run_fold(args, "dev", mt(load_split("train", args.track)), mt(load_split("dev", args.track)), device)
        write_probs(args.run, args.track, "dev", rows)
        infos.append(info)
    out = PROBS_DIR / args.run / f"track{args.track}_train_info.json"
    out.write_text(json.dumps({"args": vars(args), "folds": infos}, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(f"Xong: {PROBS_DIR / args.run}", flush=True)


if __name__ == "__main__":
    main()
