"""Train a ruBERT span extractor with an explicit NONE answer."""
import argparse
import csv
import hashlib
import json
from bisect import bisect_left
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn.functional import log_softmax
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

QUESTION = "Какую цену готов заплатить покупатель?"
MODELS = ("cointegrated/rubert-tiny2", "sergeyzh/rubert-tiny-turbo")
VERTICALS = ("Goods", "Transport", "Realty", "Services")
MAX_LENGTH = 256
MAX_SPAN = 32
SEED = 42


def read_chats(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def annotate_chat(row):
    """Keep verbatim message text, offsets, and all literal target occurrences."""
    parts, ranges, answers = [], [], []
    cursor = 0
    target = row.get("target") or "NONE"
    for message in json.loads(row["payload"]):
        text = message["text"]
        prefix = "Продавец: " if message["side"] else "Покупатель: "
        start = cursor + len(prefix)
        end = start + len(text)
        parts.append(prefix + text + "\n")
        ranges.append((start, end))
        cursor = end + 1
        if target == "NONE":
            continue

        index = text.find(target)
        while index >= 0:
            stop = index + len(target)
            left = text[index - 1] if index else ""
            right = text[stop:stop + 1]
            if not (left.isalnum() or left == "_" or right.isalnum() or right == "_"):
                answers.append((start + index, start + stop))
            index = text.find(target, index + 1)

    return "".join(parts), ranges, answers


def make_windows(tokenizer, rows, training=False):
    """Make overlapping windows and align answer character positions with tokens."""
    windows, skipped = [], 0
    for first in range(0, len(rows), 128):
        chunk = rows[first:first + 128]
        annotated = [annotate_chat(row) for row in chunk]
        encoded = tokenizer(
            [QUESTION] * len(chunk),
            [context for context, _, _ in annotated],
            truncation="only_second",
            max_length=MAX_LENGTH,
            stride=64,
            return_offsets_mapping=True,
            return_overflowing_tokens=True,
        )
        grouped = [[] for _ in chunk]
        for i, index in enumerate(encoded["overflow_to_sample_mapping"]):
            context, ranges, answers = annotated[index]
            ends = [end for _, end in ranges]
            offsets = encoded["offset_mapping"][i]
            owners, starts, stops = [], {}, {}
            for pos, ((start, stop), segment) in enumerate(zip(offsets, encoded.sequence_ids(i))):
                owner = bisect_left(ends, stop) if stop > start and segment == 1 else len(ranges)
                if owner < len(ranges) and ranges[owner][0] <= start:
                    owners.append(owner)
                    starts[start] = pos
                    stops[stop] = pos
                else:
                    owners.append(-1)
            aligned = [
                (starts[start], stops[stop]) for start, stop in answers
                if start in starts and stop in stops
                and 0 <= stops[stop] - starts[start] < MAX_SPAN
            ]
            inputs = {key: encoded[key][i] for key in tokenizer.model_input_names}
            grouped[index].append((first + index, context, offsets, owners, aligned, inputs))

        for row, features in zip(chunk, grouped):
            if training and row["target"] != "NONE" and not any(feature[4] for feature in features):
                skipped += 1
                continue
            windows.extend(features)
    return windows, skipped


def batches(windows, batch_size, rng=None):
    """Group similar lengths to limit padding, shuffle batch order each epoch."""
    ordered = list(windows)
    if rng is not None:
        rng.shuffle(ordered)
    ordered.sort(key=lambda feature: (len(feature[3]) + 15) // 16)
    groups = [ordered[i:i + batch_size] for i in range(0, len(ordered), batch_size)]
    if rng is not None:
        rng.shuffle(groups)
    return groups


def model_batch(batch, device, pad_id):
    length = max((len(feature[3]) + 15) // 16 * 16 for feature in batch)
    inputs = {}
    for key in batch[0][5]:
        fill = pad_id if key == "input_ids" else 0
        values = [f[5][key] + [fill] * (length - len(f[3])) for f in batch]
        inputs[key] = torch.tensor(values, dtype=torch.long, device=device)
    return inputs


def train_epoch(model, windows, optimizer, batch_size, device, pad_id, epoch):
    model.train()
    groups = batches(windows, batch_size, Random(SEED + epoch))
    running_loss = 0.0
    for step, batch in enumerate(groups, 1):
        inputs = model_batch(batch, device, pad_id)
        output = model(**inputs)
        length = output.start_logits.shape[1]
        allowed = [[True] + [owner >= 0 for owner in f[3][1:]] + [False] * (length - len(f[3]))
                   for f in batch]
        allowed = torch.tensor(allowed, device=device)
        starts = log_softmax(output.start_logits.masked_fill(~allowed, -1e4), dim=1)
        ends = log_softmax(output.end_logits.masked_fill(~allowed, -1e4), dim=1)
        answers = [f[4] or [(0, 0)] for f in batch]  # CLS is the NONE position.
        max_answers = max(map(len, answers))
        left = [[a for a, _ in spans] + [0] * (max_answers - len(spans)) for spans in answers]
        right = [[b for _, b in spans] + [0] * (max_answers - len(spans)) for spans in answers]
        valid = [[True] * len(spans) + [False] * (max_answers - len(spans)) for spans in answers]
        span_scores = starts.gather(1, torch.tensor(left, device=device))
        span_scores = span_scores + ends.gather(1, torch.tensor(right, device=device))
        span_scores = span_scores.masked_fill(~torch.tensor(valid, device=device), -1e4)
        loss = -torch.logsumexp(span_scores, dim=1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        if step % 100 == 0 or step == len(groups):
            print(f"Эпоха {epoch}, шаг {step}/{len(groups)}, loss {running_loss / step:.3f}", flush=True)


@torch.no_grad()
def best_answers(model, windows, row_count, batch_size, device, pad_id):
    """Compare the best span with NONE within each window, then merge by chat."""
    model.eval()
    best = [("NONE", float("-inf"))] * row_count
    positions = np.arange(MAX_LENGTH)
    width = positions[None, :] - positions[:, None]
    span_lengths = (width >= 0) & (width < MAX_SPAN)
    for batch in batches(windows, batch_size):
        output = model(**model_batch(batch, device, pad_id))
        starts, ends = output.start_logits.cpu().numpy(), output.end_logits.cpu().numpy()
        for feature, left, right in zip(batch, starts, ends):
            index, context, offsets, owners, _, _ = feature
            length = len(owners)
            owner = np.asarray(owners)
            valid = span_lengths[:length, :length] & (owner[:, None] == owner[None, :])
            valid &= owner[:, None] >= 0
            if not valid.any():
                continue
            scores = left[:length, None] + right[None, :length]
            scores[~valid] = -np.inf
            start, end = np.unravel_index(scores.argmax(), scores.shape)
            margin = float(scores[start, end] - left[0] - right[0])
            if margin > best[index][1]:
                best[index] = (context[offsets[start][0]:offsets[end][1]], margin)
    return best


def predictions_for(answers, threshold):
    return [span if margin > threshold else "NONE" for span, margin in answers]


def price_f1(rows, predictions):
    totals = {vertical: [0, 0, 0] for vertical in VERTICALS}
    for row, prediction in zip(rows, predictions):
        target = row["target"]
        counts = totals[row["vertical"]]
        counts[0] += target != "NONE"
        counts[1] += prediction != "NONE"
        counts[2] += target != "NONE" and target == prediction
    scores = {
        group: 2 * exact / (gold + predicted) if gold + predicted else 0.0
        for group, (gold, predicted, exact) in totals.items()
    }
    return sum(scores.values()) / len(scores), scores


def choose_threshold(rows, answers):
    margins = [margin for _, margin in answers if np.isfinite(margin)]
    thresholds = [-1e6, *np.quantile(margins, np.linspace(0, 1, 101)), 1e6] if margins else [0.0]
    return float(max(thresholds, key=lambda threshold: price_f1(rows, predictions_for(answers, threshold))[0]))


def load_base(model_id, device, cache_root):
    for cache in (cache_root / "huggingface", None):
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache, local_files_only=True)
            model = AutoModelForQuestionAnswering.from_pretrained(
                model_id, cache_dir=cache, local_files_only=True, use_safetensors=True,
            )
            return tokenizer, model.to(device)
        except OSError:
            continue
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_root / "huggingface")
    model = AutoModelForQuestionAnswering.from_pretrained(
        model_id, cache_dir=cache_root / "huggingface", use_safetensors=True,
    )
    return tokenizer, model.to(device)


def run_experiment(model_id, data_dir="data", cache_root=".cache", epochs=2, batch_size=32, device=None):
    data_dir, cache_root = Path(data_dir), Path(cache_root)
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    if device == "cpu":
        torch.set_num_threads(4)
    torch.manual_seed(SEED)
    train_path = data_dir / "train.csv"
    train = read_chats(train_path)
    validation = read_chats(data_dir / "val.csv")
    order = list(range(len(train)))
    Random(SEED).shuffle(order)
    calibration_size = max(1, len(train) // 10)
    calibration = [train[i] for i in order[:calibration_size]]
    fitting = [train[i] for i in order[calibration_size:]]
    fingerprint = hashlib.sha256(train_path.read_bytes() + Path(__file__).read_bytes()).hexdigest()[:12]
    name = model_id.replace("/", "--")
    run_dir = cache_root / "price_qa" / f"{name}-{fingerprint}-e{epochs}-b{batch_size}"
    print(f"{model_id} на {device}", flush=True)
    print(f"Обучение {len(fitting)}, калибровка {len(calibration)}", flush=True)

    if (run_dir / "training.json").is_file():
        metadata = json.loads((run_dir / "training.json").read_text(encoding="utf-8"))
        tokenizer = AutoTokenizer.from_pretrained(run_dir)
        model = AutoModelForQuestionAnswering.from_pretrained(run_dir).to(device)
        print(f"Загружен дообученный чекпойнт {run_dir}", flush=True)
    else:
        tokenizer, model = load_base(model_id, device, cache_root)
        fit_windows, skipped = make_windows(tokenizer, fitting, training=True)
        calibration_windows, _ = make_windows(tokenizer, calibration)
        print(f"Окон для обучения {len(fit_windows)}, пропущено диалогов {skipped}", flush=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
        for epoch in range(1, epochs + 1):
            train_epoch(model, fit_windows, optimizer, batch_size, device, tokenizer.pad_token_id, epoch)
        del optimizer, fit_windows
        calib_answers = best_answers(model, calibration_windows, len(calibration), batch_size, device, tokenizer.pad_token_id)
        threshold = choose_threshold(calibration, calib_answers)
        calib_f1, _ = price_f1(calibration, predictions_for(calib_answers, threshold))
        metadata = {"threshold": threshold, "calibration_f1": calib_f1, "skipped": skipped,
                    "fit_chats": len(fitting), "calibration_chats": len(calibration)}
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=run_dir.parent) as temporary_dir:
            checkpoint = Path(temporary_dir) / "checkpoint"
            checkpoint.mkdir()
            tokenizer.save_pretrained(checkpoint)
            model.save_pretrained(checkpoint)
            (checkpoint / "training.json").write_text(json.dumps(metadata), encoding="utf-8")
            try:
                checkpoint.rename(run_dir)
            except OSError:
                if not (run_dir / "training.json").is_file():
                    raise
                # Another process finished the same run while we were training.
                metadata = json.loads((run_dir / "training.json").read_text(encoding="utf-8"))
                tokenizer = AutoTokenizer.from_pretrained(run_dir)
                model = AutoModelForQuestionAnswering.from_pretrained(run_dir).to(device)
    windows, _ = make_windows(tokenizer, validation)
    answers = best_answers(model, windows, len(validation), batch_size, device, tokenizer.pad_token_id)
    predictions = predictions_for(answers, metadata["threshold"])
    score, scores = price_f1(validation, predictions)
    result = {
        **metadata, "model": model_id, "macro_f1": score, "by_vertical": scores,
        "checkpoint": str(run_dir), "predictions": predictions,
        "chat_ids": [row["chat_id"] for row in validation],
    }
    print(f"Macro price F1 на val {score:.4f}, порог NONE {metadata['threshold']:.3f}", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_experiment(args.model, epochs=args.epochs, batch_size=args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
