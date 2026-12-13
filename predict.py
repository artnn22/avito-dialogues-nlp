"""Reproduce validation scores and export the test predictions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import extractive_qa
from extractive_qa import read_chats, run_experiment
from price_hybrid import (
    candidate_features,
    evaluate_price_variants,
    infer_spans,
    qa_calibration_rows,
    rank_prices,
    rescue_service_price,
    take_upper_bound,
)
from price_rules import predict_rule_prices, train_context_model

MODEL_ID = "cointegrated/rubert-tiny2"


def load_qa_checkpoint(data_dir, cache_dir):
    fingerprint = hashlib.sha256(
        (data_dir / "train.csv").read_bytes() + Path(extractive_qa.__file__).read_bytes()
    ).hexdigest()[:12]
    checkpoint = cache_dir / "price_qa" / f"cointegrated--rubert-tiny2-{fingerprint}-e2-b32"
    metadata = checkpoint / "training.json"
    if not metadata.is_file():
        trained = run_experiment(MODEL_ID, data_dir=data_dir, cache_root=cache_dir)
        checkpoint = Path(trained["checkpoint"])
        metadata = checkpoint / "training.json"
    return checkpoint, json.loads(metadata.read_text(encoding="utf-8"))["threshold"]


def prepare_pipeline(data_dir=Path("data"), cache_dir=Path(".cache")):
    """Load QA and fit the dialogue classifier on train, then gather ranker training data."""
    train = read_chats(data_dir / "train.csv")
    checkpoint, threshold = load_qa_checkpoint(data_dir, cache_dir)
    act_model, act_encoder = train_context_model(train, cache_dir / "act_review.csv")
    calibration = qa_calibration_rows(train)
    rule_prices = predict_rule_prices(calibration, act_model, act_encoder)
    answers = infer_spans(checkpoint, calibration)
    candidates = candidate_features(calibration, answers, rule_prices, threshold)
    targets = [row["target"] for row in calibration]
    return checkpoint, threshold, act_model, act_encoder, candidates, targets


def predict_rows(pipeline, rows):
    checkpoint, threshold, act_model, act_encoder, calibration, targets = pipeline
    rules = predict_rule_prices(rows, act_model, act_encoder)
    answers = infer_spans(checkpoint, rows)
    candidates = candidate_features(rows, answers, rules, threshold)
    hybrid, _, scores = rank_prices(calibration, targets, candidates, return_scores=True)
    final = [
        rescue_service_price(row, group, ranked, span, prediction)
        for row, group, ranked, (span, _), prediction in zip(rows, candidates, scores, answers, hybrid, strict=True)
    ]
    return {
        "Правила": rules,
        "Extractive QA с верхней границей": [
            take_upper_bound(span) if margin > threshold else "NONE" for span, margin in answers
        ],
        "Гибрид без эмбеддингов": hybrid,
        "Итоговый гибрид": final,
    }


def write_submission(path, rows, predictions, prediction_column="target"):
    """Save exactly one prediction per test chat without altering literal prices."""
    ids = [row["chat_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate chat_id in test data.")
    pairs = list(zip(ids, predictions, strict=True))
    for row, (chat_id, prediction) in zip(rows, pairs, strict=True):
        if not prediction.strip():
            raise ValueError(f"Empty prediction for chat {chat_id}.")
        if prediction != "NONE" and not any(
            prediction in message["text"] for message in json.loads(row["payload"])
        ):
            raise ValueError(f"Prediction is not a literal fragment for chat {chat_id}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="", delete=False) as file:
        temporary = Path(file.name)
        try:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(("chat_id", prediction_column))
            writer.writerows(pairs)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Готово: {len(pairs)} строк, {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache"))
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--prediction-column", choices=("target", "prediction"), default="target")
    parser.add_argument("--validate", action="store_true", help="Also print scores on val.csv.")
    args = parser.parse_args()
    pipeline = prepare_pipeline(args.data_dir, args.cache_dir)
    if args.validate:
        validation = read_chats(args.data_dir / "val.csv")
        evaluate_price_variants(validation, predict_rows(pipeline, validation))
    test = read_chats(args.data_dir / "test.csv")
    predictions = predict_rows(pipeline, test)["Итоговый гибрид"]
    write_submission(args.output, test, predictions, args.prediction_column)


if __name__ == "__main__":
    main()
