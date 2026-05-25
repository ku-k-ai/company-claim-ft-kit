from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from claim_ft.explain import evidence_from_model, make_template_rationale
from claim_ft.io_utils import ensure_dir, read_jsonl, write_json, write_jsonl
from claim_ft.metrics import compute_classification_metrics, coverage_accuracy_curve


def make_pipeline(max_features_char: int = 300_000, max_features_word: int = 80_000) -> Pipeline:
    # char n-grams are robust for Japanese patent claims without requiring a morphological analyzer.
    features = FeatureUnion(
        [
            (
                "char",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(2, 5),
                    min_df=2,
                    max_features=max_features_char,
                    sublinear_tf=True,
                    norm="l2",
                ),
            ),
            (
                "char_wb",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 6),
                    min_df=2,
                    max_features=max_features_char // 2,
                    sublinear_tf=True,
                    norm="l2",
                ),
            ),
            (
                "wordish",
                TfidfVectorizer(
                    analyzer="word",
                    token_pattern=r"(?u)[A-Za-z0-9_\-]+|[一-龯々ぁ-んァ-ンー]{2,}",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=max_features_word,
                    sublinear_tf=True,
                    norm="l2",
                ),
            ),
        ]
    )
    clf = LogisticRegression(
        C=4.0,
        max_iter=2000,
        class_weight="balanced",
        solver="saga",
        n_jobs=-1,
        verbose=0,
        random_state=42,
    )
    return Pipeline([("features", features), ("classifier", clf)])


def predict_records(model: Pipeline, records: List[Dict[str, Any]], model_name: str = "tfidf_logreg") -> List[Dict[str, Any]]:
    texts = [r["claim"] for r in records]
    probs = model.predict_proba(texts)
    classes = list(model.named_steps["classifier"].classes_)
    preds_idx = probs.argmax(axis=1)
    preds: List[Dict[str, Any]] = []
    for r, idx, pr in zip(records, preds_idx, probs):
        label = classes[int(idx)]
        conf = float(pr[int(idx)])
        order = np.argsort(pr)[::-1]
        runner_up = classes[int(order[1])] if len(order) > 1 else None
        evidence = evidence_from_model(model, r["claim"], label, top_k=6)
        rationale = make_template_rationale(label, conf, evidence, label_config=None, runner_up=runner_up)
        preds.append(
            {
                "id": r["id"],
                "label": label,
                "confidence": conf,
                "evidence_phrases": evidence,
                "rationale": rationale,
                "review_flag": bool(conf < 0.7),
                "model_name": model_name,
                "probabilities": {classes[i]: float(pr[i]) for i in range(len(classes))},
            }
        )
    return preds


def eval_split(name: str, model: Pipeline, records: List[Dict[str, Any]], outdir: Path) -> Dict[str, Any]:
    preds = predict_records(model, records)
    labels = list(model.named_steps["classifier"].classes_)
    y_true = [r["label"] for r in records]
    y_pred = [p["label"] for p in preds]
    confs = [float(p["confidence"]) for p in preds]
    metrics = compute_classification_metrics(y_true, y_pred, labels)
    metrics["coverage_accuracy_curve"] = coverage_accuracy_curve(y_true, y_pred, confs)
    wrong = []
    for r, p in zip(records, preds):
        if r["label"] != p["label"]:
            wrong.append({"id": r["id"], "gold": r["label"], **p, "claim": r["claim"]})
    metrics["n_wrong"] = len(wrong)
    metrics["wrong_examples_preview"] = wrong[:30]
    write_json(metrics, outdir / f"{name}_metrics.json")
    write_jsonl(preds, outdir / f"{name}_predictions.jsonl")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--max-features-char", type=int, default=300_000)
    ap.add_argument("--max-features-word", type=int, default=80_000)
    args = ap.parse_args()

    outdir = ensure_dir(args.outdir)
    train = read_jsonl(args.train)
    valid = read_jsonl(args.valid)
    test = read_jsonl(args.test)

    model = make_pipeline(args.max_features_char, args.max_features_word)
    print(f"Training TF-IDF baseline on {len(train)} records...")
    model.fit([r["claim"] for r in train], [r["label"] for r in train])
    joblib.dump(model, outdir / "model.joblib")

    summary = {
        "train": eval_split("train", model, train, outdir),
        "valid": eval_split("valid", model, valid, outdir),
        "test": eval_split("test", model, test, outdir),
    }
    write_json(summary, outdir / "summary_metrics.json")
    # Convenience copy for later review-pack command.
    test_preds = read_jsonl(outdir / "test_predictions.jsonl")
    write_jsonl(test_preds, outdir / "test_predictions.jsonl")
    print(json.dumps({k: {"macro_f1": v["macro_f1"], "accuracy": v["accuracy"]} for k, v in summary.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
