from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from pathlib import Path
from typing import Any, Dict, List

from claim_ft.io_utils import ensure_dir, read_jsonl, write_json, write_jsonl
from claim_ft.json_parse import normalize_prediction_obj
from claim_ft.metrics import compute_classification_metrics, coverage_accuracy_curve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    outdir = ensure_dir(args.outdir)
    gold = {str(r["id"]): r for r in read_jsonl(args.gold)}
    preds_raw = read_jsonl(args.pred)
    labels = sorted({r["label"] for r in gold.values()})

    rows: List[Dict[str, Any]] = []
    y_true: List[str] = []
    y_pred: List[str] = []
    confs: List[float] = []
    parse_errors = 0
    valid_json_count = 0
    for p in preds_raw:
        pid = str(p.get("id"))
        if pid not in gold:
            continue
        pp = normalize_prediction_obj(p, labels=labels)
        if pp["label"] == "__PARSE_ERROR__":
            parse_errors += 1
        else:
            valid_json_count += 1
        g = gold[pid]
        y_true.append(g["label"])
        y_pred.append(pp["label"])
        confs.append(float(pp.get("confidence", 0.0)))
        rows.append(
            {
                "id": pid,
                "gold": g["label"],
                "pred": pp["label"],
                "confidence": pp.get("confidence", 0.0),
                "review_flag": pp.get("review_flag", False),
                "correct": g["label"] == pp["label"],
                "rationale": pp.get("rationale", ""),
                "evidence_phrases": pp.get("evidence_phrases", []),
                "claim": g.get("claim", ""),
            }
        )

    if not rows:
        raise ValueError("No predictions matched gold ids.")

    metrics = compute_classification_metrics(y_true, y_pred, labels)
    metrics["coverage_accuracy_curve"] = coverage_accuracy_curve(y_true, y_pred, confs)
    metrics["json_valid_rate"] = valid_json_count / len(rows)
    metrics["parse_errors"] = parse_errors
    metrics["review_flag_rate"] = sum(1 for r in rows if r["review_flag"]) / len(rows)
    metrics["accuracy_review_false"] = (
        sum(1 for r in rows if (not r["review_flag"]) and r["correct"]) / max(1, sum(1 for r in rows if not r["review_flag"]))
    )
    metrics["coverage_review_false"] = sum(1 for r in rows if not r["review_flag"]) / len(rows)
    metrics["wrong_examples"] = [r for r in rows if not r["correct"]][:50]

    write_json(metrics, outdir / "metrics.json")
    write_jsonl(rows, outdir / "joined_predictions.jsonl")
    print({"accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"], "json_valid_rate": metrics["json_valid_rate"]})


if __name__ == "__main__":
    main()
