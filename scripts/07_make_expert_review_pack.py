from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import hashlib
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

from claim_ft.io_utils import read_jsonl
from claim_ft.json_parse import normalize_prediction_obj


def parse_pred_arg(value: str) -> Tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--pred must be name=path")
    name, path = value.split("=", 1)
    return name.strip(), path.strip()


def stable_anon_name(model_name: str, seed: int = 42) -> str:
    h = hashlib.sha256((model_name + str(seed)).encode("utf-8")).hexdigest()[:8]
    return f"model_{h}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", action="append", required=True, type=parse_pred_arg, help="name=predictions.jsonl. Can be repeated.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prefer-disagreements", action="store_true")
    args = ap.parse_args()

    rnd = random.Random(args.seed)
    gold_list = read_jsonl(args.gold)
    gold = {str(r["id"]): r for r in gold_list}
    labels = sorted({r["label"] for r in gold_list})

    pred_by_model: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for name, path in args.pred:
        pred_by_model[name] = {}
        for p in read_jsonl(path):
            pid = str(p.get("id"))
            if pid in gold:
                pred_by_model[name][pid] = normalize_prediction_obj(p, labels=labels)

    common_ids = [pid for pid in gold if all(pid in pred_by_model[m] for m in pred_by_model)]
    if not common_ids:
        raise ValueError("No common ids across gold and predictions.")

    if args.prefer_disagreements:
        disagree = []
        agree = []
        for pid in common_ids:
            preds = [pred_by_model[m][pid]["label"] for m in pred_by_model]
            (disagree if len(set(preds)) > 1 else agree).append(pid)
        rnd.shuffle(disagree)
        rnd.shuffle(agree)
        selected_ids = (disagree + agree)[: args.n]
    else:
        selected_ids = rnd.sample(common_ids, k=min(args.n, len(common_ids)))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    key_path = out_path.with_suffix(".key.csv")

    fieldnames = [
        "case_id",
        "claim_id",
        "claim",
        "model_anon",
        "predicted_label",
        "confidence",
        "evidence_phrases",
        "rationale",
        "review_flag",
        "expert_score_classification_1to5",
        "expert_score_rationale_1to5",
        "expert_comment",
    ]
    key_fields = ["case_id", "claim_id", "gold_label", "model_anon", "model_name", "predicted_label"]

    rows = []
    keys = []
    case_idx = 0
    anon_map = {m: stable_anon_name(m, args.seed) for m in pred_by_model}
    for pid in selected_ids:
        for m, preds in pred_by_model.items():
            p = preds[pid]
            case_id = f"CASE{case_idx:04d}"
            case_idx += 1
            rows.append(
                {
                    "case_id": case_id,
                    "claim_id": pid,
                    "claim": gold[pid]["claim"],
                    "model_anon": anon_map[m],
                    "predicted_label": p["label"],
                    "confidence": p.get("confidence", 0.0),
                    "evidence_phrases": " | ".join(map(str, p.get("evidence_phrases", []))),
                    "rationale": p.get("rationale", ""),
                    "review_flag": p.get("review_flag", False),
                    "expert_score_classification_1to5": "",
                    "expert_score_rationale_1to5": "",
                    "expert_comment": "",
                }
            )
            keys.append(
                {
                    "case_id": case_id,
                    "claim_id": pid,
                    "gold_label": gold[pid]["label"],
                    "model_anon": anon_map[m],
                    "model_name": m,
                    "predicted_label": p["label"],
                }
            )
    rnd.shuffle(rows)
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with key_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=key_fields)
        writer.writeheader()
        writer.writerows(keys)
    print(f"Wrote review pack: {out_path}")
    print(f"Wrote blinded key: {key_path}")


if __name__ == "__main__":
    main()
