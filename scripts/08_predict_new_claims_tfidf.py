from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from pathlib import Path
from typing import Any, Dict, List

import joblib

from claim_ft.io_utils import read_table, write_jsonl
from claim_ft.text_utils import normalize_claim

# Reuse the baseline predictor.
import sys
sys.path.append(str(Path(__file__).resolve().parent))
from scripts_compat import predict_records_compat  # type: ignore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="models/tfidf_baseline/model.joblib")
    ap.add_argument("--input", required=True, help="CSV/TSV/JSONL containing new claims")
    ap.add_argument("--output", required=True)
    ap.add_argument("--text-column", default="claim")
    ap.add_argument("--id-column", default="id")
    args = ap.parse_args()

    model = joblib.load(args.model)
    df = read_table(args.input)
    if args.text_column not in df.columns:
        raise ValueError(f"text column not found: {args.text_column}; columns={list(df.columns)}")
    records: List[Dict[str, Any]] = []
    for i, row in df.iterrows():
        rid = str(row[args.id_column]) if args.id_column in df.columns else f"NEW{i:06d}"
        records.append({"id": rid, "claim": normalize_claim(row[args.text_column]), "label": ""})
    preds = predict_records_compat(model, records)
    write_jsonl(preds, args.output)
    print(f"Wrote {len(preds)} predictions to {args.output}")


if __name__ == "__main__":
    main()
