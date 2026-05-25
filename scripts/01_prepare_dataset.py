from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from claim_ft.io_utils import ensure_dir, read_table, write_json, write_jsonl
from claim_ft.text_utils import normalize_claim


def infer_column(df: pd.DataFrame, candidates: List[str], purpose: str) -> str:
    lowered = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in lowered:
            return lowered[cand.lower()]
    raise ValueError(f"Could not infer {purpose} column. Available columns: {list(df.columns)}")


def build_records(df: pd.DataFrame, text_col: str, label_col: str, id_col: str | None, group_col: str | None = None) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for i, row in df.iterrows():
        claim = normalize_claim(row[text_col])
        label = str(row[label_col]).strip()
        if not claim or not label or label.lower() == "nan":
            continue
        rid = str(row[id_col]).strip() if id_col and id_col in df.columns else f"R{i:06d}"
        rec: Dict[str, Any] = {"id": rid, "claim": claim, "label": label}
        if group_col and group_col in df.columns and pd.notna(row[group_col]):
            rec["group_id"] = str(row[group_col])
        for optional in ["title", "abstract", "publication_date", "assignee", "family_id"]:
            if optional in df.columns and pd.notna(row[optional]):
                rec[optional] = str(row[optional])
        records.append(rec)
    return records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--text-column", default=None)
    ap.add_argument("--label-column", default=None)
    ap.add_argument("--id-column", default=None)
    ap.add_argument("--group-column", default=None, help="Optional group/family/application column. If supplied, split avoids putting the same group in train and test.")
    ap.add_argument("--valid-size", type=float, default=0.1)
    ap.add_argument("--test-size", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-chars", type=int, default=20)
    args = ap.parse_args()

    outdir = ensure_dir(args.outdir)
    df = read_table(args.input)
    text_col = args.text_column or infer_column(df, ["claim", "claims", "text", "請求項", "claim_text"], "text")
    label_col = args.label_column or infer_column(df, ["label", "class", "target", "分類", "ラベル"], "label")
    id_col = args.id_column
    if id_col is None:
        for c in ["id", "doc_id", "application_id", "publication_number", "番号"]:
            if c in df.columns:
                id_col = c
                break

    records = build_records(df, text_col, label_col, id_col, args.group_column)
    records = [r for r in records if len(r["claim"]) >= args.min_chars]
    if len(records) < 30:
        raise ValueError(f"Too few usable records: {len(records)}")

    labels = sorted({r["label"] for r in records})
    if len(labels) != 3:
        print(f"WARNING: Expected 3 labels, found {len(labels)}: {labels}")
    counts = {lab: sum(1 for r in records if r["label"] == lab) for lab in labels}
    if min(counts.values()) < 5:
        raise ValueError(f"Some labels have fewer than 5 examples: {counts}")

    if args.group_column:
        groups = [r.get("group_id", r["id"]) for r in records]
        gss = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=args.seed)
        train_plus_idx, test_idx = next(gss.split(records, groups=groups))
        train_plus = [records[i] for i in train_plus_idx]
        test = [records[i] for i in test_idx]
        groups_train_plus = [r.get("group_id", r["id"]) for r in train_plus]
        valid_ratio_inside = args.valid_size / (1.0 - args.test_size)
        gss2 = GroupShuffleSplit(n_splits=1, test_size=valid_ratio_inside, random_state=args.seed)
        train_idx, valid_idx = next(gss2.split(train_plus, groups=groups_train_plus))
        train = [train_plus[i] for i in train_idx]
        valid = [train_plus[i] for i in valid_idx]
    else:
        y = [r["label"] for r in records]
        train_plus, test = train_test_split(
            records,
            test_size=args.test_size,
            random_state=args.seed,
            stratify=y,
        )
        y_train_plus = [r["label"] for r in train_plus]
        valid_ratio_inside = args.valid_size / (1.0 - args.test_size)
        train, valid = train_test_split(
            train_plus,
            test_size=valid_ratio_inside,
            random_state=args.seed,
            stratify=y_train_plus,
        )

    write_jsonl(train, outdir / "train.jsonl")
    write_jsonl(valid, outdir / "valid.jsonl")
    write_jsonl(test, outdir / "test.jsonl")
    label_map = {"labels": labels, "label_to_id": {lab: i for i, lab in enumerate(labels)}, "id_to_label": {str(i): lab for i, lab in enumerate(labels)}}
    write_json(label_map, outdir / "label_map.json")
    summary = {
        "input": str(args.input),
        "text_column": text_col,
        "label_column": label_col,
        "id_column": id_col,
        "group_column": args.group_column,
        "n_total": len(records),
        "n_train": len(train),
        "n_valid": len(valid),
        "n_test": len(test),
        "label_counts_total": counts,
        "label_counts_train": {lab: sum(1 for r in train if r["label"] == lab) for lab in labels},
        "label_counts_valid": {lab: sum(1 for r in valid if r["label"] == lab) for lab in labels},
        "label_counts_test": {lab: sum(1 for r in test if r["label"] == lab) for lab in labels},
    }
    write_json(summary, outdir / "prepare_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
