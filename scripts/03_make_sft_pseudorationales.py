from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np

from claim_ft.explain import evidence_from_model, make_template_rationale
from claim_ft.io_utils import ensure_dir, read_jsonl, read_yaml, write_json, write_jsonl
from claim_ft.prompts import build_user_prompt, messages_for_training
from claim_ft.retrieval import TfidfRetriever, render_neighbors
from claim_ft.text_utils import unique_preserve_order


def read_expert_rationales(path: str | None) -> Dict[str, Dict[str, Any]]:
    if not path:
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rid = str(row.get("id", "")).strip()
            if not rid:
                continue
            ev_raw = row.get("evidence_phrases", "") or ""
            ev = [x.strip() for x in ev_raw.replace("｜", "|").split("|") if x.strip()]
            rf_raw = str(row.get("review_flag", "")).strip().lower()
            review_flag = rf_raw in {"1", "true", "yes", "y", "要レビュー", "review"}
            out[rid] = {
                "rationale": str(row.get("rationale", "")).strip(),
                "evidence_phrases": ev,
                "review_flag": review_flag,
            }
    return out


def predict_probs(model: Any, text: str) -> Tuple[List[str], np.ndarray]:
    clf = model.named_steps["classifier"]
    classes = list(clf.classes_)
    probs = model.predict_proba([text])[0]
    return classes, probs


def make_assistant_json(
    rec: Dict[str, Any],
    model: Any,
    label_config: Dict[str, Any],
    expert: Dict[str, Dict[str, Any]],
    min_confidence_for_no_review: float = 0.72,
) -> Dict[str, Any]:
    label = rec["label"]
    classes, probs = predict_probs(model, rec["claim"])
    if label in classes:
        label_idx = classes.index(label)
        confidence = float(probs[label_idx])
    else:
        confidence = 0.5
    order = np.argsort(probs)[::-1]
    runner_up = None
    for idx in order:
        cand = classes[int(idx)]
        if cand != label:
            runner_up = cand
            break
    evidence = evidence_from_model(model, rec["claim"], label, top_k=6)
    rationale = make_template_rationale(label, confidence, evidence, label_config=label_config, runner_up=runner_up)
    review_flag = bool(confidence < min_confidence_for_no_review)

    exp = expert.get(str(rec.get("id")))
    if exp:
        if exp.get("evidence_phrases"):
            evidence = unique_preserve_order(list(exp["evidence_phrases"]) + evidence, max_items=8)
        if exp.get("rationale"):
            rationale = exp["rationale"]
        if "review_flag" in exp:
            review_flag = bool(exp["review_flag"])

    return {
        "label": label,
        "confidence": round(max(0.15, min(0.98, confidence)), 3),
        "evidence_phrases": evidence[:8],
        "rationale": rationale,
        "review_flag": review_flag,
    }


def make_sft_records(
    records: List[Dict[str, Any]],
    model: Any,
    label_config: Dict[str, Any],
    expert: Dict[str, Dict[str, Any]],
    include_neighbors: bool,
    retriever: TfidfRetriever | None,
    max_chars: int,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for rec in records:
        neighbor_block = None
        if include_neighbors and retriever is not None:
            neighbors = retriever.search(rec["claim"], k=4, exclude_id=str(rec.get("id")))
            neighbor_block = render_neighbors(neighbors)
        user_prompt = build_user_prompt(rec["claim"], label_config=label_config, neighbor_block=neighbor_block, max_chars=max_chars)
        assistant = make_assistant_json(rec, model, label_config, expert)
        item = messages_for_training(user_prompt, assistant)
        item["id"] = rec.get("id")
        item["label"] = rec.get("label")
        out.append(item)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="train.jsonl")
    ap.add_argument("--valid", required=True, help="valid.jsonl")
    ap.add_argument("--tfidf-model", required=True)
    ap.add_argument("--label-config", default=None)
    ap.add_argument("--expert-rationales", default=None)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--include-neighbors", action="store_true", help="Include nearest training examples in prompts. Better explanations, longer context.")
    ap.add_argument("--max-chars", type=int, default=3200)
    args = ap.parse_args()

    outdir = ensure_dir(args.outdir)
    train = read_jsonl(args.input)
    valid = read_jsonl(args.valid)
    model = joblib.load(args.tfidf_model)
    label_config = read_yaml(args.label_config) if args.label_config else {"labels": {lab: {"name": lab, "description": ""} for lab in sorted({r["label"] for r in train})}}
    expert = read_expert_rationales(args.expert_rationales)

    retriever = None
    if args.include_neighbors:
        retriever = TfidfRetriever().fit(train)

    train_sft = make_sft_records(train, model, label_config, expert, args.include_neighbors, retriever, args.max_chars)
    valid_sft = make_sft_records(valid, model, label_config, expert, args.include_neighbors, retriever, args.max_chars)
    write_jsonl(train_sft, outdir / "train_sft.jsonl")
    write_jsonl(valid_sft, outdir / "valid_sft.jsonl")
    write_json(
        {
            "n_train": len(train_sft),
            "n_valid": len(valid_sft),
            "used_expert_rationales": len(expert),
            "include_neighbors": args.include_neighbors,
            "note": "Pseudo-rationales are generated from an interpretable TF-IDF classifier unless expert rationales are supplied.",
        },
        outdir / "sft_summary.json",
    )
    print(f"Wrote {len(train_sft)} train and {len(valid_sft)} valid SFT examples to {outdir}")


if __name__ == "__main__":
    main()
