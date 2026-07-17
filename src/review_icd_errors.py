#!/usr/bin/env python3
"""Create a note-review table for wrong ICD predictions.

Expected prediction file: output/test_predictions_icd.csv from src/run.py multitask eval.
The output joins predictions to metadata so abbreviated/unclear doctor notes can
be reviewed case by case.
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd


ABBREV_RE = re.compile(r"\b[A-ZĐ]{2,}|\b[a-zA-ZđĐ]{1,3}\b|[A-Za-zĐđ]+\d+|\d+[A-Za-zĐđ]+")
COMMON_SHORT_WORDS = {
    "và", "có", "đau", "tay", "vai", "gối", "cổ", "hông", "chi", "trụ", "đùi",
    "gan", "tim", "phổi", "mô", "u", "ổ", "xơ", "to", "teo", "sốt", "đi", "ăn",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", default="output/test_predictions_icd.csv")
    parser.add_argument("--metadata", default="data/private/processed_metadata_multitask_icd10.csv")
    parser.add_argument("--label_map", default="data/private/label_map_multitask_icd10.json")
    parser.add_argument("--output", default="output/icd_error_note_review.csv")
    parser.add_argument("--top_k", type=int, default=300)
    parser.add_argument("--only_wrong", action="store_true", default=True)
    return parser.parse_args()


def load_icd_names(path):
    if not path or not Path(path).exists():
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    icd_payload = payload.get("icd", payload)
    id_to_label = icd_payload.get("id_to_label", icd_payload)
    return {int(k): str(v) for k, v in id_to_label.items() if str(k).lstrip("-").isdigit()}


def shorthand_tokens(note):
    text = "" if pd.isna(note) else str(note)
    hits = []
    for token in ABBREV_RE.findall(text):
        normalized = token.lower()
        if normalized in COMMON_SHORT_WORDS:
            continue
        if token.isdigit():
            continue
        hits.append(token)
    # Keep order, deduplicate lightly.
    seen = set()
    out = []
    for token in hits:
        key = token.lower()
        if key not in seen:
            seen.add(key)
            out.append(token)
    return "; ".join(out[:40])


def main():
    args = parse_args()
    pred_path = Path(args.predictions)
    meta_path = Path(args.metadata)
    if not pred_path.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {pred_path}. Run src/run.py first; multitask eval should create output/test_predictions_icd.csv."
        )
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")

    preds = pd.read_csv(pred_path)
    metadata = pd.read_csv(meta_path)
    icd_names = load_icd_names(args.label_map)

    preds = preds.rename(columns={"hadm_id": "HADM_ID"})
    metadata["HADM_ID"] = metadata["HADM_ID"].astype(str)
    preds["HADM_ID"] = preds["HADM_ID"].astype(str)

    merged = preds.merge(metadata, on="HADM_ID", how="left", suffixes=("", "_metadata"))
    if "correct" in merged.columns and args.only_wrong:
        merged = merged[~merged["correct"].astype(bool)].copy()
    elif {"true_icd_class", "predicted_icd_class"}.issubset(merged.columns) and args.only_wrong:
        merged = merged[merged["true_icd_class"] != merged["predicted_icd_class"]].copy()

    if "confidence" in merged.columns:
        merged = merged.sort_values("confidence", ascending=False)
    if args.top_k and args.top_k > 0:
        merged = merged.head(args.top_k).copy()

    true_col = "true_icd_class"
    pred_col = "predicted_icd_class"
    if true_col in merged.columns:
        merged["true_icd_name_map"] = merged[true_col].map(lambda x: icd_names.get(int(x), x) if pd.notna(x) else "")
    if pred_col in merged.columns:
        merged["predicted_icd_name_map"] = merged[pred_col].map(lambda x: icd_names.get(int(x), x) if pd.notna(x) else "")

    note_col = "clinical_note"
    if note_col in merged.columns:
        merged["note_chars"] = merged[note_col].fillna("").astype(str).str.len()
        merged["possible_shorthand_tokens"] = merged[note_col].map(shorthand_tokens)

    preferred = [
        "HADM_ID", "confidence", "true_icd_class", "true_icd_name", "true_icd_name_map",
        "predicted_icd_class", "predicted_icd_name", "predicted_icd_name_map",
        "label_group_text", "label_icd_text", "label_icd_description",
        "possible_shorthand_tokens", "note_chars", "clinical_note", "image_paths", "raw_icd", "raw_group",
    ]
    cols = [c for c in preferred if c in merged.columns]
    cols += [c for c in merged.columns if c not in cols]

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    merged[cols].to_csv(out, index=False)
    print(f"Saved {len(merged)} rows for review: {out}")
    if "possible_shorthand_tokens" in merged.columns:
        shorthand_nonempty = merged["possible_shorthand_tokens"].fillna("").ne("").sum()
        print(f"Rows with possible shorthand tokens: {int(shorthand_nonempty)}/{len(merged)}")


if __name__ == "__main__":
    main()
