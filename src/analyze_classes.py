#!/usr/bin/env python3
"""Audit selected classes using test predictions exported by src/run.py."""

import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from bone_labels import BONE_CLASS_NAMES_VI, bone_class_name


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", default="output/test_predictions.csv")
    parser.add_argument("--metadata", default="data/BTXRD/processed_metadata.csv")
    parser.add_argument("--focus-classes", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--output-dir", default="output/class_audit")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=3407)
    return parser.parse_args()


def normalize_note(value):
    text = unicodedata.normalize("NFKC", "" if pd.isna(value) else str(value)).lower()
    return re.sub(r"\s+", " ", text).strip()


def metric_ci(y_true, y_pred, label, n_boot, seed):
    def score(indices):
        p, r, f, _ = precision_recall_fscore_support(
            y_true[indices], y_pred[indices], labels=[label], zero_division=0
        )
        return float(p[0]), float(r[0]), float(f[0])

    full = score(np.arange(len(y_true)))
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if (y_true[idx] == label).any() or (y_pred[idx] == label).any():
            samples.append(score(idx))
    arr = np.asarray(samples)
    result = {}
    for col, name in enumerate(("precision", "recall", "f1")):
        result[name] = full[col]
        result[f"{name}_ci_low"] = (
            float(np.quantile(arr[:, col], 0.025)) if len(arr) else None
        )
        result[f"{name}_ci_high"] = (
            float(np.quantile(arr[:, col], 0.975)) if len(arr) else None
        )
    return result


def audit_metadata(metadata, focus):
    required = {"HADM_ID", "label", "split", "clinical_note"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"Metadata is missing columns: {sorted(missing)}")
    data = metadata.copy()
    data["normalized_note"] = data["clinical_note"].map(normalize_note)
    dup_id = data.duplicated("HADM_ID", keep=False)
    dup_note = data["normalized_note"].ne("") & data.duplicated("normalized_note", keep=False)
    conflicting = data.loc[dup_note].groupby("normalized_note")["label"].nunique().gt(1).sum()
    cross_split = data.loc[dup_note].groupby("normalized_note")["split"].nunique().gt(1).sum()

    def suspicious_script(text):
        letters = [c for c in text if c.isalpha()]
        if not letters:
            return True
        latin = sum("LATIN" in unicodedata.name(c, "") for c in letters)
        return latin / len(letters) < 0.75

    data["suspicious_script"] = data["normalized_note"].map(suspicious_script)
    counts = pd.crosstab(data["label"], data["split"]).reindex(range(9), fill_value=0)
    focus_stats = {}
    for label in focus:
        subset = data[data["label"] == label]
        focus_stats[str(label)] = {
            "name_vi": bone_class_name(label),
            "samples": int(len(subset)),
            "median_note_chars": float(subset["normalized_note"].str.len().median()),
            "suspicious_script": int(subset["suspicious_script"].sum()),
        }
    return {
        "rows": int(len(data)),
        "duplicate_hadm_rows": int(dup_id.sum()),
        "duplicate_note_rows": int(dup_note.sum()),
        "duplicate_notes_across_splits": int(cross_split),
        "duplicate_notes_with_conflicting_labels": int(conflicting),
        "empty_notes": int(data["normalized_note"].eq("").sum()),
        "suspicious_script_notes": int(data["suspicious_script"].sum()),
        "class_split_counts": {
            str(k): {str(a): int(b) for a, b in v.items()}
            for k, v in counts.to_dict("index").items()
        },
        "focus_classes": focus_stats,
    }


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = pd.read_csv(args.predictions)
    metadata = pd.read_csv(args.metadata)
    required = {"hadm_id", "true_class", "predicted_class", "confidence"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(
            f"Prediction file is missing {sorted(missing)}. Run updated src/run.py first."
        )
    focus = sorted(set(args.focus_classes))
    invalid = [x for x in focus if x not in BONE_CLASS_NAMES_VI]
    if invalid:
        raise ValueError(f"Invalid focus classes: {invalid}")

    y_true = predictions["true_class"].to_numpy(dtype=int)
    y_pred = predictions["predicted_class"].to_numpy(dtype=int)
    cm = confusion_matrix(y_true, y_pred, labels=range(9))
    rows, confusions = [], {}
    for label in focus:
        rows.append({
            "class": label,
            "name_vi": bone_class_name(label),
            "support": int((y_true == label).sum()),
            "predicted_count": int((y_pred == label).sum()),
            **metric_ci(y_true, y_pred, label, args.bootstrap, args.seed + label),
        })
        confusions[str(label)] = {
            "true_class_predicted_as": {
                f"{j}: {bone_class_name(j)}": int(cm[label, j])
                for j in range(9) if cm[label, j]
            },
            "predictions_as_class_from_true": {
                f"{i}: {bone_class_name(i)}": int(cm[i, label])
                for i in range(9) if cm[i, label]
            },
        }

    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "focus_metrics.csv", index=False)
    selected = predictions[
        predictions["true_class"].isin(focus) | predictions["predicted_class"].isin(focus)
    ].copy()
    metadata_merge = metadata.rename(columns={"HADM_ID": "hadm_id", "label": "metadata_label"})
    keep = [c for c in ("hadm_id", "metadata_label", "split", "clinical_note", "image_path")
            if c in metadata_merge.columns]
    selected = selected.merge(metadata_merge[keep], on="hadm_id", how="left")
    selected["error_type"] = np.select(
        [
            selected["true_class"].eq(selected["predicted_class"]),
            selected["true_class"].isin(focus),
        ],
        ["correct", "focus_false_negative"],
        default="focus_false_positive",
    )
    selected.sort_values(["error_type", "confidence"], ascending=[True, False]).to_csv(
        output_dir / "focus_cases.csv", index=False
    )
    report = {
        "focus_performance": rows,
        "confusions": confusions,
        "metadata_quality": audit_metadata(metadata, focus),
    }
    (output_dir / "audit_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    for label in focus:
        print(f"\nClass {label} — {bone_class_name(label)}")
        print(json.dumps(confusions[str(label)], ensure_ascii=False, indent=2))
    print(f"\nSaved audit files to {output_dir}")


if __name__ == "__main__":
    main()
