#!/usr/bin/env python3
"""Merge private group and ICD metadata into one multitask metadata file."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group_csv", default="data/private/processed_metadata_nhom_benh.csv")
    parser.add_argument("--icd_csv", default="data/private/processed_metadata_icd_prefix.csv")
    parser.add_argument("--output_csv", default="data/private/processed_metadata_multitask.csv")
    parser.add_argument("--group_label_map", default="data/private/label_map_nhom_benh.json")
    parser.add_argument("--icd_label_map", default="data/private/label_map_icd_prefix.json")
    parser.add_argument("--output_label_map", default="data/private/label_map_multitask.json")
    return parser.parse_args()


def read_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    args = parse_args()
    group_rows = read_csv(args.group_csv)
    icd_rows = read_csv(args.icd_csv)
    icd_by_hadm = {row["HADM_ID"]: row for row in icd_rows}

    merged = []
    for row in group_rows:
        label_group = row.get("label", "")
        if label_group == "":
            continue

        icd = icd_by_hadm.get(row["HADM_ID"])
        label_icd = icd.get("label", "") if icd is not None else ""
        has_icd = label_icd != ""

        merged.append({
            "HADM_ID": row["HADM_ID"],
            "clinical_note": row.get("clinical_note", ""),
            "image_paths": row.get("image_paths", ""),
            "label_group": int(float(label_group)),
            "label_group_text": row.get("label_text", ""),
            "label_icd": int(float(label_icd)) if has_icd else -100,
            "label_icd_text": icd.get("label_text", "") if has_icd else "",
            "split": row.get("split", ""),
            "raw_group": row.get("raw_group", ""),
            "raw_icd": row.get("raw_icd", icd.get("raw_icd", "") if icd else ""),
        })

    fieldnames = [
        "HADM_ID", "clinical_note", "image_paths", "label_group", "label_group_text",
        "label_icd", "label_icd_text", "split", "raw_group", "raw_icd",
    ]
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(merged)

    group_classes = max(row["label_group"] for row in merged) + 1 if merged else 0
    labeled_icd = [row["label_icd"] for row in merged if row["label_icd"] >= 0]
    icd_classes = max(labeled_icd) + 1 if labeled_icd else 0
    label_map = {
        "group": load_json(args.group_label_map),
        "icd": load_json(args.icd_label_map),
        "rows": len(merged),
        "group_num_classes": group_classes,
        "icd_num_classes": icd_classes,
    }
    Path(args.output_label_map).write_text(
        json.dumps(label_map, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    split_counts = Counter(row["split"] for row in merged)
    group_split = defaultdict(Counter)
    icd_labeled_split = Counter(row["split"] for row in merged if row["label_icd"] >= 0)
    for row in merged:
        group_split[row["label_group_text"]][row["split"]] += 1

    print(f"Saved {output_csv}: {len(merged)} rows")
    print(f"Saved {args.output_label_map}")
    print(f"Group classes: {group_classes}; ICD classes: {icd_classes}")
    print(f"Split counts: {dict(split_counts)}")
    print(f"ICD-labeled split counts: {dict(icd_labeled_split)}")
    for label, counts in sorted(group_split.items()):
        print(label, dict(counts))


if __name__ == "__main__":
    main()
