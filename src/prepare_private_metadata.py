#!/usr/bin/env python3
"""Build private bone-disease metadata for ARMOUR fusion training.

The output schema intentionally matches the BTXRD training path:

    HADM_ID, clinical_note, image_paths, label, label_text, label_source, split

Use --label_source nhom_benh for the broad 5-way task, or --label_source
icd_prefix for a finer ICD-prefix task. Encoded Qwen token files can be reused
across label sources because HADM_ID and clinical_note construction stay stable.
"""

import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


DEFAULT_XLSX = (
    "data/private/"
    "patients_export_u-xuong-viem-nhiem-chan-thuong-thoai-hoa-chuyen-hoa_"
    "2026-07-09T13-26-40.xlsx"
)

IDENTITY_COLUMNS = ["Mã ca khám", "Mã bệnh nhân", "Mã hồ sơ"]
IMAGE_CODE_COLUMN = "Mã hình ảnh"
GROUP_COLUMN = "Nhóm bệnh"
ICD_COLUMN = "TongKetBenhAn_MaICD_Chinh"

PATIENT_REPORTED_COLUMNS = [
    "LyDoVaoVien_BenhAN",
    "QuaTrinhBenhLi",
    "TienSuBenh_BanThan_LucVaoVien",
]

DOCTOR_EXAM_COLUMNS = [
    "KhamXet_CacBoPhan",
    "KhamBenh_ToanThan",
    "CacCoQuan_CoXuongKhop",
]

SECTION_TITLES = {
    "LyDoVaoVien_BenhAN": "Lý do vào viện",
    "QuaTrinhBenhLi": "Quá trình bệnh lý",
    "TienSuBenh_BanThan_LucVaoVien": "Tiền sử bản thân",
    "KhamXet_CacBoPhan": "Khám các bộ phận",
    "KhamBenh_ToanThan": "Khám toàn thân",
    "CacCoQuan_CoXuongKhop": "Cơ xương khớp",
}

NHOM_BENH_ORDER = [
    "Chấn thương",
    "Thoái hóa",
    "Viêm nhiễm",
    "U xương",
    "Chuyển hóa",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xlsx", default=DEFAULT_XLSX)
    parser.add_argument("--output_csv", default="data/private/processed_metadata_nhom_benh.csv")
    parser.add_argument("--label_map_path", default="data/private/label_map_nhom_benh.json")
    parser.add_argument("--label_source", choices=["nhom_benh", "icd_prefix"], default="nhom_benh")
    parser.add_argument("--images_dir", default="data/private/imgs")
    parser.add_argument("--min_label_count", type=int, default=1)
    parser.add_argument("--val_frac", type=float, default=0.1)
    parser.add_argument("--test_frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--split_group_col", default="Mã bệnh nhân")
    return parser.parse_args()


def clean_text(value):
    if pd.isna(value):
        return ""
    text = str(value).strip()
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\s+", " ", text)
    return "" if text in {"", ".", "nan", "NaN"} else text


def normalize_label(value):
    text = clean_text(value)
    text = re.sub(r"\s+", " ", text)
    return text


def normalize_icd(value):
    text = clean_text(value).upper()
    if not text:
        return ""
    match = re.search(r"[A-Z]\d{2}(?:\.\d+)?", text)
    if not match:
        return ""
    code = match.group(0)
    return code.split(".", 1)[0]


def make_hadm_id(row):
    parts = []
    for col in IDENTITY_COLUMNS:
        value = clean_text(row[col])
        if value.endswith(".0"):
            try:
                value = str(int(float(value)))
            except ValueError:
                pass
        value = value.replace("/", "_").replace("\\", "_")
        parts.append(value)
    return "_".join(parts)


def make_image_paths(row, images_dir):
    codes = [x.strip() for x in clean_text(row.get(IMAGE_CODE_COLUMN, "")).split(",") if x.strip()]
    paths = []
    for code in codes:
        filename = f"{make_hadm_id(row)}_{code}.jpg"
        local_path = Path(images_dir) / filename
        if local_path.exists():
            paths.append(str(Path("imgs") / filename))
        else:
            paths.append(filename)
    return paths


def make_clinical_note(row):
    lines = []
    for col in PATIENT_REPORTED_COLUMNS + DOCTOR_EXAM_COLUMNS:
        text = clean_text(row.get(col, ""))
        if text:
            lines.append(f"{SECTION_TITLES[col]}: {text}")
    return "\n".join(lines)


def assign_splits(df, args):
    rng = np.random.default_rng(args.seed)
    group_col = args.split_group_col if args.split_group_col in df.columns else "HADM_ID"
    group_labels = df.groupby(group_col)["label"].agg(lambda x: x.value_counts().index[0])
    groups = group_labels.index.to_numpy()
    labels = group_labels.to_numpy()

    stratify = labels if pd.Series(labels).value_counts().min() >= 2 else None
    train_groups, temp_groups = train_test_split(
        groups,
        test_size=args.val_frac + args.test_frac,
        random_state=args.seed,
        stratify=stratify,
    )

    temp_labels = group_labels.loc[temp_groups].to_numpy()
    stratify_temp = temp_labels if pd.Series(temp_labels).value_counts().min() >= 2 else None
    test_share = args.test_frac / (args.val_frac + args.test_frac)
    val_groups, test_groups = train_test_split(
        temp_groups,
        test_size=test_share,
        random_state=args.seed + 1,
        stratify=stratify_temp,
    )

    split = pd.Series("train", index=df.index)
    split[df[group_col].isin(val_groups)] = "val"
    split[df[group_col].isin(test_groups)] = "test"

    # Shuffle within the already assigned splits for less order bias in debug runs.
    order = rng.permutation(len(df))
    out = df.iloc[order].copy()
    out["split"] = split.iloc[order].values
    return out


def build_label_map(labels, label_source):
    if label_source == "nhom_benh":
        ordered = [x for x in NHOM_BENH_ORDER if x in set(labels)]
        ordered += sorted(set(labels) - set(ordered))
    else:
        ordered = sorted(set(labels))
    return {name: idx for idx, name in enumerate(ordered)}


def main():
    args = parse_args()
    patients = pd.read_excel(args.xlsx, sheet_name="Patients", header=1)

    for col in IDENTITY_COLUMNS + [GROUP_COLUMN]:
        if col not in patients.columns:
            raise ValueError(f"Missing required column: {col}")

    rows = []
    for _, row in patients.iterrows():
        note = make_clinical_note(row)
        if not note:
            continue

        if args.label_source == "nhom_benh":
            label_text = normalize_label(row.get(GROUP_COLUMN, ""))
        else:
            label_text = normalize_icd(row.get(ICD_COLUMN, ""))

        if not label_text:
            continue

        rows.append({
            "HADM_ID": make_hadm_id(row),
            "clinical_note": note,
            "image_paths": json.dumps(make_image_paths(row, args.images_dir), ensure_ascii=False),
            "label_text": label_text,
            "label_source": args.label_source,
            "raw_group": normalize_label(row.get(GROUP_COLUMN, "")),
            "raw_icd": clean_text(row.get(ICD_COLUMN, "")),
            args.split_group_col: clean_text(row.get(args.split_group_col, "")),
        })

    out = pd.DataFrame(rows)
    if out.empty:
        raise ValueError("No usable rows after text/label filtering")

    counts = out["label_text"].value_counts()
    keep_labels = set(counts[counts >= args.min_label_count].index)
    out = out[out["label_text"].isin(keep_labels)].copy()

    label_to_id = build_label_map(out["label_text"].tolist(), args.label_source)
    out["label"] = out["label_text"].map(label_to_id).astype(int)
    out = assign_splits(out, args)

    final_columns = [
        "HADM_ID", "clinical_note", "image_paths", "label", "label_text",
        "label_source", "split", "raw_group", "raw_icd",
    ]
    out = out[final_columns]

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)

    id_to_label = {idx: label for label, idx in label_to_id.items()}
    label_map = {
        "label_source": args.label_source,
        "label_to_id": label_to_id,
        "id_to_label": id_to_label,
        "counts": out["label_text"].value_counts().to_dict(),
        "input_columns": PATIENT_REPORTED_COLUMNS + DOCTOR_EXAM_COLUMNS,
    }
    label_map_path = Path(args.label_map_path)
    label_map_path.parent.mkdir(parents=True, exist_ok=True)
    label_map_path.write_text(json.dumps(label_map, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved metadata: {output_csv} ({len(out)} rows)")
    print(f"Saved label map: {label_map_path} ({len(label_to_id)} classes)")
    print(pd.crosstab(out["label_text"], out["split"]))


if __name__ == "__main__":
    main()
