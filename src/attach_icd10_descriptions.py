#!/usr/bin/env python3
"""Attach Vietnamese ICD-10 descriptions from ICD10.xlsx to private label maps/metadata.

Expected first-sheet columns:
  - MÃ LOẠI
  - TÊN LOẠI

If multiple rows share the same 3-character ICD prefix, the first non-empty name is used.
"""

import argparse
import csv
import json
import re
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET

NS = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--icd10_xlsx", default="data/private/ICD10.xlsx")
    parser.add_argument("--metadata_csv", default="data/private/processed_metadata_multitask.csv")
    parser.add_argument("--label_map", default="data/private/label_map_multitask.json")
    parser.add_argument("--output_metadata_csv", default="data/private/processed_metadata_multitask_icd10.csv")
    parser.add_argument("--output_label_map", default="data/private/label_map_multitask_icd10.json")
    return parser.parse_args()


def col_idx(ref):
    letters = ''.join(ch for ch in ref if ch.isalpha())
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch.upper()) - 64
    return n - 1


def read_shared_strings(z):
    if "xl/sharedStrings.xml" not in z.namelist():
        return []
    root = ET.fromstring(z.read("xl/sharedStrings.xml"))
    out = []
    for si in root.findall("a:si", NS):
        out.append(''.join((t.text or '') for t in si.findall('.//a:t', NS)))
    return out


def cell_text(c, shared_strings):
    cell_type = c.attrib.get('t')
    if cell_type == 's':
        v = c.find('a:v', NS)
        if v is None or v.text is None:
            return ''
        return shared_strings[int(v.text)]
    if cell_type == 'inlineStr':
        return ''.join((t.text or '') for t in c.findall('.//a:t', NS))
    v = c.find('a:v', NS)
    return '' if v is None or v.text is None else v.text


def read_first_sheet_rows(xlsx_path):
    with ZipFile(xlsx_path) as z:
        shared = read_shared_strings(z)
        sheet_path = "xl/worksheets/sheet1.xml"
        root = ET.fromstring(z.read(sheet_path))
        rows = []
        for r in root.findall('.//a:sheetData/a:row', NS):
            values = {}
            for c in r.findall('a:c', NS):
                values[col_idx(c.attrib['r'])] = cell_text(c, shared).strip()
            if values:
                max_col = max(values)
                rows.append([values.get(i, '') for i in range(max_col + 1)])
        return rows


def normalize_prefix(code):
    text = str(code or '').strip().upper()
    match = re.search(r"[A-Z]\d{2}", text)
    return match.group(0) if match else ''


def load_icd_descriptions(xlsx_path):
    rows = read_first_sheet_rows(xlsx_path)
    if not rows:
        raise ValueError(f"No rows found in {xlsx_path}")
    header = None
    header_idx = None
    code_idx = None
    name_idx = None
    for i, candidate in enumerate(rows):
        normalized = [cell.strip().upper() for cell in candidate]
        if "MÃ LOẠI" in normalized and "TÊN LOẠI" in normalized:
            header = candidate
            header_idx = i
            code_idx = normalized.index("MÃ LOẠI")
            name_idx = normalized.index("TÊN LOẠI")
            break
    if header is None:
        preview = rows[:5]
        raise ValueError(f"Could not find MÃ LOẠI and TÊN LOẠI columns in first sheet. Preview: {preview}")

    descriptions = {}
    for row in rows[header_idx + 1:]:
        if len(row) <= max(code_idx, name_idx):
            continue
        prefix = normalize_prefix(row[code_idx])
        name = row[name_idx].strip()
        if prefix and name and prefix not in descriptions:
            descriptions[prefix] = name
    return descriptions


def read_csv(path):
    with open(path, 'r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fieldnames):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    descriptions = load_icd_descriptions(args.icd10_xlsx)
    print(f"Loaded {len(descriptions)} ICD prefix descriptions from {args.icd10_xlsx}")

    label_map = json.loads(Path(args.label_map).read_text(encoding='utf-8'))
    icd_payload = label_map.get('icd', {})
    id_to_label = icd_payload.get('id_to_label', {})
    id_to_description = {}
    missing = []
    for idx, code in id_to_label.items():
        desc = descriptions.get(str(code).upper(), '')
        id_to_description[str(idx)] = desc
        if not desc:
            missing.append(code)
    label_map['icd10_id_to_description'] = id_to_description
    label_map['icd10_missing_codes'] = missing
    Path(args.output_label_map).write_text(
        json.dumps(label_map, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    print(f"Saved label map with ICD10 descriptions: {args.output_label_map}")
    if missing:
        print(f"Warning: missing ICD10 descriptions for: {missing}")

    rows = read_csv(args.metadata_csv)
    for row in rows:
        code = str(row.get('label_icd_text', '')).upper()
        row['label_icd_description'] = descriptions.get(code, '') if code else ''
    fieldnames = list(rows[0].keys()) if rows else []
    if 'label_icd_description' not in fieldnames:
        fieldnames.append('label_icd_description')
    write_csv(args.output_metadata_csv, rows, fieldnames)
    print(f"Saved metadata with ICD10 descriptions: {args.output_metadata_csv}")


if __name__ == "__main__":
    main()
