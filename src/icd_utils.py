import re
from collections import Counter

import numpy as np
import pandas as pd


ICD3_RE = re.compile(r"([A-Z]\d{2})", re.IGNORECASE)


def normalize_icd_code(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip().upper()
    match = ICD3_RE.search(text)
    return match.group(1) if match else text[:3]


def icd_family2(code):
    code = normalize_icd_code(code)
    return code[:2] if len(code) >= 2 else code


def icd_chapter(code):
    code = normalize_icd_code(code)
    return code[:1] if code else ""


def close_match_flags(true_code, pred_code, true_group=None, pred_group=None):
    true_code = normalize_icd_code(true_code)
    pred_code = normalize_icd_code(pred_code)
    exact = bool(true_code and true_code == pred_code)
    same_family = bool(true_code and pred_code and icd_family2(true_code) == icd_family2(pred_code))
    same_chapter = bool(true_code and pred_code and icd_chapter(true_code) == icd_chapter(pred_code))
    same_group = False
    if true_group is not None and pred_group is not None:
        try:
            same_group = int(true_group) == int(pred_group)
        except (TypeError, ValueError):
            same_group = str(true_group) == str(pred_group)
    return {
        "exact_match": exact,
        "same_icd_family2": same_family,
        "same_icd_chapter": same_chapter,
        "same_disease_group": same_group,
    }


def error_severity(true_code, pred_code, true_group=None, pred_group=None):
    flags = close_match_flags(true_code, pred_code, true_group, pred_group)
    if flags["exact_match"]:
        return "exact"
    if flags["same_icd_family2"]:
        return "close_family"
    if flags["same_icd_chapter"]:
        return "same_chapter"
    if flags["same_disease_group"]:
        return "same_disease_group"
    return "different_group"


def _lookup_list(mapping_or_list, idx, default=None):
    try:
        if isinstance(mapping_or_list, dict):
            return mapping_or_list.get(int(idx), mapping_or_list.get(str(int(idx)), default))
        return mapping_or_list[int(idx)]
    except (TypeError, ValueError, IndexError, KeyError):
        return default


def close_match_scores(y_true, y_pred, id_to_code=None, icd_to_group=None, prefix="icd"):
    if len(y_true) == 0:
        return {
            f"{prefix}_family2_acc": 0.0,
            f"{prefix}_chapter_acc": 0.0,
            f"{prefix}_same_group_acc": 0.0,
        }

    family_hits, chapter_hits, group_hits = [], [], []
    for true_id, pred_id in zip(y_true, y_pred):
        true_code = _lookup_list(id_to_code, int(true_id), str(int(true_id))) if id_to_code is not None else str(int(true_id))
        pred_code = _lookup_list(id_to_code, int(pred_id), str(int(pred_id))) if id_to_code is not None else str(int(pred_id))
        true_group = _lookup_list(icd_to_group, int(true_id), None) if icd_to_group is not None else None
        pred_group = _lookup_list(icd_to_group, int(pred_id), None) if icd_to_group is not None else None
        flags = close_match_flags(true_code, pred_code, true_group, pred_group)
        family_hits.append(flags["same_icd_family2"])
        chapter_hits.append(flags["same_icd_chapter"])
        group_hits.append(flags["same_disease_group"])

    return {
        f"{prefix}_family2_acc": float(np.mean(family_hits)),
        f"{prefix}_chapter_acc": float(np.mean(chapter_hits)),
        f"{prefix}_same_group_acc": float(np.mean(group_hits)),
    }


def add_close_match_columns(df, true_col, pred_col, id_to_code=None, icd_to_group=None):
    out = df.copy()
    true_codes, pred_codes = [], []
    true_groups, pred_groups = [], []
    flags_rows, severities = [], []
    for _, row in out.iterrows():
        true_id = int(row[true_col])
        pred_id = int(row[pred_col])
        true_code = _lookup_list(id_to_code, true_id, row.get("true_icd_name", true_id))
        pred_code = _lookup_list(id_to_code, pred_id, row.get("predicted_icd_name", pred_id))
        true_group = _lookup_list(icd_to_group, true_id, None) if icd_to_group is not None else None
        pred_group = _lookup_list(icd_to_group, pred_id, None) if icd_to_group is not None else None
        flags = close_match_flags(true_code, pred_code, true_group, pred_group)
        true_codes.append(normalize_icd_code(true_code))
        pred_codes.append(normalize_icd_code(pred_code))
        true_groups.append(true_group)
        pred_groups.append(pred_group)
        flags_rows.append(flags)
        severities.append(error_severity(true_code, pred_code, true_group, pred_group))

    out["true_icd_code3"] = true_codes
    out["predicted_icd_code3"] = pred_codes
    out["true_group_from_icd"] = true_groups
    out["predicted_group_from_icd"] = pred_groups
    for key in ("exact_match", "same_icd_family2", "same_icd_chapter", "same_disease_group"):
        out[key] = [row[key] for row in flags_rows]
    out["error_severity"] = severities
    return out


def build_icd_soft_target_matrix(
    id_to_code,
    icd_to_group=None,
    exact_mass=0.75,
    family_mass=0.15,
    chapter_mass=0.05,
    group_mass=0.05,
):
    codes = [normalize_icd_code(_lookup_list(id_to_code, i, str(i))) for i in range(len(id_to_code))]
    n = len(codes)
    matrix = np.zeros((n, n), dtype=np.float32)
    masses = [
        ("family", max(0.0, float(family_mass))),
        ("chapter", max(0.0, float(chapter_mass))),
        ("group", max(0.0, float(group_mass))),
    ]
    exact_mass = max(0.0, float(exact_mass))

    for i, code in enumerate(codes):
        matrix[i, i] = exact_mass
        used = {i}
        fallback = 0.0
        for tier, mass in masses:
            if mass <= 0:
                continue
            candidates = []
            for j, other in enumerate(codes):
                if j in used:
                    continue
                if tier == "family":
                    match = code and icd_family2(code) == icd_family2(other)
                elif tier == "chapter":
                    match = code and icd_chapter(code) == icd_chapter(other)
                else:
                    match = (
                        icd_to_group is not None
                        and _lookup_list(icd_to_group, i, None) is not None
                        and _lookup_list(icd_to_group, i, None) == _lookup_list(icd_to_group, j, None)
                    )
                if match:
                    candidates.append(j)
            if candidates:
                share = mass / len(candidates)
                for j in candidates:
                    matrix[i, j] += share
                used.update(candidates)
            else:
                fallback += mass
        matrix[i, i] += fallback
        row_sum = matrix[i].sum()
        if row_sum <= 0:
            matrix[i, i] = 1.0
        else:
            matrix[i] /= row_sum
    return matrix


def infer_id_to_icd_code(metadata_df, icd_label_col="label_icd", code_col="label_icd_text", num_classes=None):
    if num_classes is None:
        labeled = metadata_df[metadata_df[icd_label_col].astype(int) >= 0]
        num_classes = int(labeled[icd_label_col].astype(int).max()) + 1 if len(labeled) else 0
    out = []
    for icd_id in range(int(num_classes)):
        subset = metadata_df[metadata_df[icd_label_col].astype(int) == icd_id]
        if code_col in subset.columns and len(subset) > 0:
            counts = Counter(normalize_icd_code(v) for v in subset[code_col].dropna().tolist())
            out.append(counts.most_common(1)[0][0] if counts else str(icd_id))
        else:
            out.append(str(icd_id))
    return out


def prefix_collapse_audit(metadata_df, icd_label_col="label_icd", code_col="label_icd_text", raw_col="raw_icd"):
    if code_col not in metadata_df.columns:
        return pd.DataFrame()
    rows = []
    cols = [icd_label_col, code_col]
    if raw_col in metadata_df.columns:
        cols.append(raw_col)
    tmp = metadata_df[cols].copy()
    tmp["icd_code3"] = tmp[code_col].map(normalize_icd_code)
    tmp["raw_icd_clean"] = tmp[raw_col].fillna("").astype(str).str.strip() if raw_col in tmp.columns else ""
    grouped = (
        tmp.groupby(["icd_code3", icd_label_col, "raw_icd_clean"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["icd_code3", "count"], ascending=[True, False])
    )
    totals = tmp.groupby("icd_code3").size().to_dict()
    unique_raw = tmp.groupby("icd_code3")["raw_icd_clean"].nunique(dropna=True).to_dict()
    for _, row in grouped.iterrows():
        rows.append({
            "icd_code3": row["icd_code3"],
            "label_icd": row[icd_label_col],
            "raw_icd": row["raw_icd_clean"],
            "count": int(row["count"]),
            "prefix_total_count": int(totals.get(row["icd_code3"], 0)),
            "unique_raw_values_for_prefix": int(unique_raw.get(row["icd_code3"], 0)),
        })
    return pd.DataFrame(rows)
