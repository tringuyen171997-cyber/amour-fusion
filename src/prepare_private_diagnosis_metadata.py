#!/usr/bin/env python3
"""Build multitask metadata using final diagnosis text instead of unreliable ICD.

Main label source:
    TongKetBenhAn_ChanDoanXacDinh

The script creates metadata compatible with the existing multitask code by
keeping the fine-grained diagnosis label in the current `label_icd` columns.
That avoids changing the model code: the "icd head" becomes the normalized
diagnosis head for this experiment.
"""

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split


DEFAULT_XLSX = (
    "data/private/"
    "patients_export_u-xuong-viem-nhiem-chan-thuong-thoai-hoa-chuyen-hoa_"
    "2026-07-09T13-26-40.xlsx"
)

IDENTITY_COLUMNS = ["Mã ca khám", "Mã bệnh nhân", "Mã hồ sơ"]
PATIENT_ID_COLUMN = "Mã bệnh nhân"
IMAGE_CODE_COLUMN = "Mã hình ảnh"
GROUP_COLUMN = "Nhóm bệnh"
DIAGNOSIS_COLUMN = "TongKetBenhAn_ChanDoanXacDinh"
FALLBACK_DIAGNOSIS_COLUMN = "TongKetBenhAn_TomTatKetQuaXetNghiem"
PARACLINICAL_COLUMN = "KhamXet_TomTatCanLamSang"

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

ADMISSION_DIAGNOSIS_COLUMNS = [
    "KhamXet_ChanDoanVaoVien",
    "ChanDoanKhiVaoKhoaDieuTri_BenhChinh",
]

SECTION_TITLES = {
    "LyDoVaoVien_BenhAN": "Lý do vào viện",
    "QuaTrinhBenhLi": "Quá trình bệnh lý",
    "TienSuBenh_BanThan_LucVaoVien": "Tiền sử bản thân",
    "KhamXet_CacBoPhan": "Khám các bộ phận",
    "KhamBenh_ToanThan": "Khám toàn thân",
    "CacCoQuan_CoXuongKhop": "Cơ xương khớp",
    "KhamXet_ChanDoanVaoVien": "Chẩn đoán vào viện",
    "ChanDoanKhiVaoKhoaDieuTri_BenhChinh": "Chẩn đoán khi vào khoa",
    PARACLINICAL_COLUMN: "Tóm tắt cận lâm sàng",
}

NHOM_BENH_ORDER = [
    "Chấn thương",
    "Thoái hóa",
    "Viêm nhiễm",
    "U xương",
    "Chuyển hóa",
]

ABBREVIATIONS = {
    r"\bbt\b": "bình thường",
    r"\bxq\b": "x quang",
    r"\bxquang\b": "x quang",
    r"\bcs\b": "cột sống",
    r"\bth\b": "thoái hóa",
    r"\btvdd\b": "thoát vị đĩa đệm",
    r"\btvđđ\b": "thoát vị đĩa đệm",
    r"\bgx\b": "gãy xương",
    r"\bpt\b": "phẫu thuật",
    r"\bkhx\b": "kết hợp xương",
    r"\bthoai hoa\b": "thoái hóa",
    r"\bdcct\b": "dây chằng chéo trước",
    r"\bdccs\b": "dây chằng chéo sau",
    r"\bdc\b": "dây chằng",
    r"\bcstl\b": "cột sống thắt lưng",
    r"\bcsc\b": "cột sống cổ",
    r"\bthkg\b": "thoái hóa khớp gối",
    r"\bthcs\b": "thoái hóa cột sống",
    r"\bnstt\b": "nội soi tái tạo",
    r"\bkg\b": "không",
    r"\blc\b": "lồi cầu",
    r"\blcn\b": "lồi cầu ngoài",
    r"\bmontezzia\b": "monteggia",
    r"\bmonterggia\b": "monteggia",
    r"\bddxq\b": "đầu dưới xương quay",
    r"\bdd\s*xq\b": "đầu dưới xương quay",
    r"\bdtxct\b": "đầu trên xương cánh tay",
    r"\bdtxc\b": "đầu trên xương cánh tay",
    r"\bcc\b": "cẳng chân",
    r"\bx\s+ban\b": "xương bàn",
    r"\bx\s+ban\s+tay\b": "xương bàn tay",
    r"\bx\s+ban\s+chan\b": "xương bàn chân",
}

SIDE_PATTERNS = [
    ("hai bên", r"\b(2 ben|hai ben|hai tay|hai chan|hai goi|hai vai)\b"),
    ("trái", r"\b(trai|t)\b"),
    ("phải", r"\b(phai|p)\b"),
]

STATUS_PATTERNS = [
    ("đã mổ", r"\b(da mo|sau mo|hau phau|sau phau thuat|da phau thuat)\b"),
    ("tái khám", r"\b(tai kham|theo doi|hen tai kham)\b"),
    ("cũ", r"\b(cu|di chung)\b"),
]

POSITION_PATTERNS = [
    r"1/3\s*(tren|giua|duoi)",
    r"(dau tren|dau duoi|than|co|chom|mau chuyen|lien mau chuyen|mam chay|mat ca|mom khuyu)",
    r"\b(l[1-5]|s[1-5]|c[1-7]|t[1-9]|t1[0-2])(?:\s*[-/]\s*(l[1-5]|s[1-5]|c[1-7]|t[1-9]|t1[0-2]))?\b",
    r"xuong suon\s*(so)?\s*[\divx,\-\s]+",
    r"do\s*(i|ii|iii|iv|v|1|2|3|4|5)",
]

DISEASE_PATTERNS = [
    # Rare fracture eponyms are folded into trainable anatomical labels.
    ("gãy cẳng tay", [r"gay.*monteggia", r"monteggia", r"montezzia", r"gay.*galeazzi", r"galeazzi"]),
    ("gãy bàn chân", [r"gay.*lisfranc", r"lisfranc"]),
    ("gãy bàn tay", [r"gay.*bennett", r"gay.*bennet", r"bennett", r"bennet"]),
    ("gãy cổ chân", [r"gay.*tillaux", r"tillaux"]),
    ("gãy xương bệnh lý", [r"gay.*xuong benh ly", r"gay benh ly"]),
    ("gãy đầu trên xương cánh tay", [r"gay.*dau tren xuong canh tay", r"gay.*dtxct", r"gay.*dtxc"]),
    ("gãy đầu dưới xương quay", [r"gay.*dau duoi xuong quay", r"gay.*ddxq", r"gay.*dd xq", r"gay.*barton", r"barton"]),
    ("gãy xương thuyền", [r"gay.*xuong thuyen", r"gay.*xuong ghe", r"khop gia.*xuong thuyen", r"xuong thuyen", r"xuong ghe"]),
    ("gãy xương ức", [r"gay.*xuong uc", r"xuong uc"]),
    ("gãy đốt sống ngực", [r"gay.*(dot song nguc|ds n|nguc\s*\d+|n\d+|d\d+)", r"gay.*lun.*(nguc\s*\d+|n\d+|d\d+)", r"gay.*xep.*(nguc\s*\d+|n\d+|d\d+)"]),
    ("gãy xương chậu", [r"gay.*(o coi|u ngoi|nganh ngoi|thanh truoc o coi|xuong chau|khung chau)"]),
    ("gãy xương cụt", [r"gay.*xuong cut", r"gay.*xuong cung", r"gay.*cung cut", r"gay.*dot song s\d+"]),
    ("gãy lồi cầu xương cánh tay", [r"gay.*loi cau", r"gay.*rong roc", r"gay.*chom con", r"gay.*mom vet", r"gay.*tren 2 loi cau", r"gay.*mau dong lon"]),
    ("gãy xương cánh tay", [r"gay tay", r"gay.*co phau thuat.*tay", r"gay.*1/3 giua tren tay", r"gay.*1\s*3 giua tren tay"]),
    ("viêm đa khớp", [r"viem.*da khop", r"viem.*nhieu khop"]),
    ("viêm xương tủy", [r"viem.*xuong tuy", r"viem.*tuy xuong"]),
    ("viêm xương", [r"viem.*xuong"]),
    ("viêm cân gan chân", [r"viem.*can gan chan", r"viem.*can gan", r"viem.*gan got", r"viem.*achilles", r"viem.*achille"]),
    ("viêm lồi cầu ngoài khuỷu tay", [r"viem.*loi cau", r"viem.*mom tren loi cau", r"tennis elbow"]),
    ("viêm bao gân", [r"viem.*bao gan", r"viem.*mang hoat dich", r"viem.*gan gap", r"viem.*gan duoi", r"viem.*gan dang"]),
    ("viêm gân chóp xoay", [r"viem.*chop xoay", r"viem.*gan.*tren gai", r"viem.*gan.*duoi gai"]),
    ("đau cột sống cổ", [r"dau co", r"dau vung co", r"dau co gay", r"dau co lan tay", r"dau.*day chang gay", r"dau.*cang.*co.*co gay", r"cang.*day chang gay", r"cang co.*co gay"]),
    ("đau tay", [r"dau tay", r"sung dau.*tay"]),
    ("đau chân", [r"dau chan", r"sung dau.*chan"]),
    ("đau đa khớp", [r"dau da khop", r"dau nhieu khop"]),
    ("gãy", [r"\bgay\b", r"\bnut\b", r"khong lanh xuong", r"khop gia", r"cal lech"]),
    ("trật khớp", [r"\btrat\b", r"\bsai khop\b"]),
    ("đứt dây chằng chéo trước", [r"dut.*day chang cheo truoc", r"day chang cheo truoc.*dut", r"bong.*day chang cheo truoc", r"bong.*dcct", r"\bdcct\b"]),
    ("đứt dây chằng chéo sau", [r"dut.*day chang cheo sau", r"day chang cheo sau.*dut", r"bong.*day chang cheo sau", r"bong.*dccs", r"\bdccs\b"]),
    ("rách sụn chêm", [r"rach.*sun chem", r"sun chem.*rach"]),
    ("đứt gân", [r"dut.*gan", r"gan.*dut", r"rach.*gan"]),
    ("chấn thương phần mềm", [r"chan thuong phan mem", r"\bchan thuong\b", r"ton thuong nong", r"ton thuong phan mem", r"\bvet thuong\b", r"\brach\b", r"\bdap\b", r"xay xat", r"mat da", r"bong gan", r"cang co"]),
    ("thoái hóa", [r"thoai hoa", r"thoai hoa", r"\bth\b"]),
    ("thoát vị đĩa đệm", [r"thoat vi dia dem", r"tvđđ", r"tvdd"]),
    ("đau thần kinh tọa", [r"than kinh toa", r"than kinh toa"]),
    ("đau", [r"\bdau\b"]),
    ("gout", [r"\bgout\b", r"\bgut\b"]),
    ("loãng xương", [r"loang xuong"]),
    ("viêm", [r"\bviem\b", r"nhiem trung", r"ap xe", r"\blao\b"]),
    ("u", [r"\bu\b", r"buou", r"sarcoma", r"sarcom", r"carcinoma", r"loan san", r"boc xuong phong mau"]),
    ("nang", [r"\bnang\b", r"boc hoat dich"]),
    ("biến dạng", [r"ban chan bet", r"veo", r"co rut", r"cung khop", r"di chung"]),
    ("hoại tử", [r"hoai tu"]),
    ("đứt dây chằng", [r"dut.*day chang", r"day chang.*dut"]),
]

ANATOMY_PATTERNS = [
    ("cột sống thắt lưng", [r"that lung", r"\blung\b", r"\btl\d*\b", r"\bl[1-5]\b", r"l[1-5]\s*[-/]\s*[ls][1-5]"]),
    ("cột sống ngực", [r"dot song nguc", r"nguc\s*\d+", r"\bds n\d+", r"\bn\d+\b", r"\bd\d+\b"]),
    ("cột sống cổ", [r"cot song co", r"\bc[1-7]\b"]),
    ("cột sống", [r"cot song", r"\bcs\b"]),
    ("xương sườn", [r"xuong suon", r"xuong xuon", r"\bsuon\b", r"\bxuon\b"]),
    ("xương đòn", [r"xuong don", r"\bdon\b"]),
    ("xương bả vai", [r"ba vai", r"xuong vai"]),
    ("cẳng tay", [r"cang tay", r"2 xuong cang tay", r"2 xuong tay", r"dau duoi 2 xuong tay"]),
    ("xương cánh tay", [r"canh tay"]),
    ("lồi cầu xương cánh tay", [r"loi cau", r"tren 2 loi cau", r"rong roc", r"chom con", r"mom vet", r"mau dong lon"]),
    ("mỏm khuỷu", [r"mom khuyu"]),
    ("xương quay", [r"xuong quay", r"xuong qua", r"dau duoi xuong quay", r"\bddxq\b", r"\bquay\b"]),
    ("xương trụ", [r"xuong tru", r"\btru\b"]),
    ("cổ tay", [r"co tay"]),
    ("bàn tay", [r"ban tay", r"ngon tay", r"dot ban(?!.*chan)", r"dot gan ngon(?!.*chan)", r"dot xa ngon(?!.*chan)", r"dot ngon(?!.*chan)", r"xuong ban(?!.*chan)", r"xuong moc", r"ngon.*tay", r"ngon\s*[ivx0-9]+(?!.*chan)", r"bennet", r"barton"]),
    ("khuỷu tay", [r"khuyu", r"khuyu tay"]),
    ("khớp vai", [r"\bvai\b"]),
    ("khớp háng", [r"\bhang\b"]),
    ("xương chậu", [r"chau", r"mu", r"cung cut", r"o coi", r"u ngoi", r"nganh ngoi", r"thanh truoc o coi"]),
    ("xương đùi", [r"xuong dui", r"\bdui\b", r"mau chuyen"]),
    ("xương bánh chè", [r"banh che"]),
    ("khớp gối", [r"\bgoi\b", r"mam chay", r"day chang cheo"]),
    ("cẳng chân", [r"cang chan", r"2 xuong cang chan", r"2 xuong cang", r"2 xuong c c", r"2 xuong chan", r"2 chan"]),
    ("xương chày", [r"xuong chay", r"\bchay\b", r"mam chay", r"chan tray"]),
    ("xương mác", [r"xuong mac", r"\bmac\b"]),
    ("cổ chân", [r"co chan", r"mat ca", r"mat chan", r"weber", r"tillaux"]),
    ("bàn chân", [r"ban chan", r"ngon chan", r"xuong got", r"got", r"xuong sen", r"xuong chem", r"dot ban.*chan", r"xuong ban.*chan", r"ngon.*chan"]),
    ("xương cụt", [r"xuong cut", r"xuong cung", r"cung cut"]),
]

REMOVE_NOISE_PATTERNS = [
    r"\b(kin|ho|nat|nhieu manh|di lech it|di lech|phu ne|sung dau|han che van dong)\b",
    r"\b(da mo|sau mo|hau phau|sau phau thuat|da phau thuat|tai kham|theo doi|noi soi|tai tao|ket hop xuong|khx)\b",
    r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b",
    r"\b(\d+\s*(ngày|tuần|tháng|năm))\b",
    r"\b(benh nhan|bn|vao vien|nhap vien|kham)\b",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xlsx", default=DEFAULT_XLSX)
    parser.add_argument("--output_prefix", default="data/private/diagnosis")
    parser.add_argument("--images_dir", default="data/private/imgs")
    parser.add_argument("--note_variant", choices=["no_paraclinical", "with_paraclinical", "masked_paraclinical"],
                        default="no_paraclinical")
    parser.add_argument("--include_admission_diagnosis", action="store_true",
                        help="Include admission/department diagnosis fields in clinical_note. Default excludes them to reduce label leakage.")
    parser.add_argument("--min_label_count", type=int, default=30)
    parser.add_argument("--merge_similarity", type=float, default=0.86)
    parser.add_argument("--fallback_diagnosis_col", default=FALLBACK_DIAGNOSIS_COLUMN)
    parser.add_argument("--merge_method", choices=["vietnamese_model", "char"], default="vietnamese_model")
    parser.add_argument("--text_model_id", default="demdecuong/vihealthbert-base-syllable")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--merge_batch_size", type=int, default=64)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--rare_label_policy", choices=["ignore", "keep"], default="ignore")
    parser.add_argument("--val_frac", type=float, default=0.1)
    parser.add_argument("--test_frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=3407)
    return parser.parse_args()


def clean_text(value):
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFC", str(value)).strip()
    text = re.sub(r"\s+", " ", text)
    return "" if text.lower() in {"", "nan", "none", "."} else text


def strip_accents(text):
    text = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")



def is_normal_or_uninformative(raw):
    text = clean_text(raw)
    if not text:
        return True
    key = normalize_for_match_light(text)
    compact = key.replace(" ", "")
    normal_exact = {
        "bt", "b t", "b/t", "binh thuong", "thuong", "t", "b",
        "xq", "xquang", "x quang", "x-quang", "x quang binh thuong",
    }
    if key in normal_exact or compact in {"bt", "xq", "xquang", "xquangbinhthuong"}:
        return True
    if re.fullmatch(r"(xq|x quang|xquang|x-quang)?\s*(binh thuong|bt|chua phat hien bat thuong|chua ghi nhan bat thuong|chua ghi nhan bat thuong|khong ghi nhan bat thuong|khong thay bat thuong|khong phat hien bat thuong)\s*", key):
        return True
    negative_patterns = [
        r"(chua|khong)\s+(ghi\s+nhan|thay|phat\s+hien|co)\s+.*gay",
        r"khong\s+.*gay",
        r"khong\s+(gay|thay gay|co gay|phat hien gay)",
        r"chua\s+(ghi\s+nhan|ghi\s+nhan|phat\s+hien)\s+gay",
        r"chua\s+phat\s+hien\s+bat\s+thuong",
        r"chua\s+ghi\s+nhan\s+bat\s+thuong",
        r"chua\s+ghi\s+nhan\s+bat\s+thuong",
        r"khong\s+ghi\s+nhan\s+bat\s+thuong",
        r"khong\s+thay\s+bat\s+thuong",
        r"khong\s+phat\s+hien\s+bat\s+thuong",
    ]
    disease_patterns = [
        r"thoai hoa", r"\bviem\b", r"\bu\b", r"buou", r"gout", r"gut",
        r"\btrat\b", r"\bdut\b", r"\brach\b", r"ton thuong", r"bong gan",
        r"day chang", r"\bgan\b", r"sun chem", r"hoai tu", r"loang xuong",
    ]
    has_negative = any(re.search(p, key) for p in negative_patterns)
    has_positive = any(re.search(p, key) for p in disease_patterns)
    # Negative imaging statements should not become a disease label even when the
    # sentence contains the word "gãy".
    if has_negative:
        return True
    only_modality = re.sub(r"\b(xq|x quang|xquang|phim|hinh anh|ket qua|vung|khop|xuong|goi|hang|vai|co chan|co tay|ban tay|ban chan|trai|phai|hai ben)\b", " ", key)
    only_modality = re.sub(r"\s+", " ", only_modality).strip(" :;,.+-")
    return only_modality == ""


def normalize_for_match_light(text):
    text = clean_text(text).lower().replace("đ", "d")
    text = strip_accents(text)
    text = re.sub(r"[;|/:,]+", " ", text)
    text = re.sub(r"[^a-z0-9\s./-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    for pattern, repl in ABBREVIATIONS.items():
        repl_norm = strip_accents(repl.lower().replace("đ", "d"))
        text = re.sub(pattern, repl_norm, text, flags=re.IGNORECASE)
    text = text.replace("đ", "d")
    text = strip_accents(text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_for_match(text):
    return normalize_for_match_light(text)


def pretty_vi_label(text):
    replacements = {
        "gay": "gãy",
        "thoai hoa": "thoái hóa",
        "thoat vi dia dem": "thoát vị đĩa đệm",
        "viem": "viêm",
        "buou": "bướu",
        "dai bao": "đại bào",
        "tao xuong": "tạo xương",
        "sun": "sụn",
        "boc": "bọc",
        "nang": "nang",
        "hoat dich": "hoạt dịch",
        "phan mem": "phần mềm",
        "loi cu": "lồi củ",
        "mach mau": "mạch máu",
        "loang xuong": "loãng xương",
        "cot song": "cột sống",
        "that lung": "thắt lưng",
        "xuong": "xương",
        "khop": "khớp",
        "khuu": "khuỷu",
        "dau tren": "đầu trên",
        "dau duoi": "đầu dưới",
        "duoi": "dưới",
        "tren": "trên",
        "ban chan": "bàn chân",
        "ban tay": "bàn tay",
        "co tay": "cổ tay",
        "co chan": "cổ chân",
        "loang xuong": "loãng xương",
        "hoai tu": "hoại tử",
        "dut day chang": "đứt dây chằng",
        "bien dang": "biến dạng",

        "goi": "gối",
        "trai": "trái",
        "phai": "phải",
        "hai ben": "hai bên",
        "dau lung": "đau lưng",
        "than kinh toa": "thần kinh tọa",
        "canh tay": "cánh tay",
        "cang tay": "cẳng tay",
        "cang chan": "cẳng chân",
        "lung": "lưng",
        "xuong quay": "xương quay",
        "xuong tru": "xương trụ",
        "xuong chay": "xương chày",
        "xuong mac": "xương mác",
        "xuong dui": "xương đùi",
        "mom khuyu": "mỏm khuỷu",
    }
    out = text
    for src, dst in sorted(replacements.items(), key=lambda x: -len(x[0])):
        out = re.sub(rf"\b{re.escape(src)}\b", dst, out)
    return out


def first_match(text, pattern_groups):
    for label, patterns in pattern_groups:
        for pattern in patterns:
            if re.search(pattern, text):
                return pretty_vi_label(label)
    return ""


def collect_matches(text, named_patterns):
    hits = []
    for name, pattern in named_patterns:
        if re.search(pattern, text):
            hits.append(name)
    return "; ".join(dict.fromkeys(hits))


def extract_positions(text):
    hits = []
    for pattern in POSITION_PATTERNS:
        for match in re.finditer(pattern, text):
            hits.append(pretty_vi_label(match.group(0).strip()))
    return "; ".join(dict.fromkeys(hits))


def extract_side(text):
    hits = []
    for name, pattern in SIDE_PATTERNS:
        if re.search(pattern, text):
            hits.append(name)
    return "; ".join(dict.fromkeys(hits))


def extract_status(text):
    hits = []
    for name, pattern in STATUS_PATTERNS:
        if re.search(pattern, text):
            hits.append(name)
    return "; ".join(dict.fromkeys(hits))


PROTECTED_FINE_LABELS = {
    "gout",
    "loãng xương",
    "u xương",
    "sarcoma xương",
    "bướu đại bào xương",
    "u sụn xương",
    "bọc xương",
    "nang hoạt dịch",
    "bướu phần mềm",
    "u di căn xương",
}


def protected_fine_label(label):
    return label in PROTECTED_FINE_LABELS


def group_aware_disease(norm, group_norm):
    if group_norm == "chuyen hoa":
        if re.search(r"(gout|gut|tophi|axit uric|acid uric|a\.u)", norm):
            return "gout"
        if "loang xuong" in norm:
            return "loãng xương"
    if group_norm == "u xuong":
        if re.search(r"\bk\b.*di can|ung thu.*di can|di can.*xuong|huy xuong.*\bk\b", norm):
            return "u di căn xương"
        if re.search(r"sarcom|sarcoma|\bsar\b", norm):
            return "sarcoma xương"
        if re.search(r"buou.*dai bao|dai bao.*xuong", norm):
            return "bướu đại bào xương"
        if re.search(r"(u|buou).*sun|sun.*(u|buou)|noi sun", norm):
            return "u sụn xương"
        if re.search(r"boc xuong|boc.*xuong phong mau|xuong phong mau", norm):
            return "bọc xương"
        if re.search(r"(nang|boc|ken nang).*hoat dich|hoat dich", norm):
            return "nang hoạt dịch"
        if re.search(r"mach mau|vo bao than kinh|soi than kinh|buou co|u phan mem|mo biet hoa|sarcoma mo|sarcom mo|boc thuong bi|mang gan|choan cho", norm):
            return "bướu phần mềm"
        if re.search(r"\bu\b|buou|boc xuong|loan san", norm):
            return "u xương"
    return ""


def normalize_diagnosis(raw, group_text=""):
    norm = normalize_for_match(raw)
    if not norm:
        return {
            "diagnosis_raw": clean_text(raw),
            "diagnosis_normalized": "",
            "diagnosis_canonical": "",
            "disease_type": "",
            "anatomy_region": "",
            "specific_site": "",
            "side": "",
            "position": "",
            "status": "",
        }

    group_norm = normalize_for_match(group_text)
    if group_norm in {"u xuong", "chuyen hoa"}:
        disease = group_aware_disease(norm, group_norm)
    else:
        disease = first_match(norm, DISEASE_PATTERNS)
    anatomy = first_match(norm, ANATOMY_PATTERNS)
    if not disease and "chan thuong" in norm and group_norm == "chan thuong":
        disease = "chấn thương phần mềm"
    if not disease and group_norm == "viem nhiem" and any(x in norm for x in ["ap xe", "lao", "nhiem trung"]):
        disease = "viêm"
    if not disease and group_norm == "u xuong" and any(x in norm for x in ["sarcom", "buou", "boc xuong", "loan san"]):
        disease = "u"
    side = extract_side(norm)
    status = extract_status(norm)
    position = extract_positions(norm)

    simplified = norm
    for pattern in REMOVE_NOISE_PATTERNS:
        simplified = re.sub(pattern, " ", simplified)
    for _, pattern in SIDE_PATTERNS:
        simplified = re.sub(pattern, " ", simplified)
    simplified = re.sub(r"\s+", " ", simplified).strip()

    if disease and anatomy:
        disease_key = normalize_for_match(disease)
        anatomy_key = normalize_for_match(anatomy)
        specific_disease = any(term in disease_key for term in [
            "monteggia", "galeazzi", "xuong thuyen", "dot song", "xuong cut",
            "loi cau", "can gan chan", "bao gan", "chop xoay", "cot song co",
            "monteggia", "galeazzi", "lisfranc", "xuong uc", "da khop", "xuong tuy",
            "dau tay", "dau chan", "dau da khop",
            "gout", "loang xuong", "u xuong", "sarcoma", "buou", "u sun", "boc xuong", "nang hoat dich", "u di can",
        ])
        canonical = disease if specific_disease or anatomy_key in disease_key else f"{disease} {anatomy}"
    elif disease:
        canonical = disease
    elif anatomy:
        canonical = ""
    else:
        canonical = simplified[:120]

    canonical = pretty_vi_label(re.sub(r"\s+", " ", canonical).strip())
    canonical_key = normalize_for_match(canonical)
    raw_key = normalize_for_match(raw)
    # Broad pain is not a stable disease label for this task. Keep specific pain
    # labels above, but ignore generic pain/symptom-only rows.
    if canonical_key == "dau":
        canonical = ""
    # If both model label and doctor diagnosis contain only the broad word,
    # ignore instead of training a noisy generic disease class.
    if canonical_key in {"gay", "viem"} and raw_key in {canonical_key, "x quang " + canonical_key, "xquang " + canonical_key}:
        canonical = ""
    return {
        "diagnosis_raw": clean_text(raw),
        "diagnosis_normalized": pretty_vi_label(simplified),
        "diagnosis_canonical": canonical,
        "disease_type": disease,
        "anatomy_region": anatomy,
        "specific_site": anatomy,
        "side": side,
        "position": position,
        "status": status,
    }


def make_hadm_id(row):
    parts = []
    for col in IDENTITY_COLUMNS:
        value = clean_text(row[col])
        if value.endswith(".0"):
            try:
                value = str(int(float(value)))
            except ValueError:
                pass
        parts.append(value.replace("/", "_").replace("\\", "_"))
    return "_".join(parts)


def make_image_paths(row, images_dir):
    codes = [x.strip() for x in clean_text(row.get(IMAGE_CODE_COLUMN, "")).split(",") if x.strip()]
    paths = []
    for code in codes:
        filename = f"{make_hadm_id(row)}_{code}.jpg"
        local_path = Path(images_dir) / filename
        paths.append(str(Path("imgs") / filename) if local_path.exists() else filename)
    return paths


def mask_diagnosis_keywords(text, diagnosis_info):
    out = clean_text(text)
    if not out:
        return ""
    phrases = [
        diagnosis_info.get("diagnosis_canonical", ""),
        diagnosis_info.get("disease_type", ""),
        diagnosis_info.get("anatomy_region", ""),
        diagnosis_info.get("specific_site", ""),
    ]
    generic = [
        "gãy", "thoái hóa", "thoái hoá", "thoát vị đĩa đệm", "viêm", "gout", "gút",
        "loãng xương", "u xương", "trật", "đứt dây chằng", "hoại tử",
    ]
    phrases.extend(generic)
    for phrase in sorted({p for p in phrases if p}, key=len, reverse=True):
        pattern = re.escape(phrase)
        out = re.sub(pattern, "[MASK_DIAG]", out, flags=re.IGNORECASE)
        ascii_phrase = strip_accents(phrase.lower()).replace("đ", "d")
        if ascii_phrase != phrase:
            out = re.sub(re.escape(ascii_phrase), "[MASK_DIAG]", out, flags=re.IGNORECASE)
    out = re.sub(r"(\[MASK_DIAG\]\s*){2,}", "[MASK_DIAG] ", out)
    return out.strip()


def make_clinical_note(row, variant, diagnosis_info, include_admission_diagnosis=False):
    columns = PATIENT_REPORTED_COLUMNS + DOCTOR_EXAM_COLUMNS
    if include_admission_diagnosis:
        columns = columns + ADMISSION_DIAGNOSIS_COLUMNS
    lines = []
    for col in columns:
        text = clean_text(row.get(col, ""))
        if text:
            lines.append(f"{SECTION_TITLES[col]}: {text}")
    para = clean_text(row.get(PARACLINICAL_COLUMN, ""))
    if variant == "with_paraclinical" and para:
        lines.append(f"{SECTION_TITLES[PARACLINICAL_COLUMN]}: {para}")
    elif variant == "masked_paraclinical" and para:
        lines.append(f"{SECTION_TITLES[PARACLINICAL_COLUMN]}: {mask_diagnosis_keywords(para, diagnosis_info)}")
    return "\n".join(lines)


def build_group_map(labels):
    ordered = [x for x in NHOM_BENH_ORDER if x in set(labels)]
    ordered += sorted(set(labels) - set(ordered))
    return {label: idx for idx, label in enumerate(ordered)}



def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def mean_pool(outputs, attention_mask):
    hidden = outputs.last_hidden_state
    mask = attention_mask.unsqueeze(-1).bool()
    hidden = hidden.masked_fill(~mask, 0.0)
    denom = mask.sum(dim=1).clamp(min=1)
    return hidden.sum(dim=1) / denom


def encode_texts(texts, tokenizer, model, device, max_length, batch_size):
    vectors = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = model(**inputs)
            pooled = mean_pool(outputs, inputs["attention_mask"])
            pooled = torch.nn.functional.normalize(pooled, dim=-1)
        vectors.append(pooled.detach().cpu().float().numpy())
    return np.vstack(vectors) if vectors else np.zeros((0, 1), dtype=np.float32)


def compatible_labels(a, b):
    a_disease = a.split()[0] if a else ""
    b_disease = b.split()[0] if b else ""
    trauma_terms = ["gãy", "trật", "chấn", "đứt", "rách"]
    if any(a.startswith(t) for t in trauma_terms) != any(b.startswith(t) for t in trauma_terms):
        return False
    if a_disease and b_disease and a_disease != b_disease:
        close = {"đứt": {"rách", "chấn"}, "rách": {"đứt", "chấn"}, "chấn": {"đứt", "rách"}}
        if b_disease not in close.get(a_disease, set()):
            return False
    return True


def merge_rare_labels_vietnamese_model(out, min_count, similarity_threshold, rare_policy, args):
    from transformers import AutoModel, AutoTokenizer

    counts = out["diagnosis_canonical"].value_counts()
    frequent = sorted(set(counts[counts >= min_count].index.tolist()) | {label for label in counts.index if protected_fine_label(label)})
    label_map_review = []
    mapping = {}
    if not frequent:
        out["diagnosis_final"] = ""
        return out, label_map_review

    labels = sorted(counts.index.tolist())
    device = get_device()
    print(f"Loading Vietnamese text model for label merge on {device}: {args.text_model_id}")
    tokenizer = AutoTokenizer.from_pretrained(args.text_model_id, trust_remote_code=args.trust_remote_code)
    model = AutoModel.from_pretrained(args.text_model_id, trust_remote_code=args.trust_remote_code).to(device)
    model.eval()
    frequent_vec = encode_texts([f"Chẩn đoán: {x}" for x in frequent], tokenizer, model, device, args.max_length, args.merge_batch_size)
    label_vec = encode_texts([f"Chẩn đoán: {x}" for x in labels], tokenizer, model, device, args.max_length, args.merge_batch_size)

    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))
    vectorizer.fit(frequent + labels)
    frequent_char = vectorizer.transform(frequent)
    label_char = vectorizer.transform(labels)

    for i, label in enumerate(labels):
        count = int(counts[label])
        if count >= min_count or protected_fine_label(label):
            mapping[label] = label
            label_map_review.append({
                "diagnosis_canonical": label,
                "diagnosis_final": label,
                "count": count,
                "mapping_type": "kept" if count >= min_count else "kept_protected",
                "similarity": 1.0,
            })
            continue
        embed_sims = label_vec[i] @ frequent_vec.T
        char_sims = cosine_similarity(label_char[i], frequent_char)[0]
        sims = 0.55 * embed_sims + 0.45 * char_sims
        order = np.argsort(-sims)
        best_idx = None
        for idx in order:
            if compatible_labels(label, frequent[int(idx)]):
                best_idx = int(idx)
                break
        if best_idx is None:
            best_idx = int(order[0])
        best_label = frequent[best_idx]
        best_sim = float(sims[best_idx])
        if best_sim >= similarity_threshold:
            mapping[label] = best_label
            map_type = "merged_by_vietnamese_model"
        elif rare_policy == "keep":
            mapping[label] = label
            map_type = "kept_rare"
        else:
            mapping[label] = ""
            map_type = "ignored_rare"
        label_map_review.append({
            "diagnosis_canonical": label,
            "diagnosis_final": mapping[label],
            "count": count,
            "mapping_type": map_type,
            "similarity": best_sim,
            "nearest_frequent_label": best_label,
        })
    out["diagnosis_final"] = out["diagnosis_canonical"].map(mapping).fillna("")
    return out, label_map_review


def merge_rare_labels(out, min_count, similarity_threshold, rare_policy):
    counts = out["diagnosis_canonical"].value_counts()
    frequent = sorted(set(counts[counts >= min_count].index.tolist()) | {label for label in counts.index if protected_fine_label(label)})
    label_map_review = []
    mapping = {}

    if not frequent:
        out["diagnosis_final"] = ""
        return out, label_map_review

    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))
    vectorizer.fit(frequent + sorted(counts.index.tolist()))
    frequent_vec = vectorizer.transform(frequent)

    for label, count in counts.items():
        if count >= min_count or protected_fine_label(label):
            mapping[label] = label
            label_map_review.append({
                "diagnosis_canonical": label,
                "diagnosis_final": label,
                "count": int(count),
                "mapping_type": "kept" if count >= min_count else "kept_protected",
                "similarity": 1.0,
            })
            continue
        vec = vectorizer.transform([label])
        sims = cosine_similarity(vec, frequent_vec)[0]
        best_idx = int(np.argmax(sims))
        best_label = frequent[best_idx]
        best_sim = float(sims[best_idx])
        if best_sim >= similarity_threshold:
            mapping[label] = best_label
            map_type = "merged_by_similarity"
        elif rare_policy == "keep":
            mapping[label] = label
            map_type = "kept_rare"
        else:
            mapping[label] = ""
            map_type = "ignored_rare"
        label_map_review.append({
            "diagnosis_canonical": label,
            "diagnosis_final": mapping[label],
            "count": int(count),
            "mapping_type": map_type,
            "similarity": best_sim,
            "nearest_frequent_label": best_label,
        })

    out["diagnosis_final"] = out["diagnosis_canonical"].map(mapping).fillna("")
    return out, label_map_review


def assign_splits(df, seed, val_frac, test_frac):
    group_labels = df.groupby(PATIENT_ID_COLUMN)["label_group"].agg(lambda x: x.value_counts().index[0])
    groups = group_labels.index.to_numpy()
    labels = group_labels.to_numpy()
    stratify = labels if pd.Series(labels).value_counts().min() >= 2 else None
    train_groups, temp_groups = train_test_split(
        groups,
        test_size=val_frac + test_frac,
        random_state=seed,
        stratify=stratify,
    )
    temp_labels = group_labels.loc[temp_groups].to_numpy()
    stratify_temp = temp_labels if pd.Series(temp_labels).value_counts().min() >= 2 else None
    test_share = test_frac / (val_frac + test_frac)
    val_groups, test_groups = train_test_split(
        temp_groups,
        test_size=test_share,
        random_state=seed + 1,
        stratify=stratify_temp,
    )
    split = pd.Series("train", index=df.index)
    split[df[PATIENT_ID_COLUMN].isin(val_groups)] = "val"
    split[df[PATIENT_ID_COLUMN].isin(test_groups)] = "test"
    return split


def main():
    args = parse_args()
    patients = pd.read_excel(args.xlsx, sheet_name="Patients", header=1)
    required = IDENTITY_COLUMNS + [PATIENT_ID_COLUMN, GROUP_COLUMN, DIAGNOSIS_COLUMN, args.fallback_diagnosis_col]
    missing = [col for col in required if col not in patients.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    group_to_id = build_group_map([clean_text(x) for x in patients[GROUP_COLUMN].dropna().tolist()])
    rows = []
    for _, row in patients.iterrows():
        group_text = clean_text(row.get(GROUP_COLUMN, ""))
        if not group_text or group_text not in group_to_id:
            continue
        primary_diag = clean_text(row.get(DIAGNOSIS_COLUMN, ""))
        fallback_diag = clean_text(row.get(args.fallback_diagnosis_col, ""))
        label_source_col = DIAGNOSIS_COLUMN if primary_diag else args.fallback_diagnosis_col
        label_source_text = primary_diag or fallback_diag
        if is_normal_or_uninformative(label_source_text):
            diag_info = {
                "diagnosis_raw": label_source_text,
                "diagnosis_normalized": normalize_for_match(label_source_text),
                "diagnosis_canonical": "",
                "disease_type": "",
                "anatomy_region": "",
                "specific_site": "",
                "side": "",
                "position": "",
                "status": "",
            }
        else:
            diag_info = normalize_diagnosis(label_source_text, group_text=group_text)
            # If the discharge diagnosis is only a broad fracture word, use the
            # fallback summary only when it gives a more specific fracture site.
            # This rescues rows such as "Gãy kín xương" with fallback
            # "Gãy đầu dưới xương quay..." without relying on the clinical note.
            if fallback_diag and normalize_for_match(diag_info.get("diagnosis_canonical", "")) == "gay":
                fallback_info = normalize_diagnosis(fallback_diag, group_text=group_text)
                fallback_key = normalize_for_match(fallback_info.get("diagnosis_canonical", ""))
                if fallback_key and fallback_key != "gay":
                    diag_info = fallback_info
                    label_source_col = f"{args.fallback_diagnosis_col} (broad-primary-refine)"
        diag_info["diagnosis_label_source_col"] = label_source_col if label_source_text else ""
        note = make_clinical_note(
            row,
            args.note_variant,
            diag_info,
            include_admission_diagnosis=args.include_admission_diagnosis,
        )
        if not note:
            continue
        rows.append({
            "HADM_ID": make_hadm_id(row),
            "clinical_note": note,
            "image_paths": json.dumps(make_image_paths(row, args.images_dir), ensure_ascii=False),
            "label_group": group_to_id[group_text],
            "label_group_text": group_text,
            "split_key_patient": clean_text(row.get(PATIENT_ID_COLUMN, "")),
            "raw_group": group_text,
            "raw_icd": clean_text(row.get("TongKetBenhAn_MaICD_Chinh", "")),
            "raw_paraclinical": clean_text(row.get(PARACLINICAL_COLUMN, "")),
            "fallback_diagnosis": fallback_diag,
            **diag_info,
        })

    out = pd.DataFrame(rows)
    if out.empty:
        raise ValueError("No usable rows after parsing Excel")

    # assign split before dropping rare diagnosis labels so all variants remain stable
    out[PATIENT_ID_COLUMN] = out["split_key_patient"]
    out["split"] = assign_splits(out, args.seed, args.val_frac, args.test_frac).values

    if args.merge_method == "vietnamese_model":
        out, mapping_review = merge_rare_labels_vietnamese_model(
            out,
            min_count=args.min_label_count,
            similarity_threshold=args.merge_similarity,
            rare_policy=args.rare_label_policy,
            args=args,
        )
    else:
        out, mapping_review = merge_rare_labels(
            out,
            min_count=args.min_label_count,
            similarity_threshold=args.merge_similarity,
            rare_policy=args.rare_label_policy,
        )

    diagnosis_labels = sorted([x for x in out["diagnosis_final"].dropna().unique().tolist() if x])
    diagnosis_to_id = {label: idx for idx, label in enumerate(diagnosis_labels)}
    out["label_icd"] = out["diagnosis_final"].map(diagnosis_to_id).fillna(-100).astype(int)
    out.loc[out["diagnosis_final"].eq(""), "label_icd"] = -100
    out["label_icd_text"] = out["diagnosis_final"]
    out["label_icd_description"] = out["diagnosis_final"]

    # Keep compatibility with existing multitask code: diagnosis lives in label_icd.
    final_cols = [
        "HADM_ID", "clinical_note", "image_paths",
        "label_group", "label_group_text",
        "label_icd", "label_icd_text", "label_icd_description",
        "split", "raw_group", "raw_icd",
        "diagnosis_raw", "fallback_diagnosis", "diagnosis_label_source_col",
        "diagnosis_normalized", "diagnosis_canonical", "diagnosis_final",
        "disease_type", "anatomy_region", "specific_site", "side", "position", "status",
        "raw_paraclinical",
    ]
    out = out[final_cols].sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = prefix.with_name(f"{prefix.name}_{args.note_variant}.csv")
    label_map_path = prefix.with_name(f"label_map_{prefix.name}_{args.note_variant}.json")
    dictionary_path = prefix.with_name(f"{prefix.name}_{args.note_variant}_dictionary_review.csv")
    summary_path = prefix.with_name(f"{prefix.name}_{args.note_variant}_summary.json")

    out.to_csv(metadata_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(mapping_review).sort_values(["mapping_type", "count"], ascending=[True, False]).to_csv(
        dictionary_path, index=False, encoding="utf-8-sig"
    )

    group_id_to_label = {idx: label for label, idx in group_to_id.items()}
    diag_id_to_label = {idx: label for label, idx in diagnosis_to_id.items()}
    label_map = {
        "group": {
            "label_source": "nhom_benh",
            "label_to_id": group_to_id,
            "id_to_label": group_id_to_label,
            "counts": out["label_group_text"].value_counts().to_dict(),
        },
        "icd": {
            "label_source": "normalized_final_diagnosis",
            "label_to_id": diagnosis_to_id,
            "id_to_label": diag_id_to_label,
            "counts": out[out["label_icd"] >= 0]["label_icd_text"].value_counts().to_dict(),
            "raw_column": DIAGNOSIS_COLUMN,
            "fallback_column": args.fallback_diagnosis_col,
            "normal_or_uninformative_policy": "label_icd=-100",
            "merge_method": args.merge_method,
            "text_model_id": args.text_model_id if args.merge_method == "vietnamese_model" else "",
            "note_variant": args.note_variant,
            "min_label_count": args.min_label_count,
            "merge_similarity": args.merge_similarity,
            "rare_label_policy": args.rare_label_policy,
            "include_admission_diagnosis": args.include_admission_diagnosis,
        },
        "rows": len(out),
        "group_num_classes": len(group_to_id),
        "icd_num_classes": len(diagnosis_to_id),
        "fine_label_name": "normalized_final_diagnosis",
        "diagnosis_label_note": "Stored in label_icd columns for compatibility with existing multitask model code.",
    }
    label_map_path.write_text(json.dumps(label_map, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "metadata_csv": str(metadata_path),
        "label_map": str(label_map_path),
        "dictionary_review": str(dictionary_path),
        "rows": int(len(out)),
        "diagnosis_labeled_rows": int((out["label_icd"] >= 0).sum()),
        "diagnosis_ignored_rows": int((out["label_icd"] < 0).sum()),
        "group_classes": len(group_to_id),
        "diagnosis_classes": len(diagnosis_to_id),
        "split_counts": out["split"].value_counts().to_dict(),
        "diagnosis_split_counts": out[out["label_icd"] >= 0]["split"].value_counts().to_dict(),
        "top_diagnosis_labels": out[out["label_icd"] >= 0]["label_icd_text"].value_counts().head(30).to_dict(),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved metadata: {metadata_path}")
    print(f"Saved label map: {label_map_path}")
    print(f"Saved dictionary review: {dictionary_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Rows: {len(out)}; diagnosis labeled: {(out['label_icd'] >= 0).sum()}; ignored: {(out['label_icd'] < 0).sum()}")
    print(f"Group classes: {len(group_to_id)}; diagnosis classes: {len(diagnosis_to_id)}")
    print("Split counts:", out["split"].value_counts().to_dict())
    print("Top labels:")
    print(out[out["label_icd"] >= 0]["label_icd_text"].value_counts().head(20).to_string())


if __name__ == "__main__":
    main()
