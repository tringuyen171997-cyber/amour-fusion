import os
import json
import glob
import pandas as pd
import numpy as np
import torch
import random
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

# --- CONFIGURATION PATHS ---
IMAGE_DIR = "/root/amour-fusion/data/BTXRD/images"
JSON_DIR  = "/root/amour-fusion/data/BTXRD/Annotations"
EXCEL_PATH = "/root/amour-fusion/data/BTXRD/dataset.xlsx"
OUTPUT_CSV = "/root/amour-fusion/data/BTXRD/processed_metadata.csv"

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

# ---------------------------------------------------------------------------
# SYMPTOM LIBRARY — written at the *symptom / physical-exam* level only.
# These descriptions intentionally never contain the disease name, technical
# Latin term, or any direct diagnostic label. Qwen will use them to construct
# realistic clinical history language that a triage nurse or intern would
# record BEFORE the radiologist has read the film.
# ---------------------------------------------------------------------------
SYMPTOM_PROFILES = {
    0: {  # simple bone cyst
        "pain": [
            "đau nhẹ thoáng qua",
            "khó chịu nhẹ tại vùng tổn thương",
            "đau âm ỉ mức độ nhẹ",
            "thỉnh thoảng đau khi vận động"
        ],
        "swelling": [
            "không ghi nhận sưng rõ",
            "sưng nhẹ khu trú",
            "không phát hiện khối bất thường bên ngoài"
        ],
        "function": [
            "vận động gần như bình thường",
            "hạn chế nhẹ khi hoạt động mạnh",
            "sinh hoạt hằng ngày ít bị ảnh hưởng"
        ]
    },

    2: {  # osteochondroma
        "pain": [
            "thường không đau",
            "khó chịu nhẹ khi vận động",
            "đau mức độ nhẹ sau hoạt động kéo dài"
        ],
        "swelling": [
            "sờ thấy vùng lồi cứng dưới da",
            "ghi nhận khối nổi nhẹ vùng xương",
            "người bệnh phát hiện vùng nhô bất thường"
        ],
        "function": [
            "vận động bình thường",
            "hạn chế nhẹ ở vùng gần khớp",
            "ít ảnh hưởng sinh hoạt"
        ]
    },

    5: {  # giant cell tumor
        "pain": [
            "đau kéo dài nhiều tuần",
            "đau tăng dần theo thời gian",
            "đau nhiều hơn khi vận động"
        ],
        "swelling": [
            "sưng nhẹ quanh vùng tổn thương",
            "ghi nhận khối vùng đầu xương",
            "vùng tổn thương có biểu hiện sưng"
        ],
        "function": [
            "hạn chế vận động mức độ vừa",
            "đi lại khó khăn hơn bình thường",
            "đau ảnh hưởng sinh hoạt hằng ngày"
        ]
    },

    6: {  # osteosarcoma
        "pain": [
            "đau tăng dần trong thời gian gần đây",
            "đau liên tục ảnh hưởng sinh hoạt",
            "đau nhiều hơn vào ban đêm",
            "đau kéo dài không cải thiện"
        ],
        "swelling": [
            "sưng rõ vùng tổn thương",
            "vùng tổn thương tăng kích thước dần",
            "ghi nhận khối bất thường tại vùng đau"
        ],
        "function": [
            "hạn chế vận động rõ",
            "khó chịu khi chịu lực",
            "giảm khả năng sử dụng chi tổn thương"
        ]
    },

    8: {  # other malignant
        "pain": [
            "đau kéo dài",
            "đau tăng dần theo thời gian",
            "đau liên tục"
        ],
        "swelling": [
            "sưng vùng tổn thương",
            "khối bất thường phát triển nhanh",
            "vùng tổn thương tăng kích thước"
        ],
        "function": [
            "hạn chế vận động",
            "sinh hoạt bị ảnh hưởng",
            "khó vận động do đau"
        ]
    }
}

DURATION_POOL = [
    "khoảng 2 tuần",
    "1 tháng",
    "2 tháng",
    "3 tháng",
    "nhiều tháng"
]

VISIT_REASON_POOL = [
    "đến khám do triệu chứng kéo dài",
    "đến khám vì đau tăng dần",
    "được người nhà đưa đến khám",
    "đến khám để đánh giá nguyên nhân",
    "đến khám do ảnh hưởng sinh hoạt hàng ngày"
]

TRAUMA_POOL = [
    "không ghi nhận chấn thương rõ ràng trước đó",
    "không nhớ sự kiện chấn thương cụ thể",
    "có tiền sử va chạm nhẹ trong sinh hoạt",
    "từng té ngã nhẹ trước khi xuất hiện triệu chứng"
]

# Anatomy in plain Vietnamese clinic language (no diagnosis in it)
ANATOMY_MAP = {
    'hand': 'vùng bàn tay và cổ tay',
    'ulna': 'vùng xương trụ cẳng tay',
    'radius': 'vùng xương quay cẳng tay',
    'humerus': 'vùng xương cánh tay',
    'upper limb': 'chi trên',
    'foot': 'vùng bàn chân và cổ chân',
    'tibia': 'vùng xương chày cẳng chân',
    'fibula': 'vùng xương mác cẳng chân',
    'femur': 'vùng xương đùi',
    'hip bone': 'vùng xương chậu',
    'lower limb': 'chi dưới',
    'pelvis': 'vùng khung chậu',
    'ankle-joint': 'vùng khớp cổ chân',
    'knee-joint': 'vùng khớp gối',
    'hip-joint': 'vùng khớp háng',
    'wrist-joint': 'vùng khớp cổ tay',
    'elbow-joint': 'vùng khớp khuỷu tay',
    'shoulder-joint': 'vùng khớp vai',
}

LABEL_METADATA_MAP = {
    'simple bone cyst':         {'vn': 'Nang xương đơn độc', 'num_id': 0},
    'osteofibroma':             {'vn': 'U xơ xương',          'num_id': 1},
    'osteochondroma':           {'vn': 'U màng sụn xương',    'num_id': 2},
    'multiple osteochondromas': {'vn': 'Đa u màng sụn xương', 'num_id': 3},
    'synovial osteochondroma':  {'vn': 'U màng sụn hoạt dịch khớp', 'num_id': 4},
    'giant cell tumor':         {'vn': 'U tế bào khổng lồ xương', 'num_id': 5},
    'osteosarcoma':             {'vn': 'Ung thư xương',        'num_id': 6},
    'other bt':                 {'vn': 'Khối u lành tính khác', 'num_id': 7},
    'other mt':                 {'vn': 'Khối u ác tính khác',  'num_id': 8},
}

# These feature keys appear in the excel as column names and may match disease names —
# strip them from the anatomy feature list so they never reach the prompt
_DIAGNOSIS_WORDS = {k for k in LABEL_METADATA_MAP.keys()}
_ANATOMY_ONLY_KEYS = set(ANATOMY_MAP.keys())

def sample_profile(label_id):

    profile = SYMPTOM_PROFILES.get(label_id)

    if profile is None:
        profile = {
            "pain": ["đau nhẹ đến trung bình"],
            "swelling": ["sưng nhẹ khu trú"],
            "function": ["hạn chế vận động nhẹ"]
        }

    return {
        "pain": random.choice(profile["pain"]),
        "swelling": random.choice(profile["swelling"]),
        "function": random.choice(profile["function"]),
        "duration": random.choice(DURATION_POOL),
        "visit_reason": random.choice(VISIT_REASON_POOL),
        "trauma": random.choice(TRAUMA_POOL)
    }

def build_prompt(age, gender_vn, anatomy_str, label_id):

    p = sample_profile(label_id)

    if age < 18:
        arrival_text = "được phụ huynh đưa đến khám"
    else:
        arrival_text = "tự đến khám"

    prompt = f"""
Bạn là điều dưỡng tiếp nhận bệnh nhân tại khoa Chấn thương chỉnh hình.

Nhiệm vụ:
Viết MỘT đoạn ghi nhận bệnh sử ban đầu bằng tiếng Việt gồm 3-5 câu.

THÔNG TIN:

- Bệnh nhân: {gender_vn}, {age} tuổi
- Vị trí khó chịu chính: {anatomy_str}
- Thời gian xuất hiện triệu chứng: {p['duration']}
- Tiền sử chấn thương: {p['trauma']}
- Tính chất đau: {p['pain']}
- Tình trạng sưng hoặc khối: {p['swelling']}
- Chức năng vận động: {p['function']}
- Hình thức đến khám: {arrival_text}
- Lý do đến khám: {p['visit_reason']}

QUY TẮC BẮT BUỘC:

1. Chỉ mô tả bệnh sử và triệu chứng.
2. Không đề cập X-quang, CT, MRI, siêu âm.
3. Không nêu bất kỳ chẩn đoán nào.
4. Không sử dụng các từ:
   u xương,
   ung thư,
   sarcoma,
   osteo,
   nang xương,
   tế bào khổng lồ,
   ác tính,
   lành tính.
5. Không suy đoán bệnh.
6. Văn phong giống ghi nhận ban đầu khi bệnh nhân vừa nhập viện.

Chỉ xuất ra đoạn văn.
"""

    return prompt
FORBIDDEN_TERMS = [
    "osteochondroma",
    "osteosarcoma",
    "sarcoma",
    "simple bone cyst",
    "giant cell tumor",
    "u xương",
    "ung thư",
    "ác tính",
    "lành tính",
]

def contains_leakage(text):
    lower = text.lower()
    return any(term in lower for term in FORBIDDEN_TERMS)

# 1. INIT MODEL
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading {MODEL_ID} on {device}...")
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map="auto"
)
processor = AutoProcessor.from_pretrained(MODEL_ID)
processor.image_processor.max_pixels = 448 * 448
processor.image_processor.min_pixels = 224 * 224
print("Model ready.")

# 2. READ & PREPROCESS EXCEL
df_excel = pd.read_excel(EXCEL_PATH)
df_excel['image_base'] = df_excel['image_id'].astype(str).apply(lambda x: os.path.splitext(x)[0])

all_cols = df_excel.columns.tolist()
meta_ignore = ['image_id', 'image_base', 'age', 'gender', 'center']
# Only keep anatomy/joint columns — strip any column that is a disease name
binary_feature_cols = [
    c for c in all_cols
    if c not in meta_ignore and c.lower().strip() not in _DIAGNOSIS_WORDS
]

# 3. FILTER: require annotation JSON to exist
print("Filtering valid annotation files...")
extracted_labels, valid_indices = [], []
for idx, row in df_excel.iterrows():
    img_base = row['image_base']
    json_path = os.path.join(JSON_DIR, f"{img_base}.json")
    if os.path.exists(json_path):
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                json_data = json.load(f)
            shape_labels = list(set([
                s['label'] for s in json_data.get('shapes', []) if 'label' in s
            ]))
            raw_label = shape_labels[0].lower().strip() if shape_labels else "normal"
        except Exception:
            raw_label = "normal"
        numerical_label = LABEL_METADATA_MAP.get(raw_label, {'num_id': 0})['num_id']
        extracted_labels.append(numerical_label)
        valid_indices.append(idx)

df_excel = df_excel.iloc[valid_indices].copy()
df_excel['computed_label'] = extracted_labels

# 4. STRATIFIED SPLIT
train_df, temp_df = train_test_split(
    df_excel, test_size=0.30, random_state=42, stratify=df_excel['computed_label']
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.50, random_state=42, stratify=temp_df['computed_label']
)
train_df = train_df.copy(); train_df['assigned_split'] = 'train'
val_df   = val_df.copy();   val_df['assigned_split']   = 'val'
test_df  = test_df.copy();  test_df['assigned_split']  = 'test'
df_split = pd.concat([train_df, val_df, test_df]).reset_index(drop=True)
print(f"Split -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

# 5. GENERATION PIPELINE
generated_records = []

def generate_note(prompt_text):
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt_text}]}]
    text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text_input], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=180,
            do_sample=True,
            temperature=0.8,
            top_p=0.9,
            repetition_penalty=1.1
        )
        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
        return processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()

for idx, row in tqdm(df_split.iterrows(), total=len(df_split), desc="Generating clinical notes"):
    img_base       = row['image_base']
    target_split   = row['assigned_split']
    numerical_label = row['computed_label']
    json_path      = os.path.join(JSON_DIR, f"{img_base}.json")

    if not os.path.exists(json_path):
        print(f"[SKIP] Missing JSON: {json_path}")
        continue
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
    except Exception as e:
        print(f"[SKIP] Bad JSON {json_path}: {e}")
        continue

    # Build anatomy string from ANATOMY_ONLY keys (never includes disease names)
    active_features = [
        col for col in binary_feature_cols
        if col in df_excel.columns and row.get(col, 0) == 1
        and col.lower().strip() in _ANATOMY_ONLY_KEYS
    ]
    anatomy_parts = [ANATOMY_MAP.get(f.lower().strip(), f) for f in active_features]
    anatomy_str   = ", ".join(anatomy_parts) if anatomy_parts else "chi thể chưa xác định cụ thể"

    gender_vn = "Nam" if str(row['gender']).upper() in ['M', 'MALE'] else "Nữ"
    age_val   = row['age']

    prompt = build_prompt(age_val, gender_vn, anatomy_str, numerical_label)
    MAX_RETRY = 5
    note = None
    for attempt in range(MAX_RETRY):

        candidate = generate_note(prompt)

        if not contains_leakage(candidate):
            note = candidate
            break

    if note is None:
        print(f"[FAILED AFTER {MAX_RETRY} RETRIES] {img_base}")
        note = candidate

    relative_image_path = f"images/{img_base}.jpg"

    generated_records.append({
        "SUBJECT_ID":    img_base,
        "HADM_ID":       img_base,
        "ICUSTAY_ID":    img_base,
        "clinical_note": note,
        "image_path":    relative_image_path,
        "label":         numerical_label,
        "split":         target_split,
    })

    if len(generated_records) <= 3:
        print(f"\n{'='*55}")
        print(f"ID: {img_base} | Label: {numerical_label} | Split: {target_split}")
        print(f"Anatomy: {anatomy_str}")
        print(f"Note:\n{note}")
        print('='*55)

# 6. EXPORT
processed_df = pd.DataFrame(generated_records)
processed_df.to_csv(OUTPUT_CSV, index=False)
print(f"\nDone. {len(processed_df)} records saved to: {OUTPUT_CSV}")