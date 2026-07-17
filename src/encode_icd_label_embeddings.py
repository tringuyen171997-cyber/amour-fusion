#!/usr/bin/env python3
"""Encode ICD label descriptions from label_map_multitask_icd10.json.

Output is a pickle DataFrame with:
  icd_id, icd_code, description, text, vector
where vector is one mean-pooled Qwen hidden vector per ICD class.
"""

import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label_map_path", default="data/private/label_map_multitask_icd10.json")
    parser.add_argument("--output_path", default="data/private/icd_label_embeddings.p")
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_txt_tokens", type=int, default=96)
    parser.add_argument("--storage_dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--use_mock", action="store_true")
    return parser.parse_args()


def build_label_rows(label_map_path):
    payload = json.loads(Path(label_map_path).read_text(encoding="utf-8"))
    icd = payload.get("icd", {})
    id_to_label = icd.get("id_to_label", {})
    id_to_desc = payload.get("icd10_id_to_description", {})
    rows = []
    for key, code in sorted(id_to_label.items(), key=lambda kv: int(kv[0])):
        idx = int(key)
        desc = str(id_to_desc.get(str(idx), "")).strip()
        text = f"Mã ICD-10 {code}. Tên bệnh: {desc}." if desc else f"Mã ICD-10 {code}."
        rows.append({"icd_id": idx, "icd_code": code, "description": desc, "text": text})
    if not rows:
        raise ValueError(f"No ICD labels found in {label_map_path}")
    return rows


def cast_vector(array, storage_dtype):
    dtype = np.float16 if storage_dtype == "float16" else np.float32
    return np.asarray(array, dtype=dtype)


def encode_batch(model, processor, texts, max_txt_tokens, storage_dtype):
    inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.inference_mode():
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            output_hidden_states=True,
        )
    hidden = outputs.hidden_states[-1]
    masks = inputs["attention_mask"].bool()
    vectors = []
    for i in range(len(texts)):
        token_hidden = hidden[i][masks[i]][:max_txt_tokens]
        # A single label prototype is enough here; the trainable model learns
        # the projection into the fusion space.
        vector = token_hidden.mean(dim=0)
        vectors.append(cast_vector(vector.detach().cpu().numpy(), storage_dtype))
    return vectors


def main():
    args = parse_args()
    rows = build_label_rows(args.label_map_path)
    print(f"Loaded {len(rows)} ICD labels from {args.label_map_path}")

    if args.use_mock:
        for row in rows:
            row["vector"] = cast_vector(np.random.randn(3584), args.storage_dtype)
    else:
        print(f"Loading {args.model_id} for ICD label text encoding...")
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        processor = AutoProcessor.from_pretrained(args.model_id)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model_id,
            torch_dtype=torch.float16,
            device_map="auto",
            attn_implementation="flash_attention_2",
        )
        model.eval()
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            vectors = encode_batch(
                model, processor, [row["text"] for row in batch], args.max_txt_tokens, args.storage_dtype
            )
            for row, vector in zip(batch, vectors):
                row["vector"] = vector
            print(f"Encoded ICD labels {min(start + len(batch), len(rows))}/{len(rows)}")

    out = Path(args.output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(pd.DataFrame(rows), f)
    os.replace(tmp, out)
    print(f"Saved ICD label embeddings to {out}")


if __name__ == "__main__":
    main()
