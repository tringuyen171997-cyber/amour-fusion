#!/usr/bin/env python3
"""Encode a medical-domain baseline without overwriting Qwen embeddings.

This baseline intentionally writes separate pickle files:
  - notes_medtext_encoded.p
  - images_biomedclip_encoded.p.shards/images_000001.p, ...

Text is encoded with a Hugging Face encoder model and saved as token-level
hidden states [N_txt, D_txt]. Images are encoded with BiomedCLIP via open_clip
and saved as one pooled visual token [1, D_img]. The existing dataloader and
fusion model already accept both [D] and [N, D] vectors as long as run.py gets
matching --txt_feat_dim and --img_feat_dim.
"""

import argparse
import ast
import json
import os
import pickle

import numpy as np
import pandas as pd
import torch
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata_csv", type=str, required=True)
    parser.add_argument("--output_notes", type=str, default="data/private/notes_medtext_encoded.p")
    parser.add_argument("--output_images", type=str, default="data/private/images_biomedclip_encoded.p.shards",
                        help="Directory for image encoding shards. Pass this directory to --img_encode_path when training.")
    parser.add_argument(
        "--text_model_id",
        type=str,
        default="microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
        help="HF text encoder. For Vietnamese comparison, try vinai/phobert-base-v2 as a non-medical Vietnamese baseline.",
    )
    parser.add_argument(
        "--image_model_id",
        type=str,
        default="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        help="open_clip model id for BiomedCLIP.",
    )
    parser.add_argument("--max_txt_tokens", type=int, default=128)
    parser.add_argument("--max_images_per_sample", type=int, default=4)
    parser.add_argument("--image_shard_size", type=int, default=100,
                        help="Number of image rows to write per shard. 0 writes a single pickle at --output_images.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu", "mps"])
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--text_only", action="store_true", help="Only encode notes.")
    parser.add_argument("--image_only", action="store_true", help="Only encode images.")
    return parser.parse_args()


def get_device(name):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_image_paths(row):
    if "image_paths" in row and not pd.isna(row["image_paths"]):
        value = row["image_paths"]
    elif "image_path" in row and not pd.isna(row["image_path"]):
        value = row["image_path"]
    else:
        return []

    if isinstance(value, (list, tuple)):
        return [str(x).strip() for x in value if str(x).strip()]

    text = str(value).strip()
    if not text:
        return []

    if text.startswith("["):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = ast.literal_eval(text)
        return [str(x).strip() for x in parsed if str(x).strip()]

    separator = ";" if ";" in text else ","
    return [x.strip() for x in text.split(separator) if x.strip()]


def resolve_image_path(base_dir, image_path):
    if os.path.isabs(image_path):
        return image_path
    direct = os.path.join(base_dir, image_path)
    if os.path.exists(direct):
        return direct
    private_imgs = os.path.join(base_dir, "imgs", image_path)
    if os.path.exists(private_imgs):
        return private_imgs
    return direct


def load_text_encoder(args, device):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.text_model_id,
        trust_remote_code=args.trust_remote_code,
    )
    model = AutoModel.from_pretrained(
        args.text_model_id,
        trust_remote_code=args.trust_remote_code,
    ).to(device)
    model.eval()
    return tokenizer, model


def load_image_encoder(args, device):
    try:
        import open_clip
    except ImportError as exc:
        raise ImportError(
            "BiomedCLIP baseline requires open_clip_torch. Install it in your env: "
            "pip install open_clip_torch"
        ) from exc

    model, _, preprocess = open_clip.create_model_and_transforms(args.image_model_id)
    model = model.to(device)
    model.eval()
    return model, preprocess


def encode_text(note_text, tokenizer, model, device, max_tokens):
    inputs = tokenizer(
        str(note_text),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_tokens,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.inference_mode():
        outputs = model(**inputs, output_hidden_states=True, return_dict=True)
        hidden = outputs.last_hidden_state[0]
        mask = inputs["attention_mask"][0].bool()
        tokens = hidden[mask][:max_tokens]
    input_ids = inputs["input_ids"][0][mask][:max_tokens].detach().cpu().tolist()
    token_strings = tokenizer.convert_ids_to_tokens(input_ids)
    return tokens.detach().cpu().float().numpy(), input_ids, token_strings


def encode_image(image_path, model, preprocess, device):
    image = Image.open(image_path).convert("RGB")
    image_tensor = preprocess(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        image_features = model.encode_image(image_tensor)
    # Store as a one-token sequence so the existing collate/fusion path works.
    return image_features.detach().cpu().float().numpy()


def save_pickle(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(pd.DataFrame(rows), f)


def save_image_shard(output_dir, rows, shard_idx):
    os.makedirs(output_dir, exist_ok=True)
    shard_path = os.path.join(output_dir, f"images_{shard_idx:06d}.p")
    with open(shard_path, "wb") as f:
        pickle.dump(pd.DataFrame(rows), f)
    print(f"Saved image shard {shard_idx:06d}: {shard_path} ({len(rows)} rows)")
    return shard_path


def main():
    args = parse_args()
    if args.text_only and args.image_only:
        raise ValueError("Use at most one of --text_only and --image_only.")
    if not os.path.exists(args.metadata_csv):
        raise FileNotFoundError(f"Metadata file not found: {args.metadata_csv}")

    device = get_device(args.device)
    metadata = pd.read_csv(args.metadata_csv)
    base_dir = os.path.dirname(args.metadata_csv)
    print(f"Loaded {len(metadata)} rows from {args.metadata_csv}")
    print(f"Device: {device}")

    notes_data = []
    images_data = []
    image_shard_idx = 1
    image_shard_paths = []
    image_feat_dim = None

    tokenizer = text_model = None
    if not args.image_only:
        print(f"Loading text encoder: {args.text_model_id}")
        tokenizer, text_model = load_text_encoder(args, device)

    image_model = preprocess = None
    if not args.text_only:
        print(f"Loading image encoder: {args.image_model_id}")
        image_model, preprocess = load_image_encoder(args, device)

    for idx, row in metadata.iterrows():
        hadm_id = row["HADM_ID"]

        if text_model is not None:
            try:
                vector, input_ids, tokens = encode_text(
                    row.get("clinical_note", ""), tokenizer, text_model, device, args.max_txt_tokens
                )
                notes_data.append({
                    "HADM_ID": hadm_id,
                    "vector": vector,
                    "input_ids": input_ids,
                    "tokens": tokens,
                    "encoder": args.text_model_id,
                })
            except Exception as exc:
                raise RuntimeError(f"Error encoding text for HADM_ID {hadm_id}: {exc}") from exc

        if image_model is not None:
            image_paths = parse_image_paths(row)[:args.max_images_per_sample]
            if not image_paths:
                images_data.append({
                    "HADM_ID": hadm_id,
                    "image_path": "",
                    "vector": None,
                    "encoder": args.image_model_id,
                })
                if args.image_shard_size > 0 and len(images_data) >= args.image_shard_size:
                    image_shard_paths.append(save_image_shard(args.output_images, images_data, image_shard_idx))
                    image_shard_idx += 1
                    images_data = []
            for image_rel_path in image_paths:
                image_abs_path = resolve_image_path(base_dir, image_rel_path)
                if not os.path.exists(image_abs_path):
                    print(f"Warning: image file not found: {image_abs_path}")
                    vector = None
                else:
                    try:
                        vector = encode_image(image_abs_path, image_model, preprocess, device)
                        image_feat_dim = np.asarray(vector).shape[-1]
                    except Exception as exc:
                        raise RuntimeError(f"Error encoding image {image_abs_path}: {exc}") from exc
                images_data.append({
                    "HADM_ID": hadm_id,
                    "image_path": image_rel_path,
                    "vector": vector,
                    "encoder": args.image_model_id,
                })
                if args.image_shard_size > 0 and len(images_data) >= args.image_shard_size:
                    image_shard_paths.append(save_image_shard(args.output_images, images_data, image_shard_idx))
                    image_shard_idx += 1
                    images_data = []

        if (idx + 1) % 50 == 0:
            print(f"Encoded {idx + 1}/{len(metadata)} rows")
            if device == "cuda":
                torch.cuda.empty_cache()

    if notes_data:
        save_pickle(args.output_notes, notes_data)
        dim = np.asarray(notes_data[0]["vector"]).shape[-1]
        print(f"Saved text encodings to {args.output_notes}; txt_feat_dim={dim}")
    if image_model is not None:
        final_image_rows = list(images_data)
        if args.image_shard_size > 0:
            if images_data:
                image_shard_paths.append(save_image_shard(args.output_images, images_data, image_shard_idx))
            manifest_path = os.path.join(args.output_images, "manifest.json")
            os.makedirs(args.output_images, exist_ok=True)
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump({
                    "metadata_csv": args.metadata_csv,
                    "encoder": args.image_model_id,
                    "num_shards": len(image_shard_paths),
                    "shards": [os.path.basename(x) for x in image_shard_paths],
                }, f, ensure_ascii=False, indent=2)
            print(f"Saved image encodings as {len(image_shard_paths)} shards in {args.output_images}")
            print(f"Pass this directory to training: --img_encode_path {args.output_images}")
        elif images_data:
            save_pickle(args.output_images, images_data)
            print(f"Saved image encodings to {args.output_images}")

        first_vector = next((r["vector"] for r in final_image_rows if r.get("vector") is not None), None)
        dim = image_feat_dim or (np.asarray(first_vector).shape[-1] if first_vector is not None else "unknown")
        print(f"Image feature dim: img_feat_dim={dim}")


if __name__ == "__main__":
    main()
