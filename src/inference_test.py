#!/usr/bin/env python3
"""End-to-end inference from a Vietnamese note and optional X-ray.

Feature extraction mirrors src/encode_data.py. Research use only.
"""

import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from bone_labels import bone_class_name
from modules import ExpModule


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    text = parser.add_mutually_exclusive_group(required=True)
    text.add_argument("--text")
    text.add_argument("--text-file")
    parser.add_argument("--image", help="Optional X-ray; omit for text-only inference")
    parser.add_argument("--encoder-model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-text-tokens", type=int, default=128)
    parser.add_argument("--max-image-tokens", type=int, default=256)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def choose_device(requested):
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is unavailable")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def load_encoder(model_id, device):
    try:
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    except ImportError as exc:
        raise RuntimeError("Install transformers with Qwen2.5-VL support") from exc
    processor = AutoProcessor.from_pretrained(model_id)
    kwargs = {"torch_dtype": torch.float16 if device.type == "cuda" else torch.float32}
    if device.type == "cuda":
        kwargs["device_map"] = "auto"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **kwargs)
    if device.type == "cpu":
        model.to(device)
    model.eval()
    return model, processor


def encode_text(text, model, processor, max_tokens):
    inputs = processor(text=[text], return_tensors="pt", padding=True, truncation=True)
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    with torch.inference_mode():
        outputs = model(**inputs, output_hidden_states=True, return_dict=True)
    hidden = outputs.hidden_states[-1][0]
    hidden = hidden[inputs["attention_mask"][0].bool()][:max_tokens]
    if hidden.numel() == 0:
        raise ValueError("Text encoder produced no valid tokens")
    return hidden.detach().float().cpu().numpy()


def encode_image(path, model, processor, max_tokens):
    image = Image.open(path).convert("RGB")
    conversation = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "Describe this image."},
        ],
    }]
    prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = processor(
        text=[prompt], images=[image], videos=None, padding=True, return_tensors="pt",
        min_pixels=256 * 256, max_pixels=2200 * 2500,
    )
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    with torch.inference_mode():
        outputs = model(**inputs, output_hidden_states=True, return_dict=True)
    # Same extraction as encode_data.py; changing it requires retraining.
    hidden = outputs.hidden_states[-1][0][:max_tokens]
    if hidden.numel() == 0:
        raise ValueError("Image encoder produced no valid tokens")
    return hidden.detach().float().cpu().numpy()


def checkpoint_config(checkpoint):
    hp = checkpoint.get("hyper_parameters", {})
    if isinstance(hp, argparse.Namespace):
        hp = vars(hp)
    elif not isinstance(hp, dict):
        hp = dict(hp)
    defaults = {
        "task": "bone_class", "modality": "both", "batch_size": 1,
        "lr": 1e-4, "wd": 0.0, "txt_size": 768, "ts_size": 128,
        "num_layer_ts": 1, "num_layer_txt": 1, "num_layer_cross": 1,
        "num_attention_heads": 1, "intermediate_multiplier": 1,
        "dropout": 0.2, "dropout_grud": 0.2, "add_contrast": False,
        "contrast_embed_dim": 256, "queue_size": 2000, "momentum": 0.99,
        "temp": 0.1, "alpha": 0.2, "img_feat_dim": 3584,
        "txt_feat_dim": 3584, "max_position_embeddings": 512,
        "silent": True, "class_weights": None,
    }
    defaults.update(hp)
    defaults["use_weighted_loss"] = False
    defaults["class_weights"] = None
    return argparse.Namespace(**defaults)


def load_classifier(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = ExpModule(checkpoint_config(checkpoint))
    incompatible = model.load_state_dict(checkpoint["state_dict"], strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "Checkpoint/model mismatch: "
            f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
        )
    return model.to(device).eval()


def predict(model, text_features, image_features, device):
    txt = torch.from_numpy(text_features).unsqueeze(0).to(device)
    txt_mask = torch.ones((1, txt.shape[1]), dtype=torch.long, device=device)
    embed_dim = int(model.hparams.img_feat_dim)
    if image_features is None:
        img = torch.zeros((1, 1, embed_dim), dtype=torch.float32, device=device)
        img_mask = torch.zeros((1, 1), dtype=torch.long, device=device)
    else:
        img = torch.from_numpy(image_features).unsqueeze(0).to(device)
        img_mask = torch.ones((1, img.shape[1]), dtype=torch.long, device=device)
    label = torch.zeros(1, dtype=torch.long, device=device)
    with torch.inference_mode():
        logits, _ = model((img, txt), label, (img_mask, txt_mask))
    return torch.softmax(logits[0], dim=-1).cpu()


def main():
    args = parse_args()
    device = choose_device(args.device)
    note = args.text if args.text is not None else Path(args.text_file).read_text("utf-8")
    if not note.strip():
        raise ValueError("Clinical note must not be empty")
    if args.image and not Path(args.image).is_file():
        raise FileNotFoundError(args.image)

    encoder, processor = load_encoder(args.encoder_model, device)
    text_features = encode_text(note, encoder, processor, args.max_text_tokens)
    image_features = (
        encode_image(args.image, encoder, processor, args.max_image_tokens)
        if args.image else None
    )
    del encoder, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    classifier = load_classifier(args.checkpoint, device)
    probabilities = predict(classifier, text_features, image_features, device)
    predicted = int(probabilities.argmax())
    print(f"Dự đoán: lớp {predicted} — {bone_class_name(predicted)}")
    if args.verbose:
        for label, probability in enumerate(probabilities.tolist()):
            print(f"  {label}: {bone_class_name(label)} = {probability:.4f}")


if __name__ == "__main__":
    main()
