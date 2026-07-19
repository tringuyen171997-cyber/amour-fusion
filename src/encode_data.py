import os
import argparse
import pandas as pd
import numpy as np
import torch
from PIL import Image
import pickle
import json
import ast

def parse_args():
    parser = argparse.ArgumentParser(description="Encode text and images using Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--metadata_csv", type=str, default="data/bone_disease_mock/metadata.csv")
    parser.add_argument("--output_notes", type=str, default="data/BTXRD/notes_encoded.p")
    parser.add_argument("--output_images", type=str, default="data/BTXRD/images_encoded.p")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--use_mock", action="store_true", help="Force use of mock random embeddings")
    parser.add_argument("--max_txt_tokens", type=int, default=128)
    parser.add_argument("--max_img_tokens", type=int, default=128)
    parser.add_argument("--max_images_per_sample", type=int, default=4)
    parser.add_argument("--skip_text", action="store_true", help="Skip text encoding and do not write --output_notes")
    parser.add_argument("--skip_images", action="store_true", help="Skip image encoding and do not write --output_images")
    return parser.parse_args()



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

def main():
    args = parse_args()
    
    # Load metadata
    if not os.path.exists(args.metadata_csv):
        raise FileNotFoundError(f"Metadata file not found: {args.metadata_csv}")
    
    df = pd.read_csv(args.metadata_csv)
    print(f"Loaded {len(df)} samples from {args.metadata_csv}")
    
    model = None
    processor = None
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    
    if not args.use_mock:
        try:
            print(f"Attempting to load foundation model: {args.model_id} on {device}...")
            from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
            processor = AutoProcessor.from_pretrained(args.model_id)
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                args.model_id,
                torch_dtype=torch.float16,
                device_map="auto",
                attn_implementation="flash_attention_2"
            )
            print(model)
            # model.to(device)
            model.eval()
            print("Model loaded successfully.")
        except Exception as e:
            raise RuntimeError(
                f"Failed to load model {args.model_id}: {e}. "
                "Use --use_mock only for debugging."
            ) from e

    notes_data = []
    images_data = []
    
    base_dir = os.path.dirname(args.metadata_csv)
    
    for idx, row in df.iterrows():
        hadm_id = row["HADM_ID"]
        note_text = row["clinical_note"]
        image_paths = [] if args.skip_images else parse_image_paths(row)[:args.max_images_per_sample]
        
        # 1. Encode text
        if not args.skip_text and model is not None and processor is not None:
            try:
                text_inputs = processor(text=[note_text], return_tensors="pt", padding=True, truncation=True)
                text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
                with torch.no_grad():
                    outputs = model(
                        input_ids=text_inputs["input_ids"],
                        attention_mask=text_inputs["attention_mask"],
                        output_hidden_states=True
                    )
                    #print('text : ',text_inputs['input_ids'].shape)
                    # Average pool text tokens to get a single note embedding
                    # last_hidden = outputs.hidden_states[-1][0] # shape [seq_len, hidden_dim]
                    # text_emb = last_hidden.mean(dim=0).cpu().numpy().tolist()
                    ### new 03-Jul-2026 test getting full patches embedding features.
                    last_hidden = outputs.hidden_states[-1][0]          # [seq_len, 3584]
                    #print('text :' ,outputs.hidden_states[-1].shape)
                    attn_mask = text_inputs["attention_mask"][0].bool()

                    token_hidden = last_hidden[attn_mask]               # remove padding
                    token_hidden = token_hidden[:args.max_txt_tokens]    # limit length

                    text_emb = token_hidden.cpu().float().numpy()
                    ###
            except Exception as ex:
                raise RuntimeError(f"Error encoding text for HADM_ID {hadm_id}: {ex}") from ex
        elif not args.skip_text:
            text_emb = np.random.randn(args.max_txt_tokens, 3584).astype(np.float32)
        else:
            text_emb = None
            
        if not args.skip_text:
            notes_data.append({
                "HADM_ID": hadm_id,
                "vector": text_emb
            })
        
        # 2. Encode image(s), if present. Multiple rows with the same HADM_ID are
        # intentional; BoneDataset concatenates them into one visit-level token sequence.
        if not args.skip_images and not image_paths:
            images_data.append({"HADM_ID": hadm_id, "image_path": "", "vector": None})

        for img_rel_path in image_paths:
            img_emb = None
            img_abs_path = resolve_image_path(base_dir, img_rel_path)
            if os.path.exists(img_abs_path):
                if model is not None and processor is not None:
                    try:
                        img = Image.open(img_abs_path).convert("RGB")
                        conversation = [
                            {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "Describe this image."}]},
                        ]
                        text_prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)

                        inputs = processor(
                            text=[text_prompt],
                            images=[img],
                            videos=None,
                            padding=True,
                            return_tensors="pt",
                            min_pixels=256*256,
                            max_pixels=2200*2500,
                        ).to(model.device)

                        with torch.inference_mode():
                            outputs = model(**inputs, output_hidden_states=True)
                            hidden = outputs.hidden_states[-1][0]               # [seq_len, 3584]
                            #('img :' ,inputs.input_ids.shape)
                            #print('img :' ,outputs.hidden_states[-1].shape)
                            hidden = hidden[:args.max_img_tokens]
                            img_emb = hidden.cpu().float().numpy()
                        del outputs, inputs
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception as ex:
                        raise RuntimeError(f"Error encoding image {img_abs_path}: {ex}") from ex
                else:
                    img_emb = np.random.randn(args.max_img_tokens, 3584).astype(np.float32)
            else:
                print(f"Warning: Image file not found: {img_abs_path}")

            images_data.append({
                "HADM_ID": hadm_id,
                "image_path": img_rel_path,
                "vector": img_emb
            })
        
        if (idx + 1) % 50 == 0:
            print(f"Encoded {idx + 1}/{len(df)} samples...")
            
    # Save encoded pickle dataframes
    if not args.skip_text:
        notes_df = pd.DataFrame(notes_data)
        with open(args.output_notes, "wb") as f:
            pickle.dump(notes_df, f)
        print(f"Encoded text saved to {args.output_notes}")
    else:
        print("Skipped text encoding")

    if not args.skip_images:
        images_df = pd.DataFrame(images_data)
        with open(args.output_images, "wb") as f:
            pickle.dump(images_df, f)
        print(f"Encoded images saved to {args.output_images}")
    else:
        print("Skipped image encoding")

if __name__ == "__main__":
    main()
