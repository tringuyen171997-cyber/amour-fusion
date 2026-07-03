# ARMOUR Fusion for Vietnamese bone-tumour classification

This repository adapts ARMOUR from EHR time-series prediction to nine-class
bone-tumour classification. The active pipeline combines a Vietnamese
preclinical note and an optional X-ray image.

> Research only. Predictions are not diagnoses and must not guide patient care
> without prospective validation and review by qualified clinicians.

## Current flow

```text
metadata CSV
  ├─ clinical_note ─┐
  └─ image_path ────┴─ Qwen2.5-VL hidden states (3584 dimensions)
                         ├─ notes_encoded.p
                         └─ images_encoded.p
                                  ↓
                 projections + self/cross attention
                                  ↓
                         9-class prediction
```

The model supports image+text training and text-only inference. In text-only
mode, image features are zero-filled and their attention mask is zero.
`--img_dropout_prob` can simulate this condition during training.

## Classes

| ID | Vietnamese label |
|---:|---|
| 0 | Nang xương đơn độc |
| 1 | U xơ xương |
| 2 | U màng sụn xương |
| 3 | Đa u màng sụn xương di truyền |
| 4 | U màng sụn hoạt dịch khớp |
| 5 | U tế bào khổng lồ xương |
| 6 | Ung thư xương (Osteosarcoma) |
| 7 | Khối u xương lành tính khác |
| 8 | Khối u xương ác tính khác / Tổn thương choán chỗ |

The runtime mapping is in `src/bone_labels.py`. Keep it fixed when preparing
private hospital data.

## Data

The metadata CSV must contain:

```csv
SUBJECT_ID,HADM_ID,ICUSTAY_ID,clinical_note,image_path,label,split
```

- `HADM_ID` joins metadata to encoded features.
- `image_path` is relative to the metadata CSV directory.
- `label` is an integer from 0 to 8.
- `split` is `train`, `val`, or `test`.

Do not allow one patient, duplicated note, or duplicated image to cross splits.
The current synthetic notes need manual review: some records contain corrupted
or non-Vietnamese content, implausible statements, and label-revealing phrases.
Synthetic performance validates the pipeline, not expected hospital performance.

Run all commands from the repository root:

```bash
cd /root/amour-fusion
```

Use the project environment containing PyTorch, PyTorch Lightning,
transformers, pandas, scikit-learn, Pillow, matplotlib, and seaborn.
Qwen2.5-VL encoding is GPU-intensive.

## 1. Encode notes and images

```bash
python src/encode_data.py \
  --metadata_csv data/BTXRD/processed_metadata.csv \
  --output_notes data/BTXRD/notes_encoded.p \
  --output_images data/BTXRD/images_encoded.p \
  --model_id Qwen/Qwen2.5-VL-7B-Instruct
```

`--use_mock` creates random features for smoke tests only. Never use it for
experiments or inference.

The current encoder retains up to 128 text tokens and 256 image-prompt tokens
from Qwen's last hidden layer. Changing the model, prompt, pooling, or limits
changes the feature distribution and requires full re-encoding and retraining.

## 2. Train

```bash
python src/run.py \
  --task bone_class \
  --modality both \
  --metadata_csv data/BTXRD/processed_metadata.csv \
  --txt_encode_path data/BTXRD/notes_encoded.p \
  --img_encode_path data/BTXRD/images_encoded.p \
  --img_feat_dim 3584 \
  --txt_feat_dim 3584 \
  --ts_size 128 \
  --batch_size 16 \
  --lr 1e-4 \
  --dropout 0.2 \
  --patience 10 \
  --epochs 100
```

Train robustness to missing images and evaluate text-only performance:

```bash
python src/run.py \
  --task bone_class --modality both \
  --metadata_csv data/BTXRD/processed_metadata.csv \
  --txt_encode_path data/BTXRD/notes_encoded.p \
  --img_encode_path data/BTXRD/images_encoded.p \
  --img_dropout_prob 0.3 \
  --eval_missing_image
```

Test imbalance methods separately before combining them:

```bash
# Moderate minority oversampling
python src/run.py ... --use_weighted_sampler --sampler_smoothing 0.2

# Weighted cross-entropy without the sampler
python src/run.py ... --use_weighted_loss
```

Checkpoint selection uses validation macro-F1. Report accuracy, macro-F1,
per-class precision/recall/F1, and variation across multiple seeds.

## 3. Audit classes 1 and 4

After training, `src/run.py` writes:

- `output/test_predictions.csv`: every prediction and all probabilities;
- `output/confident_failures_audit.csv`: errors sorted by confidence;
- `output/confusion_matrix_diagnostic.png`: confusion matrix.

```bash
python src/analyze_classes.py \
  --predictions output/test_predictions.csv \
  --metadata data/BTXRD/processed_metadata.csv \
  --focus-classes 1 4
```

`output/class_audit/` contains bootstrap confidence intervals, incoming and
outgoing confusion counts, every case involving class 1 or 4, split counts,
duplicate-note leakage, conflicting labels, empty notes, and suspicious script.
Review `focus_cases.csv` manually with a clinician.

## 4. End-to-end inference

Image plus text:

```bash
python src/inference_test.py \
  --checkpoint output/model/both/bone_class/<run>/<checkpoint>.ckpt \
  --text-file example_note.txt \
  --image example_xray.jpg
```

Text only:

```bash
python src/inference_test.py \
  --checkpoint output/model/both/bone_class/<run>/<checkpoint>.ckpt \
  --text "Bệnh nhân nam, 20 tuổi, đau và sưng vùng đầu dưới xương đùi..."
```

Default output:

```text
Dự đoán: lớp 6 — Ung thư xương (Osteosarcoma)
```

Add `--verbose` for every softmax probability. These values are not calibrated
clinical confidence; calibration requires real target-hospital validation data.

## Before private hospital data arrives

1. Remove corrupted, duplicated, label-revealing, and implausible notes.
2. Ask clinicians to review every class-1/class-4 example and confusion.
3. Compare paired input against forced text-only evaluation.
4. Run multiple seeds or stratified cross-validation; six class-1 test samples
   cannot provide a stable performance estimate.
5. Freeze preprocessing, label mapping, Qwen version/prompt, and an untouched
   evaluation protocol.
6. Evaluate that frozen baseline on hospital data before fine-tuning. Split real
   data by patient and, when possible, acquisition period/site.

The original EHR time-series modules remain for reference, but are not the active
BTXRD workflow documented here.
