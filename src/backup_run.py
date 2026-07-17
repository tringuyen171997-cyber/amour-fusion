
import numpy as np, logging
from collections import defaultdict

import pytorch_lightning as pl

from data_utils import ExpDataModule
from eval_utils import Evaluator, evaluate_predict_output, _print_score_dicts
from modules import ExpModule, init_trainer

from options import args 
from bone_labels import BONE_CLASS_NAMES_VI

logging.basicConfig(format='%(asctime)s %(levelname)s: %(message)s', level=logging.INFO, datefmt='%m/%d %I:%M:%S %p')

import os
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, f1_score

def load_class_names(label_map_path=""):
    if not label_map_path:
        return None
    if not os.path.exists(label_map_path):
        raise FileNotFoundError(f"Label map not found: {label_map_path}")
    with open(label_map_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    id_to_label = payload.get("id_to_label", payload)
    items = sorted((int(k), str(v)) for k, v in id_to_label.items())
    return [name for _, name in items]


def run_diagnostic_analysis(all_hadms, all_trues, all_preds, all_probs, class_names=None,
                            output_dir="./output"):
    """
    Executes a complete error evaluation post-training.
    """
    os.makedirs(output_dir, exist_ok=True)
    labels = list(range(all_probs.shape[1]))
    if class_names is None and len(labels) == len(BONE_CLASS_NAMES_VI):
        class_names = [BONE_CLASS_NAMES_VI[i] for i in labels]
    
    # 1. Print Text-Based Classification Report
    print("\n" + "="*50)
    print("         POST-TRAINING ERROR ANALYSIS          ")
    print("="*50)
    report_kwargs = {"labels": labels, "zero_division": 0}
    if class_names is not None and len(class_names) == len(labels):
        report_kwargs["target_names"] = class_names
    print(classification_report(all_trues, all_preds, **report_kwargs))
    
    # 2. Compute and Save Confusion Matrix Plot
    cm = confusion_matrix(all_trues, all_preds, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_percent = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm_percent, 
        annot=cm, # Displays raw prediction counts inside the squares
        fmt="d", 
        cmap="Blues",
        xticklabels=class_names if class_names else True,
        yticklabels=class_names if class_names else True
    )
    plt.ylabel('Actual Label (Ground Truth)')
    plt.xlabel('Predicted Label')
    plt.title('Normalized Confusion Matrix')
    
    matrix_path = os.path.join(output_dir, 'confusion_matrix_diagnostic.png')
    plt.savefig(matrix_path, bbox_inches='tight')
    plt.close()
    print(f"[✓] Saved confusion matrix visualization to: {matrix_path}")
    
    # 3. Export Spreadsheet of Confidently Wrong Predictions
    prediction_records = []
    records = []
    for i in range(len(all_hadms)):
        t_label = int(all_trues[i])
        p_label = int(all_preds[i])
        prediction_record = {
            "hadm_id": all_hadms[i], "true_class": t_label,
            "predicted_class": p_label,
            "confidence": float(all_probs[i][p_label]),
            "correct": bool(t_label == p_label),
        }
        prediction_record.update(
            {f"prob_class_{j}": float(p) for j, p in enumerate(all_probs[i])}
        )
        prediction_records.append(prediction_record)
        
        if t_label != p_label:
            records.append({
                "hadm_id": all_hadms[i],
                "true_class": t_label,
                "predicted_class": p_label,
                "confidence_score": float(all_probs[i][p_label]) # How sure it was about the wrong answer
            })
            
    predictions_path = os.path.join(output_dir, "test_predictions.csv")
    pd.DataFrame(prediction_records).to_csv(predictions_path, index=False)
    print(f"[✓] Exported all test predictions to: {predictions_path}")

    if records:
        df = pd.DataFrame(records).sort_values(by="confidence_score", ascending=False)
        csv_path = os.path.join(output_dir, "confident_failures_audit.csv")
        df.to_csv(csv_path, index=False)
        print(f"[✓] Exported {len(df)} misclassifications to: {csv_path}\n")
    else:
        print("[!] Amazing! No misclassifications found on this split.")




def print_model_summary(model):
    print("\n" + "=" * 80)
    print("MODEL ARCHITECTURE")
    print("=" * 80)
    print(model)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("=" * 80)
    print(f"Total parameters: {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    print("=" * 80 + "\n")

def evaluate_multitask_predict_output(output):
    logits_group, logits_icd, labels = [], [], []
    for item in output:
        logits = item[0]
        y = item[1]
        logits_group.append(logits['group'].detach().cpu())
        logits_icd.append(logits['icd'].detach().cpu())
        labels.append(y.detach().cpu())

    logits_group = torch.cat(logits_group)
    logits_icd = torch.cat(logits_icd)
    labels = torch.cat(labels)
    y_group = labels[:, 0].numpy()
    y_icd = labels[:, 1].numpy()
    pred_group = torch.argmax(logits_group, dim=-1).numpy()
    pred_icd = torch.argmax(logits_icd, dim=-1).numpy()
    icd_mask = y_icd >= 0

    scores = {
        'group_acc': accuracy_score(y_group, pred_group),
        'group_f1_macro': f1_score(y_group, pred_group, average='macro', labels=np.unique(y_group), zero_division=0),
        'group_f1_micro': f1_score(y_group, pred_group, average='micro', labels=np.unique(y_group), zero_division=0),
    }
    if icd_mask.any():
        scores.update({
            'icd_acc': accuracy_score(y_icd[icd_mask], pred_icd[icd_mask]),
            'icd_f1_macro': f1_score(y_icd[icd_mask], pred_icd[icd_mask], average='macro', labels=np.unique(y_icd[icd_mask]), zero_division=0),
            'icd_f1_micro': f1_score(y_icd[icd_mask], pred_icd[icd_mask], average='micro', labels=np.unique(y_icd[icd_mask]), zero_division=0),
        })
    else:
        scores.update({'icd_acc': 0.0, 'icd_f1_macro': 0.0, 'icd_f1_micro': 0.0})
    print('Eval results [group head]')
    print('Acc\tMacroF1\tMicroF1')
    print(f"{scores['group_acc']:.3f}\t{scores['group_f1_macro']:.3f}\t{scores['group_f1_micro']:.3f}")
    print('Eval results [icd head]')
    print('Acc\tMacroF1\tMicroF1')
    if icd_mask.any():
        print(f"{scores['icd_acc']:.3f}\t{scores['icd_f1_macro']:.3f}\t{scores['icd_f1_micro']:.3f}")
    else:
        print("No ICD-labeled samples in this prediction output.")
    main_score = 0.5 * (scores['group_f1_macro'] + scores['icd_f1_macro'])
    return main_score, scores

def init_backbone_from_checkpoint(model, ckpt_path):
    if not ckpt_path:
        return
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Backbone checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    current = model.state_dict()
    filtered = {}
    skipped = []
    for key, value in state_dict.items():
        if "output_layer" in key:
            skipped.append(key)
            continue
        if key in current and tuple(current[key].shape) == tuple(value.shape):
            filtered[key] = value
        else:
            skipped.append(key)

    missing, unexpected = model.load_state_dict(filtered, strict=False)
    print(
        f"[init_backbone_ckpt] loaded {len(filtered)} tensors from {ckpt_path}; "
        f"skipped {len(skipped)} incompatible/head tensors"
    )
    if unexpected:
        print(f"[init_backbone_ckpt] unexpected keys: {unexpected[:10]}")
    head_missing = [k for k in missing if "output_layer" in k]
    if head_missing:
        print("[init_backbone_ckpt] classifier head left randomly initialized")

def main_run(args, dm=None, seed=None):

    if seed is not None:
        pl.seed_everything(seed)
        logging.info(f'Set seed to {seed}')

    if dm is None:
        dm = ExpDataModule(args)
        dm.setup()
    class_names = None if getattr(args, 'multitask', False) else load_class_names(getattr(args, 'label_map_path', ''))
    model = ExpModule(args)
    init_backbone_from_checkpoint(model, getattr(args, 'init_backbone_ckpt', ''))
    if getattr(args, 'print_model', False):
        print_model_summary(model)

    if args.task != 'bone_class' and args.modality != 'text' and getattr(args, 'baseline_type', None) != 'early':
        model.model.grud._init_x_mean(dm.X_mean)


    trainer = init_trainer(args)
    trainer.fit(model, dm)

    output = trainer.predict(model, dataloaders=dm.test_dataloader(), ckpt_path='best')
    if getattr(args, 'multitask', False):
        main_score, scores = evaluate_multitask_predict_output(output)
    else:
        main_score, scores = evaluate_predict_output(output, args.task)

    # Optional: measure robustness to a fully-missing image modality at eval time.
    if getattr(args, 'eval_missing_image', False) and args.task == 'bone_class':
        logging.info('Running additional eval pass with ALL images forced missing (text-only)...')
        output_missing_img = trainer.predict(
            model, dataloaders=dm.test_dataloader_missing_image(), ckpt_path='best'
        )
        if getattr(args, 'multitask', False):
            missing_img_score, missing_img_scores = evaluate_multitask_predict_output(output_missing_img)
        else:
            missing_img_score, missing_img_scores = evaluate_predict_output(output_missing_img, args.task)
        logging.info(f'[missing-image eval] main_score={missing_img_score:.4f}  scores={missing_img_scores}')
    # -------------------------------------------------------------
    if getattr(args, 'multitask', False):
        return main_score, scores

    try:
        all_hadms = []
        all_trues = []
        all_preds = []
        all_probs = []

        for batch_out in output:
            # Handle unpack structures depending on your predict_step return mapping
            if isinstance(batch_out, dict):
                logits = batch_out['logits']
                labels = batch_out['labels']
                hadms = batch_out.get('hadm_id', batch_out.get('hadms', []))
            elif isinstance(batch_out, (tuple, list)):
                logits, labels = batch_out[0], batch_out[1]
                hadms = batch_out[2] if len(batch_out) > 2 else range(len(labels))
            else:
                continue

            # Compute prediction probabilities
            logits_cpu = logits.detach().cpu() if torch.is_tensor(logits) else torch.as_tensor(logits)
            probs = torch.softmax(logits_cpu, dim=-1).numpy()
            preds = np.argmax(probs, axis=-1)
            trues = labels.detach().cpu().numpy() if torch.is_tensor(labels) else np.asarray(labels)

            all_hadms.extend(hadms)
            all_trues.extend(trues)
            all_preds.extend(preds)
            all_probs.extend(probs)

        # Run diagnostic if samples were parsed successfully
        if len(all_trues) > 0:
            run_diagnostic_analysis(
                all_hadms=all_hadms,
                all_trues=np.array(all_trues),
                all_preds=np.array(all_preds),
                all_probs=np.vstack(all_probs),
                output_dir=args.output_dir,
                class_names=class_names,
            )
    except Exception as e:
        logging.error(f"Failed to generate diagnostics: {str(e)}")
    # -------------------------------------------------------------
    return main_score, scores

def seed_runs(args):

    score_dicts = []
    seeds = [3407, 34071, 34072, 340, 1234]
    if args.debug: seeds = seeds[:2]
    for seed in seeds:
        main_score, scores = main_run(args, seed=seed)
        score_dicts.append(scores)

    _ = _print_score_dicts(score_dicts, args)


if __name__ == '__main__':
    # main_run(args, seed=3407)
    seed_runs(args)
