import json
import logging
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from bone_labels import BONE_CLASS_NAMES_VI
from data_utils import ExpDataModule
from eval_utils import evaluate_predict_output
from icd_utils import add_close_match_columns, close_match_scores
from modules import ExpModule, init_trainer
from options import args



def load_class_names(label_map_path=""):
    if not label_map_path:
        return None
    if not os.path.exists(label_map_path):
        raise FileNotFoundError(f"Label map not found: {label_map_path}")
    with open(label_map_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    id_to_label = payload.get("id_to_label", payload)
    if "icd" in payload and "id_to_label" not in payload:
        id_to_label = payload["icd"].get("id_to_label", payload["icd"])
    items = sorted((int(k), str(v)) for k, v in id_to_label.items())
    return [name for _, name in items]


def load_icd_class_names(label_map_path=""):
    return load_class_names(label_map_path)


def load_nested_class_names(label_map_path="", key="group"):
    if not label_map_path:
        return None
    if not os.path.exists(label_map_path):
        raise FileNotFoundError(f"Label map not found: {label_map_path}")
    with open(label_map_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    nested = payload.get(key, {})
    id_to_label = nested.get("id_to_label", nested)
    items = sorted((int(k), str(v)) for k, v in id_to_label.items() if str(k).lstrip("-").isdigit())
    return [name for _, name in items]


def run_diagnostic_analysis(all_hadms, all_trues, all_preds, all_probs, class_names=None,
                            output_dir="./output"):
    os.makedirs(output_dir, exist_ok=True)
    labels = list(range(all_probs.shape[1]))
    if class_names is None and len(labels) == len(BONE_CLASS_NAMES_VI):
        class_names = [BONE_CLASS_NAMES_VI[i] for i in labels]
    print("\n" + "=" * 50)
    print("         POST-TRAINING ERROR ANALYSIS          ")
    print("=" * 50)
    report_kwargs = {"labels": labels, "zero_division": 0}
    if class_names is not None and len(class_names) == len(labels):
        report_kwargs["target_names"] = class_names
    print(classification_report(all_trues, all_preds, **report_kwargs))
    cm = confusion_matrix(all_trues, all_preds, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_percent = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_percent, annot=cm, fmt="d", cmap="Blues",
                xticklabels=class_names if class_names else True,
                yticklabels=class_names if class_names else True)
    plt.ylabel('Actual Label (Ground Truth)')
    plt.xlabel('Predicted Label')
    plt.title('Normalized Confusion Matrix')
    matrix_path = os.path.join(output_dir, 'confusion_matrix_diagnostic.png')
    plt.savefig(matrix_path, bbox_inches='tight')
    plt.close()
    print(f"[✓] Saved confusion matrix visualization to: {matrix_path}")
    records = []
    for i in range(len(all_hadms)):
        t_label = int(all_trues[i])
        p_label = int(all_preds[i])
        row = {
            "hadm_id": all_hadms[i],
            "true_class": t_label,
            "predicted_class": p_label,
            "confidence": float(all_probs[i][p_label]),
            "true_icd_prob": float(all_probs[i][t_label]),
            "icd_nll": float(-np.log(max(float(all_probs[i][t_label]), 1e-12))),
            "correct": bool(t_label == p_label),
        }
        row.update({f"prob_class_{j}": float(prob) for j, prob in enumerate(all_probs[i])})
        records.append(row)
    predictions_path = os.path.join(output_dir, "test_predictions.csv")
    pd.DataFrame(records).to_csv(predictions_path, index=False)
    print(f"[✓] Exported all test predictions to: {predictions_path}")


def evaluate_multitask_predict_output(output, icd_only=False, score_mode="icd", icd_id_to_label=None, icd_to_group=None):
    logits_group, logits_icd, labels = [], [], []
    for item in output:
        logits, y = item[0], item[1]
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
            'icd_f1_micro': f1_score(y_icd[icd_mask], pred_icd[icd_mask], average='micro', zero_division=0),
        })
        if icd_id_to_label is not None:
            scores.update(close_match_scores(
                y_icd[icd_mask], pred_icd[icd_mask],
                id_to_code=icd_id_to_label,
                icd_to_group=icd_to_group,
                prefix='icd',
            ))
    else:
        scores.update({'icd_acc': 0.0, 'icd_f1_macro': 0.0, 'icd_f1_micro': 0.0})
    if not icd_only:
        print('Eval results [group head]')
        print('Acc\tMacroF1\tMicroF1')
        print(f"{scores['group_acc']:.3f}\t{scores['group_f1_macro']:.3f}\t{scores['group_f1_micro']:.3f}")
    print('Eval results [diagnosis head]')
    print('Acc\tMacroF1\tMicroF1')
    if icd_mask.any():
        print(f"{scores['icd_acc']:.3f}\t{scores['icd_f1_macro']:.3f}\t{scores['icd_f1_micro']:.3f}")
        if 'icd_family2_acc' in scores:
            print('Close ICD metrics (only for real ICD labels)')
            print('Family2Acc\tChapterAcc\tSameGroupAcc')
            print(f"{scores['icd_family2_acc']:.3f}\t{scores['icd_chapter_acc']:.3f}\t{scores['icd_same_group_acc']:.3f}")
    else:
        print("No diagnosis-labeled samples in this prediction output.")
    if icd_only:
        score_mode = "icd"
    if score_mode == "group":
        main_score = scores['group_f1_macro']
    elif score_mode == "avg":
        main_score = 0.5 * (scores['group_f1_macro'] + scores['icd_f1_macro'])
    else:
        main_score = scores['icd_f1_macro']
    return main_score, {'main_score': main_score, **scores}


def run_icd_diagnostic_analysis(all_hadms, all_trues, all_preds, all_probs, class_names=None,
                                output_dir="./output", min_support=1, icd_to_group=None,
                                group_trues=None, group_preds=None, group_probs=None,
                                group_class_names=None, metadata_csv=None):
    os.makedirs(output_dir, exist_ok=True)
    labels = list(range(all_probs.shape[1]))
    if class_names is not None and len(class_names) != len(labels):
        class_names = None
    name_lookup = class_names if class_names is not None else [str(label) for label in labels]
    print("\n" + "=" * 50)
    print(" DIAGNOSIS HEAD — PER-CLASS DIAGNOSTIC          ")
    print("=" * 50)
    report_kwargs = {"labels": labels, "zero_division": 0, "output_dict": True}
    if class_names is not None:
        report_kwargs["target_names"] = class_names
    report_dict = classification_report(all_trues, all_preds, **report_kwargs)
    support = np.bincount(all_trues, minlength=len(labels))
    metric_rows = []
    for i, label in enumerate(labels):
        key = name_lookup[i] if class_names is not None else str(label)
        metrics = report_dict.get(key, {})
        metric_rows.append({
            "label_id": int(label),
            "label": name_lookup[i],
            "support": int(support[label]),
            "precision": float(metrics.get('precision', 0.0)),
            "recall": float(metrics.get('recall', 0.0)),
            "f1": float(metrics.get('f1-score', 0.0)),
        })
    rows = sorted(
        [(r["label"], r["support"], r["precision"], r["recall"], r["f1"]) for r in metric_rows],
        key=lambda row: row[1],
    )
    print(f"{'class':<12}{'support':>8}{'precision':>11}{'recall':>9}{'f1':>8}")
    for name, sup, precision, recall, f1 in rows:
        print(f"{name:<12}{sup:>8}{precision:>11.3f}{recall:>9.3f}{f1:>8.3f}")
    macro_f1_all = report_dict['macro avg']['f1-score']
    keep = [label for label in labels if support[label] >= min_support]
    macro_f1_filtered = f1_score(all_trues, all_preds, average='macro', labels=keep, zero_division=0) if keep else float('nan')
    print(f"\nMacro-F1 (all {len(labels)} classes): {macro_f1_all:.3f}")
    print(f"Macro-F1 (classes with >= {min_support} support only, n={len(keep)}): {macro_f1_filtered:.3f}")
    cm = confusion_matrix(all_trues, all_preds, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_percent = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm_percent, annot=False, cmap="Blues", xticklabels=name_lookup, yticklabels=name_lookup)
    plt.ylabel('Actual diagnosis label')
    plt.xlabel('Predicted diagnosis label')
    plt.title('Diagnosis Head — Normalized Confusion Matrix')
    matrix_path = os.path.join(output_dir, 'confusion_matrix_icd_diagnostic.png')
    plt.savefig(matrix_path, bbox_inches='tight')
    plt.close()
    print(f"[✓] Saved diagnosis confusion matrix to: {matrix_path}")
    records = []
    for i in range(len(all_hadms)):
        t_label, p_label = int(all_trues[i]), int(all_preds[i])
        row = {
            "hadm_id": all_hadms[i],
            "true_icd_class": t_label,
            "true_icd_name": name_lookup[t_label],
            "predicted_icd_class": p_label,
            "predicted_icd_name": name_lookup[p_label],
            "confidence": float(all_probs[i][p_label]),
            "correct": bool(t_label == p_label),
        }
        if group_trues is not None and group_preds is not None and group_probs is not None:
            g_true = int(group_trues[i])
            g_pred = int(group_preds[i])
            row.update({
                "true_group_class": g_true,
                "predicted_group_class": g_pred,
                "group_confidence": float(group_probs[i][g_pred]),
                "group_label_confidence": float(group_probs[i][g_true]),
                "group_correct": bool(g_true == g_pred),
            })
            if group_class_names is not None and g_true < len(group_class_names) and g_pred < len(group_class_names):
                row["true_group_name"] = group_class_names[g_true]
                row["predicted_group_name"] = group_class_names[g_pred]
        row.update({f"prob_icd_{j}": float(prob) for j, prob in enumerate(all_probs[i])})
        records.append(row)
    pred_df = pd.DataFrame(records)
    if class_names is not None:
        pred_df = add_close_match_columns(
            pred_df,
            true_col='true_icd_class',
            pred_col='predicted_icd_class',
            id_to_code=class_names,
            icd_to_group=icd_to_group,
        )
    preds_path = os.path.join(output_dir, "test_predictions_icd.csv")
    pred_df.to_csv(preds_path, index=False, encoding='utf-8-sig')

    review_df = pred_df.copy()
    if metadata_csv and os.path.exists(metadata_csv):
        meta = pd.read_csv(metadata_csv)
        keep_cols = [c for c in [
            "HADM_ID", "diagnosis_raw", "fallback_diagnosis", "label_icd_text",
            "label_group_text", "clinical_note", "split"
        ] if c in meta.columns]
        meta_small = meta[keep_cols].drop_duplicates("HADM_ID")
        review_df = review_df.merge(meta_small, left_on="hadm_id", right_on="HADM_ID", how="left")
    compact_cols = pd.DataFrame({
        "HADM_ID": review_df["hadm_id"],
        "doctor_diagnosis_raw": review_df.get("diagnosis_raw", pd.Series([""] * len(review_df))),
        "predicted_label": review_df["predicted_icd_name"],
        "true_label": review_df["true_icd_name"],
    })
    compact_wrong = compact_cols[compact_cols["predicted_label"] != compact_cols["true_label"]].copy()
    metrics_df = pd.DataFrame(metric_rows).sort_values(["support", "f1", "label"], ascending=[True, True, True])
    xlsx_path = os.path.join(output_dir, "diagnosis_prediction_review.xlsx")
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        metrics_df.to_excel(writer, index=False, sheet_name="per_label_metrics")
        compact_cols.to_excel(writer, index=False, sheet_name="all_predictions_4col")
        compact_wrong.to_excel(writer, index=False, sheet_name="wrong_predictions_4col")
        review_cols = [c for c in [
            "hadm_id", "diagnosis_raw", "fallback_diagnosis", "true_icd_name",
            "predicted_icd_name", "confidence", "correct", "true_group_name",
            "predicted_group_name", "group_correct", "label_group_text", "split", "clinical_note"
        ] if c in review_df.columns]
        review_df[review_cols].to_excel(writer, index=False, sheet_name="detailed_review")

    print(f"[✓] Exported diagnosis test predictions to: {preds_path}")
    print(f"[✓] Exported diagnosis Excel review to: {xlsx_path}\n")

logging.basicConfig(
    format='%(asctime)s %(levelname)s: %(message)s',
    level=logging.INFO,
    datefmt='%m/%d %I:%M:%S %p',
)


def load_eval_checkpoint(model, ckpt_path):
    if not ckpt_path:
        raise ValueError("Eval-only mode requires --load_ckpt PATH_TO_CHECKPOINT")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    state_dict = checkpoint.get('state_dict', checkpoint)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(
        f"[eval] loaded checkpoint {ckpt_path}; "
        f"missing={len(missing)}, unexpected={len(unexpected)}"
    )
    if unexpected:
        print(f"[eval] unexpected keys: {unexpected[:10]}")
    return model


def collect_single_head_diagnostics(output, output_dir, class_names=None):
    all_hadms, all_trues, all_preds, all_probs = [], [], [], []
    for batch_out in output:
        logits, labels = batch_out[0], batch_out[1]
        hadms = batch_out[2] if len(batch_out) > 2 else range(len(labels))
        logits_cpu = logits.detach().cpu() if torch.is_tensor(logits) else torch.as_tensor(logits)
        probs = torch.softmax(logits_cpu, dim=-1).numpy()
        preds = np.argmax(probs, axis=-1)
        trues = labels.detach().cpu().numpy() if torch.is_tensor(labels) else np.asarray(labels)
        all_hadms.extend(hadms)
        all_trues.extend(trues)
        all_preds.extend(preds)
        all_probs.extend(probs)

    if all_trues:
        run_diagnostic_analysis(
            all_hadms=all_hadms,
            all_trues=np.asarray(all_trues),
            all_preds=np.asarray(all_preds),
            all_probs=np.vstack(all_probs),
            output_dir=output_dir,
            class_names=class_names,
        )


def collect_multitask_icd_diagnostics(output, args):
    label_map_path = getattr(args, 'icd_label_map_path', '') or getattr(args, 'label_map_path', '')
    icd_class_names = load_icd_class_names(label_map_path)
    group_class_names = load_nested_class_names(label_map_path, key="group")
    all_hadms, all_icd_true, all_icd_pred, all_icd_probs = [], [], [], []
    all_group_true, all_group_pred, all_group_probs = [], [], []
    for item in output:
        logits, y, stay = item[0], item[1], item[2]
        y_group = y[:, 0].detach().cpu().numpy()
        y_icd = y[:, 1].detach().cpu().numpy()
        icd_mask = y_icd >= 0
        if not icd_mask.any():
            continue
        group_probs = torch.softmax(logits['group'].detach().cpu(), dim=-1).numpy()[icd_mask]
        group_preds = np.argmax(group_probs, axis=-1)
        probs = torch.softmax(logits['icd'].detach().cpu(), dim=-1).numpy()[icd_mask]
        preds = np.argmax(probs, axis=-1)
        trues = y_icd[icd_mask]
        stays = np.asarray(stay)[icd_mask] if len(stay) == len(icd_mask) else np.arange(len(trues))
        all_hadms.extend(stays.tolist())
        all_icd_true.extend(trues.tolist())
        all_icd_pred.extend(preds.tolist())
        all_icd_probs.extend(probs.tolist())
        all_group_true.extend(y_group[icd_mask].astype(int).tolist())
        all_group_pred.extend(group_preds.astype(int).tolist())
        all_group_probs.extend(group_probs.tolist())

    if all_icd_true:
        run_icd_diagnostic_analysis(
            all_hadms=all_hadms,
            all_trues=np.asarray(all_icd_true, dtype=int),
            all_preds=np.asarray(all_icd_pred, dtype=int),
            all_probs=np.vstack(all_icd_probs),
            class_names=icd_class_names,
            output_dir=args.output_dir,
            min_support=10,
            icd_to_group=getattr(args, 'icd_to_group', None),
            group_trues=np.asarray(all_group_true, dtype=int),
            group_preds=np.asarray(all_group_pred, dtype=int),
            group_probs=np.vstack(all_group_probs),
            group_class_names=group_class_names,
            metadata_csv=getattr(args, 'metadata_csv', None),
        )

def run_loader_eval(model, trainer, loader, args, title):
    logging.info(f"Starting prediction: {title}")
    output = trainer.predict(model, dataloaders=loader)

    print(f"\n--- Eval results: {title} ---")
    if getattr(args, 'multitask', False):
        main_score, scores = evaluate_multitask_predict_output(
            output,
            icd_only=getattr(args, 'icd_only', False),
            score_mode=getattr(args, 'multitask_score', 'icd'),
            icd_id_to_label=getattr(args, 'icd_id_to_label', None),
            icd_to_group=getattr(args, 'icd_to_group', None),
        )
        collect_multitask_icd_diagnostics(output, args)
    else:
        main_score, scores = evaluate_predict_output(output, args.task)
        class_names = load_class_names(getattr(args, 'label_map_path', ''))
        collect_single_head_diagnostics(output, args.output_dir, class_names)

    print(f"[eval] main_score={main_score:.4f} scores={scores}")
    return main_score, scores


def get_eval_loader_for_split(dm, args):
    split = getattr(args, 'eval_split', 'test')
    if split == 'test':
        return dm.test_dataloader()
    if split == 'val':
        return dm.val_dataloader()
    if split == 'train':
        return DataLoader(
            dm.train_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=dm.my_collate_fn,
        )
    raise ValueError(f"Unsupported --eval_split={split}")


def main():
    # DataModule.setup() mutates args for bone_class metadata-inferred class counts.
    dm = ExpDataModule(args)
    dm.setup()

    model = ExpModule(args)
    load_eval_checkpoint(model, args.load_ckpt)
    model.eval()

    trainer = init_trainer(args)
    run_loader_eval(model, trainer, get_eval_loader_for_split(dm, args), args, title=getattr(args, 'eval_split', 'test'))

    if getattr(args, 'eval_missing_image', False) and args.task == 'bone_class':
        run_loader_eval(
            model,
            trainer,
            dm.test_dataloader_missing_image(),
            args,
            title='test_missing_image',
        )


if __name__ == '__main__':
    main()
