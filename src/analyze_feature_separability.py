#!/usr/bin/env python3
"""Visualize private bone-disease feature separability for text/image/fused offline features.

This script uses saved Qwen token embeddings, not the trained ARMOUR checkpoint. It
helps answer: are minority ICD classes embedded near majority classes before fusion?

Outputs:
  - PCA/t-SNE scatter plots for text, image, and combined features
  - class centroid nearest-neighbor tables
  - per-class compactness/separation summary
"""

import argparse
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata_csv", default="data/private/processed_metadata_multitask.csv")
    parser.add_argument("--txt_encode_path", default="data/private/notes_token_encoded.p")
    parser.add_argument("--img_encode_path", default="data/private/images_token_encoded.p.shards")
    parser.add_argument("--label_col", default="label_icd")
    parser.add_argument("--label_text_col", default="label_icd_text")
    parser.add_argument("--output_dir", default="output/feature_analysis_icd")
    parser.add_argument("--max_total_img_tokens", type=int, default=128)
    parser.add_argument("--max_txt_tokens", type=int, default=96)
    parser.add_argument("--min_class_count", type=int, default=20)
    parser.add_argument("--max_samples_per_class", type=int, default=300)
    parser.add_argument("--focus_labels", default="", help="Comma-separated label ids or texts to emphasize.")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--no_tsne", action="store_true")
    parser.add_argument("--max_tsne_samples", type=int, default=3000,
                        help="Maximum sampled points for t-SNE plots to avoid RAM/time blowups.")
    return parser.parse_args()


def load_pickle_df(path):
    with open(path, "rb") as f:
        obj = pickle.load(f)
    return obj if isinstance(obj, pd.DataFrame) else pd.DataFrame(obj)


def iter_shard_records(path):
    if os.path.isdir(path):
        shard_paths = [
            os.path.join(path, name)
            for name in sorted(os.listdir(path))
            if name.endswith(".p")
        ]
        if not shard_paths:
            raise FileNotFoundError(f"No .p shards in {path}")
        for shard_idx, shard_path in enumerate(shard_paths, start=1):
            df = load_pickle_df(shard_path)
            for record in df.to_dict("records"):
                yield record
            if shard_idx % 20 == 0 or shard_idx == len(shard_paths):
                print(f"  streamed image shard {shard_idx}/{len(shard_paths)}")
            del df
    else:
        df = load_pickle_df(path)
        for record in df.to_dict("records"):
            yield record
        del df


def mean_pool(feat, max_tokens=0):
    if feat is None:
        return None
    arr = np.asarray(feat, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[0] == 0:
        return None
    if max_tokens and max_tokens > 0:
        arr = arr[:max_tokens]
    return arr.mean(axis=0)


def build_image_vectors(path, max_tokens, needed_hadms):
    # Stream shards and keep only selected HADM_IDs. This avoids loading every
    # encoded image row into RAM just to visualize a balanced sample.
    needed_hadms = {str(x) for x in needed_hadms}
    sums = {}
    counts = {}
    used_tokens = {}
    for row in iter_shard_records(path):
        hadm = str(row.get("HADM_ID"))
        if hadm not in needed_hadms:
            continue
        feat = row.get("vector")
        if feat is None:
            continue
        arr = np.asarray(feat, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[0] == 0:
            continue
        current_used = used_tokens.get(hadm, 0)
        if max_tokens and max_tokens > 0:
            remaining = max_tokens - current_used
            if remaining <= 0:
                continue
            arr = arr[:remaining]
        if arr.shape[0] == 0:
            continue
        sums[hadm] = arr.sum(axis=0) if hadm not in sums else sums[hadm] + arr.sum(axis=0)
        counts[hadm] = counts.get(hadm, 0) + arr.shape[0]
        used_tokens[hadm] = current_used + arr.shape[0]
    return {hadm: sums[hadm] / max(counts[hadm], 1) for hadm in sums}


def balanced_sample(df, label_col, max_per_class, seed):
    rng = np.random.default_rng(seed)
    pieces = []
    for _, group in df.groupby(label_col):
        if len(group) > max_per_class:
            idx = rng.choice(group.index.to_numpy(), size=max_per_class, replace=False)
            pieces.append(group.loc[idx])
        else:
            pieces.append(group)
    return pd.concat(pieces, ignore_index=True)


def make_embedding_plot(X, labels, label_texts, counts, title, output_path, method="pca", focus=set(), seed=3407):
    if method == "pca":
        coords = PCA(n_components=2, random_state=seed).fit_transform(X)
    else:
        perplexity = min(30, max(5, (len(X) - 1) // 3))
        coords = TSNE(n_components=2, perplexity=perplexity, init="pca", learning_rate="auto", random_state=seed).fit_transform(X)

    unique_labels = sorted(np.unique(labels))
    cmap = plt.get_cmap("tab20")
    plt.figure(figsize=(12, 9))
    for i, label in enumerate(unique_labels):
        mask = labels == label
        text = str(label_texts.get(label, label))
        size = 42 if label in focus or text in focus else 13
        alpha = 0.9 if label in focus or text in focus else 0.45
        plt.scatter(
            coords[mask, 0], coords[mask, 1], s=size, alpha=alpha,
            color=cmap(i % 20), label=f"{label}: {text} (n={counts.get(label, 0)})"
        )
    plt.title(title)
    plt.xlabel(f"{method.upper()}-1")
    plt.ylabel(f"{method.upper()}-2")
    plt.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8, markerscale=1.4)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def centroid_analysis(X, labels, label_texts, output_prefix):
    rows = []
    centroids = {}
    for label in sorted(np.unique(labels)):
        cls = X[labels == label]
        centroids[label] = cls.mean(axis=0)
    centroid_labels = list(centroids.keys())
    C = np.vstack([centroids[label] for label in centroid_labels])
    dist = pairwise_distances(C, metric="cosine")

    for i, label in enumerate(centroid_labels):
        order = np.argsort(dist[i])
        neighbors = [j for j in order if j != i][:5]
        cls = X[labels == label]
        within = pairwise_distances(cls, centroids[label][None, :], metric="cosine").mean()
        nearest = neighbors[0]
        rows.append({
            "label": label,
            "label_text": label_texts.get(label, str(label)),
            "support_used": int((labels == label).sum()),
            "mean_distance_to_own_centroid": float(within),
            "nearest_label": centroid_labels[nearest],
            "nearest_label_text": label_texts.get(centroid_labels[nearest], str(centroid_labels[nearest])),
            "nearest_centroid_cosine_distance": float(dist[i, nearest]),
            "five_nearest": "; ".join(
                f"{centroid_labels[j]}:{label_texts.get(centroid_labels[j], centroid_labels[j])}({dist[i,j]:.3f})"
                for j in neighbors
            ),
        })
    pd.DataFrame(rows).to_csv(f"{output_prefix}_centroid_neighbors.csv", index=False)


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(args.metadata_csv)
    metadata["HADM_ID"] = metadata["HADM_ID"].astype(str)
    metadata = metadata[metadata[args.label_col].astype(int) >= 0].copy()
    metadata[args.label_col] = metadata[args.label_col].astype(int)

    counts_all = metadata[args.label_col].value_counts().to_dict()
    keep_labels = [label for label, count in counts_all.items() if count >= args.min_class_count]
    metadata = metadata[metadata[args.label_col].isin(keep_labels)].copy()
    metadata = balanced_sample(metadata, args.label_col, args.max_samples_per_class, args.seed)

    label_texts = metadata.groupby(args.label_col)[args.label_text_col].agg(lambda x: x.dropna().astype(str).iloc[0] if len(x.dropna()) else "").to_dict()
    counts_used = metadata[args.label_col].value_counts().to_dict()

    focus = set()
    if args.focus_labels.strip():
        for item in args.focus_labels.split(","):
            item = item.strip()
            if not item:
                continue
            try:
                focus.add(int(item))
            except ValueError:
                focus.add(item)

    print(f"Loading text features from {args.txt_encode_path}")
    txt_df = load_pickle_df(args.txt_encode_path)
    txt_df["HADM_ID"] = txt_df["HADM_ID"].astype(str)
    txt_map = {
        row["HADM_ID"]: mean_pool(row["vector"], args.max_txt_tokens)
        for row in txt_df.to_dict("records")
    }
    del txt_df

    needed_hadms = set(metadata["HADM_ID"].astype(str).tolist())
    print(f"Loading image features from {args.img_encode_path} for {len(needed_hadms)} sampled HADM_IDs")
    img_map = build_image_vectors(args.img_encode_path, args.max_total_img_tokens, needed_hadms)

    rows = []
    X_text, X_img, X_both, labels = [], [], [], []
    for row in metadata.to_dict("records"):
        hadm = str(row["HADM_ID"])
        txt = txt_map.get(hadm)
        img = img_map.get(hadm)
        if txt is None and img is None:
            continue
        if txt is None:
            txt = np.zeros(3584, dtype=np.float32)
        if img is None:
            img = np.zeros(3584, dtype=np.float32)
        X_text.append(txt)
        X_img.append(img)
        X_both.append(np.concatenate([txt, img], axis=0))
        labels.append(int(row[args.label_col]))
        rows.append(row)

    labels = np.asarray(labels)
    feature_sets = {
        "text": np.vstack(X_text),
        "image": np.vstack(X_img),
        "text_image_concat": np.vstack(X_both),
    }

    summary_rows = []
    for name, X in feature_sets.items():
        X = StandardScaler().fit_transform(X)
        np.save(out_dir / f"{name}_features_sampled.npy", X.astype(np.float32))
        make_embedding_plot(
            X, labels, label_texts, counts_used,
            title=f"{args.label_col} {name} PCA feature map",
            output_path=out_dir / f"{name}_pca.png",
            method="pca", focus=focus, seed=args.seed,
        )
        if not args.no_tsne:
            if len(X) > args.max_tsne_samples:
                rng = np.random.default_rng(args.seed)
                idx = rng.choice(np.arange(len(X)), size=args.max_tsne_samples, replace=False)
                X_tsne = X[idx]
                labels_tsne = labels[idx]
            else:
                X_tsne = X
                labels_tsne = labels
            make_embedding_plot(
                X_tsne, labels_tsne, label_texts, counts_used,
                title=f"{args.label_col} {name} t-SNE feature map",
                output_path=out_dir / f"{name}_tsne.png",
                method="tsne", focus=focus, seed=args.seed,
            )
        centroid_analysis(X, labels, label_texts, str(out_dir / name))
        for label in sorted(np.unique(labels)):
            cls = X[labels == label]
            centroid = cls.mean(axis=0, keepdims=True)
            within = pairwise_distances(cls, centroid, metric="cosine").mean()
            summary_rows.append({
                "feature_set": name,
                "label": label,
                "label_text": label_texts.get(label, str(label)),
                "support_used": int((labels == label).sum()),
                "mean_cosine_distance_to_centroid": float(within),
            })

    pd.DataFrame(rows).to_csv(out_dir / "sampled_rows.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(out_dir / "class_compactness_summary.csv", index=False)
    print(f"Saved feature analysis to {out_dir}")


if __name__ == "__main__":
    main()
