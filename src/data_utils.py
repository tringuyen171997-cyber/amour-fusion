import numpy as np 
import pandas as pd 
from tqdm import tqdm

import torch, os, pickle, re

from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

import pytorch_lightning as pl

from icd_utils import infer_id_to_icd_code



def _pickle_to_df(path):
    with open(path, 'rb') as f:
        obj = pickle.load(f)
    if isinstance(obj, pd.DataFrame):
        return obj
    return pd.DataFrame(obj)


def load_encoded_pickle_or_shards(path):
    if os.path.isdir(path):
        shard_paths = sorted(
            os.path.join(path, name)
            for name in os.listdir(path)
            if name.endswith('.p')
        )
        if not shard_paths:
            raise FileNotFoundError(f"No .p shard files found in {path}")
        frames = [_pickle_to_df(shard_path) for shard_path in shard_paths]
        return pd.concat(frames, ignore_index=True)
    return _pickle_to_df(path)


def _append_capped_feature(store, hadm, feat, max_tokens, embed_dim=3584):
    if feat is None:
        return
    arr = np.asarray(feat)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[-1] != embed_dim:
        raise ValueError(f"Expected image feature [N, {embed_dim}], got {arr.shape}")

    existing = store.get(hadm)
    existing_len = 0 if existing is None else existing.shape[0]
    if max_tokens and max_tokens > 0:
        remaining = max_tokens - existing_len
        if remaining <= 0:
            return
        arr = arr[:remaining]
    if arr.shape[0] == 0:
        return
    arr = np.asarray(arr, dtype=np.float16)
    store[hadm] = arr if existing is None else np.concatenate([existing, arr], axis=0)


def load_bone_text_features(path, max_tokens=128, embed_dim=3584):
    df = load_encoded_pickle_or_shards(path)
    out = {}
    for record in df.to_dict('records'):
        hadm = str(record.get('HADM_ID'))
        feat = record.get('vector')
        if feat is None:
            continue
        arr = np.asarray(feat)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[-1] != embed_dim:
            raise ValueError(f"Expected text feature [N, {embed_dim}], got {arr.shape}")
        if max_tokens and max_tokens > 0:
            arr = arr[:max_tokens]
        out[hadm] = np.asarray(arr, dtype=np.float16)
    del df
    print(f"[load_bone_text_features] loaded {len(out)} HADM_IDs")
    return out


def load_bone_image_features(path, max_tokens=256, embed_dim=3584):
    if not os.path.isdir(path):
        df = load_encoded_pickle_or_shards(path)
        by_hadm = {}
        for record in df.to_dict('records'):
            hadm = str(record.get('HADM_ID'))
            _append_capped_feature(by_hadm, hadm, record.get('vector'), max_tokens=max_tokens, embed_dim=embed_dim)
        del df
        print(f"[load_bone_image_features] loaded {len(by_hadm)} HADM_IDs from pickle")
        return by_hadm

    shard_paths = sorted(
        os.path.join(path, name)
        for name in os.listdir(path)
        if name.endswith('.p')
    )
    if not shard_paths:
        raise FileNotFoundError(f"No .p shard files found in {path}")

    by_hadm = {}
    missing_hadms = set()
    for shard_idx, shard_path in enumerate(shard_paths, start=1):
        df = _pickle_to_df(shard_path)
        for record in df.to_dict('records'):
            hadm = str(record.get('HADM_ID'))
            feat = record.get('vector')
            if feat is None:
                missing_hadms.add(hadm)
                continue
            _append_capped_feature(by_hadm, hadm, feat, max_tokens=max_tokens, embed_dim=embed_dim)
        if shard_idx % 20 == 0 or shard_idx == len(shard_paths):
            print(f"[load_bone_image_features] loaded {shard_idx}/{len(shard_paths)} shards; "
                  f"compacted {len(by_hadm)} HADM_IDs")

    for hadm in missing_hadms - set(by_hadm):
        by_hadm[hadm] = None
    return by_hadm

class ExpDataModule(pl.LightningDataModule):
    def __init__(self, args):
        super().__init__()

        self.task = args.task
        # task/input config
        self.target = _task2target(args.task) # e.g., MORT_HOSP
        self.modality = args.modality # default to both
        self.batch_size = args.batch_size
        self.silent = args.silent
        self.trim_cohort = args.trim_cohort

        self.use_weighted_sampler = getattr(args, 'use_weighted_sampler', False)
        self.sampler_smoothing = getattr(args, 'sampler_smoothing', 0.4)
        self.icd_weight_smoothing = getattr(args, 'icd_weight_smoothing', self.sampler_smoothing)
        self.img_dropout_prob = getattr(args, 'img_dropout_prob', 0.0)

        # self.note_encode_dir = args.note_encode_dir
        self.note_encode_name = args.note_encode_name

        root_dir = os.path.abspath(args.root_dir)
        self.root_dir = root_dir

        if self.task == 'bone_class':
            metadata_df = pd.read_csv(args.metadata_csv)
            self.multitask = getattr(args, 'multitask', False)
            self.group_label_col = getattr(args, 'group_label_col', 'label_group')
            self.icd_label_col = getattr(args, 'icd_label_col', 'label_icd')

            if self.multitask:
                _validate_bone_multitask_metadata(
                    metadata_df, args.metadata_csv, self.group_label_col, self.icd_label_col
                )
                inferred_group_classes = int(metadata_df[self.group_label_col].astype(int).max()) + 1
                icd_labeled = metadata_df[metadata_df[self.icd_label_col].astype(int) >= 0]
                if len(icd_labeled) == 0:
                    raise ValueError(f"{args.metadata_csv} has no diagnosis-labeled rows for multitask eval/training.")
                inferred_icd_classes = int(icd_labeled[self.icd_label_col].astype(int).max()) + 1

                if getattr(args, 'group_num_classes', 0) in (0, None):
                    args.group_num_classes = inferred_group_classes
                if getattr(args, 'icd_num_classes', 0) in (0, None):
                    args.icd_num_classes = inferred_icd_classes
                args.num_classes = args.group_num_classes

                icd_to_group = []
                for icd_id in range(args.icd_num_classes):
                    subset = metadata_df[
                        metadata_df[self.icd_label_col].astype(int) == icd_id
                    ][self.group_label_col].astype(int)
                    icd_to_group.append(0 if len(subset) == 0 else int(subset.value_counts().idxmax()))
                args.icd_to_group = icd_to_group
                if 'label_icd_text' in metadata_df.columns:
                    inferred_fine_labels = infer_id_to_icd_code(
                        metadata_df,
                        icd_label_col=self.icd_label_col,
                        code_col='label_icd_text',
                        num_classes=args.icd_num_classes,
                    )
                else:
                    inferred_fine_labels = [str(i) for i in range(args.icd_num_classes)]
                args.fine_label_is_icd = all(
                    re.fullmatch(r"[A-Z]\d{2}", str(label).upper())
                    for label in inferred_fine_labels
                )
                args.icd_id_to_label = inferred_fine_labels if args.fine_label_is_icd else None
                args.fine_id_to_label = inferred_fine_labels
                print(f"[multitask] inferred group classes={args.group_num_classes}, "
                      f"diagnosis classes={args.icd_num_classes}")
                if getattr(args, 'icd_only', False):
                    before = len(metadata_df)
                    metadata_df = icd_labeled.copy()
                    print(f"[diagnosis_only] using {len(metadata_df)}/{before} rows with diagnosis labels")
            else:
                if getattr(args, 'icd_only', False):
                    raise ValueError("--icd_only requires --multitask.")
                _validate_bone_metadata(metadata_df, args.metadata_csv)
                inferred_num_classes = int(metadata_df['label'].max()) + 1
                if getattr(args, 'num_classes', 0) in (0, None):
                    args.num_classes = inferred_num_classes
                elif int(args.num_classes) != inferred_num_classes:
                    raise ValueError(
                        f"--num_classes={args.num_classes} does not match labels in "
                        f"{args.metadata_csv}: inferred {inferred_num_classes}"
                    )
            self.max_total_img_tokens = getattr(args, 'max_total_img_tokens', 256)
            self.img_feat_dim = getattr(args, 'img_feat_dim', 3584)
            self.txt_feat_dim = getattr(args, 'txt_feat_dim', 3584)
            # Filter rows by split
            self.train_df = metadata_df[metadata_df['split'] == 'train']
            self.val_df = metadata_df[metadata_df['split'] == 'val']
            self.test_df = metadata_df[metadata_df['split'] == 'test']
            
            self.data_txt = load_bone_text_features(
                args.txt_encode_path,
                max_tokens=getattr(args, 'max_txt_tokens', 128),
                embed_dim=getattr(args, 'txt_feat_dim', 3584),
            )
            self.data_img = load_bone_image_features(
                args.img_encode_path,
                max_tokens=self.max_total_img_tokens,
                embed_dim=getattr(args, 'img_feat_dim', 3584),
            )
                
            self.my_collate_fn = collate_both_bone
            
            if args.debug:
                self.train_df, self.val_df, self.test_df = [df.head(5) for df in [self.train_df, self.val_df, self.test_df]]
        else:
            # cohort df 
            cohort_name = _task2cohort(args.task)
            if not args.trim_cohort:
                all_cohort_df = pd.read_pickle(os.path.join(root_dir, 'data/cohort', f'splits_{cohort_name}.p'))
            else:
                all_cohort_df = pd.read_pickle(os.path.join(root_dir, 'data/cohort', f'trim_splits_{cohort_name}.p'))

            self.train_df, self.val_df, self.test_df = all_cohort_df['train'], all_cohort_df['val'], all_cohort_df['test']
            if args.debug:
                self.train_df, self.val_df, self.test_df = [df.head(200) for df in [self.train_df, self.val_df, self.test_df]]

            if args.train_size_frac < 1:
                # use frac of all train data
                num_sample = int(len(self.train_df) * args.train_size_frac)
                self.train_df = self.train_df.head(num_sample)


            if self.modality == 'both':
                self.my_collate_fn = collate_both

                self.data_txt = pd.read_pickle(os.path.join(root_dir, 'data/notes_encoded', f'{cohort_name}_df_{self.note_encode_name}.p' ))
                self.data_ts  = pd.read_pickle(os.path.join(root_dir, 'data/measurements', f'{cohort_name}_hourly.p'))
                self.X_mean = get_X_mean(self.data_ts[0])

            elif self.modality == 'struct':
                self.my_collate_fn = collate_ts

                self.data_ts  = pd.read_pickle(os.path.join(root_dir, 'data/measurements', f'{cohort_name}_hourly.p'))
                self.X_mean = get_X_mean(self.data_ts[0])

            elif self.modality == 'text':
                self.my_collate_fn = collate_txt

                self.data_txt = pd.read_pickle(os.path.join(root_dir, 'data/notes_encoded', f'{cohort_name}_df_{self.note_encode_name}.p' ))
    

    def init_datasets(self, cohort_df_list):

        if self.task == 'bone_class':
            target_str = 'trim_missing' if self.trim_cohort else self.target
            # cohort_df_list is always [train_df] or [train_df, val_df, test_df] in that order
            is_train_flags = [True] + [False] * (len(cohort_df_list) - 1) if len(cohort_df_list) > 1 else [False]
            dataset_list = [
                BoneDataset(
                    target_str, cohort_df, self.data_txt, self.data_img, self.silent,
                    img_dropout_prob=self.img_dropout_prob, is_train=is_train,
                    max_total_img_tokens=getattr(self, 'max_total_img_tokens', 256),
                    multitask=getattr(self, 'multitask', False),
                    group_label_col=getattr(self, 'group_label_col', 'label_group'),
                    icd_label_col=getattr(self, 'icd_label_col', 'label_icd'),
                    img_feat_dim=getattr(self, 'img_feat_dim', 3584),
                    txt_feat_dim=getattr(self, 'txt_feat_dim', 3584),
                )
                for cohort_df, is_train in zip(cohort_df_list, is_train_flags)
            ]
        elif self.modality == 'struct':
            dataset_list = [
                StructDataset(self.target, cohort_df, data_df, self.silent)
                for cohort_df, data_df in zip(cohort_df_list, self.data_ts)
            ] 
        elif self.modality == 'text':
            dataset_list = [
                TextDataset(self.target, cohort_df, self.data_txt, silent=self.silent)
                for cohort_df in cohort_df_list
            ]
        elif self.modality == 'both':
            dataset_list = [
                BimodalDataset(self.target, cohort_df, [self.data_txt, data_df], silent=self.silent)
                for cohort_df, data_df in zip(cohort_df_list, self.data_ts)
            ]
        else:
            raise NotImplementedError

        return dataset_list


    def setup(self, stage=None):
        if stage == None:
            self.train_dataset, self.val_dataset, self.test_dataset = self.init_datasets(
                [self.train_df, self.val_df, self.test_df]
            )

        elif stage == 'test':
            if self.task == 'bone_class':
                self.test_dataset = self.init_datasets([self.test_df])[0]
            else:
                self.test_dataset = BimodalDataset(self.target, self.test_df, [self.data_txt, self.data_ts[-1]], silent=self.silent )


    # def train_dataloader(self, bsize=None):
    #     batch_size = bsize if bsize else self.batch_size
    #     return DataLoader(self.train_dataset, batch_size=batch_size, shuffle=True, collate_fn=self.my_collate_fn, drop_last=True)

    def train_dataloader(self, bsize=None):
        batch_size = bsize if bsize else self.batch_size
        
        if self.task == 'bone_class' and getattr(self, 'use_weighted_sampler', False):
            from torch.utils.data import WeightedRandomSampler

            if getattr(self, 'multitask', False):
                group_labels = []
                icd_labels = []
                for sample in self.train_dataset.data:
                    group_label, icd_label = sample[1]
                    group_labels.append(int(group_label))
                    icd_labels.append(int(icd_label))

                group_counts = np.bincount(group_labels, minlength=max(group_labels) + 1)
                group_counts = np.where(group_counts == 0, 1, group_counts)
                group_weights = 1.0 / (group_counts ** self.sampler_smoothing)

                icd_labeled = [label for label in icd_labels if label >= 0]
                if icd_labeled:
                    icd_smoothing = getattr(self, 'icd_weight_smoothing', self.sampler_smoothing)
                    icd_counts = np.bincount(icd_labeled, minlength=max(icd_labeled) + 1)
                    icd_counts = np.where(icd_counts == 0, 1, icd_counts)
                    icd_weights = 1.0 / (icd_counts ** icd_smoothing)
                else:
                    icd_counts = np.array([1])
                    icd_weights = np.array([1.0])

                sample_weights = []
                for group_label, icd_label in zip(group_labels, icd_labels):
                    if icd_label >= 0:
                        sample_weights.append(float(icd_weights[icd_label]))
                    else:
                        sample_weights.append(float(group_weights[group_label]))

                print(f"[use_weighted_sampler multitask] group counts: {group_counts.tolist()}")
                print(f"[use_weighted_sampler multitask] diagnosis counts: {icd_counts.tolist()}")
                print(f"[use_weighted_sampler multitask] group smoothing={self.sampler_smoothing}, "
                      f"diagnosis smoothing={getattr(self, 'icd_weight_smoothing', self.sampler_smoothing)}")
            else:
                train_labels = [int(sample[1]) for sample in self.train_dataset.data]
                class_counts = np.bincount(train_labels, minlength=max(train_labels) + 1)
                class_counts = np.where(class_counts == 0, 1, class_counts)
                class_weights = 1.0 / (class_counts ** self.sampler_smoothing)
                sample_weights = [class_weights[label] for label in train_labels]

                print(f"[use_weighted_sampler] class counts: {class_counts.tolist()}")
                print(f"[use_weighted_sampler] sampler smoothing={self.sampler_smoothing}, "
                      f"per-class weight: {[round(w,3) for w in class_weights]}")

            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(sample_weights),
                replacement=True
            )

            return DataLoader(
                self.train_dataset,
                batch_size=batch_size,
                sampler=sampler,
                collate_fn=self.my_collate_fn,
                drop_last=True,
                num_workers=4,
                pin_memory=True,
            )

        return DataLoader(
            self.train_dataset, batch_size=batch_size, shuffle=True, collate_fn=self.my_collate_fn, drop_last=True
        )

    def val_dataloader(self, bsize=None):
        batch_size = bsize if bsize else self.batch_size
        return DataLoader(self.val_dataset, batch_size=batch_size, shuffle=False, collate_fn=self.my_collate_fn)
    def test_dataloader(self, bsize=None):
        batch_size = bsize if bsize else self.batch_size
        return DataLoader(self.test_dataset, batch_size=batch_size, shuffle=False, collate_fn=self.my_collate_fn)

    def test_dataloader_missing_image(self, bsize=None):
        """Eval-only dataloader that forces every image to be treated as missing,
        to measure how well the model degrades to text-only inference.
        Only valid for task == 'bone_class'."""
        assert self.task == 'bone_class', "missing-image eval only implemented for bone_class"
        batch_size = bsize if bsize else self.batch_size
        target_str = 'trim_missing' if self.trim_cohort else self.target
        forced_missing_dataset = BoneDataset(
            target_str, self.test_df, self.data_txt, self.data_img, self.silent,
            img_dropout_prob=1.0, is_train=True,  # is_train=True just to make the dropout prob active; it still only touches img
            max_total_img_tokens=getattr(self, 'max_total_img_tokens', 256),
            multitask=getattr(self, 'multitask', False),
            group_label_col=getattr(self, 'group_label_col', 'label_group'),
            icd_label_col=getattr(self, 'icd_label_col', 'label_icd'),
            img_feat_dim=getattr(self, 'img_feat_dim', 3584),
            txt_feat_dim=getattr(self, 'txt_feat_dim', 3584),
        )
        return DataLoader(forced_missing_dataset, batch_size=batch_size, shuffle=False, collate_fn=self.my_collate_fn)


def _validate_bone_multitask_metadata(metadata_df, metadata_csv, group_col, icd_col):
    required = {'HADM_ID', 'clinical_note', 'split', group_col, icd_col}
    missing = required.difference(metadata_df.columns)
    if missing:
        raise ValueError(f"{metadata_csv} is missing required multitask columns: {sorted(missing)}")

    for col in (group_col, icd_col):
        if metadata_df[col].isna().any():
            raise ValueError(f"{metadata_csv} contains missing labels in {col}")
        labels = sorted(metadata_df[col].astype(int).unique().tolist())
        if col == icd_col:
            labels = [x for x in labels if x >= 0]
        expected = list(range(max(labels) + 1)) if labels else []
        if labels != expected:
            raise ValueError(
                f"{metadata_csv} {col} labels must be contiguous integers starting at 0; got {labels[:20]}"
            )

    valid_splits = {'train', 'val', 'test'}
    unknown_splits = sorted(set(metadata_df['split'].dropna()) - valid_splits)
    if unknown_splits:
        raise ValueError(f"{metadata_csv} has unsupported split values: {unknown_splits}")


def _validate_bone_metadata(metadata_df, metadata_csv):
    required = {'HADM_ID', 'clinical_note', 'label', 'split'}
    missing = required.difference(metadata_df.columns)
    if missing:
        raise ValueError(f"{metadata_csv} is missing required columns: {sorted(missing)}")

    if metadata_df['label'].isna().any():
        raise ValueError(f"{metadata_csv} contains missing labels")

    labels = sorted(metadata_df['label'].astype(int).unique().tolist())
    expected = list(range(max(labels) + 1)) if labels else []
    if labels != expected:
        raise ValueError(
            f"{metadata_csv} labels must be contiguous integers starting at 0; "
            f"got {labels[:20]}{'...' if len(labels) > 20 else ''}"
        )

    valid_splits = {'train', 'val', 'test'}
    unknown_splits = sorted(set(metadata_df['split'].dropna()) - valid_splits)
    if unknown_splits:
        raise ValueError(f"{metadata_csv} has unsupported split values: {unknown_splits}")


def _task2target(task):
    if task in ['ms_drg', 'apr_drg']:
        target = 'DRG'
    else:
        target = task.upper()
    return target

def _task2cohort(task):
    if 'ms' in task:
        cohort = 'drg_ms'
    elif 'apr' in task:
        cohort = 'drg_apr'
    else:
        cohort = 'mextract'
    return cohort
    


def collate_txt(batch):

    notes = []
    masks = []
    for b in batch:
        n = b[0]
        if len(n) > 0 and isinstance(n, list):
            notes.append(torch.tensor(np.array(n)))
            masks.append(torch.ones(len(n)).long())
        else:
            notes.append(torch.zeros(0, 768))
            masks.append(torch.zeros(1))

    # notes = [ torch.tensor(np.array(b[0])) for b in batch ]
    # masks = [ torch.ones(n.size(0)).long() for n in notes ]

    notes = pad_sequence(notes, batch_first=True)
    masks = pad_sequence(masks, batch_first=True)

    labels = torch.tensor(np.array([ b[1] for b in batch ]))
    stays  = np.array([ b[2] for b in batch ])

    return notes, labels, masks, stays


def collate_ts(batch):

    input_window = batch[0][-1]

    series = []
    masks = []
    for b in batch:
        x = b[0]
        if x is not None:
            series.append(x)
            masks.append(np.ones(input_window))
        else:
            series.append(np.zeros((input_window, 312)))
            masks.append(np.zeros(input_window))

    series = torch.tensor(np.array(series))
    masks = torch.tensor(np.array(masks)).long()

    labels = torch.tensor(np.array([ b[1] for b in batch ]))
    stays  = np.array([ b[2] for b in batch ])

    return series, labels, masks, stays


def collate_both(batch):

    # ts 
    input_window = batch[0][-1]

    series = []
    masks_ts = []
    for b in batch:
        x = b[0][0]
        if x is not None:
            series.append(x)
            masks_ts.append(np.ones(input_window))
        else:
            series.append(np.zeros((input_window, 312)))
            masks_ts.append(np.zeros(input_window))

    series = torch.tensor(np.array(series))
    masks_ts = torch.tensor(np.array(masks_ts)).long()

    # txt
    notes = []
    masks_txt = []
    for b in batch:
        n = b[0][1]
        if len(n) > 0 and isinstance(n, list):
            notes.append(torch.tensor(np.array(n)))
            masks_txt.append(torch.ones(len(n)).long())
        else:
            notes.append(torch.zeros(0, 768))
            masks_txt.append(torch.zeros(1))

    notes = pad_sequence(notes, batch_first=True)
    masks_txt = pad_sequence(masks_txt, batch_first=True)

    # others
    labels = torch.tensor(np.array([ b[1] for b in batch ]))
    stays  = np.array([ b[2] for b in batch ])

    return (series, notes), labels, (masks_ts, masks_txt), stays


class TemplateDataset(Dataset):
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return self.data[idx]


class TextDataset(TemplateDataset):
    def __init__(self, target, cohort_df, note_df, max_num_note=31, silent=False):
        super().__init__()

        self.data = []
        input_window = 48 if target == 'DRG' else 24

        for _, row in tqdm(cohort_df.reset_index().iterrows(), total=len(cohort_df), disable=silent):
            
            x, hadm = _query_note(row, note_df)
            x = x[::-1][:max_num_note] # keep latest note first 

            y = row[target]
            self.data.append([x, y, hadm, input_window])


class StructDataset(TemplateDataset):
    def __init__(self, target, cohort_df, ts_df, silent=False):
        super().__init__()

        self.data = []
        input_window = 48 if target == 'DRG' else 24

        for _, row in tqdm(cohort_df.reset_index().iterrows(), total=len(cohort_df), disable=silent):

            x, hadm = _query_ts(row, ts_df)

            y = row[target]
            self.data.append([x, y, hadm, input_window])



class BimodalDataset(TemplateDataset):
    def __init__(self, target, cohort_df, data_dfs, max_num_note=31, silent=False):
        super().__init__()

        assert len(data_dfs) == 2
        note_df, ts_df = data_dfs

        self.data = []
        input_window = 48 if target == 'DRG' else 24

        for _, row in tqdm(cohort_df.reset_index().iterrows(), total=len(cohort_df), disable=silent):

            x_ts, hadm = _query_ts(row, ts_df)
            x_txt, hadm2=_query_note(row, note_df)
            x_txt = x_txt[::-1][:max_num_note] # keep latest note first 

            assert hadm == hadm2 

            y = row[target]
            self.data.append([(x_ts, x_txt), y, hadm, input_window])



def _query_ts(row, ts_df):
    subj, hadm, icu = row['SUBJECT_ID'], row['HADM_ID'], row['ICUSTAY_ID']
    msk = id_msk(ts_df, subj, hadm, icu)

    if msk.any() == False:
        return None, hadm

    else:
        x = ts_df[msk].values
        return x, hadm 


def _query_note(row, note_df):
    hadm = row['HADM_ID']
    msk = note_df['HADM_ID'] == hadm

    if msk.any() == False:
        return [], hadm

    else:
        x = note_df[msk]['vector'].tolist()
        return x, hadm




def id_msk(df, subj, hadm, icu):
    msk1 = df.index.get_level_values('subject_id') == subj
    msk2 = df.index.get_level_values('hadm_id') == hadm
    msk3 = df.index.get_level_values('icustay_id') == icu
    return msk1 & msk2 & msk3

def to_3D_tensor(df):
    idx = pd.IndexSlice
    return np.dstack([df.loc[idx[:,:,:,i], :].values for i in sorted(set(df.index.get_level_values('hours_in')))])

def get_X_mean(lvl2_train):
    X_mean = np.nanmean(
            to_3D_tensor(
                lvl2_train.loc[:, pd.IndexSlice[:, 'mean']] * 
                np.where((lvl2_train.loc[:, pd.IndexSlice[:, 'mask']] == 1).values, 1, np.NaN)
            ),
            axis=0, keepdims=True
        ).transpose([0, 2, 1])
    X_mean = np.nan_to_num(X_mean,0)
    return X_mean

# def collate_both_bone(batch):
#     images = []
#     masks_img = []
#     EMBED_DIM = 3584
#     for b in batch:
#         img_feat = b[0][0]
#         if img_feat is not None and not (isinstance(img_feat, float) and np.isnan(img_feat).all()):
#             images.append(torch.tensor(img_feat, dtype=torch.float32).view(1, -1)) # [1, 1536]
#             masks_img.append(torch.ones(1, 1, dtype=torch.long))                  # [1, 1] -> Keep it 2D
#         else:
#             images.append(torch.zeros(1, EMBED_DIM, dtype=torch.float32))
#             masks_img.append(torch.zeros(1, 1, dtype=torch.long))
            
#     images = torch.stack(images, dim=0).squeeze(1) # [batch_size, 1, 1536]
    
#     # CRITICAL FIX: Use torch.cat along dim=0 instead of stack+squeeze to guarantee [batch_size, 1]
#     masks_img = torch.cat(masks_img, dim=0)        # Shape: [batch_size, 1]

#     ###
#     notes = []
#     masks_txt = []
#     for b in batch:
#         txt_feat = b[0][1]
#         if txt_feat is not None:
#             if isinstance(txt_feat, list) and len(txt_feat) > 0:
#                 feat_arr = txt_feat[0] if isinstance(txt_feat[0], (list, np.ndarray)) else txt_feat
#                 notes.append(torch.tensor(feat_arr, dtype=torch.float32).view(1, -1))
#                 masks_txt.append(torch.ones(1, 1, dtype=torch.long))
#             elif isinstance(txt_feat, np.ndarray):
#                 notes.append(torch.tensor(txt_feat, dtype=torch.float32).view(1, -1))
#                 masks_txt.append(torch.ones(1, 1, dtype=torch.long))
#             else:
#                 notes.append(torch.tensor(txt_feat, dtype=torch.float32).view(1, -1))
#                 masks_txt.append(torch.ones(1, 1, dtype=torch.long))
#         else:
#             notes.append(torch.zeros(1, EMBED_DIM, dtype=torch.float32))
#             masks_txt.append(torch.zeros(1, 1, dtype=torch.long))
            
#     notes = torch.stack(notes, dim=0).squeeze(1)   # [batch_size, 1, 1536]
    
#     # CRITICAL FIX: Match the 2D configuration here too
#     masks_txt = torch.cat(masks_txt, dim=0)        # Shape: [batch_size, 1]
    
#     labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
#     hadms = [b[2] for b in batch]
    
#     return (images, notes), labels, (masks_img, masks_txt), hadms

def _to_2d_tensor(feat, embed_dim=3584):
    if feat is None:
        return None

    arr = np.asarray(feat, dtype=np.float32)

    if arr.ndim == 1:
        arr = arr[None, :]          # [3584] -> [1, 3584]

    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D feature, got shape {arr.shape}")

    if arr.shape[-1] != embed_dim:
        raise ValueError(f"Expected feature dim {embed_dim}, got shape {arr.shape}")

    return torch.tensor(arr, dtype=torch.float32)


def _concat_feature_rows(rows, max_tokens=0, embed_dim=3584):
    tensors = []
    for feat in rows:
        tensor = _to_2d_tensor(feat, embed_dim)
        if tensor is not None and tensor.numel() > 0:
            tensors.append(tensor)

    if not tensors:
        return None

    out = torch.cat(tensors, dim=0).numpy()
    if max_tokens and max_tokens > 0:
        out = out[:max_tokens]
    return out


def _infer_embed_dim(batch, modality_idx, default=3584):
    for b in batch:
        if len(b) > 4 and b[4] is not None:
            return int(b[4][modality_idx])
    for b in batch:
        feat = b[0][modality_idx]
        if feat is not None:
            arr = np.asarray(feat)
            if arr.ndim >= 1:
                return int(arr.shape[-1])
    return default


def collate_both_bone(batch):
    IMG_DIM = _infer_embed_dim(batch, 0)
    TXT_DIM = _infer_embed_dim(batch, 1)

    img_tokens = []
    img_masks = []
    txt_tokens = []
    txt_masks = []

    for b in batch:
        img_feat = _to_2d_tensor(b[0][0], IMG_DIM)
        txt_feat = _to_2d_tensor(b[0][1], TXT_DIM)

        if img_feat is None:
            img_feat = torch.zeros(1, IMG_DIM)
            img_mask = torch.zeros(1, dtype=torch.long)
        else:
            img_mask = torch.ones(img_feat.size(0), dtype=torch.long)

        if txt_feat is None:
            txt_feat = torch.zeros(1, TXT_DIM)
            txt_mask = torch.zeros(1, dtype=torch.long)
        else:
            txt_mask = torch.ones(txt_feat.size(0), dtype=torch.long)

        img_tokens.append(img_feat)
        img_masks.append(img_mask)
        txt_tokens.append(txt_feat)
        txt_masks.append(txt_mask)

    images = pad_sequence(img_tokens, batch_first=True)      # [B, N_img, 3584]
    notes = pad_sequence(txt_tokens, batch_first=True)       # [B, N_txt, 3584]

    masks_img = pad_sequence(img_masks, batch_first=True)    # [B, N_img]
    masks_txt = pad_sequence(txt_masks, batch_first=True)    # [B, N_txt]

    labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
    hadms = [b[2] for b in batch]

    return (images, notes), labels, (masks_img, masks_txt), hadms


class BoneDataset(Dataset):
    def __init__(self, target, cohort_df, data_txt, data_img, silent=False,
                 img_dropout_prob=0.0, is_train=False, max_total_img_tokens=256,
                 multitask=False, group_label_col='label_group', icd_label_col='label_icd',
                 img_feat_dim=3584, txt_feat_dim=3584):
        super().__init__()
        self.data = []

        # img_dropout_prob: probability of simulating a MISSING image at __getitem__ time,
        # even when a real image embedding is available. Only meaningful when is_train=True
        # (we don't want eval metrics randomly fluctuating run to run on the standard val/test loop).
        # This is the modality-dropout strategy used to train robustness to missing modalities:
        # text is always kept (required), image is randomly dropped so the model learns to use
        # the masked-attention fallback path (mask=0 -> CLS-only / text-only inference) instead of
        # only ever seeing fully-paired inputs at train time.
        self.img_dropout_prob = img_dropout_prob if is_train else 0.0
        self.is_train = is_train
        self.max_total_img_tokens = max_total_img_tokens
        self.img_feat_dim = img_feat_dim
        self.txt_feat_dim = txt_feat_dim

        for _, row in cohort_df.iterrows():
            hadm = row['HADM_ID']
            if multitask:
                label = (int(row[group_label_col]), int(row[icd_label_col]))
            else:
                label = int(row['label'])
            
            hadm_key = str(hadm)
            if isinstance(data_txt, dict):
                x_txt = data_txt.get(hadm_key)
            else:
                txt_row = data_txt[data_txt['HADM_ID'].astype(str) == hadm_key]
                x_txt = txt_row.iloc[0]['vector'] if len(txt_row) > 0 else None

            if isinstance(data_img, dict):
                x_img = data_img.get(hadm_key)
            else:
                img_row = data_img[data_img['HADM_ID'].astype(str) == hadm_key]
                if len(img_row) > 0:
                    x_img = _concat_feature_rows(
                        img_row['vector'].tolist(),
                        max_tokens=self.max_total_img_tokens,
                        embed_dim=np.asarray(next((v for v in data_img.values() if v is not None), np.zeros((1, 3584)))).shape[-1] if isinstance(data_img, dict) else 3584,
                    )
                else:
                    x_img = None
                
            # Missing modalities handling config:
            # If target is 'trim_missing' and image is missing, we exclude this sample.
            if target == 'trim_missing' and x_img is None:
                continue
                
            self.data.append([(x_img, x_txt), label, hadm, 1, (self.img_feat_dim, self.txt_feat_dim)])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        (x_img, x_txt), label, hadm, window, feat_dims = self.data[idx]

        if self.img_dropout_prob > 0.0 and x_img is not None and np.random.rand() < self.img_dropout_prob:
            # Simulate a missing image for this sample on this access.
            # Original self.data is left untouched, so this re-randomizes every epoch.
            x_img = None

        return [(x_img, x_txt), label, hadm, window, feat_dims]



