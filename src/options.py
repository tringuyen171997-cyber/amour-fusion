import argparse


def add_task_args(parent_parser):
    parser = parent_parser.add_argument_group("Task")

    parser.add_argument("--task", type=str, default="mort_hosp", choices=['mort_hosp', 'mort_icu', 'los_3', 'los_7', 'ms_drg', 'apr_drg', 'bone_class'])

    parser.add_argument('--trim_cohort', '-T', action="store_const", const=True, default=False, help='remove cases w/ missing input modality')

    parser.add_argument("--root_dir", type=str, default="./")
    parser.add_argument("--output_dir", type=str, default="./output")
    parser.add_argument("--inf_dir", type=str, default="inf")
    parser.add_argument("--ckpt_dir", type=str, default="ckpt")
    parser.add_argument("--modality", type=str, default="both")
    parser.add_argument("--note_encode_name", type=str, default="ClinicalBERT")
    parser.add_argument("--train_size_frac", type=float, default=1.)

    # New options for bone disease classification (image-text flow)
    parser.add_argument("--metadata_csv", type=str, default="data/bone_disease_mock/metadata.csv")
    parser.add_argument("--img_encode_path", type=str, default="data/bone_disease_mock/images_encoded.p")
    parser.add_argument("--txt_encode_path", type=str, default="data/bone_disease_mock/notes_encoded.p")
    parser.add_argument("--img_feat_dim", type=int, default=3584)
    parser.add_argument("--txt_feat_dim", type=int, default=3584)
    parser.add_argument("--num_classes", type=int, default=0,
                        help="Number of output classes for bone_class. 0 means infer from metadata label column.")
    parser.add_argument("--label_map_path", type=str, default="",
                        help="Optional JSON label map created by private metadata preprocessing.")
    parser.add_argument("--max_total_img_tokens", type=int, default=256,
                        help="Cap concatenated image tokens per sample after loading encoded image rows. 0 disables cap.")
    parser.add_argument("--multitask", action="store_const", const=True, default=False,
                        help="For bone_class, train shared fusion backbone with group and ICD heads.")
    parser.add_argument("--icd_only", action="store_const", const=True, default=False,
                        help="With --multitask, fine-tune/evaluate only ICD-labeled samples and optimize ICD MacroF1.")
    parser.add_argument("--multitask_score", type=str, default="icd",
                        choices=["icd", "group", "avg", "icd_family2", "icd_chapter", "icd_same_group"],
                        help="Validation/checkpoint score for multitask bone_class runs.")
    parser.add_argument("--group_label_col", type=str, default="label_group")
    parser.add_argument("--icd_label_col", type=str, default="label_icd")
    parser.add_argument("--group_num_classes", type=int, default=0)
    parser.add_argument("--icd_num_classes", type=int, default=0)
    parser.add_argument("--icd_loss_weight", type=float, default=1.0)
    parser.add_argument("--hier_icd_beta", type=float, default=0.0,
                        help="Soft hierarchy strength: ICD logits += beta * log P(parent group). 0 disables.")
    parser.add_argument("--use_icd_weighted_loss", action="store_const", const=True, default=False,
                        help="For multitask bone_class, apply smoothed inverse-frequency class weights to ICD loss.")
    parser.add_argument("--icd_weight_smoothing", type=float, default=0.5,
                        help="Exponent for ICD loss weights. 0 disables weighting, 1 is full inverse frequency.")
    parser.add_argument("--icd_label_embed_path", type=str, default="",
                        help="Optional pickle/CSV containing ICD label description embeddings with columns icd_id and vector.")
    parser.add_argument("--icd_label_embed_alpha", type=float, default=0.5,
                        help="Weight for ICD description similarity logits added to the learned ICD classifier logits.")
    parser.add_argument("--icd_label_embed_temp", type=float, default=0.2,
                        help="Temperature for normalized patient-to-label embedding similarity logits.")
    parser.add_argument("--icd_label_attention", action="store_const", const=True, default=False,
                        help="Use ICD label descriptions as attention queries over fused patient text/image tokens.")
    parser.add_argument("--icd_label_attention_alpha", type=float, default=1.0,
                        help="Weight for label-wise attention ICD logits added to the learned classifier logits.")
    parser.add_argument("--use_icd_hier_soft_loss", action="store_const", const=True, default=False,
                        help="For multitask bone_class, add a soft ICD loss that gives small target mass to related ICD codes.")
    parser.add_argument("--icd_hier_loss_weight", type=float, default=0.2,
                        help="Weight of the hierarchy-aware soft ICD loss added on top of exact ICD CrossEntropy.")
    parser.add_argument("--icd_soft_exact", type=float, default=0.75,
                        help="Soft-target mass kept on the exact ICD class.")
    parser.add_argument("--icd_soft_family", type=float, default=0.15,
                        help="Soft-target mass shared by same first-two-character ICD family classes, e.g. S51/S52.")
    parser.add_argument("--icd_soft_chapter", type=float, default=0.05,
                        help="Soft-target mass shared by same first-character ICD chapter classes, e.g. S/M/T.")
    parser.add_argument("--icd_soft_group", type=float, default=0.05,
                        help="Soft-target mass shared by ICD classes mapped to the same disease group.")

    # Imbalance-handling toggles for bone_class. Default both OFF so you can
    # A/B test: sampler alone, loss-weight alone, both, or neither.
    parser.add_argument('--use_weighted_loss', action="store_const", const=True, default=False,
                         help='Apply inverse-frequency class weights to CrossEntropyLoss (bone_class task only)')
    parser.add_argument('--use_weighted_sampler', action="store_const", const=True, default=False,
                         help='Use a WeightedRandomSampler to oversample minority classes during training (bone_class task only)')
    parser.add_argument('--sampler_smoothing', type=float, default=0.4,
                         help='Exponent applied to inverse class counts for the sampler (1.0=full inverse-freq, 0=uniform)')

    # Missing-modality training (image optional, clinical notes always required).
    # Randomly masks out the image embedding during TRAINING ONLY so the model learns to
    # fall back on text-only inference via the existing attention-masking pathway in layers.py.
    parser.add_argument('--img_dropout_prob', type=float, default=0.0,
                         help='Probability of simulating a missing image at train time (0=off, e.g. 0.3 = drop image on 30%% of train samples each epoch)')
    parser.add_argument('--eval_missing_image', action="store_const", const=True, default=False,
                         help='If set, also run an extra eval pass on val/test with ALL images forced missing, to measure text-only robustness')
    parser.add_argument("--max_position_embeddings", type=int, default=512)
    parser.add_argument("--max_img_tokens", type=int, default=128)
    parser.add_argument("--max_txt_tokens", type=int, default=128)
    parser.add_argument("--max_images_per_sample", type=int, default=4,
                        help="Encoder-time cap for number of images encoded per sample when image_paths is a list.")
    parser.add_argument("--eval_split", type=str, default="test", choices=["train", "val", "test"],
                        help="For src/evaluate.py, choose which split to export predictions for.")

    return parent_parser


def add_hp_args(parent_parser):
    parser = parent_parser.add_argument_group("Hyperparameter")

    parser.add_argument("--ts_size", type=int, default=128)
    parser.add_argument("--txt_size", type=int, default=768)

    parser.add_argument("--num_layer_ts", type=int, default=1)
    parser.add_argument("--num_layer_txt", type=int, default=1)
    parser.add_argument("--num_layer_cross", type=int, default=1)

    parser.add_argument("--num_attention_heads", type=int, default=1)
    parser.add_argument("--intermediate_multiplier", type=int, default=1)

    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--dropout_grud", type=float, default=0.2)


    parser.add_argument('--add_contrast', '-C', action="store_const", const=True, default=False)

    parser.add_argument("--contrast_embed_dim", type=int, default=256)
    parser.add_argument("--queue_size", type=int, default=2000)
    parser.add_argument("--momentum", type=float, default=0.99)
    parser.add_argument("--temp", type=float, default=0.1)
    parser.add_argument("--alpha", type=float, default=0.2)

    return parent_parser



def add_train_args(parent_parser):
    parser = parent_parser.add_argument_group("Train")

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--wd", type=float, default=0)
    parser.add_argument('--batch_size', default=16, type=int)
    parser.add_argument('--patience', default=5, type=int)
    parser.add_argument('--epochs', default=100, type=int)

    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--seed', type=int, default=3407,
                        help='First/random seed to run. Used with --num_seeds.')
    parser.add_argument('--num_seeds', type=int, default=1,
                        help='Number of seeds to run. Use 1 for normal GPU experiments; use 5 for final multi-seed reporting.')

    parser.add_argument('--silent', action="store_const", const=True, default=False)
    parser.add_argument('--debug', '-D', action="store_const", const=True, default=False)

    parser.add_argument('--load_ckpt', "-L", default="", type=str)
    parser.add_argument('--init_backbone_ckpt', default="", type=str,
                        help="Initialize compatible non-head weights from a previous bone_class checkpoint, e.g. Nhóm bệnh -> ICD.")
    parser.add_argument('--init_include_heads', action="store_const", const=True, default=False,
                        help="When using --init_backbone_ckpt, also load compatible classifier heads instead of skipping them.")
    
    return parent_parser



parser = argparse.ArgumentParser()

parser = add_task_args(parser)
parser = add_hp_args(parser)
parser = add_train_args(parser)

args = parser.parse_args()
