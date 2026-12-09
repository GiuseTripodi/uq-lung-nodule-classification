import argparse
import os
import warnings
from os.path import join

import numpy as np

# pylidc (and its dependencies) use removed np aliases — patch before import
if not hasattr(np, 'int'):
    np.int = int
if not hasattr(np, 'float'):
    np.float = float
if not hasattr(np, 'bool'):
    np.bool = bool

import pandas as pd
import pylidc as pl
from pylidc.utils import consensus
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')


def extract_nodule_annotations(save_path, min_agreement=4):
    """
    Extract nodule-level annotations from LIDC-IDRI.

    pylidc reads the DICOM path from ~/.pylidcrc — no path argument needed here.
    Only nodules annotated by at least `min_agreement` radiologists are kept.
    Nodules with average malignancy in (2.5, 3.5) are discarded as uncertain.
    """
    print("Querying LIDC-IDRI database...")
    scans = pl.query(pl.Scan).all()

    nodule_data = []
    nodule_id = 0

    for scan in scans:
        patient_id = scan.patient_id
        series_uid = scan.series_instance_uid

        for nodule_annotations in scan.cluster_annotations():
            if len(nodule_annotations) < min_agreement:
                continue

            malignancy_scores = [ann.malignancy for ann in nodule_annotations]
            avg_malignancy = np.mean(malignancy_scores)

            if avg_malignancy <= 2.5:
                binary_label = 0
            elif avg_malignancy >= 3.5:
                binary_label = 1
            else:
                continue

            try:
                cmask, cbbox, masks = consensus(nodule_annotations, clevel=0.5)

                nodule_data.append({
                    'nodule_id': nodule_id,
                    'patient_id': patient_id,
                    'series_uid': series_uid,
                    'z_min': cbbox[0].start,
                    'z_max': cbbox[0].stop,
                    'y_min': cbbox[1].start,
                    'y_max': cbbox[1].stop,
                    'x_min': cbbox[2].start,
                    'x_max': cbbox[2].stop,
                    'volume_voxels': int(np.sum(cmask)),
                    'avg_malignancy': avg_malignancy,
                    'binary_label': binary_label,
                    'subtlety': np.mean([ann.subtlety for ann in nodule_annotations]),
                    'spiculation': np.mean([ann.spiculation for ann in nodule_annotations]),
                    'calcification': np.mean([ann.calcification for ann in nodule_annotations]),
                    'num_annotations': len(nodule_annotations),
                })
                nodule_id += 1

            except Exception as e:
                print(f"Error processing nodule in {patient_id}: {e}")
                continue

            if len(nodule_data) > 0 and len(nodule_data) % 100 == 0:
                print(f"  Processed {len(nodule_data)} nodules...")

    df = pd.DataFrame(nodule_data)
    print(f"\nTotal nodules extracted: {len(df)}")
    print(f"  Benign (0):    {len(df[df['binary_label'] == 0])}")
    print(f"  Malignant (1): {len(df[df['binary_label'] == 1])}")

    os.makedirs(save_path, exist_ok=True)
    df.to_csv(join(save_path, 'nodules_metadata.csv'), index=False)
    df.to_pickle(join(save_path, 'nodules_metadata.pkl'))

    return df


def split_nodule_dataset(df, save_path, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Patient-level stratified split so no patient appears in more than one set.
    """
    patient_labels = df.groupby('patient_id')['binary_label'].agg(
        lambda x: x.mode()[0] if len(x.mode()) > 0 else x.iloc[0]
    )
    unique_patients = patient_labels.index.values
    stratify_labels = patient_labels.values

    test_size = test_ratio / (train_ratio + val_ratio + test_ratio)
    patients_trainval, patients_test = train_test_split(
        unique_patients, test_size=test_size, random_state=42, stratify=stratify_labels
    )

    val_size = val_ratio / (train_ratio + val_ratio)
    patients_train, patients_val = train_test_split(
        patients_trainval,
        test_size=val_size,
        random_state=42,
        stratify=patient_labels.loc[patients_trainval].values,
    )

    train_df = df[df['patient_id'].isin(patients_train)].copy()
    val_df   = df[df['patient_id'].isin(patients_val)].copy()
    test_df  = df[df['patient_id'].isin(patients_test)].copy()

    for name, split_df in [('train', train_df), ('val', val_df), ('test', test_df)]:
        n_patients = split_df['patient_id'].nunique()
        print(f"{name.capitalize():5s}: {len(split_df):4d} nodules from {n_patients} patients  "
              f"(benign={len(split_df[split_df['binary_label']==0])}, "
              f"malignant={len(split_df[split_df['binary_label']==1])})")
        split_df.to_csv(join(save_path, f'{name}_nodules.csv'), index=False)
        split_df.to_pickle(join(save_path, f'{name}_nodules.pkl'))

    return train_df, val_df, test_df


def build_patch_cache(pkl_dir, cache_dir, patch_size=(48, 48, 48)):
    """
    Extract 3D patches for every nodule in each split and save as .pt files.
    After this runs, CachedDataset can serve samples without pylidc at runtime.
    """
    from src.data_loader.lidc_nodule_loader import LidcNoduleDataset, OptimizedDataLoading

    for split in ('train', 'val', 'test'):
        pkl_path = join(pkl_dir, f'{split}_nodules.pkl')
        out_dir  = join(cache_dir, split)
        print(f"\n{'='*60}")
        print(f"Caching {split} split")
        print(f"  Source : {pkl_path}")
        print(f"  Output : {out_dir}")
        print(f"{'='*60}")
        dataset = LidcNoduleDataset(pkl_path, patch_size=patch_size, use_cache=False)
        OptimizedDataLoading.cache_dataset_to_memory(dataset, out_dir)

    print("\nAll splits cached successfully.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build LIDC-IDRI nodule dataset and patch cache')
    parser.add_argument(
        '--save_path',
        default='./saves/data/train_test_val_lidc',
        help='Directory to save nodule metadata pkl/csv files',
    )
    parser.add_argument(
        '--cache_dir',
        default='./cache',
        help='Directory to write .pt patch cache (train/val/test sub-dirs created here)',
    )
    parser.add_argument('--patch_size', type=int, default=48, help='Cubic patch size in voxels')
    parser.add_argument('--min_agreement', type=int, default=4,
                        help='Min number of radiologists that must agree on a nodule')
    args = parser.parse_args()

    print("=" * 60)
    print("LIDC-IDRI Nodule Dataset Pipeline")
    print("=" * 60)
    print(f"  Save path    : {args.save_path}")
    print(f"  Cache dir    : {args.cache_dir}")
    print(f"  Patch size   : {args.patch_size}")
    print(f"  Min agreement: {args.min_agreement}")

    print("\nStep 1: Extracting nodule annotations...")
    df = extract_nodule_annotations(args.save_path, min_agreement=args.min_agreement)

    print("\nStep 2: Splitting dataset (patient-level stratified)...")
    train_df, val_df, test_df = split_nodule_dataset(df, args.save_path)

    print("\nStep 3: Building patch cache...")
    patch_size = (args.patch_size, args.patch_size, args.patch_size)
    build_patch_cache(args.save_path, args.cache_dir, patch_size=patch_size)

    print("\nDone.")
    print(f"  Metadata : {args.save_path}")
    print(f"  Cache    : {args.cache_dir}/{{train,val,test}}/")
