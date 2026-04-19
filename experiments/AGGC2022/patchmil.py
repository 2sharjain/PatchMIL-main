"""
AGGC2022 2mm Patch-level MIL Training and Inference Experiment.

This script trains MIL models on 2mm tissue patches for Gleason grading classification.
The 2mm patches (4096x4096 @ 20x) are composed of multiple 256px patches with extracted features.

Dataset: AGGC2022 (Automated Gleason Grading Challenge 2022)

Classification Modes:
    4-Category (default): 0-Non-Cancer (Stroma+Normal), 1-G3, 2-G4, 3-G5
    Binary (--binary_classification): 0-Non-Cancer, 1-Cancerous (G3+G4+G5)

Usage:
    # Single-split Training (Multi-class)
    python patchmil.py --mode train --model abmil.base.uni_v2.none \\
        --features_path /path/to/features_uni_v2 \\
        --labels_tsv /path/to/2mm_labels.tsv \\
        --mapping_dir /path/to/patch_2mm_mapping \\
        --output_dir ./results/aggc2022_abmil

    # Binary Classification Training
    python patchmil.py --mode train --model abmil.base.uni_v2.none \\
        --features_path /path/to/features_uni_v2 \\
        --labels_tsv /path/to/2mm_labels.tsv \\
        --mapping_dir /path/to/patch_2mm_mapping \\
        --output_dir ./results/aggc2022_abmil_binary \\
        --binary_classification

    # K-Fold Cross-Validation Training
    python patchmil.py --mode kfold --model abmil.base.uni_v2.none \\
        --features_path /path/to/features_uni_v2 \\
        --labels_tsv /path/to/2mm_labels.tsv \\
        --mapping_dir /path/to/patch_2mm_mapping \\
        --output_dir ./results/aggc2022_abmil_kfold \\
        --k_folds 5

    # Inference
    python patchmil.py --mode inference \\
        --features_path /path/to/features_uni_v2 \\
        --labels_tsv /path/to/2mm_labels.tsv \\
        --mapping_dir /path/to/patch_2mm_mapping \\
        --checkpoint ./results/aggc2022_abmil/checkpoints/best_model.pt

    # Binary Classification Inference
    python patchmil.py --mode inference \\
        --features_path /path/to/features_uni_v2 \\
        --labels_tsv /path/to/2mm_labels.tsv \\
        --mapping_dir /path/to/patch_2mm_mapping \\
        --checkpoint ./results/aggc2022_abmil_binary/checkpoints/best_model.pt \\
        --binary_classification

    # Train with different models
    python patchmil.py --mode train --model transmil ...
    python patchmil.py --mode train --model clam ...
    python patchmil.py --mode train --model dsmil ...
"""

import os
import sys
import argparse
import torch
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedKFold

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.builder import create_model
from src.dataloaders.patch_dataloader import (
    PatchMILTrainingDataset,
    PatchMILInferenceDataset,
    create_patchmil_inference_dataloader,
    mil_collate,
)
from src.training import train_model
from src.inference.inference import load_checkpoint_and_infer
from torch.utils.data import DataLoader


# ============================================================================
# AGGC2022 Configuration
# ============================================================================

# Dataset-specific configuration
# Labels are 0-indexed for PyTorch compatibility

# 4-Category Classification (default) - Aligns with combined prostate dataset
# This matches the new AGGC2022_Labels CLASS_NAMES mapping
AGGC2022_CLASS_NAMES = {
    0: 'Non-Cancer',  # Combines Stroma + Normal
    1: 'G3',
    2: 'G4',
    3: 'G5'
}

# Binary classification: Non-Cancer (0) vs Cancerous (1)
# Non-Cancer (0) -> Non-Cancer (0)
# G3 (1), G4 (2), G5 (3) -> Cancerous (1)
AGGC2022_BINARY_CLASS_NAMES = {
    0: 'Non-Cancer',
    1: 'Cancerous'
}

NUM_CLASSES = 4  # AGGC2022 now has 4 categories (will be updated to 2 if binary mode is enabled)


# ============================================================================
# Configuration Parser
# ============================================================================

def get_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='AGGC2022 2mm Patch-level MIL Training and Inference',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Mode
    parser.add_argument('--mode', type=str, required=True, choices=['train', 'inference', 'kfold'],
                       help='Execution mode: train, inference, or kfold')

    # Paths
    parser.add_argument('--features_path', type=str, required=True,
                       help='Path to features directory (e.g., ./processing/20x_256px_0px_overlap/features_uni_v2)')
    parser.add_argument('--labels_tsv', type=str, required=True,
                       help='Path to 2mm patch labels TSV file (from aggc2022_labels.py)')
    parser.add_argument('--mapping_dir', type=str, required=True,
                       help='Path to 2mm patch mapping directory (e.g., ./labels/2mm_MIL/patch_2mm_mapping)')
    parser.add_argument('--output_dir', type=str, default='./results/aggc2022_patchmil',
                       help='Output directory for results')

    # Model configuration
    parser.add_argument('--model', type=str, default='abmil.base.uni_v2.none',
                       help='Model name (e.g., abmil.base.uni_v2.none, transmil, clam, dsmil)')
    parser.add_argument('--encoder', type=str, default='uni_v2',
                       help='Feature encoder name (affects input dimension)')

    # Training hyperparameters
    parser.add_argument('--batch_size', type=int, default=1,
                       help='Batch size (1 recommended for MIL)')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                       help='Weight decay (default: 1e-5)')
    parser.add_argument('--epochs', type=int, default=20,
                       help='Maximum number of training epochs')
    parser.add_argument('--min_epochs', type=int, default=10,
                       help='Minimum epochs before early stopping')
    parser.add_argument('--early_stopping_patience', type=int, default=5,
                       help='Early stopping patience (epochs)')
    parser.add_argument('--use_mixed_precision', action='store_true', default=True,
                       help='Use mixed precision training (AMP)')
    parser.add_argument('--no_mixed_precision', dest='use_mixed_precision', action='store_false',
                       help='Disable mixed precision training')
    parser.add_argument('--use_class_weights', action='store_true', default=True,
                       help='Use class-weighted loss')
    parser.add_argument('--no_class_weights', dest='use_class_weights', action='store_false',
                       help='Disable class-weighted loss')

    # Inference
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to model checkpoint for inference')

    # Device and reproducibility
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device: cuda or cpu')
    parser.add_argument('--gpu_id', type=str, default=None,
                       help='GPU ID to use (e.g., "0", "1", "2"). If None, uses GPU 0 by default.')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')

    # Data options
    parser.add_argument('--cache_h5', action='store_true', default=True,
                       help='Cache H5 files for faster loading')
    parser.add_argument('--no_cache_h5', dest='cache_h5', action='store_false',
                       help='Disable H5 caching')

    # K-fold cross-validation
    parser.add_argument('--k_folds', type=int, default=5,
                       help='Number of folds for k-fold cross-validation')

    # Binary classification
    parser.add_argument('--binary_classification', action='store_true', default=False,
                       help='Use binary classification (Non-Cancer vs Cancerous). '
                            'Non-Cancer (0): Already combined. Cancerous (1): G3 + G4 + G5')

    return parser.parse_args()


# ============================================================================
# GPU Configuration
# ============================================================================

def setup_gpu(gpu_id: str = None):
    """
    Configure GPU device for training (single-GPU only).

    Args:
        gpu_id: GPU ID to use (e.g., "0", "1", "2", etc.)
                If None, uses GPU 0 by default

    Returns:
        device: torch.device object
        gpu_id: GPU ID being used
    """
    if not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        return torch.device('cpu'), None

    if gpu_id is not None:
        # Parse GPU ID (support single GPU only)
        if ',' in gpu_id:
            print(f"\n{'='*80}")
            print(f"WARNING: Multiple GPUs specified: {gpu_id}")
            print(f"Multi-GPU training is not supported for MIL (batch_size=1)")
            print(f"Using only the first GPU: {gpu_id.split(',')[0]}")
            print(f"{'='*80}\n")
            gpu_id = gpu_id.split(',')[0].strip()

        gpu_id = int(gpu_id)

        # Set visible device to specified GPU
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)

        print(f"\n{'='*80}")
        print(f"GPU Configuration")
        print(f"{'='*80}")
        print(f"Using GPU {gpu_id}: {torch.cuda.get_device_name(0)}")
        print(f"{'='*80}\n")

        # After setting CUDA_VISIBLE_DEVICES, device 0 refers to the specified GPU
        device = torch.device('cuda:0')
        return device, gpu_id
    else:
        # Use GPU 0 by default
        print(f"\n{'='*80}")
        print(f"GPU Configuration")
        print(f"{'='*80}")
        print(f"Using default GPU 0: {torch.cuda.get_device_name(0)}")
        print(f"{'='*80}\n")

        device = torch.device('cuda:0')
        return device, 0


# ============================================================================
# Label Remapping for Binary Classification
# ============================================================================

def remap_labels_to_binary(labels_df: pd.DataFrame) -> pd.DataFrame:
    """
    Remap 4-category labels to binary classification.

    4-Category labels (input):
        0: Non-Cancer (Stroma + Normal combined)
        1: G3
        2: G4
        3: G5

    Binary labels (output):
        0: Non-Cancer
        1: Cancerous (G3 + G4 + G5)

    Args:
        labels_df: DataFrame with 'label' column containing 4-category labels

    Returns:
        DataFrame with remapped binary labels
    """
    df = labels_df.copy()

    # Mapping: 0 -> 0 (Non-Cancer), 1,2,3 -> 1 (Cancerous)
    label_mapping = {
        0: 0,  # Non-Cancer -> Non-Cancer
        1: 1,  # G3 -> Cancerous
        2: 1,  # G4 -> Cancerous
        3: 1   # G5 -> Cancerous
    }

    df['label'] = df['label'].map(label_mapping)

    # Update class names if present
    if 'class_name' in df.columns:
        class_name_mapping = {
            'Non-Cancer': 'Non-Cancer',
            'G3': 'Cancerous',
            'G4': 'Cancerous',
            'G5': 'Cancerous'
        }
        df['class_name'] = df['class_name'].map(class_name_mapping)

    return df


# ============================================================================
# Dataloader Creation
# ============================================================================

def create_patch_dataloaders(args):
    """
    Create patch dataloaders for training.

    Args:
        args: Command-line arguments

    Returns:
        dict: {'train': DataLoader, 'val': DataLoader, 'test': DataLoader}
    """
    print("\n" + "="*80)
    print("Creating Patch DataLoaders")
    print("="*80)

    # Load labels DataFrame
    print(f"Loading labels from: {args.labels_tsv}")
    labels_df = pd.read_csv(args.labels_tsv, sep='\t')

    # Apply binary label remapping if enabled
    if args.binary_classification:
        print("\nApplying binary classification label remapping...")
        print("  Non-Cancer (0): Already combined from Stroma + Normal")
        print("  Cancerous (1): G3 + G4 + G5")
        labels_df = remap_labels_to_binary(labels_df)

    print(f"\nTotal patches: {len(labels_df)}")
    print(f"\nClass distribution:")
    class_counts = labels_df['label'].value_counts().sort_index()
    for label, count in class_counts.items():
        if args.binary_classification:
            class_name = AGGC2022_BINARY_CLASS_NAMES.get(label, f'Unknown-{label}')
        else:
            class_name = AGGC2022_CLASS_NAMES.get(label, f'Unknown-{label}')
        print(f"  {label} ({class_name}): {count}")

    print(f"\nSplit distribution:")
    split_counts = labels_df['fold_0'].value_counts()
    for split, count in split_counts.items():
        print(f"  {split}: {count}")

    # Verify mapping directory exists
    mapping_path = Path(args.mapping_dir)
    if not mapping_path.exists():
        raise FileNotFoundError(f"Mapping directory not found: {mapping_path}")

    mapping_files = list(mapping_path.glob("*.h5"))
    print(f"\nFound {len(mapping_files)} mapping H5 files in {mapping_path}")

    # Verify features path exists
    features_path = Path(args.features_path)
    if not features_path.exists():
        raise FileNotFoundError(f"Features directory not found: {features_path}")

    feature_files = list(features_path.glob("*.h5"))
    print(f"Found {len(feature_files)} feature H5 files in {features_path}")

    # Construct dataset-specific paths for single-dataset case
    # For AGGC2022, we have one dataset with both features and mapping
    dataset_feats_paths = {'AGGC2022': args.features_path}
    dataset_mapping_dirs = {'AGGC2022': str(args.mapping_dir)}

    # Create datasets for each split
    print("\nCreating datasets...")
    train_dataset = PatchMILTrainingDataset(
        feats_path=args.features_path,
        df=labels_df,
        split="Training",
        dataset_feats_paths=dataset_feats_paths,
        dataset_mapping_dirs=dataset_mapping_dirs,
        feature_key="features",
        cache_h5=args.cache_h5,
        seed=args.seed,
    )


    val_dataset = None
    val_df = labels_df[labels_df['fold_0'] == "Validation"].reset_index(drop=True)
    if len(val_df) != 0:
        val_dataset = PatchMILTrainingDataset(
            feats_path=args.features_path,
            df=labels_df,
            split="Validation",
            dataset_feats_paths=dataset_feats_paths,
            dataset_mapping_dirs=dataset_mapping_dirs,
            feature_key="features",
            cache_h5=args.cache_h5,
            seed=args.seed,
        )

    test_dataset = PatchMILTrainingDataset(
        feats_path=args.features_path,
        df=labels_df,
        split="Testing",
        dataset_feats_paths=dataset_feats_paths,
        dataset_mapping_dirs=dataset_mapping_dirs,
        feature_key="features",
        cache_h5=args.cache_h5,
        seed=args.seed,
    )

    # Create DataLoaders
    print("\nCreating DataLoaders...")
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=mil_collate,
        pin_memory=True,
    )

    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=mil_collate,
            pin_memory=True,
        )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=mil_collate,
        pin_memory=True,
    )

    loaders = {
        'train': train_loader,
        'val': val_loader,
        'test': test_loader
    }

    print("\n" + "="*80)
    print("DataLoader Creation Complete")
    print("="*80)
    print(f"Training batches:   {len(train_loader)}")
    print(f"Validation batches: {len(val_loader) if val_loader is not None else 0}")
    print(f"Test batches:       {len(test_loader)}")

    return loaders


# ============================================================================
# Training Functions
# ============================================================================

def train_single_split(args):
    """Train model using predefined train/val/test splits."""

    # Determine number of classes and class names
    if args.binary_classification:
        num_classes = 2
        class_names = AGGC2022_BINARY_CLASS_NAMES
        classification_type = "Binary Classification (Normal vs Cancerous)"
    else:
        num_classes = NUM_CLASSES
        class_names = AGGC2022_CLASS_NAMES
        classification_type = "4-Category Classification (Non-Cancer, G3, G4, G5)"

    print("\n" + "="*80)
    print("AGGC2022 2mm Patch-level MIL Training")
    print("="*80)
    print(f"Model: {args.model}")
    print(f"Classification: {classification_type}")
    print(f"Features: {args.features_path}")
    print(f"Labels: {args.labels_tsv}")
    print(f"Mapping: {args.mapping_dir}")
    print(f"Output: {args.output_dir}")
    print(f"Device: {args.device}")
    print(f"Learning Rate: {args.lr}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch Size: {args.batch_size}")
    print("="*80 + "\n")

    # Create model
    print("Creating model...")
    model = create_model(args.model, num_classes=num_classes)
    print(f"✓ Model created: {args.model} with {num_classes} classes\n")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}\n")

    # Create dataloaders
    loaders = create_patch_dataloaders(args)

    # Train model
    print("\n" + "="*80)
    print("Starting Training...")
    print("="*80 + "\n")

    results = train_model(
        model=model,
        loaders=loaders,
        out_dir=args.output_dir,
        num_classes=num_classes,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        min_epochs=args.min_epochs,
        early_stopping_patience=args.early_stopping_patience,
        use_mixed_precision=args.use_mixed_precision,
        use_class_weights=args.use_class_weights,
        device=args.device,
        seed=args.seed,
        class_names=class_names
    )

    # Print final results
    print("\n" + "="*80)
    print("Training Complete!")
    print("="*80)
    print("\nValidation Performance:")
    print(f"  Best Balanced Acc: {results['best_val_balanced_acc']:.4f}")
    print(f"  Best Spec@98Sens: {results['best_val_spec_at_98sens']:.4f}")

    print("\nTest Performance:")
    print(f"  Accuracy:         {results['test_acc']:.4f}")
    print(f"  AUC:              {results['test_auc']:.4f}")
    print(f"  Spec@98Sens:      {results['test_spec_at_98sens']:.4f}")

    print(f"\nOutput Files:")
    print(f"  Checkpoints:      {args.output_dir}/checkpoints/")
    print(f"  Training stats:   {args.output_dir}/training_stats.csv")
    print(f"  Best model:       {args.output_dir}/checkpoints/best_model.pt")
    print("="*80 + "\n")

    # Save result summary
    summary_path = os.path.join(args.output_dir, 'result_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("Training Results Summary\n")
        f.write("="*80 + "\n\n")
        f.write(f"Model: {args.model}\n")
        f.write(f"Classification: {classification_type}\n\n")

        f.write("Validation Performance:\n")
        f.write(f"  Best Balanced Acc: {results['best_val_balanced_acc']:.4f}\n")
        f.write(f"  Best Spec@98Sens: {results['best_val_spec_at_98sens']:.4f}\n\n")

        f.write("Test Performance:\n")
        f.write(f"  Accuracy:         {results['test_acc']:.4f}\n")
        f.write(f"  AUC:              {results['test_auc']:.4f}\n")
        f.write(f"  Spec@98Sens:      {results['test_spec_at_98sens']:.4f}\n")
        f.write("="*80 + "\n")

    print(f"Result summary saved to: {summary_path}\n")

    return results


def create_kfold_dataloaders(args, labels_df, train_indices, val_indices, test_df=None):
    """
    Create dataloaders for a specific k-fold split.

    Args:
        args: Command-line arguments
        labels_df: Full labels DataFrame (train+val only, no test)
        train_indices: Indices for training set
        val_indices: Indices for validation set
        test_df: Optional separate test DataFrame (held out from k-fold)

    Returns:
        dict: {'train': DataLoader, 'val': DataLoader, 'test': DataLoader}
    """
    # Create fold-specific DataFrames
    train_df = labels_df.iloc[train_indices].copy()
    val_df = labels_df.iloc[val_indices].copy()

    # Create temporary fold column for dataset filtering
    train_df['fold_split'] = 'Training'
    val_df['fold_split'] = 'Validation'

    # Combine for dataset creation
    fold_df = pd.concat([train_df, val_df], ignore_index=True)

    # Construct dataset-specific paths for single-dataset case
    dataset_feats_paths = {'AGGC2022': args.features_path}
    dataset_mapping_dirs = {'AGGC2022': str(args.mapping_dir)}

    # Create datasets
    train_dataset = PatchMILTrainingDataset(
        feats_path=args.features_path,
        df=fold_df,
        split="Training",
        dataset_feats_paths=dataset_feats_paths,
        dataset_mapping_dirs=dataset_mapping_dirs,
        feature_key="features",
        cache_h5=args.cache_h5,
        seed=args.seed,
        split_column='fold_split',  # Use temporary fold column
    )

    val_dataset = PatchMILTrainingDataset(
        feats_path=args.features_path,
        df=fold_df,
        split="Validation",
        dataset_feats_paths=dataset_feats_paths,
        dataset_mapping_dirs=dataset_mapping_dirs,
        feature_key="features",
        cache_h5=args.cache_h5,
        seed=args.seed,
        split_column='fold_split',  # Use temporary fold column
    )

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=mil_collate,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=mil_collate,
        pin_memory=True,
    )

    # Create test loader if test set is provided (held out from k-fold)
    if test_df is not None and len(test_df) > 0:
        test_df_copy = test_df.copy()
        test_df_copy['fold_split'] = 'Testing'

        test_dataset = PatchMILTrainingDataset(
            feats_path=args.features_path,
            df=test_df_copy,
            split="Testing",
            dataset_feats_paths=dataset_feats_paths,
            dataset_mapping_dirs=dataset_mapping_dirs,
            feature_key="features",
            cache_h5=args.cache_h5,
            seed=args.seed,
            split_column='fold_split',
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=mil_collate,
            pin_memory=True,
        )
    else:
        test_loader = None

    return {'train': train_loader, 'val': val_loader, 'test': test_loader}


def train_kfold(args):
    """
    Train model using k-fold cross-validation.

    Args:
        args: Command-line arguments

    Returns:
        dict: Aggregated results across all folds
    """
    # Determine number of classes and class names
    if args.binary_classification:
        num_classes = 2
        class_names = AGGC2022_BINARY_CLASS_NAMES
        classification_type = "Binary Classification (Normal vs Cancerous)"
    else:
        num_classes = NUM_CLASSES
        class_names = AGGC2022_CLASS_NAMES
        classification_type = "4-Category Classification (Non-Cancer, G3, G4, G5)"

    print("\n" + "="*80)
    print(f"AGGC2022 {args.k_folds}-Fold Cross-Validation Training")
    print("="*80)
    print(f"Model: {args.model}")
    print(f"Classification: {classification_type}")
    print(f"Features: {args.features_path}")
    print(f"Labels: {args.labels_tsv}")
    print(f"Mapping: {args.mapping_dir}")
    print(f"Output: {args.output_dir}")
    print(f"Device: {args.device}")
    print(f"Learning Rate: {args.lr}")
    print(f"Epochs: {args.epochs}")
    print(f"K-Folds: {args.k_folds}")
    print("="*80 + "\n")

    # Load labels
    labels_df = pd.read_csv(args.labels_tsv, sep='\t')

    # Apply binary label remapping if enabled
    if args.binary_classification:
        print("Applying binary classification label remapping...")
        print("  Non-Cancer (0): Already combined from Stroma + Normal")
        print("  Cancerous (1): G3 + G4 + G5\n")
        labels_df = remap_labels_to_binary(labels_df)

    # Only use training and validation samples for k-fold
    # Keep test set separate if it exists
    if 'fold_0' in labels_df.columns:
        # Filter out test samples
        train_val_df = labels_df[labels_df['fold_0'] != 'Testing'].reset_index(drop=True)
        test_df = labels_df[labels_df['fold_0'] == 'Testing'].reset_index(drop=True)
        has_test_set = len(test_df) > 0
    else:
        train_val_df = labels_df.copy()
        test_df = None
        has_test_set = False

    print(f"Total samples for k-fold CV: {len(train_val_df)}")
    if has_test_set:
        print(f"Test samples (held out): {len(test_df)}")

    print(f"\nClass distribution (k-fold samples):")
    class_counts = train_val_df['label'].value_counts().sort_index()
    for label, count in class_counts.items():
        if args.binary_classification:
            class_name = AGGC2022_BINARY_CLASS_NAMES.get(label, f'Unknown-{label}')
        else:
            class_name = AGGC2022_CLASS_NAMES.get(label, f'Unknown-{label}')
        print(f"  {label} ({class_name}): {count}")

    # Verify mapping and features
    mapping_path = Path(args.mapping_dir)
    if not mapping_path.exists():
        raise FileNotFoundError(f"Mapping directory not found: {mapping_path}")

    features_path = Path(args.features_path)
    if not features_path.exists():
        raise FileNotFoundError(f"Features directory not found: {features_path}")

    # Initialize k-fold splitter with stratification on labels
    kfold = StratifiedKFold(n_splits=args.k_folds, shuffle=True, random_state=args.seed)

    # Storage for results across folds
    fold_results = []

    # Train on each fold
    for fold_idx, (train_indices, val_indices) in enumerate(kfold.split(train_val_df, train_val_df['label'])):
        print("\n" + "="*80)
        print(f"FOLD {fold_idx + 1}/{args.k_folds}")
        print("="*80)

        # Create fold-specific output directory
        fold_output_dir = os.path.join(args.output_dir, f'fold_{fold_idx}')
        os.makedirs(fold_output_dir, exist_ok=True)

        print(f"Training samples: {len(train_indices)}")
        print(f"Validation samples: {len(val_indices)}")

        # Create model for this fold
        print("\nCreating model...")
        model = create_model(args.model, num_classes=num_classes)
        print(f"✓ Model created: {args.model} with {num_classes} classes")

        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}\n")

        # Create dataloaders for this fold
        print("Creating fold-specific dataloaders...")
        loaders = create_kfold_dataloaders(args, train_val_df, train_indices, val_indices, test_df)

        print(f"Training batches: {len(loaders['train'])}")
        print(f"Validation batches: {len(loaders['val'])}")
        if loaders['test'] is not None:
            print(f"Test batches: {len(loaders['test'])}")

        # Train model on this fold
        print("\n" + "-"*80)
        print(f"Training Fold {fold_idx + 1}...")
        print("-"*80 + "\n")

        results = train_model(
            model=model,
            loaders=loaders,
            out_dir=fold_output_dir,
            num_classes=num_classes,
            lr=args.lr,
            weight_decay=args.weight_decay,
            epochs=args.epochs,
            min_epochs=args.min_epochs,
            early_stopping_patience=args.early_stopping_patience,
            use_mixed_precision=args.use_mixed_precision,
            use_class_weights=args.use_class_weights,
            device=args.device,
            seed=args.seed + fold_idx,  # Different seed per fold
            class_names=class_names
        )

        # Store results
        fold_results.append({
            'fold': fold_idx,
            'val_balanced_acc': results['best_val_balanced_acc'],
            'val_spec_at_98sens': results['best_val_spec_at_98sens'],
            'test_acc': results['test_acc'],
            'test_auc': results['test_auc'],
            'test_balanced_acc': results['test_balanced_acc'],
            'test_spec_at_98sens': results['test_spec_at_98sens'],
            'output_dir': fold_output_dir,
        })

        # Print fold results
        print("\n" + "-"*80)
        print(f"Fold {fold_idx + 1} Complete!")
        print("-"*80)
        print(f"Best Val Balanced Acc: {results['best_val_balanced_acc']:.4f}")
        print(f"Best Val Spec@98Sens: {results['best_val_spec_at_98sens']:.4f}")
        print(f"\nTest Results:")
        print(f"  Test Accuracy:         {results['test_acc']:.4f}")
        print(f"  Test AUC:              {results['test_auc']:.4f}")
        print(f"  Test Spec@98Sens:      {results['test_spec_at_98sens']:.4f}")
        print(f"\nCheckpoint: {fold_output_dir}/checkpoints/best_model.pt")
        print("-"*80)

    # Aggregate results across folds
    print("\n" + "="*80)
    print("K-FOLD CROSS-VALIDATION RESULTS")
    print("="*80)

    val_scores = [r['val_spec_at_98sens'] for r in fold_results]
    test_accs = [r['test_acc'] for r in fold_results]
    test_aucs = [r['test_auc'] for r in fold_results]
    test_specs = [r['test_spec_at_98sens'] for r in fold_results]

    print(f"\nValidation Spec@98Sens per fold:")
    for i, score in enumerate(val_scores):
        print(f"  Fold {i+1}: {score:.4f}")

    print(f"\nTest Accuracy per fold:")
    for i, score in enumerate(test_accs):
        print(f"  Fold {i+1}: {score:.4f}")

    print(f"\nTest AUC per fold:")
    for i, score in enumerate(test_aucs):
        print(f"  Fold {i+1}: {score:.4f}")

    print(f"\nTest Spec@98Sens per fold:")
    for i, score in enumerate(test_specs):
        print(f"  Fold {i+1}: {score:.4f}")

    print(f"\nAggregated Performance:")
    print(f"  Validation:")
    print(f"    Mean Spec@98Sens: {np.mean(val_scores):.4f} ± {np.std(val_scores):.4f}")
    print(f"    Min:  {np.min(val_scores):.4f}")
    print(f"    Max:  {np.max(val_scores):.4f}")
    print(f"\n  Test:")
    print(f"    Mean Accuracy:    {np.mean(test_accs):.4f} ± {np.std(test_accs):.4f}")
    print(f"    Mean AUC:         {np.mean(test_aucs):.4f} ± {np.std(test_aucs):.4f}")
    print(f"    Mean Spec@98Sens: {np.mean(test_specs):.4f} ± {np.std(test_specs):.4f}")

    # Save aggregated results
    results_df = pd.DataFrame(fold_results)
    results_path = os.path.join(args.output_dir, 'kfold_results.csv')
    results_df.to_csv(results_path, index=False)
    print(f"\nK-fold results saved to: {results_path}")

    # Save summary
    summary_path = os.path.join(args.output_dir, 'kfold_summary.txt')
    with open(summary_path, 'w') as f:
        f.write(f"{args.k_folds}-Fold Cross-Validation Summary\n")
        f.write("="*80 + "\n\n")
        f.write(f"Model: {args.model}\n")
        f.write(f"Total samples: {len(train_val_df)}\n")
        f.write(f"Folds: {args.k_folds}\n\n")

        f.write("Validation Spec@98Sens per fold:\n")
        for i, score in enumerate(val_scores):
            f.write(f"  Fold {i+1}: {score:.4f}\n")
        f.write(f"\nValidation Mean: {np.mean(val_scores):.4f} ± {np.std(val_scores):.4f}\n")
        f.write(f"Validation Min:  {np.min(val_scores):.4f}\n")
        f.write(f"Validation Max:  {np.max(val_scores):.4f}\n\n")

        f.write("Test Accuracy per fold:\n")
        for i, score in enumerate(test_accs):
            f.write(f"  Fold {i+1}: {score:.4f}\n")
        f.write(f"\nTest AUC per fold:\n")
        for i, score in enumerate(test_aucs):
            f.write(f"  Fold {i+1}: {score:.4f}\n")
        f.write(f"\nTest Spec@98Sens per fold:\n")
        for i, score in enumerate(test_specs):
            f.write(f"  Fold {i+1}: {score:.4f}\n")

        f.write(f"\n" + "="*80 + "\n")
        f.write(f"Aggregated Test Performance:\n")
        f.write(f"  Mean Accuracy:    {np.mean(test_accs):.4f} ± {np.std(test_accs):.4f}\n")
        f.write(f"  Mean AUC:         {np.mean(test_aucs):.4f} ± {np.std(test_aucs):.4f}\n")
        f.write(f"  Mean Spec@98Sens: {np.mean(test_specs):.4f} ± {np.std(test_specs):.4f}\n")
        f.write(f"="*80 + "\n")

    print(f"Summary saved to: {summary_path}")
    print("="*80 + "\n")

    return {
        'fold_results': fold_results,
        'mean_val_spec_at_98sens': np.mean(val_scores),
        'std_val_spec_at_98sens': np.std(val_scores),
        'all_val_scores': val_scores,
        'mean_test_acc': np.mean(test_accs),
        'std_test_acc': np.std(test_accs),
        'mean_test_auc': np.mean(test_aucs),
        'std_test_auc': np.std(test_aucs),
        'mean_test_spec_at_98sens': np.mean(test_specs),
        'std_test_spec_at_98sens': np.std(test_specs),
        'all_test_accs': test_accs,
        'all_test_aucs': test_aucs,
        'all_test_specs': test_specs,
    }


# ============================================================================
# Inference Functions
# ============================================================================

def run_inference(args):
    """Run inference using trained model checkpoint."""

    # Determine number of classes and class names
    if args.binary_classification:
        num_classes = 2
        class_names_dict = AGGC2022_BINARY_CLASS_NAMES
        classification_type = "Binary Classification (Normal vs Cancerous)"
    else:
        num_classes = NUM_CLASSES
        class_names_dict = AGGC2022_CLASS_NAMES
        classification_type = "4-Category Classification (Non-Cancer, G3, G4, G5)"

    print("\n" + "="*80)
    print("AGGC2022 2mm Patch-level MIL Inference")
    print("="*80)
    print(f"Model: {args.model}")
    print(f"Classification: {classification_type}")
    print(f"Features: {args.features_path}")
    print(f"Labels: {args.labels_tsv}")
    print(f"Mapping: {args.mapping_dir}")
    print("="*80 + "\n")

    # Determine checkpoint path
    if args.checkpoint is None:
        checkpoint_path = os.path.join(args.output_dir, 'checkpoints', 'best_model.pt')
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"No checkpoint found at {checkpoint_path}. "
                "Please specify --checkpoint or train a model first."
            )
    else:
        checkpoint_path = args.checkpoint

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print(f"Loading checkpoint from: {checkpoint_path}\n")

    # Create model
    model = create_model(args.model, num_classes=num_classes)

    # Load labels
    labels_df = pd.read_csv(args.labels_tsv, sep='\t')

    # Apply binary label remapping if enabled
    if args.binary_classification:
        print("Applying binary classification label remapping...")
        print("  Non-Cancer (0): Already combined from Stroma + Normal")
        print("  Cancerous (1): G3 + G4 + G5\n")
        labels_df = remap_labels_to_binary(labels_df)

    # Create test dataset
    test_df = labels_df[labels_df['fold_0'] == 'Testing'].reset_index(drop=True)

    if len(test_df) == 0:
        raise ValueError("No test samples found in labels TSV file")

    print(f"Running inference on {len(test_df)} test samples...")
    print(f"Test class distribution:")
    test_class_counts = test_df['label'].value_counts().sort_index()
    for label, count in test_class_counts.items():
        class_name = class_names_dict.get(label, f'Unknown-{label}')
        print(f"  {label} ({class_name}): {count}")

    # Create test dataloader
    test_loader = create_patchmil_inference_dataloader(
        feats_path=args.features_path,
        df=test_df,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        patch_mapping_dir=args.mapping_dir,
        cache_h5=args.cache_h5,
    )

    # Load checkpoint and run inference
    results_df = load_checkpoint_and_infer(
        model=model,
        checkpoint_path=checkpoint_path,
        test_loader=test_loader,
        device=args.device,
        save_path=os.path.join(args.output_dir, 'inference_results.csv'),
        class_names=class_names_dict
    )

    print("\n" + "="*80)
    print("Inference Complete!")
    print("="*80)
    print(f"Results saved to: {args.output_dir}/inference_results.csv")
    print(f"Total predictions: {len(results_df)}")

    # Calculate accuracy if we have labels
    if 'true_label' in results_df.columns and 'pred_label' in results_df.columns:
        accuracy = (results_df['true_label'] == results_df['pred_label']).mean()
        print(f"Test Accuracy: {accuracy:.4f}")

    print("="*80 + "\n")

    return results_df


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    """Main execution function."""

    args = get_args()

    # Setup GPU before anything else
    if args.device == 'cuda':
        device, gpu_id = setup_gpu(args.gpu_id)
        args.device = str(device)  # Update device string

    # Set random seeds for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Save configuration
    config_path = os.path.join(args.output_dir, 'config.txt')
    with open(config_path, 'w') as f:
        f.write("AGGC2022 2mm Patch-level MIL Experiment Configuration\n")
        f.write("="*80 + "\n\n")
        for arg in sorted(vars(args)):
            f.write(f"{arg}: {getattr(args, arg)}\n")
        f.write("\n" + "="*80 + "\n")
        f.write(f"\nClass Names:\n")
        if args.binary_classification:
            f.write("Binary Classification Mode:\n")
            for label, name in AGGC2022_BINARY_CLASS_NAMES.items():
                f.write(f"  {label}: {name}\n")
            f.write("\n4-Category to Binary Mapping:\n")
            f.write("  Non-Cancer (0) -> Non-Cancer (0)\n")
            f.write("  G3 (1) -> Cancerous (1)\n")
            f.write("  G4 (2) -> Cancerous (1)\n")
            f.write("  G5 (3) -> Cancerous (1)\n")
        else:
            f.write("4-Category Mode (Non-Cancer, G3, G4, G5):\n")
            for label, name in AGGC2022_CLASS_NAMES.items():
                f.write(f"  {label}: {name}\n")
    print(f"Configuration saved to: {config_path}\n")

    # Execute based on mode
    if args.mode == 'train':
        results = train_single_split(args)

    elif args.mode == 'inference':
        results = run_inference(args)

    elif args.mode == 'kfold':
        results = train_kfold(args)

    print("\n" + "="*80)
    print("AGGC2022 Experiment Complete!")
    print("="*80 + "\n")

    return results


if __name__ == "__main__":
    main()
