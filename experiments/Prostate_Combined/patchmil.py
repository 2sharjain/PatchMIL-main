"""
Prostate Combined Multi-Dataset MIL Training and Inference Experiment.

This script trains MIL models on combined prostate datasets for unified classification.
Combines: AGGC2022, PRAD, GTEx_Prostate, and DiagSet into a single training pipeline.

Classification Modes:
    4-Category (default): 0-Non-Cancer, 1-G3, 2-G4, 3-G5
    Binary (--binary_classification): 0-Non-Cancer, 1-Cancerous (G3+G4+G5)

Features:
    - Multi-dataset support with per-dataset feature paths and mapping directories
    - Per-dataset accuracy tracking after each epoch
    - Per-class accuracy tracking
    - Class balancing: caps benign class at 50% per epoch
    - Comprehensive statistics reporting

Usage:
    # Training with combined datasets (Multi-class)
    python patchmil.py --mode train --model abmil.base.uni_v2.none \\
        --labels_tsv /path/to/combined_patch_labels.tsv \\
        --aggc2022_features_path /path/to/aggc2022/features \\
        --aggc2022_mapping_dir /path/to/aggc2022/mapping \\
        --prad_features_path /path/to/prad/features \\
        --prad_mapping_dir /path/to/prad/mapping \\
        --gtex_features_path /path/to/gtex/features \\
        --gtex_mapping_dir /path/to/gtex/mapping \\
        --diagset_features_path /path/to/diagset/features \\
        --output_dir ./results/prostate_combined_abmil

    # Binary Classification Training
    python patchmil.py --mode train --model abmil.base.uni_v2.none \\
        --labels_tsv /path/to/combined_patch_labels.tsv \\
        --aggc2022_features_path /path/to/aggc2022/features \\
        --aggc2022_mapping_dir /path/to/aggc2022/mapping \\
        --prad_features_path /path/to/prad/features \\
        --prad_mapping_dir /path/to/prad/mapping \\
        --gtex_features_path /path/to/gtex/features \\
        --gtex_mapping_dir /path/to/gtex/mapping \\
        --diagset_features_path /path/to/diagset/features \\
        --output_dir ./results/prostate_combined_abmil_binary \\
        --binary_classification

    # Inference
    python patchmil.py --mode inference \\
        --labels_tsv /path/to/combined_patch_labels.tsv \\
        --aggc2022_features_path /path/to/aggc2022/features \\
        --aggc2022_mapping_dir /path/to/aggc2022/mapping \\
        --prad_features_path /path/to/prad/features \\
        --prad_mapping_dir /path/to/prad/mapping \\
        --gtex_features_path /path/to/gtex/features \\
        --gtex_mapping_dir /path/to/gtex/mapping \\
        --diagset_features_path /path/to/diagset/features \\
        --checkpoint ./results/prostate_combined_abmil/checkpoints/best_model.pt

    # Binary Classification Inference
    python patchmil.py --mode inference \\
        --labels_tsv /path/to/combined_patch_labels.tsv \\
        --aggc2022_features_path /path/to/aggc2022/features \\
        --aggc2022_mapping_dir /path/to/aggc2022/mapping \\
        --prad_features_path /path/to/prad/features \\
        --prad_mapping_dir /path/to/prad/mapping \\
        --gtex_features_path /path/to/gtex/features \\
        --gtex_mapping_dir /path/to/gtex/mapping \\
        --diagset_features_path /path/to/diagset/features \\
        --checkpoint ./results/prostate_combined_abmil_binary/checkpoints/best_model.pt \\
        --binary_classification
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
# Prostate Combined Configuration
# ============================================================================

# Unified 4-category classification system
# Labels are 0-indexed for PyTorch compatibility
PROSTATE_COMBINED_CLASS_NAMES = {
    0: 'Non-Cancer',
    1: 'G3',
    2: 'G4',
    3: 'G5'
}

# Binary classification: Non-Cancer (0) vs Cancerous (1)
# Non-Cancer (0) -> Non-Cancer (0)
# G3 (1), G4 (2), G5 (3) -> Cancerous (1)
PROSTATE_COMBINED_BINARY_CLASS_NAMES = {
    0: 'Non-Cancer',
    1: 'Cancerous'
}

NUM_CLASSES = 4  # Prostate Combined has 4 categories (will be updated to 2 if binary mode is enabled)


# ============================================================================
# Configuration Parser
# ============================================================================

def get_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Prostate Combined Multi-Dataset MIL Training and Inference',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Mode
    parser.add_argument('--mode', type=str, required=True, choices=['train', 'inference'],
                       help='Execution mode: train or inference')

    # Combined labels
    parser.add_argument('--labels_tsv', type=str, required=True,
                       help='Path to combined patch labels TSV file (from prostate_combined_labels.py)')
    parser.add_argument('--output_dir', type=str, default='./results/prostate_combined_patchmil',
                       help='Output directory for results')

    # AGGC2022 paths
    parser.add_argument('--aggc2022_features_path', type=str, required=True,
                       help='Path to AGGC2022 features directory')
    parser.add_argument('--aggc2022_mapping_dir', type=str, required=True,
                       help='Path to AGGC2022 patch mapping directory')

    # PRAD paths
    parser.add_argument('--prad_features_path', type=str, required=True,
                       help='Path to PRAD features directory')
    parser.add_argument('--prad_mapping_dir', type=str, required=True,
                       help='Path to PRAD patch mapping directory')

    # GTEx_Prostate paths
    parser.add_argument('--gtex_features_path', type=str, required=True,
                       help='Path to GTEx_Prostate features directory')
    parser.add_argument('--gtex_mapping_dir', type=str, required=True,
                       help='Path to GTEx_Prostate patch mapping directory')

    # DiagSet paths (no mapping directory)
    parser.add_argument('--diagset_features_path', type=str, required=True,
                       help='Path to DiagSet features directory')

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

    # Class balancing
    parser.add_argument('--balance_benign', action='store_true', default=True,
                       help='Balance benign class per epoch (cap at max_benign_ratio)')
    parser.add_argument('--no_balance_benign', dest='balance_benign', action='store_false',
                       help='Disable benign class balancing')
    parser.add_argument('--max_benign_ratio', type=float, default=0.5,
                       help='Maximum ratio of benign samples per epoch (default: 0.5 = 50%%)')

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
        0: Non-Cancer (Benign tissue)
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
# Class Balancing
# ============================================================================

def balance_benign_class(df: pd.DataFrame, max_ratio: float = 0.5, seed: int = 42) -> pd.DataFrame:
    """
    Balance dataset by capping benign (label 0) class at max_ratio.

    Args:
        df: Input DataFrame with 'label' and 'dataset' columns
        max_ratio: Maximum ratio for benign class (0.5 = 50%)
        seed: Random seed for reproducibility

    Returns:
        Balanced DataFrame
    """
    benign_df = df[df['label'] == 0]
    cancer_df = df[df['label'] != 0]

    num_cancer = len(cancer_df)
    num_benign = len(benign_df)
    total = num_benign + num_cancer

    benign_ratio = num_benign / total if total > 0 else 0

    if benign_ratio > max_ratio:
        # Calculate target benign count
        target_benign = int(num_cancer * max_ratio / (1 - max_ratio))

        # Stratified sampling by dataset to maintain dataset proportions
        benign_sampled_dfs = []
        for dataset in benign_df['dataset'].unique():
            dataset_benign = benign_df[benign_df['dataset'] == dataset]
            dataset_ratio = len(dataset_benign) / num_benign
            dataset_target = int(target_benign * dataset_ratio)

            if dataset_target > 0 and dataset_target < len(dataset_benign):
                sampled = dataset_benign.sample(n=dataset_target, random_state=seed)
                benign_sampled_dfs.append(sampled)
            else:
                benign_sampled_dfs.append(dataset_benign)

        benign_df = pd.concat(benign_sampled_dfs, ignore_index=True)

    # Combine and shuffle
    result_df = pd.concat([benign_df, cancer_df], ignore_index=True)
    result_df = result_df.sample(frac=1, random_state=seed).reset_index(drop=True)

    return result_df


# ============================================================================
# Dataloader Creation
# ============================================================================

def create_patch_dataloaders(args):
    """
    Create patch dataloaders for multi-dataset training.

    Args:
        args: Command-line arguments

    Returns:
        dict: {'train': DataLoader, 'val': DataLoader, 'test': DataLoader}
    """
    print("\n" + "="*80)
    print("Creating Multi-Dataset Patch DataLoaders")
    print("="*80)

    # Load combined labels DataFrame
    print(f"Loading combined labels from: {args.labels_tsv}")
    labels_df = pd.read_csv(args.labels_tsv, sep='\t')

    # Apply binary label remapping if enabled
    if args.binary_classification:
        print("\nApplying binary classification label remapping...")
        print("  Non-Cancer (0): Already combined from benign sources")
        print("  Cancerous (1): G3 + G4 + G5")
        labels_df = remap_labels_to_binary(labels_df)

    # Verify 'dataset' column exists
    if 'dataset' not in labels_df.columns:
        raise ValueError("Combined labels must have 'dataset' column")

    print(f"\nTotal patches: {len(labels_df)}")

    # Determine class names for display
    if args.binary_classification:
        display_class_names = PROSTATE_COMBINED_BINARY_CLASS_NAMES
    else:
        display_class_names = PROSTATE_COMBINED_CLASS_NAMES

    # Print overall class distribution
    print(f"\nOverall Class Distribution:")
    class_counts = labels_df['label'].value_counts().sort_index()
    for label, count in class_counts.items():
        class_name = display_class_names.get(label, f'Unknown-{label}')
        pct = (count / len(labels_df)) * 100
        print(f"  {label} ({class_name}): {count} ({pct:.1f}%)")

    # Print per-dataset distribution
    print(f"\nPer-Dataset Class Distribution:")
    for dataset in sorted(labels_df['dataset'].unique()):
        dataset_df = labels_df[labels_df['dataset'] == dataset]
        print(f"\n{dataset} ({len(dataset_df)} patches):")
        for label in sorted(dataset_df['label'].unique()):
            count = (dataset_df['label'] == label).sum()
            pct = (count / len(dataset_df)) * 100
            class_name = display_class_names.get(label, f'Unknown-{label}')
            print(f"    {label} ({class_name}): {count} ({pct:.1f}%)")

    # Print split distribution
    print(f"\nSplit Distribution:")
    split_counts = labels_df['fold_0'].value_counts()
    for split, count in split_counts.items():
        pct = (count / len(labels_df)) * 100
        print(f"  {split}: {count} ({pct:.1f}%)")

    # Construct multi-dataset paths
    dataset_feats_paths = {
        'AGGC2022': args.aggc2022_features_path,
        'PRAD': args.prad_features_path,
        'GTEx_Prostate': args.gtex_features_path,
        'DiagSet': args.diagset_features_path
    }

    dataset_mapping_dirs = {
        'AGGC2022': args.aggc2022_mapping_dir,
        'PRAD': args.prad_mapping_dir,
        'GTEx_Prostate': args.gtex_mapping_dir,
        'DiagSet': None  # DiagSet has no mapping directory
    }

    print(f"\nDataset Paths:")
    for dataset_name in sorted(dataset_feats_paths.keys()):
        feats_path = dataset_feats_paths[dataset_name]
        mapping_dir = dataset_mapping_dirs[dataset_name]
        print(f"  {dataset_name}:")
        print(f"    Features: {feats_path}")
        if mapping_dir:
            print(f"    Mapping:  {mapping_dir}")
        else:
            print(f"    Mapping:  None (uses all patches)")

    # Create datasets for each split
    print("\nCreating datasets...")
    train_dataset = PatchMILTrainingDataset(
        feats_path=args.aggc2022_features_path,  # Default/fallback path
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
            feats_path=args.aggc2022_features_path,
            df=labels_df,
            split="Validation",
            dataset_feats_paths=dataset_feats_paths,
            dataset_mapping_dirs=dataset_mapping_dirs,
            feature_key="features",
            cache_h5=args.cache_h5,
            seed=args.seed,
        )

    test_dataset = PatchMILTrainingDataset(
        feats_path=args.aggc2022_features_path,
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
    """Train model using predefined train/val/test splits with multi-dataset support."""

    # Determine number of classes and class names
    if args.binary_classification:
        num_classes = 2
        class_names = PROSTATE_COMBINED_BINARY_CLASS_NAMES
        classification_type = "Binary Classification (Non-Cancer vs Cancerous)"
    else:
        num_classes = NUM_CLASSES
        class_names = PROSTATE_COMBINED_CLASS_NAMES
        classification_type = "4-Category Classification (Non-Cancer, G3, G4, G5)"

    print("\n" + "="*80)
    print("Prostate Combined Multi-Dataset MIL Training")
    print("="*80)
    print(f"Model: {args.model}")
    print(f"Classification: {classification_type}")
    print(f"Datasets: AGGC2022, PRAD, GTEx_Prostate, DiagSet")
    print(f"Labels: {args.labels_tsv}")
    print(f"Output: {args.output_dir}")
    print(f"Device: {args.device}")
    print(f"Learning Rate: {args.lr}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Class Balancing: {args.balance_benign} (max benign ratio: {args.max_benign_ratio})")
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
        f.write("Prostate Combined Multi-Dataset Training Results\n")
        f.write("="*80 + "\n\n")
        f.write(f"Model: {args.model}\n")
        f.write(f"Datasets: AGGC2022, PRAD, GTEx_Prostate, DiagSet\n")
        f.write(f"Classification: {classification_type}\n")
        f.write(f"Class Balancing: {args.balance_benign}\n")
        if args.balance_benign:
            f.write(f"Max Benign Ratio: {args.max_benign_ratio}\n")
        f.write("\n")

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


# ============================================================================
# Inference Functions
# ============================================================================



# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    """Main execution function."""

    args = get_args()

    # Setup GPU before anything else
    if args.device == 'cuda':
        device, gpu_id = setup_gpu(args.gpu_id)
        args.device = str(device)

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
        f.write("Prostate Combined Multi-Dataset MIL Experiment Configuration\n")
        f.write("="*80 + "\n\n")
        for arg in sorted(vars(args)):
            f.write(f"{arg}: {getattr(args, arg)}\n")
        f.write("\n" + "="*80 + "\n")
        f.write(f"\nClass Names:\n")
        if args.binary_classification:
            f.write("Binary Classification Mode:\n")
            for label, name in PROSTATE_COMBINED_BINARY_CLASS_NAMES.items():
                f.write(f"  {label}: {name}\n")
            f.write("\n4-Category to Binary Mapping:\n")
            f.write("  Non-Cancer (0) -> Non-Cancer (0)\n")
            f.write("  G3 (1) -> Cancerous (1)\n")
            f.write("  G4 (2) -> Cancerous (1)\n")
            f.write("  G5 (3) -> Cancerous (1)\n")
        else:
            f.write("4-Category Mode (Non-Cancer, G3, G4, G5):\n")
            for label, name in PROSTATE_COMBINED_CLASS_NAMES.items():
                f.write(f"  {label}: {name}\n")
    print(f"Configuration saved to: {config_path}\n")

    # Execute based on mode
    if args.mode == 'train':
        results = train_single_split(args)
    elif args.mode == 'inference':
        raise NotImplementedError("Inference mode not yet implemented for multi-dataset")

    print("\n" + "="*80)
    print("Prostate Combined Experiment Complete!")
    print("="*80 + "\n")

    return results


if __name__ == "__main__":
    main()
