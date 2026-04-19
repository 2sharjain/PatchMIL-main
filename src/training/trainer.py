"""
Trainer module for Multiple Instance Learning (MIL) models.

Provides comprehensive training, validation, and k-fold cross-validation functionality.
"""

import os
import csv
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from typing import Dict, Tuple, Optional, List
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
import pandas as pd

from .metrics import calculate_metrics, get_spec_at_sens, print_metrics_summary


def set_seed(seed: int = 42):
    """Set random seed for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class MILTrainer:
    """
    Trainer class for MIL models with support for single-split and k-fold cross-validation training.

    Args:
        model: MIL model instance (from PatchMIL)
        loaders: Dictionary with 'train', 'val', 'test' DataLoaders
        out_dir: Output directory for checkpoints and logs
        num_classes: Number of output classes
        lr: Learning rate (default: 1e-4)
        weight_decay: Weight decay for optimizer (default: 0.0)
        epochs: Number of training epochs (default: 50)
        early_stopping_patience: Patience for early stopping (default: 10)
        device: Device to use ('cuda' or 'cpu')
        seed: Random seed for reproducibility (default: 42)
    """

    def __init__(
        self,
        model: nn.Module,
        loaders: Dict[str, DataLoader],
        out_dir: str,
        num_classes: int,
        lr: float = 1e-4,
        weight_decay: float = 1e-5,
        epochs: int = 20,
        early_stopping_patience: int = 5,
        min_epochs: int = 10,
        device: str = "cuda",
        seed: int = 42,
        use_mixed_precision: bool = True,
        use_class_weights: bool = True,
        class_names: Optional[Dict[int, str]] = None,
    ):
        self.model = model
        self.loaders = loaders
        self.out_dir = out_dir
        self.num_classes = num_classes
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.early_stopping_patience = early_stopping_patience
        self.min_epochs = min_epochs
        self.device = torch.device(device if torch.cuda.is_available() and device != "cpu" else "cpu")
        self.seed = seed
        self.use_mixed_precision = use_mixed_precision
        self.use_class_weights = use_class_weights

        set_seed(seed)

        os.makedirs(out_dir, exist_ok=True)

        self.model = self.model.to(self.device)

        # AdamW optimizer with weight decay
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)

        # Cosine annealing scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=epochs, eta_min=0
        )

        # Class-weighted cross-entropy loss
        if use_class_weights:
            # Compute class weights from training data
            class_weights = self._compute_class_weights()
            self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        else:
            self.criterion = nn.CrossEntropyLoss()

        # Mixed precision training
        self.scaler = torch.cuda.amp.GradScaler() if use_mixed_precision and self.device.type == "cuda" else None

        # Store class names for pretty printing stratified metrics
        # Default to 4-category prostate names if not provided
        if class_names is None:
            self.class_names = {
                0: 'Non-Cancer',
                1: 'G3',
                2: 'G4',
                3: 'G5'
            }
        else:
            self.class_names = class_names

        print(f"\n>>> Using device: {self.device}")
        if self.device.type == "cuda":
            print(f"    GPU: {torch.cuda.get_device_name(0)}")
        print(f">>> Optimizer: AdamW (lr={lr}, weight_decay={weight_decay})")
        print(f">>> Scheduler: CosineAnnealingLR")
        print(f">>> Mixed Precision: {use_mixed_precision and self.device.type == 'cuda'}")
        print(f">>> Class-weighted Loss: {use_class_weights}")
        print(f">>> Min Epochs: {min_epochs}, Max Epochs: {epochs}, Early Stop Patience: {early_stopping_patience}")

    def _compute_class_weights(self) -> torch.Tensor:
        """Compute class weights from training data for balanced loss."""
        from collections import Counter

        all_labels = []
        for _, labels, _ in self.loaders['train']:
            all_labels.extend(labels.cpu().numpy().tolist())

        # Count class frequencies
        class_counts = Counter(all_labels)

        # Compute inverse frequency weights
        total_samples = len(all_labels)
        weights = torch.zeros(self.num_classes)

        for class_idx in range(self.num_classes):
            count = class_counts.get(class_idx, 1)  # Avoid division by zero
            weights[class_idx] = total_samples / (self.num_classes * count)

        weights = weights.to(self.device)
        print(f">>> Class weights: {weights.cpu().numpy()}")

        return weights

    def train_one_epoch(self) -> Tuple[float, float, float, float, Dict, Dict, Dict, Dict]:
        """Train for one epoch with mixed precision support."""
        self.model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        all_probs = []
        all_labels = []
        all_datasets = []  # Track dataset for each sample

        for feats_list, labels, metadata_list in tqdm(self.loaders['train'], desc="Train", leave=False):
            labels = labels.to(self.device)

            self.optimizer.zero_grad()

            # Mixed precision training
            if self.scaler is not None:
                with torch.amp.autocast('cuda'):
                    logits_list = []
                    for bag_feats in feats_list:
                        bag_feats = bag_feats.to(self.device).unsqueeze(0)  # Add batch dimension
                        results_dict, _ = self.model(bag_feats)
                        logits = results_dict['logits']
                        logits_list.append(logits)

                    logits_batch = torch.cat(logits_list, dim=0)
                    loss = self.criterion(logits_batch, labels)

                # Scaled backward pass
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()

            else:
                logits_list = []
                for bag_feats in feats_list:
                    bag_feats = bag_feats.to(self.device).unsqueeze(0)  # Add batch dimension
                    results_dict, _ = self.model(bag_feats)
                    logits = results_dict['logits']
                    logits_list.append(logits)

                logits_batch = torch.cat(logits_list, dim=0)
                loss = self.criterion(logits_batch, labels)
                loss.backward()
                self.optimizer.step()

            total_loss += loss.item() * labels.size(0)

            probs = torch.softmax(logits_batch, dim=1)
            preds = probs.argmax(dim=1)

            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)

            all_probs.append(probs.detach().cpu())
            all_labels.append(labels.detach().cpu())

            # Accumulate metadata for stratified metrics
            datasets = [meta.get('dataset', 'Unknown') for meta in metadata_list]
            all_datasets.extend(datasets)

        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples

        all_probs = torch.cat(all_probs, dim=0).numpy()
        all_labels = torch.cat(all_labels, dim=0).numpy()

        try:
            if len(np.unique(all_labels)) < 2:
                auc = float("nan")
            elif self.num_classes == 2:
                from sklearn.metrics import roc_auc_score
                all_labels_binary = (all_labels == 1).astype(int)
                auc = roc_auc_score(all_labels_binary, all_probs[:, 1])
            else:
                from sklearn.metrics import roc_auc_score
                auc = roc_auc_score(all_labels, all_probs, multi_class="ovr", average="macro")
        except ValueError:
            auc = float("nan")

        # Calculate stratified metrics
        from .metrics import (
            calculate_balanced_accuracy,
            calculate_stratified_balanced_accuracy,
            calculate_stratified_accuracy,
            calculate_per_dataset_per_class_accuracy
        )

        all_labels_np = np.array(all_labels)
        all_preds_np = np.argmax(all_probs, axis=1)
        all_datasets_np = np.array(all_datasets)

        # Balanced accuracy (overall)
        balanced_acc = calculate_balanced_accuracy(
            all_labels_np, all_preds_np, self.num_classes
        )

        # Per-dataset accuracy
        per_dataset_acc = calculate_stratified_accuracy(
            all_labels_np, all_preds_np, all_datasets_np
        )

        # Per-dataset balanced accuracy
        per_dataset_bal_acc = calculate_stratified_balanced_accuracy(
            all_labels_np, all_preds_np, all_datasets_np, self.num_classes
        )

        # Per-class accuracy
        per_class_acc = calculate_stratified_accuracy(
            all_labels_np, all_preds_np, all_labels_np
        )

        # Per-dataset per-class accuracy
        per_dataset_per_class = calculate_per_dataset_per_class_accuracy(
            all_labels_np, all_preds_np, all_datasets_np, self.num_classes
        )

        return (avg_loss, avg_acc, auc, balanced_acc,
                per_dataset_acc, per_dataset_bal_acc, per_class_acc, per_dataset_per_class)

    @torch.no_grad()
    def eval_one_epoch(
        self,
        split: str = 'val',
        return_predictions: bool = False
    ) -> Tuple:
        """Evaluate model on validation or test set."""
        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        all_probs = []
        all_labels = []
        all_datasets = []  # Track dataset for each sample

        loader = self.loaders[split]
        if loader is None:
            return float("nan"), float("nan"), float("nan"), float("nan"), None, None, {}, {}, {}, {}
        for feats_list, labels, metadata_list in tqdm(loader, desc=f"Eval ({split})", leave=False):
            labels = labels.to(self.device)

            logits_list = []
            for bag_feats in feats_list:
                bag_feats = bag_feats.to(self.device).unsqueeze(0)
                results_dict, _ = self.model(bag_feats)
                logits = results_dict['logits']
                logits_list.append(logits)

            logits_batch = torch.cat(logits_list, dim=0)

            loss = self.criterion(logits_batch, labels)

            total_loss += loss.item() * labels.size(0)

            probs = torch.softmax(logits_batch, dim=1)
            preds = probs.argmax(dim=1)

            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)

            all_probs.append(probs.detach().cpu())
            all_labels.append(labels.detach().cpu())

            # Accumulate metadata for stratified metrics
            datasets = [meta.get('dataset', 'Unknown') for meta in metadata_list]
            all_datasets.extend(datasets)

        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples

        all_probs = torch.cat(all_probs, dim=0).numpy()
        all_labels = torch.cat(all_labels, dim=0).numpy()

        try:
            if len(np.unique(all_labels)) < 2:
                auc = float("nan")
            elif self.num_classes == 2:
                from sklearn.metrics import roc_auc_score
                all_labels_binary = (all_labels == 1).astype(int)
                auc = roc_auc_score(all_labels_binary, all_probs[:, 1])
            else:
                from sklearn.metrics import roc_auc_score
                auc = roc_auc_score(all_labels, all_probs, multi_class="ovr", average="macro")
        except ValueError:
            auc = float("nan")

        # Calculate stratified metrics and balanced accuracy
        from .metrics import (
            calculate_balanced_accuracy,
            calculate_stratified_balanced_accuracy,
            calculate_stratified_accuracy,
            calculate_per_dataset_per_class_accuracy
        )

        all_labels_np = np.array(all_labels)
        all_preds_np = np.argmax(np.array(all_probs), axis=1)
        all_datasets_np = np.array(all_datasets)

        # Balanced accuracy
        balanced_acc = calculate_balanced_accuracy(
            all_labels_np, all_preds_np, self.num_classes
        )

        per_dataset_acc = calculate_stratified_accuracy(
            all_labels_np, all_preds_np, all_datasets_np
        )
        per_dataset_bal_acc = calculate_stratified_balanced_accuracy(
            all_labels_np, all_preds_np, all_datasets_np, self.num_classes
        )
        per_class_acc = calculate_stratified_accuracy(
            all_labels_np, all_preds_np, all_labels_np
        )
        per_dataset_per_class = calculate_per_dataset_per_class_accuracy(
            all_labels_np, all_preds_np, all_datasets_np, self.num_classes
        )

        if return_predictions:
            return (avg_loss, avg_acc, auc, balanced_acc, np.array(all_labels), np.array(all_probs),
                    per_dataset_acc, per_dataset_bal_acc, per_class_acc, per_dataset_per_class)
        else:
            return (avg_loss, avg_acc, auc, balanced_acc,
                    per_dataset_acc, per_dataset_bal_acc, per_class_acc, per_dataset_per_class)

    def train(self) -> Dict:
        """
        Train the model for the specified number of epochs with early stopping.

        Returns:
            Dictionary with training results including best validation metrics and test results
        """
        # Create CSV file for training stats
        stats_path = os.path.join(self.out_dir, "training_stats.csv")
        with open(stats_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "train_acc", "train_auc", "train_balanced_acc",
                             "val_loss", "val_acc", "val_auc", "val_balanced_acc", "val_spec_at_98sens"])

        best_balanced_acc = 0.0  # Track best validation balanced accuracy
        best_spec_at_98 = 0.0  # Track best validation Spec@98Sens for reference
        ckpt_dir = os.path.join(self.out_dir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
        best_ckpt_path = os.path.join(ckpt_dir, "best_model.pt")
        patience_counter = 0
        best_train_acc = 0.0

        print("\n=== Starting training ===")
        for epoch in tqdm(range(1, self.epochs + 1), desc="Epochs", position=0):
            print(f"\nEpoch {epoch}/{self.epochs}")

            # Training
            (train_loss, train_acc, train_auc, train_bal_acc,
             train_per_dataset, train_per_dataset_bal_acc, train_per_class,
             train_per_dataset_per_class) = self.train_one_epoch()
            print(f"  Train   - loss: {train_loss:.4f}, acc: {train_acc:.4f}, auc: {train_auc:.4f}")

            # Validation
            (val_loss, val_acc, val_auc, val_bal_acc, val_labels, val_probs,
             val_per_dataset, val_per_dataset_bal_acc, val_per_class,
             val_per_dataset_per_class) = self.eval_one_epoch(
                split='val', return_predictions=True
            )
            val_available = val_labels is not None and val_probs is not None

            if not val_available:
                #skip validation metrics but continue with checkpoint saving
                print("  No validation data available, skipping validation metrics.")
                val_spec_at_98 = 0.0  # Default value when no validation data
            else:
                # Calculate specificity at 98% sensitivity
                val_spec_at_98 = get_spec_at_sens(val_labels, val_probs, target_sens=0.98)

                print(f"  Val     - loss: {val_loss:.4f}, acc: {val_acc:.4f}, auc: {val_auc:.4f}, spec@98sens: {val_spec_at_98:.4f}")

                # Print balanced accuracy
                print(f"  Train Balanced Acc: {train_bal_acc:.4f}, Val Balanced Acc: {val_bal_acc:.4f}")

                # Print stratified metrics with balanced accuracy
                from .metrics import print_stratified_metrics

                print(f"\n  Train Per-Dataset Balanced Accuracy:")
                print("  " + "-" * 50)
                for dataset, bal_acc in sorted(train_per_dataset_bal_acc.items()):
                    print(f"    {dataset:<20} {bal_acc:.4f}")

                print(f"\n  Val Per-Dataset Balanced Accuracy:")
                print("  " + "-" * 50)
                for dataset, bal_acc in sorted(val_per_dataset_bal_acc.items()):
                    print(f"    {dataset:<20} {bal_acc:.4f}")

                # Print standard accuracy stratified metrics
                print_stratified_metrics(
                    train_per_dataset, train_per_class, train_per_dataset_per_class,
                    self.class_names if hasattr(self, 'class_names') else {},
                    prefix="  Train"
                )
                print_stratified_metrics(
                    val_per_dataset, val_per_class, val_per_dataset_per_class,
                    self.class_names if hasattr(self, 'class_names') else {},
                    prefix="  Val"
                )

            # Save epoch checkpoint
            epoch_ckpt_path = os.path.join(ckpt_dir, f"epoch_{epoch:03d}.pt")

            torch.save(
                {
                    "epoch": epoch,
                    "model_state": self.model.state_dict(),
                    "optimizer_state": self.optimizer.state_dict(),
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "train_auc": train_auc,
                    "train_balanced_acc": train_bal_acc,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "val_auc": val_auc,
                    "val_balanced_acc": val_bal_acc,
                    "val_spec_at_98sens": val_spec_at_98,  # Keep for reference
                },
                epoch_ckpt_path,
            )
            print(f"  Saved epoch checkpoint → {epoch_ckpt_path}")
            
            if val_available:
                # Early stopping logic based on balanced accuracy (only after minimum epochs)
                if not np.isnan(val_bal_acc) and val_bal_acc > best_balanced_acc:
                    best_balanced_acc = val_bal_acc
                    best_spec_at_98 = val_spec_at_98  # Track Spec@98Sens for the best model
                    patience_counter = 0

                    torch.save(
                        {
                            "epoch": epoch,
                            "model_state": self.model.state_dict(),
                            "optimizer_state": self.optimizer.state_dict(),
                            "scheduler_state": self.scheduler.state_dict(),
                            "train_balanced_acc": train_bal_acc,
                            "val_loss": val_loss,
                            "val_acc": val_acc,
                            "val_auc": val_auc,
                            "val_balanced_acc": val_bal_acc,
                            "val_spec_at_98sens": val_spec_at_98,  # Keep for reference
                        },
                        best_ckpt_path,
                    )
                    print(f"  New BEST checkpoint (Balanced Acc={val_bal_acc:.4f}) saved → {best_ckpt_path}")

                else:
                    patience_counter += 1
                    print(
                        f"  → No improvement in Balanced Accuracy. Patience: "
                        f"{patience_counter}/{self.early_stopping_patience}"
                    )

                    # Early stopping only after minimum epochs
                    if epoch >= self.min_epochs and patience_counter >= self.early_stopping_patience:
                        print(f"\nEarly stopping triggered after {epoch} epochs (min_epochs={self.min_epochs}).")
                        break
            else:
                if train_acc > best_train_acc:
                    #use the model with highest train acc as best checkpoint
                    best_train_acc = train_acc
                    torch.save(
                        {
                            "epoch": epoch,
                            "model_state": self.model.state_dict(),
                            "optimizer_state": self.optimizer.state_dict(),
                            "scheduler_state": self.scheduler.state_dict(),
                            "train_acc": train_acc,
                        },
                        best_ckpt_path,
                    )
                    print(f"  New BEST checkpoint (Train_ACC={train_acc:.4f}) saved → {best_ckpt_path}")
                
            # Step the scheduler at the end of each epoch
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"  Learning rate: {current_lr:.6f}")

            # Save stats row after each epoch
            with open(stats_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    epoch,
                    train_loss, train_acc, train_auc, train_bal_acc,
                    val_loss, val_acc, val_auc, val_bal_acc, val_spec_at_98
                ])

        print("\n=== Training finished ===")
        print(f"Best validation balanced accuracy: {best_balanced_acc:.4f}")

        # Evaluate on test set with best checkpoint
        if os.path.exists(best_ckpt_path):
            print("\nLoading best checkpoint for test evaluation...")
            ckpt = torch.load(best_ckpt_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state"])

        (test_loss, test_acc, test_auc, test_bal_acc, test_labels, test_probs,
         test_per_dataset, test_per_dataset_bal_acc, test_per_class,
         test_per_dataset_per_class) = self.eval_one_epoch(
            split='test', return_predictions=True
        )

        # Calculate test specificity at 98% sensitivity
        test_spec_at_98 = get_spec_at_sens(test_labels, test_probs, target_sens=0.98)

        print(f"\nTest  - loss: {test_loss:.4f}, acc: {test_acc:.4f}, auc: {test_auc:.4f}, spec@98sens: {test_spec_at_98:.4f}")

        # Print test balanced accuracy
        print("\n" + "="*70)
        print("TEST BALANCED ACCURACY AND STRATIFIED METRICS")
        print("="*70)
        print(f"\nOverall Test Balanced Accuracy: {test_bal_acc:.4f}")

        print(f"\nTest Per-Dataset Balanced Accuracy:")
        print("-" * 50)
        for dataset, bal_acc in sorted(test_per_dataset_bal_acc.items()):
            print(f"  {dataset:<20} {bal_acc:.4f}")

        # Print test standard accuracy stratified metrics
        from .metrics import print_stratified_metrics
        print_stratified_metrics(
            test_per_dataset, test_per_class, test_per_dataset_per_class,
            self.class_names if hasattr(self, 'class_names') else {},
            prefix="Test"
        )

        # Calculate comprehensive test metrics
        test_metrics = calculate_metrics(test_labels, test_probs, self.num_classes)
        print_metrics_summary(test_metrics, self.num_classes, prefix="Test")

        return {
            "best_val_balanced_acc": best_balanced_acc,
            "best_val_spec_at_98sens": best_spec_at_98,  # Keep for reference
            "test_loss": test_loss,
            "test_acc": test_acc,
            "test_auc": test_auc,
            "test_balanced_acc": test_bal_acc,
            "test_spec_at_98sens": test_spec_at_98,
            "test_labels": test_labels,
            "test_probs": test_probs,
            "test_metrics": test_metrics
        }


def train_model(
    model: nn.Module,
    loaders: Dict[str, DataLoader],
    out_dir: str,
    num_classes: int,
    **kwargs
) -> Dict:
    """
    Convenience function to create a trainer and train the model.

    Args:
        model: MIL model instance
        loaders: Dictionary with 'train', 'val', 'test' DataLoaders
        out_dir: Output directory for checkpoints and logs
        num_classes: Number of output classes
        **kwargs: Additional arguments passed to MILTrainer

    Returns:
        Dictionary with training results
    """
    trainer = MILTrainer(
        model=model,
        loaders=loaders,
        out_dir=out_dir,
        num_classes=num_classes,
        **kwargs
    )
    return trainer.train()


def train_kfold_cv(
    model_fn,
    feats_path: str,
    labels_tsv: str,
    out_dir: str,
    num_classes: int,
    k_folds: int = 5,
    batch_size: int = 1,
    num_workers: int = 4,
    num_features: Optional[int] = None,
    **trainer_kwargs
) -> List[Dict]:
    """
    Perform k-fold cross-validation training.

    Args:
        model_fn: Function that returns a new model instance (callable)
        feats_path: Path to directory containing .h5 feature files
        labels_tsv: Path to TSV file with slide labels
        out_dir: Output directory for checkpoints and logs
        num_classes: Number of output classes
        k_folds: Number of folds for cross-validation (default: 5)
        batch_size: Batch size for dataloaders (default: 1)
        num_workers: Number of workers for dataloaders (default: 4)
        num_features: Maximum number of patches per slide (default: None)
        **trainer_kwargs: Additional arguments passed to MILTrainer

    Returns:
        List of dictionaries with results for each fold
    """
    from src.dataloaders import SlideTrainingDataset
    from torch.utils.data import DataLoader

    # Load labels
    df = pd.read_csv(labels_tsv, sep="\t")

    # Get training + validation data for k-fold split
    train_val_df = df[df['fold_0'].isin(['Training', 'Validation'])].copy()
    test_df = df[df['fold_0'] == 'Testing'].copy()

    # Create k-fold splits
    skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=trainer_kwargs.get('seed', 42))

    fold_results = []

    print(f"\n{'='*60}")
    print(f"Starting {k_folds}-Fold Cross-Validation")
    print(f"{'='*60}\n")

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(train_val_df, train_val_df['label'])):
        print(f"\n\n{'#'*60}")
        print(f"# FOLD {fold_idx + 1}/{k_folds}")
        print(f"{'#'*60}\n")

        # Create fold-specific dataframes
        fold_train_df = train_val_df.iloc[train_idx].copy()
        fold_val_df = train_val_df.iloc[val_idx].copy()

        fold_train_df['fold_0'] = 'Training'
        fold_val_df['fold_0'] = 'Validation'

        # Combine with test set
        fold_df = pd.concat([fold_train_df, fold_val_df, test_df], ignore_index=True)

        # Custom collate function
        def collate_fn(batch):
            features_list = [item[0] for item in batch]
            labels = torch.stack([item[1] for item in batch])
            metadata_list = [item[2] for item in batch]
            return features_list, labels, metadata_list

        # Create datasets
        train_dataset = SlideTrainingDataset(
            feats_path=feats_path,
            df=fold_df,
            split='Training',
            num_features=num_features,
            random_sampling=True,
            seed=trainer_kwargs.get('seed', 42)
        )

        val_dataset = SlideTrainingDataset(
            feats_path=feats_path,
            df=fold_df,
            split='Validation',
            num_features=num_features,
            random_sampling=False,
            seed=trainer_kwargs.get('seed', 42)
        )

        test_dataset = SlideTrainingDataset(
            feats_path=feats_path,
            df=fold_df,
            split='Testing',
            num_features=num_features,
            random_sampling=False,
            seed=trainer_kwargs.get('seed', 42)
        )

        # Create dataloaders
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, collate_fn=collate_fn
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, collate_fn=collate_fn
        )
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, collate_fn=collate_fn
        )

        loaders = {'train': train_loader, 'val': val_loader, 'test': test_loader}

        # Create new model for this fold
        model = model_fn()

        # Create fold-specific output directory
        fold_out_dir = os.path.join(out_dir, f"fold_{fold_idx}")
        os.makedirs(fold_out_dir, exist_ok=True)

        # Train on this fold
        result = train_model(
            model=model,
            loaders=loaders,
            out_dir=fold_out_dir,
            num_classes=num_classes,
            **trainer_kwargs
        )

        result['fold'] = fold_idx
        fold_results.append(result)

        print(f"\nFold {fold_idx} Results:")
        print(f"  Val Spec@98Sens:  {result['best_val_spec_at_98sens']:.4f}")
        print(f"  Test Acc:         {result['test_acc']:.4f}")
        print(f"  Test AUC:         {result['test_auc']:.4f}")
        print(f"  Test Spec@98Sens: {result['test_spec_at_98sens']:.4f}")

    # Print aggregate results
    print(f"\n\n{'='*60}")
    print(f"K-Fold Cross-Validation Complete")
    print(f"{'='*60}\n")

    avg_val_spec = np.mean([r['best_val_spec_at_98sens'] for r in fold_results])
    avg_test_acc = np.mean([r['test_acc'] for r in fold_results])
    avg_test_auc = np.mean([r['test_auc'] for r in fold_results])
    avg_test_spec = np.mean([r['test_spec_at_98sens'] for r in fold_results])

    print(f"Average Results Across {k_folds} Folds:")
    print(f"  Val Spec@98Sens:  {avg_val_spec:.4f}")
    print(f"  Test Acc:         {avg_test_acc:.4f}")
    print(f"  Test AUC:         {avg_test_auc:.4f}")
    print(f"  Test Spec@98Sens: {avg_test_spec:.4f}")

    return fold_results
