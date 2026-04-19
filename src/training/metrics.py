"""
Metrics calculation utilities for MIL model evaluation.

Includes functions for computing accuracy, AUC, specificity at target sensitivity,
confusion matrices, and comprehensive per-class metrics.
"""

import numpy as np
from typing import Dict, Optional
from sklearn.metrics import roc_curve, auc, roc_auc_score, confusion_matrix


def get_spec_at_sens(
    labels: np.ndarray,
    probs: np.ndarray,
    target_sens: float = 0.98
) -> float:
    """
    Calculate macro-averaged specificity at a target sensitivity threshold using One-vs-Rest.

    Args:
        labels: Class labels (shape: [N,])
        probs: Predicted probabilities (shape: [N, num_classes])
        target_sens: Target sensitivity threshold (default 0.98)

    Returns:
        Macro-averaged specificity at the target sensitivity across all classes, or NaN if calculation fails
    """
    try:
        if len(np.unique(labels)) < 1:
            return float("nan")

        num_classes = probs.shape[1]
        specificities = []

        # One-vs-Rest for each class
        for class_idx in range(num_classes):
            labels_binary = (labels == class_idx).astype(int)

            if labels_binary.sum() == 0:
                continue

            class_probs = probs[:, class_idx]

            # Calculate ROC curve
            fpr, tpr, thresholds = roc_curve(labels_binary, class_probs)

            # Find threshold where sensitivity >= target_sens
            valid_idx = np.where(tpr >= target_sens)[0]

            if len(valid_idx) > 0:
                idx = valid_idx[0]
                spec = 1 - fpr[idx]
                specificities.append(spec)

        if len(specificities) > 0:
            return np.mean(specificities)
        else:
            return float("nan")

    except (ValueError, IndexError):
        return float("nan")


def calculate_metrics(
    y_true: np.ndarray,
    y_pred_probs: np.ndarray,
    num_classes: int,
    target_sensitivity: float = 0.98
) -> Dict:
    """
    Calculate comprehensive classification metrics including per-class ROC, specificity at target sensitivity,
    and confusion matrix.

    Args:
        y_true: True labels, shape (N,)
        y_pred_probs: Predicted probabilities, shape (N, num_classes)
        num_classes: Number of classes
        target_sensitivity: Target sensitivity level for specificity calculation (default: 0.98)

    Returns:
        Dictionary containing:
            - overall_acc: Overall accuracy
            - overall_auc: Macro-average AUC
            - confusion_matrix: Confusion matrix
            - per_class_metrics: Dict with per-class AUC, specificity at target sensitivity, etc.
    """
    # Overall accuracy
    y_pred = np.argmax(y_pred_probs, axis=1)
    overall_acc = (y_pred == y_true).mean()

    # Overall AUC (macro-average)
    try:
        if len(np.unique(y_true)) < 2:
            overall_auc = float("nan")
        elif num_classes == 2:
            # Binary classification: use probability of positive class (class 1)
            y_true_binary = (y_true == 1).astype(int)
            overall_auc = roc_auc_score(y_true_binary, y_pred_probs[:, 1])
        else:
            # Multi-class: use ovr
            overall_auc = roc_auc_score(y_true, y_pred_probs, multi_class="ovr", average="macro")
    except ValueError:
        overall_auc = float("nan")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    # Per-class metrics
    per_class_metrics = {}
    for c in range(num_classes):
        y_true_binary = (y_true == c).astype(int)
        y_pred_class = y_pred_probs[:, c]

        # ROC curve and AUC
        try:
            fpr, tpr, thresholds = roc_curve(y_true_binary, y_pred_class, pos_label=1)
            class_auc = auc(fpr, tpr)

            # Find threshold for target sensitivity
            idx = np.argmax(tpr >= target_sensitivity)
            sens_at_target = tpr[idx]
            spec_at_target = 1.0 - fpr[idx]
            thr_at_target = thresholds[idx]

            per_class_metrics[c] = {
                'auc': class_auc,
                'specificity_at_target_sens': spec_at_target,
                'sensitivity_at_target': sens_at_target,
                'threshold_at_target': thr_at_target
            }
        except ValueError:
            per_class_metrics[c] = {
                'auc': float("nan"),
                'specificity_at_target_sens': float("nan"),
                'sensitivity_at_target': float("nan"),
                'threshold_at_target': float("nan")
            }

    return {
        'overall_acc': overall_acc,
        'overall_auc': overall_auc,
        'confusion_matrix': cm,
        'per_class_metrics': per_class_metrics,
        'target_sensitivity': target_sensitivity
    }


def print_metrics_summary(
    metrics: Dict,
    num_classes: int,
    class_labels: Optional[Dict[int, str]] = None,
    prefix: str = ""
):
    """
    Print a formatted summary of evaluation metrics.

    Args:
        metrics: Dictionary returned by calculate_metrics()
        num_classes: Number of classes
        class_labels: Optional mapping of class indices to names
        prefix: Optional prefix for the output (e.g., "Test", "Validation")
    """
    if class_labels is None:
        class_labels = {i: f"Class {i}" for i in range(num_classes)}

    print(f"\n{'='*60}")
    if prefix:
        print(f"{prefix} Evaluation Metrics")
    else:
        print("Evaluation Metrics")
    print(f"{'='*60}\n")

    print(f"Overall Metrics:")
    print(f"  Accuracy: {metrics['overall_acc']:.4f}")
    print(f"  AUC:      {metrics['overall_auc']:.4f}")

    print(f"\nPer-Class Metrics:")
    for c in range(num_classes):
        class_metrics = metrics['per_class_metrics'][c]
        class_name = class_labels.get(c, f'Class {c}')
        print(f"  {class_name}:")
        print(f"    ROC AUC:                        {class_metrics['auc']:.4f}")
        print(f"    Specificity at 98% sensitivity: {class_metrics['specificity_at_target_sens']:.4f}")

    print(f"\nConfusion Matrix:")
    print(metrics['confusion_matrix'])
    print(f"{'='*60}\n")


def calculate_balanced_accuracy(
    labels: np.ndarray,
    predictions: np.ndarray,
    num_classes: int
) -> float:
    """
    Calculate balanced accuracy (macro-averaged recall).

    Balanced Accuracy = mean of per-class recall
    Handles class imbalance by giving equal weight to each class.

    Args:
        labels: Ground truth labels (N,)
        predictions: Predicted labels (N,)
        num_classes: Total number of classes

    Returns:
        Balanced accuracy score (0.0 to 1.0)
    """
    recalls = []
    for cls in range(num_classes):
        cls_mask = labels == cls
        if cls_mask.sum() > 0:
            # Recall for this class = TP / (TP + FN)
            recall = (predictions[cls_mask] == cls).mean()
            recalls.append(recall)
        else:
            # No samples for this class - skip
            continue

    if len(recalls) == 0:
        return 0.0

    return float(np.mean(recalls))


def calculate_stratified_balanced_accuracy(
    labels: np.ndarray,
    predictions: np.ndarray,
    stratify_by: np.ndarray,
    num_classes: int
) -> Dict[str, float]:
    """
    Calculate balanced accuracy stratified by a grouping variable.

    Args:
        labels: Ground truth labels (N,)
        predictions: Predicted labels (N,)
        stratify_by: Grouping variable (N,) - e.g., dataset names
        num_classes: Total number of classes

    Returns:
        Dict mapping group name to balanced accuracy
    """
    balanced_accs = {}
    unique_groups = np.unique(stratify_by)

    for group in unique_groups:
        mask = stratify_by == group
        if mask.sum() > 0:
            group_bal_acc = calculate_balanced_accuracy(
                labels[mask], predictions[mask], num_classes
            )
            balanced_accs[str(group)] = group_bal_acc

    return balanced_accs


def calculate_stratified_accuracy(
    labels: np.ndarray,
    predictions: np.ndarray,
    stratify_by: np.ndarray
) -> Dict[str, float]:
    """
    Calculate accuracy stratified by a grouping variable.

    Args:
        labels: Ground truth labels (N,)
        predictions: Predicted labels (N,)
        stratify_by: Grouping variable (N,) - e.g., dataset names or class IDs

    Returns:
        Dict mapping group name to accuracy
    """
    accuracies = {}
    unique_groups = np.unique(stratify_by)

    for group in unique_groups:
        mask = stratify_by == group
        if mask.sum() > 0:
            group_acc = (labels[mask] == predictions[mask]).mean()
            accuracies[str(group)] = float(group_acc)

    return accuracies


def calculate_per_dataset_per_class_accuracy(
    labels: np.ndarray,
    predictions: np.ndarray,
    datasets: np.ndarray,
    num_classes: int
) -> Dict[str, Dict[int, float]]:
    """
    Calculate accuracy for each dataset, broken down by class.

    Args:
        labels: Ground truth labels (N,)
        predictions: Predicted labels (N,)
        datasets: Dataset names (N,)
        num_classes: Number of classes

    Returns:
        Nested dict: {dataset_name: {class_id: accuracy}}
    """
    result = {}
    unique_datasets = np.unique(datasets)

    for dataset in unique_datasets:
        dataset_mask = datasets == dataset
        dataset_labels = labels[dataset_mask]
        dataset_preds = predictions[dataset_mask]

        class_accs = {}
        for cls in range(num_classes):
            class_mask = dataset_labels == cls
            if class_mask.sum() > 0:
                class_acc = (dataset_labels[class_mask] == dataset_preds[class_mask]).mean()
                class_accs[cls] = float(class_acc)
            else:
                class_accs[cls] = None  # No samples for this class in this dataset

        result[str(dataset)] = class_accs

    return result


def print_stratified_metrics(
    per_dataset_acc: Dict[str, float],
    per_class_acc: Dict[str, float],
    per_dataset_per_class: Dict[str, Dict[int, float]],
    class_names: Dict[int, str],
    prefix: str = ""
):
    """
    Pretty-print stratified accuracy metrics.

    Args:
        per_dataset_acc: {dataset_name: accuracy}
        per_class_acc: {class_id: accuracy}
        per_dataset_per_class: {dataset_name: {class_id: accuracy}}
        class_names: {class_id: class_name}
        prefix: String prefix for output (e.g., "Train", "Val")
    """
    print(f"\n{prefix} Per-Dataset Accuracy:")
    print("-" * 50)
    for dataset, acc in sorted(per_dataset_acc.items()):
        print(f"  {dataset:<20} {acc:.4f}")

    print(f"\n{prefix} Per-Class Accuracy:")
    print("-" * 50)
    for cls_id, acc in sorted(per_class_acc.items(), key=lambda x: int(x[0])):
        cls_name = class_names.get(int(cls_id), f"Class-{cls_id}")
        print(f"  {cls_id} ({cls_name}){' ' * (15 - len(cls_name))} {acc:.4f}")

    print(f"\n{prefix} Per-Dataset Per-Class Accuracy:")
    print("-" * 70)
    for dataset in sorted(per_dataset_per_class.keys()):
        print(f"  {dataset}:")
        for cls_id, acc in sorted(per_dataset_per_class[dataset].items()):
            if acc is not None:
                cls_name = class_names.get(cls_id, f"Class-{cls_id}")
                print(f"    {cls_id} ({cls_name}){' ' * (13 - len(cls_name))} {acc:.4f}")
            else:
                cls_name = class_names.get(cls_id, f"Class-{cls_id}")
                print(f"    {cls_id} ({cls_name}){' ' * (13 - len(cls_name))} N/A (no samples)")
