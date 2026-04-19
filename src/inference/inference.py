"""
Inference module for MIL models.

Provides unified functions for running inference on trained models with both
slide-level and tile-level dataloaders, and saving predictions.
"""

import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from typing import Dict, Tuple, Optional, List
from torch.utils.data import DataLoader


@torch.no_grad()
def run_inference(
    model: nn.Module,
    loader: DataLoader,
    device: str = "cuda",
    return_attention: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, list, Optional[list]]:
    """
    Run inference on a dataset using a trained MIL model.

    Args:
        model: Trained MIL model
        loader: DataLoader for the dataset
        device: Device to use ('cuda' or 'cpu')
        return_attention: If True, returns attention scores for each slide

    Returns:
        Tuple of (labels, predictions, probabilities, metadata_list, [attention_scores])
            - labels: Ground truth labels (N,)
            - predictions: Predicted class labels (N,)
            - probabilities: Predicted class probabilities (N, num_classes)
            - metadata_list: List of metadata dicts (with slide_id, num_patches, etc.)
            - attention_scores: List of attention score arrays (only if return_attention=True)
    """
    device = torch.device(device if torch.cuda.is_available() and device != "cpu" else "cpu")
    model = model.to(device)
    model.eval()

    all_labels = []
    all_preds = []
    all_probs = []
    all_metadata = []
    all_attention = [] if return_attention else None

    for feats_list, labels, metadata_list in tqdm(loader, desc="Inference"):
        labels = labels.to(device)

        for idx, bag_feats in enumerate(feats_list):
            bag_feats = bag_feats.to(device).unsqueeze(0)

            # Run inference
            results_dict, log_dict = model(
                bag_feats,
                return_attention=return_attention
            )

            logits = results_dict['logits']
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)

            all_labels.append(labels[idx].cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            all_metadata.append(metadata_list[idx])

            if return_attention and 'attention' in log_dict:
                all_attention.append(log_dict['attention'].cpu().numpy())

    all_labels = np.array(all_labels)
    all_preds = np.concatenate(all_preds)
    all_probs = np.concatenate(all_probs, axis=0)

    return all_labels, all_preds, all_probs, all_metadata, all_attention


def save_predictions(
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    slide_ids: list,
    save_path: str,
    class_names: Optional[Dict[int, str]] = None
):
    """
    Save predictions to a CSV file.

    Args:
        labels: Ground truth labels (N,)
        predictions: Predicted class labels (N,)
        probabilities: Predicted class probabilities (N, num_classes)
        slide_ids: List of slide IDs
        save_path: Path to save the CSV file
        class_names: Optional mapping of class indices to names
    """
    num_classes = probabilities.shape[1]

    # Create DataFrame
    results = {
        'slide_id': slide_ids,
        'true_label': labels,
        'pred_label': predictions
    }

    # Add probability columns
    for c in range(num_classes):
        col_name = f'prob_class_{c}'
        if class_names is not None and c in class_names:
            col_name = f'prob_{class_names[c]}'
        results[col_name] = probabilities[:, c]

    # Add label names if provided
    if class_names is not None:
        results['true_label_name'] = [class_names.get(int(l), f'Class_{l}') for l in labels]
        results['pred_label_name'] = [class_names.get(int(p), f'Class_{p}') for p in predictions]

    df = pd.DataFrame(results)

    # Save to CSV
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)

    print(f"Predictions saved to: {save_path}")
    return df


def load_checkpoint_and_infer(
    model: nn.Module,
    checkpoint_path: str,
    loader: DataLoader,
    save_predictions_path: Optional[str] = None,
    class_names: Optional[Dict[int, str]] = None,
    device: str = "cuda",
    return_attention: bool = False
) -> Dict:
    """
    Load a model checkpoint and run inference.

    Args:
        model: MIL model instance (will be loaded with checkpoint weights)
        checkpoint_path: Path to the model checkpoint (.pt file)
        loader: DataLoader for the dataset
        save_predictions_path: Optional path to save predictions CSV
        class_names: Optional mapping of class indices to names
        device: Device to use ('cuda' or 'cpu')
        return_attention: If True, returns attention scores

    Returns:
        Dictionary with inference results including labels, predictions, probabilities, and metrics
    """
    from ..training.metrics import calculate_metrics, print_metrics_summary

    # Load checkpoint
    device = torch.device(device if torch.cuda.is_available() and device != "cpu" else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if 'model_state' in checkpoint:
        model.load_state_dict(checkpoint['model_state'])
    else:
        model.load_state_dict(checkpoint)

    print(f"Loaded checkpoint from: {checkpoint_path}")

    # Run inference
    labels, preds, probs, metadata_list, attention = run_inference(
        model=model,
        loader=loader,
        device=device,
        return_attention=return_attention
    )

    # Extract slide IDs from metadata
    slide_ids = [meta['slide_id'] for meta in metadata_list]

    # Calculate metrics
    num_classes = probs.shape[1]
    metrics = calculate_metrics(labels, probs, num_classes)

    # Print metrics
    print_metrics_summary(metrics, num_classes, class_labels=class_names, prefix="Inference")

    # Save predictions if requested
    predictions_df = None
    if save_predictions_path is not None:
        predictions_df = save_predictions(
            labels=labels,
            predictions=preds,
            probabilities=probs,
            slide_ids=slide_ids,
            save_path=save_predictions_path,
            class_names=class_names
        )

    results = {
        'labels': labels,
        'predictions': preds,
        'probabilities': probs,
        'slide_ids': slide_ids,
        'metadata': metadata_list,
        'metrics': metrics,
        'predictions_df': predictions_df
    }

    if return_attention:
        results['attention'] = attention

    return results
