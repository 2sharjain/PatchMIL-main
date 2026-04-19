"""
Unified dataloaders for training and inference.

This module consolidates dataloaders for slide-level and patch-level
training and inference into a single location.
"""

# Builder pattern (recommended interface)
from .builder import create_dataloader, list_available_dataloaders

# Training dataloaders
from .slide_dataloader import SlideTrainingDataset, create_slide_training_dataloaders
from .patch_dataloader import PatchMILTrainingDataset, create_patchmil_training_dataloaders

# Inference dataloaders
from .base import BaseInferenceDataset
from .patch_dataloader import PatchMILInferenceDataset, mil_collate, create_patchmil_inference_dataloader
from .slide_dataloader import SlideInferenceDataset, create_slide_inference_dataloader

__all__ = [
    # Builder (recommended)
    'create_dataloader',
    'list_available_dataloaders',
    # Training
    'SlideTrainingDataset',
    'PatchMILTrainingDataset',
    'create_slide_training_dataloaders',
    'create_patchmil_training_dataloaders',
    # Inference
    'BaseInferenceDataset',
    'SlideInferenceDataset',
    'PatchMILInferenceDataset',
    'mil_collate',
    'create_patchmil_inference_dataloader',
    'create_slide_inference_dataloader',
]
