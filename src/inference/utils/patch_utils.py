"""
Utilities for patch coordinate generation and mapping.

This module re-exports functions from src.dataloaders.utils.patch_utils.
All functions are maintained in the dataloaders.utils module.
"""

# Import from the canonical location in dataloaders
from src.dataloaders.utils.patch_utils import (
    generate_patch_inference_h5,
    build_patch_mapping,
    load_patch_mapping_h5,
    get_features_path,
)

__all__ = [
    'generate_patch_inference_h5',
    'build_patch_mapping',
    'load_patch_mapping_h5',
    'get_features_path',
]
