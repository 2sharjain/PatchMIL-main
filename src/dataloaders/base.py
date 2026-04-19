"""
Base dataset classes for training and inference with H5 file caching support.
"""

from abc import ABC, abstractmethod
import h5py
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Optional


class BaseTrainingDataset(Dataset, ABC):
    """
    Abstract base class for training datasets.
    Provides common functionality like H5 caching and data split management.

    This class handles:
    - H5 file caching for efficient repeated access
    - Data split filtering (Training/Validation/Testing)
    - Abstract interface for slide/patch datasets
    - Proper resource management (closing H5 files)

    Subclasses must implement:
    - _get_h5_path(slide_id): Return path to H5 file for given slide
    - __getitem__(idx): Return (features, label, metadata) for given index
    """

    def __init__(self, feats_path: str, split: str = "Training", cache_h5: bool = True):
        """
        Initialize base training dataset.

        Args:
            feats_path: Path to directory containing feature H5 files
            split: Data split ("Training", "Validation", "Testing")
            cache_h5: Whether to cache H5 file handles during iteration
        """
        self.features_dir = Path(feats_path)
        self.split = split
        self.cache_h5 = cache_h5
        self._h5_cache = {} if cache_h5 else None
        self.data = None  # To be set by subclass

    def _get_h5(self, slide_id: str) -> h5py.File:
        """
        Get H5 file handle with optional caching.

        Caching provides dramatic speedup (10-100x) for repeated access
        during dataloader iteration at the cost of higher memory usage.

        Args:
            slide_id: Slide identifier

        Returns:
            H5 file handle
        """
        if self.cache_h5:
            if slide_id not in self._h5_cache:
                h5_path = self._get_h5_path(slide_id)
                self._h5_cache[slide_id] = h5py.File(h5_path, "r")
            return self._h5_cache[slide_id]
        else:
            h5_path = self._get_h5_path(slide_id)
            return h5py.File(h5_path, "r")

    @abstractmethod
    def _get_h5_path(self, slide_id: str) -> Path:
        """
        Get path to H5 file for given slide_id.

        Args:
            slide_id: Slide identifier

        Returns:
            Path to H5 file
        """
        pass

    @abstractmethod
    def __getitem__(self, idx: int):
        """
        Get item at index.

        Args:
            idx: Index

        Returns:
            Tuple of (features, label, metadata)
        """
        pass

    def __len__(self) -> int:
        """Dataset length."""
        if self.data is None:
            raise NotImplementedError("Subclass must set self.data")
        return len(self.data)

    def close(self):
        """Close all cached H5 files."""
        if hasattr(self, '_h5_cache') and self._h5_cache is not None:
            for f in self._h5_cache.values():
                if isinstance(f, h5py.File):
                    try:
                        f.close()
                    except:
                        pass
            self._h5_cache.clear()

    def __del__(self):
        """Cleanup on deletion."""
        self.close()


class BaseInferenceDataset(Dataset, ABC):
    """
    Abstract base class for inference datasets.
    Provides common functionality like H5 caching and coordinate management.

    This class handles:
    - H5 file caching for efficient repeated access
    - Abstract interface for slide/tile datasets
    - Proper resource management (closing H5 files)

    Subclasses must implement:
    - _get_h5_path(slide_id): Return path to H5 file for given slide
    - __getitem__(idx): Return (features, label, metadata) for given index
    """

    def __init__(self, feats_path: str, cache_h5: bool = True):
        """
        Initialize base inference dataset.

        Args:
            feats_path: Path to directory containing feature H5 files
            cache_h5: Whether to cache H5 file handles during iteration
        """
        self.features_dir = Path(feats_path)
        self.cache_h5 = cache_h5
        self._h5_cache = {} if cache_h5 else None
        self.data = None  # To be set by subclass

    def _get_h5(self, slide_id: str) -> h5py.File:
        """
        Get H5 file handle with optional caching.

        Caching provides dramatic speedup (10-100x) for repeated access
        during dataloader iteration at the cost of higher memory usage.

        Args:
            slide_id: Slide identifier

        Returns:
            H5 file handle
        """
        if self.cache_h5:
            if slide_id not in self._h5_cache:
                h5_path = self._get_h5_path(slide_id)
                self._h5_cache[slide_id] = h5py.File(h5_path, "r")
            return self._h5_cache[slide_id]
        else:
            h5_path = self._get_h5_path(slide_id)
            return h5py.File(h5_path, "r")

    @abstractmethod
    def _get_h5_path(self, slide_id: str) -> Path:
        """
        Get path to H5 file for given slide_id.

        Args:
            slide_id: Slide identifier

        Returns:
            Path to H5 file
        """
        pass

    @abstractmethod
    def __getitem__(self, idx: int):
        """
        Get item at index.

        Args:
            idx: Index

        Returns:
            Tuple of (features, label, metadata)
        """
        pass

    def __len__(self) -> int:
        """Dataset length."""
        if self.data is None:
            raise NotImplementedError("Subclass must set self.data")
        return len(self.data)

    def close(self):
        """Close all cached H5 files."""
        if hasattr(self, '_h5_cache') and self._h5_cache is not None:
            for f in self._h5_cache.values():
                if isinstance(f, h5py.File):
                    try:
                        f.close()
                    except:
                        pass
            self._h5_cache.clear()

    def __del__(self):
        """Cleanup on deletion."""
        self.close()
