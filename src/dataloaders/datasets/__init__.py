"""
Dataset-specific label generation modules.

This package contains label generation classes for different datasets.
Each dataset has its own subdirectory with a labels class that inherits
from the Labels abstract class.
"""

from .labels import Labels

__all__ = ['Labels']
