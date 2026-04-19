"""
WSI object wrappers for loading whole slide images.

Only includes WSI loading functionality (not patching - that's done separately).
"""

from .WSIFactory import load_wsi

__all__ = ['load_wsi']
