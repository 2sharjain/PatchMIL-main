"""
Utilities for WSI file discovery and handling.
"""

from pathlib import Path
from typing import List, Optional


# Common WSI file extensions
WSI_EXTENSIONS = ['.svs', '.tif', '.tiff', '.ndpi', '.mrxs', '.scn', '.vms', '.vmu', '.bif']


def find_wsi_files(
    wsi_dir: str,
    recursive: bool = True,
    extensions: Optional[List[str]] = None,
) -> List[Path]:
    """
    Find all WSI files in directory.

    Args:
        wsi_dir: Directory to search
        recursive: Whether to search recursively in subdirectories
        extensions: List of extensions to search for (None = all common WSI formats)

    Returns:
        List of WSI file paths
    """
    wsi_dir = Path(wsi_dir)
    if not wsi_dir.exists():
        raise ValueError(f"WSI directory not found: {wsi_dir}")

    if extensions is None:
        extensions = WSI_EXTENSIONS

    wsi_files = []

    # Search for each extension
    for ext in extensions:
        if recursive:
            pattern = f"**/*{ext}"
        else:
            pattern = f"*{ext}"
        wsi_files.extend(wsi_dir.glob(pattern))

    return sorted(wsi_files)


def get_slide_ids_from_wsi_dir(
    wsi_dir: str,
    recursive: bool = True,
    extensions: Optional[List[str]] = None,
) -> List[str]:
    """
    Get list of slide IDs from WSI directory.

    Args:
        wsi_dir: Directory containing WSI files
        recursive: Whether to search recursively
        extensions: List of extensions to search for

    Returns:
        List of slide IDs (filenames without extension)
    """
    wsi_files = find_wsi_files(wsi_dir, recursive, extensions)
    slide_ids = [f.stem for f in wsi_files]
    return sorted(list(set(slide_ids)))  # Remove duplicates


def find_wsi_path(wsi_dir: str, slide_id: str) -> Optional[Path]:
    """
    Find WSI file path for given slide ID.

    Args:
        wsi_dir: Directory containing WSI files
        slide_id: Slide ID (filename without extension)

    Returns:
        Path to WSI file, or None if not found
    """
    wsi_dir = Path(wsi_dir)

    # Try each extension
    for ext in WSI_EXTENSIONS:
        # Try direct path
        wsi_path = wsi_dir / f"{slide_id}{ext}"
        if wsi_path.exists():
            return wsi_path

        # Try recursive search
        matches = list(wsi_dir.glob(f"**/{slide_id}{ext}"))
        if matches:
            return matches[0]

    return None
