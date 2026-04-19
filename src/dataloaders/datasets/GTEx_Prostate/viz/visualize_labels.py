"""
Visualization utilities for AGGC2022 dataset labels.

This module provides functions to visualize 2mm patch labels overlaid on WSI thumbnails
along with GeoJSON annotations for quality assessment.
"""

import json
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Union
from matplotlib.patches import Rectangle, Polygon as MPLPolygon
from shapely.geometry import Polygon
import warnings

try:
    import openslide
    OPENSLIDE_AVAILABLE = True
except ImportError:
    OPENSLIDE_AVAILABLE = False
    warnings.warn("OpenSlide not available. Will attempt to use other slide reading libraries.")

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


class AGGC2022Visualizer:
    """Visualizer for AGGC2022 patch labels and annotations."""

    # Color scheme for different Gleason grades (0-indexed for PyTorch)
    CLASS_COLORS = {
        0: '#808080',  # Stroma - Gray
        1: '#00FF00',  # Normal - Green
        2: '#FFFF00',  # G3 - Yellow
        3: '#FFA500',  # G4 - Orange
        4: '#FF0000',  # G5 - Red
    }

    CLASS_NAMES = {
        0: 'Stroma',
        1: 'Normal',
        2: 'G3',
        3: 'G4',
        4: 'G5'
    }

    def __init__(self):
        """Initialize the visualizer."""
        if not OPENSLIDE_AVAILABLE and not PIL_AVAILABLE:
            raise ImportError("Either OpenSlide or PIL is required for visualization")

    def _find_wsi_file(
        self,
        slide_id: str,
        wsi_dir: Path,
        extensions: List[str] = None
    ) -> Optional[Path]:
        """
        Recursively find WSI file in directory and subdirectories.

        Args:
            slide_id: Slide identifier
            wsi_dir: Root directory to search
            extensions: List of file extensions to search for

        Returns:
            Path to WSI file if found, None otherwise
        """
        if extensions is None:
            extensions = ['.svs', '.mrxs', '.tiff', '.tif', '.ndpi', '.scn']

        # Search recursively
        for ext in extensions:
            # Try exact match
            matches = list(wsi_dir.rglob(f"{slide_id}{ext}"))
            if matches:
                return matches[0]

            # Try case-insensitive match
            matches = list(wsi_dir.rglob(f"{slide_id}.*"))
            for match in matches:
                if match.suffix.lower() in [e.lower() for e in extensions]:
                    return match

        return None

    def _load_wsi_thumbnail(
        self,
        wsi_path: Path,
        min_dimension: int = 1000
    ) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        """
        Load WSI thumbnail with minimum dimension constraint.

        Args:
            wsi_path: Path to WSI file
            min_dimension: Minimum size for smallest dimension

        Returns:
            Tuple of (thumbnail_array, scale_factor, original_dimensions)
        """
        if OPENSLIDE_AVAILABLE:
            try:
                slide = openslide.OpenSlide(str(wsi_path))
                level_count = slide.level_count
                dimensions = slide.dimensions  # (width, height) at level 0

                # Find appropriate level or calculate downsample
                target_downsample = min(dimensions) / min_dimension

                # Try to find closest level
                best_level = 0
                for level in range(level_count):
                    downsample = slide.level_downsamples[level]
                    if downsample <= target_downsample:
                        best_level = level
                    else:
                        break

                # Read at the selected level
                level_dims = slide.level_dimensions[best_level]
                thumbnail = slide.read_region((0, 0), best_level, level_dims)
                thumbnail = np.array(thumbnail.convert('RGB'))

                scale_factor = dimensions[0] / thumbnail.shape[1]

                slide.close()
                return thumbnail, scale_factor, dimensions

            except Exception as e:
                print(f"OpenSlide failed: {e}. Falling back to PIL if available.")

        # Fallback to PIL
        if PIL_AVAILABLE:
            img = Image.open(wsi_path)

            # Get original dimensions
            orig_width, orig_height = img.size
            dimensions = (orig_width, orig_height)

            # Calculate scale to meet min_dimension requirement
            scale = min_dimension / min(orig_width, orig_height)
            new_width = int(orig_width * scale)
            new_height = int(orig_height * scale)

            # Resize
            img_resized = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
            thumbnail = np.array(img_resized.convert('RGB'))

            scale_factor = orig_width / thumbnail.shape[1]

            return thumbnail, scale_factor, dimensions

        raise RuntimeError("No image reading library available")

    def _load_geojson_annotations(
        self,
        geojson_path: Path
    ) -> Dict[str, List[Polygon]]:
        """
        Load GeoJSON annotations and organize by class.

        Args:
            geojson_path: Path to GeoJSON file

        Returns:
            Dictionary mapping class names to list of polygons
        """
        with open(geojson_path, 'r') as f:
            geojson_data = json.load(f)

        polygon_map = {}

        features = []
        if 'features' in geojson_data:
            features = geojson_data['features']
        elif isinstance(geojson_data, list):
            features = geojson_data

        for feature in features:
            class_name = None
            if 'properties' in feature:
                props = feature['properties']
                class_name = props.get('classification', {}).get('name') or \
                           props.get('class') or \
                           props.get('name') or \
                           props.get('label')

            if class_name and 'geometry' in feature:
                geom = feature['geometry']
                if geom['type'] == 'Polygon':
                    polygon_coords = geom['coordinates'][0]
                    poly = Polygon(polygon_coords)

                    if class_name not in polygon_map:
                        polygon_map[class_name] = []
                    polygon_map[class_name].append(poly)

        return polygon_map

    def _load_patch_mapping(
        self,
        mapping_path: Path,
        slide_id: str
    ) -> Tuple[np.ndarray, Dict]:
        """
        Load patch mapping from H5 file.

        Args:
            mapping_path: Path to mapping directory
            slide_id: Slide identifier

        Returns:
            Tuple of (indices_array, metadata_dict)
        """
        h5_path = mapping_path / f"{slide_id}.h5"

        if not h5_path.exists():
            raise FileNotFoundError(f"Mapping file not found: {h5_path}")

        with h5py.File(h5_path, 'r') as f:
            indices = f['indices'][:]

            # Load metadata
            metadata = {}
            for key in f.attrs.keys():
                metadata[key] = f.attrs[key]

        return indices, metadata

    def visualize_slide_patches(
        self,
        slide_id: str,
        wsi_dir: Union[str, Path],
        labels_tsv_path: Union[str, Path],
        mapping_dir: Union[str, Path],
        annotations_dir: Optional[Union[str, Path]] = None,
        feats_h5_path: Optional[Union[str, Path]] = None,
        output_path: Optional[Union[str, Path]] = None,
        min_dimension: int = 1000,
        patch_alpha: float = 0.4,
        patch_2mm_size: int = 4096,
        show_patch_boundaries: bool = True,
        figsize: Tuple[int, int] = (20, 20)
    ):
        """
        Visualize 2mm patches with labels overlaid on WSI thumbnail and annotations.

        The visualization shows:
        - WSI thumbnail as background
        - 2mm patches as colored semi-transparent rectangles (filled)
        - GeoJSON annotations as black outline polygons with text labels at centroids

        Args:
            slide_id: Slide identifier
            wsi_dir: Directory containing WSI files (searched recursively)
            labels_tsv_path: Path to 2mm_labels.tsv file
            mapping_dir: Directory containing H5 mapping files
            annotations_dir: Optional directory containing GeoJSON annotations
            feats_h5_path: Optional path to features H5 file (to get coordinates)
            output_path: Optional path to save figure
            min_dimension: Minimum dimension for thumbnail (default: 1000)
            patch_alpha: Alpha transparency for patch overlays (0-1, default: 0.4)
            patch_2mm_size: Size of 2mm patches in pixels at original magnification
            show_patch_boundaries: Whether to show black borders around patches
            figsize: Figure size (width, height)
        """
        wsi_dir = Path(wsi_dir)
        labels_tsv_path = Path(labels_tsv_path)
        mapping_dir = Path(mapping_dir)

        # Find WSI file
        print(f"Searching for WSI file for {slide_id}...")
        wsi_path = self._find_wsi_file(slide_id, wsi_dir)
        if wsi_path is None:
            raise FileNotFoundError(f"WSI file not found for {slide_id} in {wsi_dir}")
        print(f"  Found: {wsi_path}")

        # Load WSI thumbnail
        print(f"Loading WSI thumbnail...")
        thumbnail, scale_factor, orig_dims = self._load_wsi_thumbnail(wsi_path, min_dimension)
        print(f"  Original dimensions: {orig_dims}")
        print(f"  Thumbnail shape: {thumbnail.shape}")
        print(f"  Scale factor: {scale_factor:.2f}")

        # Load labels
        print(f"Loading patch labels...")
        labels_df = pd.read_csv(labels_tsv_path, sep='\t')
        slide_patches = labels_df[labels_df['slide_id'] == slide_id]

        if slide_patches.empty:
            raise ValueError(f"No patches found for slide {slide_id} in labels file")

        print(f"  Found {len(slide_patches)} patches")
        print(f"  Label distribution: {slide_patches['label'].value_counts().to_dict()}")

        # Load patch mapping
        print(f"Loading patch mapping...")
        indices_array, metadata = self._load_patch_mapping(mapping_dir, slide_id)
        print(f"  Mapping shape: {indices_array.shape}")
        print(f"  Metadata: {metadata}")

        # Load feature coordinates if provided
        coords = None
        if feats_h5_path:
            feats_h5_path = Path(feats_h5_path)
            if feats_h5_path.is_dir():
                feats_h5_file = feats_h5_path / f"{slide_id}.h5"
            else:
                feats_h5_file = feats_h5_path

            if feats_h5_file.exists():
                print(f"Loading feature coordinates...")
                with h5py.File(feats_h5_file, 'r') as f:
                    if 'coords' in f:
                        coords = f['coords'][:]
                        print(f"  Loaded {len(coords)} patch coordinates")

        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        ax.imshow(thumbnail)
        ax.set_title(f"Slide: {slide_id}\n2mm Patch Labels (N={len(slide_patches)})",
                     fontsize=16, fontweight='bold')
        ax.axis('off')

        # Draw 2mm patches
        print(f"Drawing patches...")
        for idx, row in slide_patches.iterrows():
            patch_2mm_idx = row['patch_2mm_idx']
            label = row['label']
            color = self.CLASS_COLORS.get(label, '#FFFFFF')

            # Get patch indices from mapping
            patch_indices = indices_array[patch_2mm_idx]
            patch_indices = patch_indices[patch_indices >= 0]  # Filter out -1 padding

            if len(patch_indices) == 0:
                continue

            # Calculate 2mm patch bounding box from the indices
            if coords is not None and len(patch_indices) > 0:
                # Get coordinates of patches in this 2mm patch
                patch_coords = coords[patch_indices]

                # Calculate bounding box
                x_min = patch_coords[:, 0].min()
                y_min = patch_coords[:, 1].min()
                x_max = patch_coords[:, 0].max()
                y_max = patch_coords[:, 1].max()

                # Add patch size to get full extent
                # Assume 256px patches at the same magnification
                x_max += 256
                y_max += 256
            else:
                # If no coordinates, we can't determine exact position
                # This shouldn't happen in normal usage
                continue

            # Scale to thumbnail coordinates
            x_min_scaled = x_min / scale_factor
            y_min_scaled = y_min / scale_factor
            width_scaled = (x_max - x_min) / scale_factor
            height_scaled = (y_max - y_min) / scale_factor

            # Draw patch
            rect = Rectangle(
                (x_min_scaled, y_min_scaled),
                width_scaled,
                height_scaled,
                linewidth=2 if show_patch_boundaries else 0,
                edgecolor='black' if show_patch_boundaries else 'none',
                facecolor=color,
                alpha=patch_alpha
            )
            ax.add_patch(rect)

        # Draw GeoJSON annotations if provided
        if annotations_dir:
            annotations_dir = Path(annotations_dir)
            geojson_files = list(annotations_dir.rglob(f"{slide_id}.geojson")) + \
                          list(annotations_dir.rglob(f"{slide_id}.json"))

            if geojson_files:
                print(f"Loading GeoJSON annotations...")
                geojson_path = geojson_files[0]
                polygon_map = self._load_geojson_annotations(geojson_path)

                print(f"Drawing annotations...")
                for class_name, polygons in polygon_map.items():
                    # Map class name to label number
                    label = None
                    for lbl, name in self.CLASS_NAMES.items():
                        if name == class_name:
                            label = lbl
                            break

                    if label is None:
                        continue

                    for poly in polygons:
                        # Get exterior coordinates
                        coords_poly = np.array(poly.exterior.coords)

                        # Scale to thumbnail
                        coords_scaled = coords_poly / scale_factor

                        # Draw polygon outline with black boundary
                        polygon_patch = MPLPolygon(
                            coords_scaled,
                            linewidth=2,
                            edgecolor='black',
                            facecolor='none',
                            alpha=1.0,
                            linestyle='-'
                        )
                        ax.add_patch(polygon_patch)

                        # Add text label near the centroid of the polygon
                        centroid = poly.centroid
                        centroid_scaled_x = centroid.x / scale_factor
                        centroid_scaled_y = centroid.y / scale_factor

                        # Add text with background for better readability
                        ax.text(
                            centroid_scaled_x,
                            centroid_scaled_y,
                            class_name,
                            fontsize=10,
                            fontweight='bold',
                            color='black',
                            ha='center',
                            va='center',
                            bbox=dict(
                                boxstyle='round,pad=0.3',
                                facecolor='white',
                                edgecolor='black',
                                alpha=0.8,
                                linewidth=1
                            )
                        )

        # Create legend
        legend_elements = []
        unique_labels = sorted(slide_patches['label'].unique())

        for label in unique_labels:
            color = self.CLASS_COLORS.get(label, '#FFFFFF')
            class_name = self.CLASS_NAMES.get(label, f'Class {label}')
            count = len(slide_patches[slide_patches['label'] == label])

            # Solid patch for filled patches
            legend_elements.append(
                mpatches.Patch(
                    facecolor=color,
                    edgecolor='black',
                    alpha=patch_alpha,
                    label=f'{class_name} (n={count})'
                )
            )

        # Add annotation legend if annotations were drawn
        if annotations_dir and geojson_files:
            legend_elements.append(
                mpatches.Patch(
                    facecolor='none',
                    edgecolor='black',
                    linestyle='-',
                    linewidth=2,
                    label='GeoJSON Annotations (black outline + labels)'
                )
            )

        ax.legend(
            handles=legend_elements,
            loc='upper right',
            fontsize=12,
            framealpha=0.9
        )

        plt.tight_layout()

        # Save if output path provided
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"Saved visualization to {output_path}")

        plt.show()

        return fig, ax

    def visualize_multiple_slides(
        self,
        slide_ids: List[str],
        wsi_dir: Union[str, Path],
        labels_tsv_path: Union[str, Path],
        mapping_dir: Union[str, Path],
        annotations_dir: Optional[Union[str, Path]] = None,
        feats_h5_dir: Optional[Union[str, Path]] = None,
        output_dir: Optional[Union[str, Path]] = None,
        **kwargs
    ):
        """
        Visualize multiple slides in batch.

        Args:
            slide_ids: List of slide identifiers
            wsi_dir: Directory containing WSI files
            labels_tsv_path: Path to 2mm_labels.tsv file
            mapping_dir: Directory containing H5 mapping files
            annotations_dir: Optional directory containing GeoJSON annotations
            feats_h5_dir: Optional directory containing feature H5 files
            output_dir: Optional directory to save figures
            **kwargs: Additional arguments passed to visualize_slide_patches
        """
        for slide_id in slide_ids:
            print(f"\n{'='*80}")
            print(f"Processing slide: {slide_id}")
            print(f"{'='*80}")

            try:
                output_path = None
                if output_dir:
                    output_path = Path(output_dir) / f"{slide_id}_visualization.png"

                feats_h5_path = None
                if feats_h5_dir:
                    feats_h5_path = Path(feats_h5_dir) / f"{slide_id}.h5"

                self.visualize_slide_patches(
                    slide_id=slide_id,
                    wsi_dir=wsi_dir,
                    labels_tsv_path=labels_tsv_path,
                    mapping_dir=mapping_dir,
                    annotations_dir=annotations_dir,
                    feats_h5_path=feats_h5_path,
                    output_path=output_path,
                    **kwargs
                )

            except Exception as e:
                print(f"Error processing {slide_id}: {e}")
                import traceback
                traceback.print_exc()
                continue


def main():
    """Example usage of the visualizer."""
    import argparse

    parser = argparse.ArgumentParser(description='Visualize AGGC2022 patch labels')

    parser.add_argument('--slide_id', type=str, required=True,
                       help='Slide ID to visualize')
    parser.add_argument('--wsi_dir', type=str, required=True,
                       help='Directory containing WSI files')
    parser.add_argument('--labels_tsv', type=str, required=True,
                       help='Path to 2mm_labels.tsv file')
    parser.add_argument('--mapping_dir', type=str, required=True,
                       help='Directory containing H5 mapping files')
    parser.add_argument('--annotations_dir', type=str, default=None,
                       help='Directory containing GeoJSON annotations')
    parser.add_argument('--feats_h5', type=str, default=None,
                       help='Path to features H5 file or directory')
    parser.add_argument('--output', type=str, default=None,
                       help='Output path for saved figure')
    parser.add_argument('--min_dimension', type=int, default=1000,
                       help='Minimum dimension for thumbnail')
    parser.add_argument('--patch_alpha', type=float, default=0.4,
                       help='Alpha transparency for patches (0-1)')
    parser.add_argument('--show_patch_boundaries', action='store_true', default=True,
                       help='Show black borders around patches')

    args = parser.parse_args()

    visualizer = AGGC2022Visualizer()

    visualizer.visualize_slide_patches(
        slide_id=args.slide_id,
        wsi_dir=args.wsi_dir,
        labels_tsv_path=args.labels_tsv,
        mapping_dir=args.mapping_dir,
        annotations_dir=args.annotations_dir,
        feats_h5_path=args.feats_h5,
        output_path=args.output,
        min_dimension=args.min_dimension,
        patch_alpha=args.patch_alpha,
        show_patch_boundaries=args.show_patch_boundaries
    )


if __name__ == "__main__":
    main()
