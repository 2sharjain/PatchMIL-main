"""
PRAD (Prostate Adenocarcinoma) dataset label generation.

This module implements label generation for the PRAD dataset with Gleason score-based categorization.
Parses Gleason patterns from GeoJSON annotations (e.g., "Gleason Pattern 3+4", "Mucinous Carcinoma")
and maps them to 4-category system for Prostate_Combined.
"""

import json
import h5py
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from shapely.geometry import Polygon, Point
from shapely import prepared
import re

from ..labels import Labels


class PRAD_Labels(Labels):
    """
    Label generation for PRAD dataset with Gleason score-based categorization.

    PRAD uses Gleason scores from GeoJSON annotations and maps them to 4 categories:
    - 0: Non-Cancer
    - 1: Gleason Pattern 3+3, 3+4, 3+5 (G3-dominant)
    - 2: Gleason Pattern 4+3, 4+4, 4+5 (G4-dominant)
    - 3: Gleason Pattern 5+3, 5+4, 5+5 (G5-dominant), Mucinous Carcinoma
    """

    # 4-category mapping for Prostate_Combined (0-indexed for PyTorch compatibility)
    CLASS_NAMES = {
        0: 'Non-Cancer',
        1: 'G3-dominant',  # 3+3, 3+4, 3+5
        2: 'G4-dominant',  # 4+3, 4+4, 4+5
        3: 'G5-dominant'   # 5+3, 5+4, 5+5, Mucinous Carcinoma
    }

    # Mapping from Gleason patterns to category labels
    # Key is the Gleason pattern string (e.g., "3+3", "4+3", "Pattern 3 Glands")
    # Value is the category label (0-3)
    GLEASON_PATTERN_TO_LABEL = {
        # Non-Cancer (if explicitly annotated)
        'Benign': 0,
        'Normal': 0,
        'Stroma': 0,

        # Category 1: G3-dominant (3+3, 3+4, 3+5)
        '3+3': 1,
        '3+4': 1,
        '3+5': 1,
        'Gleason Pattern 3+3': 1,
        'Gleason Pattern 3+4': 1,
        'Gleason Pattern 3+5': 1,
        # Individual Pattern 3 annotations
        'Pattern 3 Glands': 1,
        'Pattern 3': 1,

        # Category 2: G4-dominant (4+3, 4+4, 4+5)
        '4+3': 2,
        '4+4': 2,
        '4+5': 2,
        'Gleason Pattern 4+3': 2,
        'Gleason Pattern 4+4': 2,
        'Gleason Pattern 4+5': 2,
        # Individual Pattern 4 annotations
        'Pattern 4 Glands': 2,
        'Pattern 4': 2,

        # Category 3: G5-dominant (5+3, 5+4, 5+5) + Mucinous Carcinoma
        '5+3': 3,
        '5+4': 3,
        '5+5': 3,
        'Gleason Pattern 5+3': 3,
        'Gleason Pattern 5+4': 3,
        'Gleason Pattern 5+5': 3,
        # Individual Pattern 5 annotations
        'Pattern 5 Glands': 3,
        'Pattern 5': 3,
        'Mucinous Carcinoma': 3,
    }

    def __init__(self):
        """Initialize PRAD_Labels."""
        super().__init__(dataset_name='PRAD')

    def _parse_gleason_pattern(self, class_name: str) -> Optional[int]:
        """
        Parse Gleason pattern from annotation class name.

        Args:
            class_name: Class name from GeoJSON annotation
                       (e.g., "Gleason Pattern 3+4", "Mucinous Carcinoma")

        Returns:
            Category label (0-3) or None if pattern not recognized
        """
        if not class_name:
            return None

        # Try exact match first
        if class_name in self.GLEASON_PATTERN_TO_LABEL:
            return self.GLEASON_PATTERN_TO_LABEL[class_name]

        # Try case-insensitive match
        for pattern, label in self.GLEASON_PATTERN_TO_LABEL.items():
            if class_name.lower() == pattern.lower():
                return label

        # Try to extract Gleason score using regex (e.g., "3+4" from various formats)
        gleason_match = re.search(r'(\d)\s*\+\s*(\d)', class_name)
        if gleason_match:
            primary = gleason_match.group(1)
            secondary = gleason_match.group(2)
            gleason_str = f"{primary}+{secondary}"
            if gleason_str in self.GLEASON_PATTERN_TO_LABEL:
                return self.GLEASON_PATTERN_TO_LABEL[gleason_str]

        return None

    def create_slide_labels(
        self,
        data_dir: Optional[str] = None,
        save_path: Optional[str] = None,
        annotations_dir: Optional[str] = None,
        seed: int = 42,
        **kwargs
    ) -> pd.DataFrame:
        """
        Create slide-level labels for PRAD dataset from GeoJSON annotations.

        Parses Gleason patterns and assigns slide label based on highest category:
        Non-Cancer < G3-dominant < G4-dominant < G5-dominant

        Args:
            data_dir: Path to PRAD dataset directory (optional if annotations_dir provided)
            save_path: Optional path to save the labels TSV file
            annotations_dir: Path to directory containing GeoJSON annotation files
            seed: Random seed for reproducibility
            **kwargs: Additional parameters

        Returns:
            DataFrame with slide-level labels (4 categories)
        """
        if not annotations_dir:
            raise ValueError("annotations_dir is required for PRAD dataset")

        annotations_dir = Path(annotations_dir)
        if not annotations_dir.exists():
            raise ValueError(f"Annotations directory not found: {annotations_dir}")

        all_slides = []
        geojson_files = list(annotations_dir.rglob("*.geojson")) + list(annotations_dir.rglob("*.json"))

        if not geojson_files:
            raise ValueError(f"No GeoJSON files found in {annotations_dir}")

        print(f"Processing {len(geojson_files)} PRAD slides with Gleason pattern parsing...")

        for geojson_file in geojson_files:
            slide_id = geojson_file.stem

            # Parse GeoJSON
            with open(geojson_file, 'r') as f:
                geojson_data = json.load(f)

            max_priority = -1
            found_patterns = set()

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

                if class_name:
                    # Parse Gleason pattern to category label
                    category_label = self._parse_gleason_pattern(class_name)
                    if category_label is not None:
                        found_patterns.add(class_name)
                        if category_label > max_priority:
                            max_priority = category_label

            # Assign slide-level label based on highest category
            # Skip slides that only have benign/normal (category 0) without any Gleason patterns
            # since PRAD slides are diagnostic and should contain cancer patterns
            if max_priority > 0:
                # Only include slides with Gleason patterns (category 1, 2, or 3)
                label = max_priority
                class_name = self.CLASS_NAMES[label]

                slide_data = {
                    'slide_id': slide_id,
                    'label': label,
                    'class_name': class_name,
                    'found_patterns': ','.join(sorted(found_patterns)),
                    'dataset': 'PRAD'
                }
                all_slides.append(slide_data)
            elif max_priority == 0:
                # Skip slides with only benign/normal annotations
                print(f"Skipping {geojson_file.name}: Only benign/normal annotations found (no Gleason patterns)")
            else:
                print(f"Warning: No valid annotations found in {geojson_file.name}")

        if not all_slides:
            raise ValueError(f"No valid slides found in {annotations_dir}")

        df = pd.DataFrame(all_slides)

        # Create train/val/test splits
        # 10% test from total, 10% validation from remaining training
        num_slides = len(df)
        indices = list(range(num_slides))

        # Shuffle with fixed seed for reproducibility
        np.random.seed(seed)
        np.random.shuffle(indices)

        # Split: 10% test
        test_size = max(1, int(num_slides * 0.1))
        test_indices = indices[:test_size]

        # From remaining 90%: 10% validation
        remaining_indices = indices[test_size:]
        val_size = max(1, int(len(remaining_indices) * 0.1))
        val_indices = remaining_indices[:val_size]
        train_indices = remaining_indices[val_size:]

        # Assign splits
        df['fold_0'] = 'Training'
        df.loc[test_indices, 'fold_0'] = 'Testing'
        df.loc[val_indices, 'fold_0'] = 'Validation'

        print(f"Created train/val/test splits:")
        print(f"  Training: {len(train_indices)} slides")
        print(f"  Validation: {len(val_indices)} slides")
        print(f"  Testing: {len(test_indices)} slides")

        # Reorder columns
        cols = ['slide_id', 'label', 'fold_0', 'class_name', 'dataset']
        other_cols = [c for c in df.columns if c not in cols]
        df = df[cols + other_cols]

        # Validate
        required_cols = ['slide_id', 'label', 'fold_0']
        self._validate_output(df, required_cols, 'slide')

        # Save if path provided
        if save_path:
            self._save_labels(df, save_path, 'slide')

        print(f"✓ Created slide labels: {len(df)} slides")
        print(f"  Category distribution:")
        for label in sorted(df['label'].unique()):
            count = (df['label'] == label).sum()
            print(f"    {label} ({self.CLASS_NAMES[label]}): {count}")

        return df

    def create_patch_2mm_labels(
        self,
        feats_dir: str,
        data_dir: Optional[str] = None,
        annotations_dir: Optional[str] = None,
        slide_labels_df: Optional[pd.DataFrame] = None,
        save_path: Optional[str] = None,
        patch_2mm_size: int = 4096,
        min_patches: int = 1,
        source_magnification: int = 20,
        target_magnification: int = 20,
        seed: int = 42,
        min_patch_coverage: float = 0.10,
        min_annotation_coverage: float = 0.30,
        overlap_percentage: float = 0.5,
        combine_by_category: bool = False,
        **kwargs
    ) -> pd.DataFrame:
        """
        Create 2mm patch-level labels with Gleason pattern-based categorization.

        Similar to AGGC2022 but parses Gleason scores from GeoJSON annotations.

        Args:
            feats_dir: Path to features directory
            annotations_dir: Path to GeoJSON annotations
            save_path: Path to save labels TSV
            combine_by_category: Use category-based combining (recommended)
            **kwargs: Additional parameters

        Returns:
            DataFrame with patch-level labels (4 categories)
        """
        # Get or create slide-level labels
        if slide_labels_df is None:
            slide_labels_df = self.create_slide_labels(
                data_dir=data_dir,
                annotations_dir=annotations_dir,
                seed=seed,
                **kwargs
            )

        feats_path = Path(feats_dir)
        if not feats_path.exists():
            raise ValueError(f"Features directory not found: {feats_path}")

        # Priority hierarchy using combined 4-category mapping
        # Non-Cancer (Stroma/Normal) < G3 < G4 < G5
        class_priority = self.GLEASON_PATTERN_TO_LABEL.copy()

        # If annotations_dir provided, use GeoJSON-based labeling
        if annotations_dir:
            annotations_dir = Path(annotations_dir)
            if not annotations_dir.exists():
                raise ValueError(f"Annotations directory not found: {annotations_dir}")

            if combine_by_category:
                print("Processing GeoJSON annotations: Combining patches by category...")
                return self._create_category_combined_labels(
                    feats_dir=feats_dir,
                    annotations_dir=annotations_dir,
                    slide_labels_df=slide_labels_df,
                    save_path=save_path,
                    source_magnification=source_magnification,
                    target_magnification=target_magnification,
                    class_priority=class_priority,
                    **kwargs
                )

            if overlap_percentage > 0:
                print(f"Processing GeoJSON annotations for 2mm patch labeling with {overlap_percentage*100:.0f}% overlap...")
            else:
                print("Processing GeoJSON annotations for 2mm patch labeling...")
            all_patches_2mm = []

            # Create directory for H5 mapping files
            if save_path:
                mapping_dir = Path(save_path).parent / f"patch_2mm_mapping"
                mapping_dir.mkdir(parents=True, exist_ok=True)
            else:
                mapping_dir = None

            # Recursively find all GeoJSON files
            geojson_files = list(annotations_dir.rglob("*.geojson")) + list(annotations_dir.rglob("*.json"))

            for geojson_file in geojson_files:
                slide_id = geojson_file.stem

                # Check if we have features for this slide
                h5_path = feats_path / f"{slide_id}.h5"
                if not h5_path.exists():
                    print(f"Warning: No features found for {slide_id}, skipping")
                    continue

                # Get slide-level info
                slide_row = slide_labels_df[slide_labels_df['slide_id'] == slide_id]
                if slide_row.empty:
                    print(f"Warning: {slide_id} not in slide labels, skipping")
                    continue

                slide_split = slide_row['fold_0'].iloc[0]

                try:
                    # Load patch coordinates from features H5
                    with h5py.File(h5_path, 'r') as f:
                        if 'coords' not in f:
                            print(f"Warning: No coords in {h5_path.name}")
                            continue
                        coords = f['coords'][:]  # (N, 2) [x, y]

                        if 'level0_magnification' in f.attrs:
                            source_magnification = int(f.attrs['level0_magnification'])
                        elif 'magnification' in f.attrs:
                            source_magnification = int(f.attrs['magnification'])

                    if len(coords) == 0:
                        continue

                    # Scale coordinates if source magnification differs from target
                    # E.g., if features extracted at 40x but target is 20x, scale coords by 0.5
                    mag_scale = target_magnification / source_magnification
                    if mag_scale != 1.0:
                        coords_scaled = (coords * mag_scale).astype(np.int32)
                        print(f"  Scaling {slide_id} coords from {source_magnification}x to {target_magnification}x (scale={mag_scale:.2f})")
                    else:
                        coords_scaled = coords

                    # Load GeoJSON annotations
                    with open(geojson_file, 'r') as f:
                        geojson_data = json.load(f)

                    # Parse features from GeoJSON
                    features = []
                    if 'features' in geojson_data:
                        features = geojson_data['features']
                    elif isinstance(geojson_data, list):
                        features = geojson_data

                    # Build polygon map: {class_name: [list of Polygon objects]}
                    polygon_map = {}
                    for feature in features:
                        class_name = None
                        if 'properties' in feature:
                            props = feature['properties']
                            class_name = props.get('classification', {}).get('name') or \
                                       props.get('class') or \
                                       props.get('name') or \
                                       props.get('label')

                        if class_name not in class_priority:
                            continue

                        # Extract polygon coordinates
                        if 'geometry' in feature:
                            geom = feature['geometry']
                            if geom['type'] == 'Polygon':
                                polygon_coords = geom['coordinates'][0]  # Exterior ring
                                poly = Polygon(polygon_coords)
                                if class_name not in polygon_map:
                                    polygon_map[class_name] = []
                                polygon_map[class_name].append(poly)

                    # Calculate stride based on overlap percentage
                    # stride = patch_size * (1 - overlap)
                    # e.g., 50% overlap: stride = 4096 * 0.5 = 2048
                    stride = int(patch_2mm_size * (1.0 - overlap_percentage))

                    # Build list of (2mm_patch_info, patch_indices, label) for this slide
                    slide_2mm_patches = []

                    # Determine the bounds of the slide from 256px patch coordinates
                    min_x, min_y = coords_scaled.min(axis=0)
                    max_x, max_y = coords_scaled.max(axis=0)

                    # Generate overlapping 2mm patches using sliding window
                    # Start from min coordinates and slide with the specified stride
                    x_starts = np.arange(min_x, max_x, stride)
                    y_starts = np.arange(min_y, max_y, stride)

                    # For each 2mm patch position in the sliding window
                    for x_2mm in x_starts:
                        for y_2mm in y_starts:
                            x_2mm = int(x_2mm)
                            y_2mm = int(y_2mm)

                            # Define the bounding box of this 2mm patch
                            x_min = x_2mm
                            x_max = x_2mm + patch_2mm_size
                            y_min = y_2mm
                            y_max = y_2mm + patch_2mm_size

                            # Find all 256px patches whose centers fall within this 2mm patch
                            mask = (coords_scaled[:, 0] >= x_min) & (coords_scaled[:, 0] < x_max) & \
                                   (coords_scaled[:, 1] >= y_min) & (coords_scaled[:, 1] < y_max)
                            indices = np.where(mask)[0]

                            if len(indices) < min_patches:
                                continue

                            # Create 2mm patch polygon
                            patch_2mm_poly = Polygon([
                                (x_2mm, y_2mm),
                                (x_2mm + patch_2mm_size, y_2mm),
                                (x_2mm + patch_2mm_size, y_2mm + patch_2mm_size),
                                (x_2mm, y_2mm + patch_2mm_size)
                            ])

                            # Determine label based on priority and area coverage
                            max_priority = -1
                            assigned_class = None
                            highest_intersecting_priority = -1

                            # Calculate 2mm patch area for coverage calculation
                            patch_2mm_area = patch_2mm_poly.area

                            for class_name, polygons in polygon_map.items():
                                priority = class_priority[class_name]

                                # Check if any polygon of this class meets coverage criteria with the 2mm patch
                                for poly in polygons:
                                    if patch_2mm_poly.intersects(poly):
                                        # Track the highest priority class that intersects (regardless of threshold)
                                        if priority > highest_intersecting_priority:
                                            highest_intersecting_priority = priority

                                        # Calculate intersection area
                                        intersection = patch_2mm_poly.intersection(poly)
                                        intersection_area = intersection.area

                                        # Calculate coverage ratios
                                        patch_coverage = intersection_area / patch_2mm_area
                                        annotation_coverage = intersection_area / poly.area

                                        # Check if either coverage threshold is met
                                        meets_patch_threshold = patch_coverage >= min_patch_coverage
                                        meets_annotation_threshold = annotation_coverage >= min_annotation_coverage

                                        if meets_patch_threshold or meets_annotation_threshold:
                                            if priority > max_priority:
                                                max_priority = priority
                                                assigned_class = class_name
                                            break

                            # Discard patch if:
                            # 1. No annotation intersects at all, OR
                            # 2. A higher priority class intersects but doesn't meet thresholds,
                            #    and we would assign a lower priority class
                            # This prevents false positives (e.g., labeling as G3 when barely touching G5)
                            if assigned_class is None:
                                continue

                            if highest_intersecting_priority > max_priority :
                                # Higher priority class intersects but doesn't meet threshold
                                # Don't assign lower priority class - discard this patch
                                continue

                            # Store 2mm patch info with its label and indices
                            slide_2mm_patches.append({
                                'indices': indices,
                                'label': max_priority,
                                'class_name': assigned_class,
                            })

                    # Create H5 mapping file for this slide
                    if mapping_dir and len(slide_2mm_patches) > 0:
                        slide_h5_path = mapping_dir / f"{slide_id}.h5"

                        # Create array to store patch indices (max 256 patches per 2mm patch)
                        max_patches_per_2mm = 256
                        num_2mm_patches = len(slide_2mm_patches)
                        indices_array = np.full((num_2mm_patches, max_patches_per_2mm), -1, dtype=np.int32)

                        # Fill the array and create DataFrame entries
                        for patch_2mm_idx, patch_info in enumerate(slide_2mm_patches):
                            patch_indices = patch_info['indices']
                            num_indices = min(len(patch_indices), max_patches_per_2mm)

                            # Store patch indices
                            indices_array[patch_2mm_idx, :num_indices] = patch_indices[:num_indices]

                            # Create DataFrame entry
                            patch_data = {
                                'slide_id': slide_id,
                                'h5_idx': patch_2mm_idx,
                                'label': patch_info['label'],
                                'class_name': patch_info['class_name'],
                                'fold_0': slide_split,
                            }
                            all_patches_2mm.append(patch_data)

                        # Save H5 file
                        with h5py.File(slide_h5_path, 'w') as h5f:
                            h5f.create_dataset('indices', data=indices_array, compression='gzip')
                            # Store metadata about overlap configuration
                            h5f.attrs['overlap_percentage'] = overlap_percentage
                            h5f.attrs['stride'] = stride
                            h5f.attrs['patch_2mm_size'] = patch_2mm_size

                        if overlap_percentage > 0:
                            print(f"  Created mapping for {slide_id}: {num_2mm_patches} overlapping 2mm patches (stride={stride}px)")
                        else:
                            print(f"  Created mapping for {slide_id}: {num_2mm_patches} 2mm patches")

                except Exception as e:
                    print(f"Error processing {slide_id}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

            if not all_patches_2mm:
                raise ValueError("No 2mm patches generated from GeoJSON annotations")

            df = pd.DataFrame(all_patches_2mm)

        else:
            raise ValueError("annotations_dir is required for create_patch_2mm_labels()")

        # Reorder columns
        base_cols = ['slide_id', 'h5_idx', 'label', 'fold_0']
        if 'class_name' in df.columns:
            base_cols.append('class_name')
        other_cols = [c for c in df.columns if c not in base_cols]
        df = df[base_cols + other_cols]

        # Validate
        required_cols = ['slide_id', 'h5_idx', 'label', 'fold_0']
        self._validate_output(df, required_cols, 'patch_2mm')

        # Save if path provided
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            self._save_labels(df, save_path, 'patch_2mm')

        # Print split statistics
        print(f"\n✓ PRAD patch labels created: {len(df)} patches")
        print(f"  Split distribution:")
        for split in ['Training', 'Validation', 'Testing']:
            count = (df['fold_0'] == split).sum()
            if count > 0:
                print(f"    {split}: {count} patches")

        return df

    def _create_category_combined_labels(
        self,
        feats_dir: str,
        annotations_dir: Path,
        slide_labels_df: Optional[pd.DataFrame],
        save_path: Optional[str],
        source_magnification: int,
        target_magnification: int,
        **kwargs
    ) -> pd.DataFrame:
        """Create category-combined labels with Gleason pattern parsing."""
        feats_path = Path(feats_dir)

        # Create directory for H5 mapping files
        if save_path:
            mapping_dir = Path(save_path).parent / "patch_annotation_mapping"
            mapping_dir.mkdir(parents=True, exist_ok=True)
        else:
            mapping_dir = None

        geojson_files = list(annotations_dir.rglob("*.geojson")) + list(annotations_dir.rglob("*.json"))
        if not geojson_files:
            raise ValueError(f"No GeoJSON files found in {annotations_dir}")

        all_category_labels = []

        for geojson_file in geojson_files:
            slide_id = geojson_file.stem

            h5_path = feats_path / f"{slide_id}.h5"
            if not h5_path.exists():
                print(f"Warning: No features found for {slide_id}, skipping")
                continue

            # Get slide-level info
            if slide_labels_df is not None:
                slide_row = slide_labels_df[slide_labels_df['slide_id'] == slide_id]
                if slide_row.empty:
                    slide_split = 'Training'
                else:
                    slide_split = slide_row['fold_0'].iloc[0]
            else:
                slide_split = 'Training'

            try:
                # Load patch coordinates
                with h5py.File(h5_path, 'r') as f:
                    if 'coords' not in f:
                        print(f"Warning: No coords in {h5_path.name}")
                        continue
                    coords = f['coords'][:]

                    if 'level0_magnification' in f.attrs:
                        source_magnification = int(f.attrs['level0_magnification'])
                    elif 'magnification' in f.attrs:
                        source_magnification = int(f.attrs['magnification'])

                if len(coords) == 0:
                    continue

                # Scale coordinates if needed
                mag_scale = target_magnification / source_magnification
                if mag_scale != 1.0:
                    coords_scaled = (coords * mag_scale).astype(np.int32)
                else:
                    coords_scaled = coords

                # Load GeoJSON
                with open(geojson_file, 'r') as f:
                    geojson_data = json.load(f)

                features = []
                if 'features' in geojson_data:
                    features = geojson_data['features']
                elif isinstance(geojson_data, list):
                    features = geojson_data

                # Build polygon map with PARSED Gleason patterns
                # Map: {category_label: [list of Polygon objects]}
                polygon_map_by_category = {}

                for feature in features:
                    class_name = None
                    if 'properties' in feature:
                        props = feature['properties']
                        class_name = props.get('classification', {}).get('name') or \
                                   props.get('class') or \
                                   props.get('name') or \
                                   props.get('label')

                    if not class_name:
                        continue

                    # Parse Gleason pattern to category label
                    category_label = self._parse_gleason_pattern(class_name)
                    if category_label is None:
                        continue

                    # Extract polygon coordinates
                    if 'geometry' in feature:
                        geom = feature['geometry']
                        if geom['type'] == 'Polygon':
                            polygon_coords = geom['coordinates'][0]
                            poly = Polygon(polygon_coords)
                            if category_label not in polygon_map_by_category:
                                polygon_map_by_category[category_label] = []
                            polygon_map_by_category[category_label].append(poly)

                # Find patches for each category
                category_patch_indices = {}
                for category_label, polygons in polygon_map_by_category.items():
                    patch_indices_set = set()

                    for idx, (x, y) in enumerate(coords_scaled):
                        patch_center = Point(x + 128, y + 128)

                        for poly in polygons:
                            if poly.contains(patch_center) or poly.intersects(patch_center):
                                patch_indices_set.add(idx)
                                break

                    if len(patch_indices_set) > 0:
                        category_patch_indices[category_label] = sorted(list(patch_indices_set))

                # Create H5 file for this slide
                if mapping_dir and len(category_patch_indices) > 0:
                    slide_h5_path = mapping_dir / f"{slide_id}.h5"

                    # Sort by category label
                    sorted_categories = sorted(category_patch_indices.items(), key=lambda x: x[0])

                    max_patches = max(len(indices) for _, indices in sorted_categories)
                    num_categories = len(sorted_categories)

                    indices_array = np.full((num_categories, max_patches), -1, dtype=np.int32)

                    category_labels_list = []

                    for cat_idx, (category_label, patch_indices) in enumerate(sorted_categories):
                        num_indices = len(patch_indices)
                        indices_array[cat_idx, :num_indices] = patch_indices

                        category_labels_list.append(category_label)

                    # Save H5 file
                    with h5py.File(slide_h5_path, 'w') as h5f:
                        h5f.create_dataset('indices', data=indices_array, compression='gzip')
                        h5f.attrs['slide_id'] = slide_id
                        h5f.attrs['format'] = 'categories'
                        h5f.attrs['num_categories'] = num_categories
                        h5f.attrs['category_labels'] = category_labels_list
                        h5f.attrs['dataset'] = 'PRAD'

                    # Create TSV entries
                    for cat_idx, (category_label, patch_indices) in enumerate(sorted_categories):
                        num_patches = len(patch_indices)

                        category_data = {
                            'slide_id': slide_id,
                            'h5_idx': cat_idx,
                            'label': category_label,
                            'class_name': self.CLASS_NAMES[category_label],
                            'num_patches': num_patches,
                            'fold_0': slide_split,
                            'dataset': 'PRAD'
                        }
                        all_category_labels.append(category_data)

                    print(f"  {slide_id}: {num_categories} categories, {[len(idx) for _, idx in sorted_categories]} patches")

            except Exception as e:
                print(f"Error processing {slide_id}: {e}")
                import traceback
                traceback.print_exc()
                continue

        if not all_category_labels:
            raise ValueError("No category labels generated")

        df = pd.DataFrame(all_category_labels)

        # Reorder columns
        base_cols = ['slide_id', 'h5_idx', 'label', 'class_name', 'num_patches', 'fold_0', 'dataset']
        other_cols = [c for c in df.columns if c not in base_cols]
        df = df[base_cols + other_cols]

        # Validate
        required_cols = ['slide_id', 'h5_idx', 'label', 'class_name', 'fold_0']
        self._validate_output(df, required_cols, 'annotation')

        # Save
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            self._save_labels(df, save_path, 'annotation')

        print(f"\n✓ PRAD annotation labels created: {len(df)} category annotations from {df['slide_id'].nunique()} slides")
        print(f"  Split distribution:")
        for split in ['Training', 'Validation', 'Testing']:
            count = (df['fold_0'] == split).sum()
            if count > 0:
                print(f"    {split}: {count} categories")
        return df

    def create_mlp_labels(
        self,
        data_dir: str,
        feats_path: str,
        save_path: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Create MLP patch-level labels with Gleason pattern categorization.

        Args:
            data_dir: Path to dataset directory
            feats_path: Path to features directory
            save_path: Optional path to save labels
            **kwargs: Additional parameters

        Returns:
            DataFrame with MLP patch-level labels
        """
        # Get slide-level labels
        slide_labels_df = self.create_slide_labels(data_dir, **kwargs)

        feats_path = Path(feats_path)
        if not feats_path.exists():
            raise ValueError(f"Features directory not found: {feats_path}")

        all_patches = []
        h5_files = list(feats_path.glob("*.h5"))

        for h5_path in h5_files:
            slide_id = h5_path.stem

            slide_row = slide_labels_df[slide_labels_df['slide_id'] == slide_id]
            if slide_row.empty:
                print(f"Warning: Skipping {slide_id} - not in slide labels")
                continue

            slide_label = int(slide_row['label'].iloc[0])
            slide_split = slide_row['fold_0'].iloc[0]
            slide_class_name = slide_row['class_name'].iloc[0] if 'class_name' in slide_row.columns else None

            try:
                with h5py.File(h5_path, 'r') as f:
                    if 'coords' not in f:
                        continue
                    coords = f['coords'][:]

                if len(coords) == 0:
                    continue

                for idx, (x, y) in enumerate(coords):
                    patch_data = {
                        'slide_id': slide_id,
                        'h5_idx': idx,
                        'x': int(x),
                        'y': int(y),
                        'label': slide_label,
                        'class_name': slide_class_name,
                        'fold_0': slide_split,
                        'dataset': 'PRAD'
                    }
                    all_patches.append(patch_data)

            except Exception as e:
                print(f"Error processing {slide_id}: {e}")
                continue

        if not all_patches:
            raise ValueError("No patches generated")

        df = pd.DataFrame(all_patches)

        # Reorder columns
        base_cols = ['slide_id', 'h5_idx', 'x', 'y', 'label', 'class_name', 'fold_0', 'dataset']
        other_cols = [c for c in df.columns if c not in base_cols]
        df = df[base_cols + other_cols]

        # Validate
        required_cols = ['slide_id', 'h5_idx', 'x', 'y', 'label', 'class_name', 'fold_0']
        self._validate_output(df, required_cols, 'mlp')

        # Save
        if save_path:
            self._save_labels(df, save_path, 'mlp')

        return df
