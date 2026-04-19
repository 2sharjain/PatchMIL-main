from __future__ import annotations
from abc import abstractmethod
import numpy as np
from PIL import Image
import os 
import warnings
import torch 
from typing import List, Tuple, Optional, Literal, Union
from torch.utils.data import DataLoader
from tqdm import tqdm

# Local implementations of WSI utilities (moved from trident)
from .WSIPatcher import WSIPatcher
from .WSIPatcherDataset import WSIPatcherDataset
from .IO import (
    save_h5, read_coords,
    mask_to_gdf, overlay_gdf_on_thumbnail, get_num_workers, coords_to_h5
)

ReadMode = Literal['pil', 'numpy']


class WSI:
    """
    The `WSI` class provides an interface to work with Whole Slide Images (WSIs). 
    It supports lazy initialization, metadata extraction, tissue segmentation,
    patching, and feature extraction. The class handles various WSI file formats and 
    offers utilities for integration with AI models.

    Attributes
    ----------
    slide_path : str
        Path to the WSI file.
    name : str
        Name of the WSI (inferred from the file path if not provided).
    custom_mpp_keys : dict
        Custom keys for extracting microns per pixel (MPP) and magnification metadata.
    lazy_init : bool
        Indicates whether lazy initialization is used.
    tissue_seg_path : str
        Path to a tissue segmentation mask (if available).
    width : int
        Width of the WSI in pixels (set during lazy initialization).
    height : int
        Height of the WSI in pixels (set during lazy initialization).
    dimensions : Tuple[int, int]
        (width, height) tuple of the WSI (set during lazy initialization).
    mpp : float
        Microns per pixel (set during lazy initialization or inferred).
    mag : float
        Estimated magnification level (set during lazy initialization or inferred).
    level_count : int
        Number of resolution levels in the WSI (set during lazy initialization).
    level_downsamples : List[float]
        Downsampling factors for each pyramid level (set during lazy initialization).
    level_dimensions : List[Tuple[int, int]]
        Dimensions of the WSI at each pyramid level (set during lazy initialization).
    properties : dict
        Metadata properties extracted from the image backend (set during lazy initialization).
    img : Any
        Backend-specific image object used for reading regions (set during lazy initialization).
    gdf_contours : geopandas.GeoDataFrame
        Tissue segmentation mask as a GeoDataFrame, if available (set during lazy initialization).
    """

    def __init__(
        self,
        slide_path: str,
        name: Optional[str] = None,
        tissue_seg_path: Optional[str] = None,
        custom_mpp_keys: Optional[List[str]] = None,
        lazy_init: bool = True,
        mpp: Optional[float] = None,
        max_workers: Optional[int] = None,
        max_memory_gb: float = 300.0,
        auto_correct_mpp: bool = True,
    ):
        """
        Initialize the `WSI` object for working with a Whole Slide Image (WSI).

        Args:
        -----
        slide_path : str
            Path to the WSI file.
        name : str, optional
            Optional name for the WSI. Defaults to the filename (without extension).
        tissue_seg_path : str, optional
            Path to the tissue segmentation mask file. Defaults to None.
        custom_mpp_keys : Optional[List[str]]
            Custom keys for extracting MPP and magnification metadata. Defaults to None.
        lazy_init : bool, optional
            If True, defer loading the WSI until required. Defaults to True.
        mpp: float, optional
            If not None, will be the reference micron per pixel (mpp). Handy when mpp is not provided in the WSI.
        max_workers (Optional[int]): Maximum number of workers for data loading
        max_memory_gb (float): Maximum memory usage in GB before applying safety corrections. Defaults to 8.0.
        auto_correct_mpp (bool): Whether to automatically correct MPP values that would cause OOM. Defaults to True.

        """
        self.slide_path = slide_path
        if name is None:
            self.name, self.ext = os.path.splitext(os.path.basename(slide_path)) 
        else:
            self.name, self.ext = os.path.splitext(name)
        self.tissue_seg_path = tissue_seg_path
        self.custom_mpp_keys = custom_mpp_keys

        self.width, self.height = None, None  # Placeholder dimensions
        self.mpp = mpp  # Placeholder microns per pixel. Defaults will be None unless specified in constructor. 
        self.mag = None  # Placeholder magnification
        self.lazy_init = lazy_init  # Initialize immediately if lazy_init is False
        self.max_workers = max_workers
        self.max_memory_gb = max_memory_gb
        self.auto_correct_mpp = auto_correct_mpp

        if not self.lazy_init:
            self._lazy_initialize()
        else: 
            self.lazy_init = not self.lazy_init

    def __repr__(self) -> str:
        if self.lazy_init:
            return f"<width={self.width}, height={self.height}, backend={self.__class__.__name__}, mpp={self.mpp}, mag={self.mag}>"
        else:
            return f"<name={self.name}>"
    
    def _lazy_initialize(self) -> None:
        """
        Perform lazy initialization of internal attributes for the WSI interface.

        This method is intended to be called by subclasses of `WSI`, and should not be used directly.
        It sets default values for key image attributes and optionally loads a tissue segmentation mask
        if a path is provided. Subclasses must override this method to implement backend-specific behavior.

        Raises
        ------
        FileNotFoundError
            If the tissue segmentation mask file is provided but cannot be found.

        Notes
        -----
        This method sets the following attributes:
        - `img`, `dimensions`, `width`, `height`: placeholder image properties (set to None).
        - `level_count`, `level_downsamples`, `level_dimensions`: multiresolution placeholders (None).
        - `properties`, `mag`: metadata and magnification (None).
        - `gdf_contours`: loaded from `tissue_seg_path` if available.
        """

        if not self.lazy_init:
            self.img = None
            self.dimensions = None
            self.width, self.height = None, None
            self.level_count = None
            self.level_downsamples = None
            self.level_dimensions = None
            self.properties = None
            self.mag = None
            if self.tissue_seg_path is not None:
                try:
                    self.gdf_contours = gpd.read_file(self.tissue_seg_path)
                except FileNotFoundError:
                    raise FileNotFoundError(f"Tissue segmentation file not found: {self.tissue_seg_path}")

    def create_patcher(
        self, 
        patch_size: int, 
        src_pixel_size: Optional[float] = None, 
        dst_pixel_size: Optional[float] = None, 
        src_mag: Optional[int] = None, 
        dst_mag: Optional[int] = None, 
        overlap: int = 0, 
        mask: Optional[gpd.GeoDataFrame] = None,
        coords_only: bool = False, 
        custom_coords:  Optional[np.ndarray] = None,
        threshold: float = 0.15,
        pil: bool = False,
    ) -> WSIPatcher:
        """
        The `create_patcher` function from the class `WSI` Create a patcher object for extracting patches from the WSI.

        Args:
        -----
        patch_size : int
            Size of each patch in pixels.
        src_pixel_size : float, optional
            Source pixel size. Defaults to None.
        dst_pixel_size : float, optional
            Destination pixel size. Defaults to None.
        ...

        Returns:
        --------
        WSIPatcher:
            An object for extracting patches.

        Example:
        --------
        >>> patcher = wsi.create_patcher(patch_size=512, src_pixel_size=0.25, dst_pixel_size=0.5)
        >>> for patch in patcher:
        ...     process(patch)
        """
        return WSIPatcher(
            self, patch_size, src_pixel_size, dst_pixel_size, src_mag, dst_mag,
            overlap, mask, coords_only, custom_coords, threshold, pil
        )
    
    def _estimate_safe_mpp(self, width: int, height: int, max_memory_gb: float, patch_size: int = 256) -> float:
        """
        Estimate a safe MPP value that won't cause OOM based on image dimensions and memory constraints.
        
        Args:
        -----
        width : int
            Image width in pixels
        height : int  
            Image height in pixels
        max_memory_gb : float
            Maximum memory usage allowed in GB
        patch_size : int
            Expected patch size for calculations
            
        Returns:
        --------
        float
            Safe MPP value that should prevent OOM
        """
        total_pixels = width * height
        
        # Estimate memory usage per pixel (3 channels, uint8)
        bytes_per_pixel = 3
        max_bytes = max_memory_gb * 1e9
        
        # Calculate safe downsampling factor
        safe_downsample = (total_pixels * bytes_per_pixel / max_bytes) ** 0.5
        
        # Convert to MPP (assuming 40x = 0.25 MPP as baseline)
        baseline_mpp = 0.25
        safe_mpp = baseline_mpp * max(1.0, safe_downsample)
        
        return round(safe_mpp, 4)

    def _validate_mpp_for_memory(self, mpp: float, custom_mpp_keys: Optional[List[str]] = None) -> float:
        """
        Validate MPP value and correct if it would cause OOM.
        
        Args:
        -----
        mpp : float
            Original MPP value
        custom_mpp_keys : Optional[List[str]]
            Custom keys for MPP extraction
            
        Returns:
        --------
        float
            Validated and potentially corrected MPP value
        """
        if not self.auto_correct_mpp or mpp is None:
            return mpp
            
        # Get dimensions for memory calculation
        if self.width is None or self.height is None:
            return mpp  # Can't validate without dimensions
            
        width, height = self.width, self.height
        
        # Estimate memory usage for segmentation at this MPP
        # Using 10x magnification as baseline (mpp = 1.0)
        baseline_mpp = 1.0
        mpp_scale_factor = baseline_mpp / mpp
        scaled_width = int(width * mpp_scale_factor)
        scaled_height = int(height * mpp_scale_factor)
        
        # Estimate memory in GB (assuming uint8, single channel mask)
        estimated_memory_gb = (scaled_width * scaled_height) / 1e9
        
        if estimated_memory_gb > self.max_memory_gb:
            safe_mpp = self._estimate_safe_mpp(width, height, self.max_memory_gb)
            raise ValueError(f"MPP {mpp} would require ~{estimated_memory_gb:.1f}GB memory, "
                f"exceeding limit of {self.max_memory_gb}GB. ")
            
        return mpp

    def _fetch_magnification(self, custom_mpp_keys: Optional[List[str]] = None) -> int:
        """
        The `_fetch_magnification` function of the class `WSI` calculates the magnification level 
        of the WSI based on the microns per pixel (MPP) value or other metadata. The magnification levels are 
        approximated to commonly used values such as 80x, 40x, 20x, etc. If the MPP is unavailable or insufficient 
        for calculation, it attempts to fallback to metadata-based values.

        Args:
        -----
        custom_mpp_keys : Optional[List[str]], optional
            Custom keys to search for MPP values in the WSI properties. Defaults to None.

        Returns:
        --------
        Optional[int]]:
            The approximated magnification level, or None if the magnification could not be determined.

        Raises:
        -------
        ValueError:
            If the identified MPP is too low for valid magnification values.

        Example:
        --------
        >>> mag = wsi._fetch_magnification()
        >>> print(mag)
        40
        """
        if self.mpp is None:
            mpp_x = self._fetch_mpp(custom_mpp_keys)
        else:
            mpp_x = self.mpp

        if mpp_x is not None:
            if mpp_x < 0.16:
                return 80
            elif mpp_x < 0.2:
                return 60
            elif mpp_x < 0.3:
                return 40
            elif mpp_x < 0.6:
                return 20
            elif mpp_x < 1.2:
                return 10
            elif mpp_x < 2.4:
                return 5
            else:
                raise ValueError(f"Identified mpp is very low: mpp={mpp_x}. Most WSIs are at 20x, 40x magnfication.")

    def _check_segmentation_memory(self, destination_mpp: float) -> Tuple[bool, int, int]:
        """
        Check if segmentation would exceed memory limits and return safe dimensions.
        
        Args:
        -----
        destination_mpp : float
            Target MPP for segmentation
            
        Returns:
        --------
        Tuple[bool, int, int]
            (needs_chunking, safe_width, safe_height)
        """
        mpp_reduction_factor = self.mpp / destination_mpp
        width, height = self.get_dimensions()
        scaled_width = int(round(width * mpp_reduction_factor))
        scaled_height = int(round(height * mpp_reduction_factor))
        
        # Estimate memory usage in GB
        estimated_memory_gb = (scaled_width * scaled_height) / 1e9
        
        if estimated_memory_gb <= self.max_memory_gb:
            return False, scaled_width, scaled_height
        
        # Calculate safe dimensions
        max_pixels = int(self.max_memory_gb * 1e9)
        scale_factor = (max_pixels / (scaled_width * scaled_height)) ** 0.5
        safe_width = int(scaled_width * scale_factor)
        safe_height = int(scaled_height * scale_factor)
        
        return True, safe_width, safe_height

    # NOTE: Segmentation methods (_segment_semantic, segment_tissue, segment_semantic)
    # have been removed as they depend on SegmentationModel from trident which is not used in this codebase.


    def get_best_level_and_custom_downsample(
        self,
        downsample: float,
        tolerance: float = 0.01
    ) -> Tuple[int, float]:
        """
        The `get_best_level_and_custom_downsample` function of the class `WSI` determines the best level 
        and custom downsample factor to approximate a desired downsample value. It identifies the most suitable 
        resolution level of the WSI and calculates any additional scaling required.

        Args:
        -----
        downsample : float
            The desired downsample factor.
        tolerance : float, optional
            Tolerance for rounding differences. Defaults to 0.01.

        Returns:
        --------
        Tuple[int, float]:
            The closest resolution level and the custom downsample factor.

        Raises:
        -------
        ValueError:
            If no suitable resolution level is found for the specified downsample factor.

        Example:
        --------
        >>> level, custom_downsample = wsi.get_best_level_and_custom_downsample(2.5)
        >>> print(level, custom_downsample)
        2, 1.1
        """
        level_downsamples = self.level_downsamples

        # First, check for an exact match within tolerance
        for level, level_downsample in enumerate(level_downsamples):
            if abs(level_downsample - downsample) <= tolerance:
                return level, 1.0  # Exact match, no custom downsampling needed

        if downsample >= level_downsamples[0]:
            # Downsampling: find the highest level_downsample less than or equal to the desired downsample
            closest_level = None
            closest_downsample = None
            for level, level_downsample in enumerate(level_downsamples):
                if level_downsample <= downsample:
                    closest_level = level
                    closest_downsample = level_downsample
                else:
                    break  # Since level_downsamples are sorted, no need to check further
            if closest_level is not None:
                custom_downsample = downsample / closest_downsample
                return closest_level, custom_downsample
        else:
            # Upsampling: find the smallest level_downsample greater than or equal to the desired downsample
            for level, level_downsample in enumerate(level_downsamples):
                if level_downsample >= downsample:
                    custom_downsample = level_downsample / downsample
                    return level, custom_downsample

        # If no suitable level is found, raise an error
        raise ValueError(f"No suitable level found for downsample {downsample}.")

    def extract_tissue_coords(
        self,
        target_mag: int,
        patch_size: int,
        save_coords: str,
        overlap: int = 0,
        min_tissue_proportion: float = 0.,
        label_size: int | None = None,
        label_geojson: str | None = None,
        slide_label: int | None = None,
    ) -> str:
        """
        The `extract_tissue_coords` function of the class `WSI` extracts patch coordinates
        from tissue regions in the WSI. It generates coordinates of patches at the specified
        magnification and saves the results in an HDF5 file.

        Args:
        -----
        target_mag : int
            Target magnification level for the patches.
        patch_size : int
            Size of each patch at the target magnification.
        save_coords : str
            Directory path to save the extracted coordinates.
        overlap : int, optional
            Overlap between patches in pixels. Defaults to 0.
        min_tissue_proportion: float, optional
            Minimum proportion of the patch under tissue to be kept. Defaults to 0.
        label_size : int, optional
            Size of label patches in pixels at target magnification. Defaults to None.
        label_geojson : str, optional
            Path to GeoJSON file with annotation polygons for labeling. Defaults to None.
        slide_label : int, optional
            Slide-level numeric label (0-4). Defaults to None.

        Returns:
        --------
        str:
            The absolute file path to the saved HDF5 file containing the patch coordinates.

        Example:
        --------
        >>> coords_path = wsi.extract_tissue_coords(20, 256, "output_coords", overlap=32)
        >>> print(coords_path)
        output_coords/patches/sample_name_patches.h5
        """

        self._lazy_initialize()

        patcher = self.create_patcher(
            patch_size=patch_size,
            src_mag=self.mag,
            dst_mag=target_mag,
            mask=self.gdf_contours if hasattr(self, "gdf_contours") else None,
            coords_only=True,
            overlap=overlap,
            threshold=min_tissue_proportion,
        )

        coords_to_keep = [(x, y) for x, y in patcher]

        os.makedirs(os.path.join(save_coords, 'patches'), exist_ok=True)
        out_fname = os.path.join(save_coords, 'patches', str(self.name) + '_patches.h5')
        coords_to_h5(coords_to_keep, out_fname, patch_size, self.mag, target_mag,
                     save_coords, self.width, self.height, self.name, overlap,
                     label_size=label_size, label_geojson=label_geojson, slide_label=slide_label)
        return out_fname

    def visualize_coords(self, coords_path: str, save_patch_viz: str) -> str:
        """
        The `visualize_coords` function of the class `WSI` overlays patch coordinates
        onto a scaled thumbnail of the WSI. It creates a visualization of the extracted patches
        and saves it as an image file.

        Args:
        -----
        coords_path : str
            Path to the file containing the patch coordinates.
        save_patch_viz : str
            Directory path to save the visualization image.

        Returns:
        --------
        str:
            The file path to the saved visualization image.

        Example:
        --------
        >>> viz_path = wsi.visualize_coords("output_coords/sample_name_patches.h5", "output_viz")
        >>> print(viz_path)
        output_viz/sample_name.png
        """

        self._lazy_initialize()

        try:
            coords_attrs, coords = read_coords(coords_path)  # Coords are ALWAYS wrt. level 0 of the slide.
            patch_size = coords_attrs.get('patch_size', None)
            level0_magnification = coords_attrs.get('level0_magnification', None)
            target_magnification = coords_attrs.get('target_magnification', None)
            overlap = coords_attrs.get('overlap', 'NA')

            if None in (patch_size, level0_magnification, target_magnification):
                raise KeyError('Missing essential attributes in coords_attrs.')

        except (KeyError, FileNotFoundError, ValueError) as e:
            warnings.warn(f"Cannot read using Trident coords format ({str(e)}). Trying with CLAM/Fishing-Rod.")
            patcher = WSIPatcher.from_legacy_coords_file(self, coords_path, coords_only=True)

        else:
            patcher = self.create_patcher(
                patch_size=patch_size,
                src_mag=level0_magnification,
                dst_mag=target_magnification,
                custom_coords=coords,
                coords_only=True
            )

        img =  patcher.visualize()

        # Save visualization
        os.makedirs(save_patch_viz, exist_ok=True)
        viz_coords_path = os.path.join(save_patch_viz, f'{self.name}.jpg')
        img.save(viz_coords_path)
        return viz_coords_path

    def visualize_labels(self, coords_path: str, save_label_viz: str, label_tsv: str | None = None) -> str:
        """
        Visualize label patches with color-coded classification labels.

        This function reads the labels from an H5 file and creates a visualization
        where each label patch is color-coded based on its classification:
        - Gray: No annotation (-1)
        - Green: Benign (0)
        - Yellow: Pathological-benign/UDH (1)
        - Orange: FEA/ADH (2)
        - Red: DCIS (3)
        - Dark Red: Malignant (4)

        Args:
        -----
        coords_path : str
            Path to the H5 file containing patch coordinates and labels.
        save_label_viz : str
            Directory path to save the label visualization image.
        label_tsv : str, optional
            Path to slide_labels.tsv file. If provided, a tile_labels.tsv file will be created.

        Returns:
        --------
        str:
            The file path to the saved visualization image.

        Example:
        --------
        >>> viz_path = wsi.visualize_labels("output_coords/sample_name_patches.h5", "output_viz")
        >>> print(viz_path)
        output_viz/sample_name_labels.png
        """
        import h5py

        self._lazy_initialize()

        # Read labels from H5 file
        try:
            with h5py.File(coords_path, 'r') as f:
                if 'labels' not in f:
                    raise ValueError(f"No labels found in {coords_path}. Run patching with label_size parameter.")

                labels = f['labels'][:]
                coords_attrs = dict(f['coords'].attrs)
                label_size = coords_attrs.get('label_size', None)

                if label_size is None:
                    raise ValueError(f"No label_size attribute found in {coords_path}")

                target_mag = coords_attrs.get('target_magnification', None)
                level0_mag = coords_attrs.get('level0_magnification', None)
        except Exception as e:
            raise ValueError(f"Error reading labels from {coords_path}: {e}")

        # Create thumbnail
        max_dimension = 1000
        if self.width > self.height:
            thumbnail_width = max_dimension
            thumbnail_height = int(thumbnail_width * self.height / self.width)
        else:
            thumbnail_height = max_dimension
            thumbnail_width = int(thumbnail_height * self.width / self.height)

        downsample_factor = self.width / thumbnail_width

        # Calculate label patch size in level 0 coordinates
        label_size_level0 = label_size * level0_mag // target_mag
        thumbnail_label_size = max(1, int(label_size_level0 / downsample_factor))

        # Get thumbnail
        canvas = np.array(self.get_thumbnail((thumbnail_width, thumbnail_height))).astype(np.uint8)

        # Define colors for each classification label (BGR format for OpenCV)
        label_colors = {
            -1: (128, 128, 128),  # Gray - No annotation
            0: (0, 255, 0),        # Green - Benign
            1: (0, 255, 255),      # Yellow - Pathological-benign/UDH
            2: (0, 165, 255),      # Orange - FEA/ADH
            3: (0, 0, 255),        # Red - DCIS
            4: (0, 0, 139),        # Dark Red - Malignant
        }

        # Get unique label coordinates and their classification
        unique_labels = {}
        for label_row in labels:
            x_label, y_label, class_label = label_row
            key = (int(x_label), int(y_label))
            if key not in unique_labels:
                unique_labels[key] = int(class_label)

        # Draw rectangles for each label patch
        for (x_label, y_label), class_label in unique_labels.items():
            # Convert to thumbnail coordinates
            # Note: x_label, y_label are already in level0_mag space (source magnification)
            # So we just need to scale by downsample_factor to get thumbnail coordinates
            x_thumb = int(x_label / downsample_factor)
            y_thumb = int(y_label / downsample_factor)

            # Get color for this classification
            color = label_colors.get(class_label, (255, 255, 255))

            # Draw filled rectangle with transparency
            overlay = canvas.copy()
            cv2.rectangle(
                overlay,
                (x_thumb, y_thumb),
                (x_thumb + thumbnail_label_size, y_thumb + thumbnail_label_size),
                color,
                -1  # Filled
            )
            # Blend with original
            alpha = 0.4
            canvas = cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0)

            # Draw border
            thickness = max(1, thumbnail_label_size // 20)
            cv2.rectangle(
                canvas,
                (x_thumb, y_thumb),
                (x_thumb + thumbnail_label_size, y_thumb + thumbnail_label_size),
                color,
                thickness
            )

        # Add legend and annotations
        text_area_height = 200
        text_x_offset = int(thumbnail_width * 0.03)
        text_y_spacing = 25

        # Darken text area
        canvas[:text_area_height, :400] = (
            canvas[:text_area_height, :400] * 0.5
        ).astype(np.uint8)

        # Title
        cv2.putText(canvas, f'Label Patches ({len(unique_labels)} labels)',
                    (text_x_offset, text_y_spacing), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # WSI info
        cv2.putText(canvas, f'Label size: {label_size}x{label_size} @ {target_mag}x',
                    (text_x_offset, text_y_spacing * 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Legend
        legend_y_start = text_y_spacing * 3 + 10
        cv2.putText(canvas, 'Classifications:',
                    (text_x_offset, legend_y_start), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        legend_items = [
            (-1, "No annotation"),
            (0, "Benign"),
            (1, "Path-benign/UDH"),
            (2, "FEA/ADH"),
            (3, "DCIS"),
            (4, "Malignant"),
        ]

        for i, (label_val, label_name) in enumerate(legend_items):
            y_pos = legend_y_start + (i + 1) * 18
            color = label_colors[label_val]
            # Draw color box
            cv2.rectangle(canvas, (text_x_offset, y_pos - 10), (text_x_offset + 15, y_pos), color, -1)
            cv2.rectangle(canvas, (text_x_offset, y_pos - 10), (text_x_offset + 15, y_pos), (255, 255, 255), 1)
            # Draw text
            cv2.putText(canvas, f'{label_name}', (text_x_offset + 20, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Save visualization
        os.makedirs(save_label_viz, exist_ok=True)
        viz_labels_path = os.path.join(save_label_viz, f'{self.name}_labels.jpg')
        Image.fromarray(canvas).save(viz_labels_path)

        # Create tile_labels.tsv if label_tsv is provided
        if label_tsv is not None and os.path.exists(label_tsv):
            self._create_tile_labels_tsv(coords_path, label_tsv, save_label_viz, labels)

        return viz_labels_path

    def _create_tile_labels_tsv(self, coords_path: str, label_tsv: str, save_label_viz: str, labels: np.ndarray) -> None:
        """
        Append tile labels to a consolidated tile_labels.tsv file from H5 labels and slide_labels.tsv.

        Args:
        -----
        coords_path : str
            Path to the H5 file containing patch coordinates and labels.
        label_tsv : str
            Path to slide_labels.tsv file containing slide-level labels and fold information.
        save_label_viz : str
            Directory path to save the tile_labels.tsv file.
        labels : np.ndarray
            Array of shape (N, 3) with (x_label, y_label, classification_label) for each coord.
        """
        import pandas as pd
        import fcntl

        # Read slide-level labels to build label mapping
        slide_labels_df = pd.read_csv(label_tsv, sep='\t')

        # Create label name mapping from the slide_labels.tsv file
        # Map label number to label_name from the TSV
        label_name_mapping = {}
        for _, row in slide_labels_df.iterrows():
            label_num = int(row['label'])
            label_name = row['label_name']
            if label_num not in label_name_mapping:
                label_name_mapping[label_num] = label_name

        # Find the row for this slide
        slide_row = slide_labels_df[slide_labels_df['slide_id'] == self.name]

        if slide_row.empty:
            print(f"Warning: Slide {self.name} not found in {label_tsv}. Skipping tile_labels.tsv creation.")
            return

        # Get slide-level information
        slide_label = slide_row['label'].values[0]
        slide_label_name = slide_row['label_name'].values[0]
        slide_fold = slide_row['fold_0'].values[0]

        # Get unique tiles (x_label, y_label, classification_label)
        unique_tiles = {}
        for label_row in labels:
            x_label, y_label, class_label = label_row
            key = (int(x_label), int(y_label))
            if key not in unique_tiles:
                unique_tiles[key] = int(class_label)

        # Create tile labels data, excluding tiles with "No annotation" (label = -1)
        tile_data = []
        for (x_label, y_label), class_label in unique_tiles.items():
            # Skip tiles with no annotation
            if class_label == -1:
                continue

            tile_data.append({
                'slide_id': self.name,
                'tile_x': x_label,
                'tile_y': y_label,
                'label': class_label,
                'label_name': label_name_mapping.get(class_label, "Unknown"),
                'fold_0': slide_fold
            })

        # Create DataFrame
        tile_labels_df = pd.DataFrame(tile_data)

        # Use a consolidated tile_labels.tsv file for all slides
        tile_labels_path = os.path.join(save_label_viz, 'tile_labels.tsv')

        # Use file locking to handle concurrent writes safely
        with open(tile_labels_path, 'a') as f:
            try:
                # Acquire exclusive lock
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)

                # Check if file is empty (needs header)
                f.seek(0, 2)  # Seek to end
                file_size = f.tell()
                write_header = (file_size == 0)

                # Write data
                tile_labels_df.to_csv(f, sep='\t', index=False, header=write_header, mode='a')

                print(f"Appended {len(tile_data)} tiles from slide {self.name} to {tile_labels_path}")

            finally:
                # Release lock
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    @torch.inference_mode()
    def extract_patch_features(
        self,
        patch_encoder: torch.nn.Module,
        coords_path: str,
        save_features: str,
        device: str = 'cuda:0',
        saveas: str = 'h5',
        batch_limit: int = 512,
        verbose: bool = False
    ) -> str:
        """
        The `extract_patch_features` function of the class `WSI` extracts feature embeddings
        from the WSI using a specified patch encoder. It processes the patches as specified
        in the coordinates file and saves the features in the desired format.

        Args:
        -----
        patch_encoder : torch.nn.Module
            The model used for feature extraction.
        coords_path : str
            Path to the file containing patch coordinates.
        save_features : str
            Directory path to save the extracted features.
        device : str, optional
            Device to run feature extraction on (e.g., 'cuda:0'). Defaults to 'cuda:0'.
        saveas : str, optional
            Format to save the features ('h5' or 'pt'). Defaults to 'h5'.
        batch_limit : int, optional
            Maximum batch size for feature extraction. Defaults to 512.
        verbose: bool, optional:
            Whenever to print patch embedding progress. Defaults to False.

        Returns:
        --------
        str:
            The absolute file path to the saved feature file in the specified format.

        Example:
        --------
        >>> features_path = wsi.extract_features(patch_encoder, "output_coords/sample_name_patches.h5", "output_features")
        >>> print(features_path)
        output_features/sample_name.h5
        """
        import h5py

        self._lazy_initialize()
        patch_encoder.to(device)
        patch_encoder.eval()
        precision = getattr(patch_encoder, 'precision', torch.float32)
        patch_transforms = patch_encoder.eval_transforms

        # Read labels from coords file if they exist
        labels = None
        try:
            with h5py.File(coords_path, 'r') as f:
                if 'labels' in f:
                    labels = f['labels'][:]
        except Exception as e:
            warnings.warn(f"Could not read labels from coords file: {str(e)}")

        try:
            coords_attrs, coords = read_coords(coords_path)
            patch_size = coords_attrs.get('patch_size', None)
            level0_magnification = coords_attrs.get('level0_magnification', None)
            target_magnification = coords_attrs.get('target_magnification', None)
            if None in (patch_size, level0_magnification, target_magnification):
                raise KeyError('Missing attributes in coords_attrs.')

        except (KeyError, FileNotFoundError, ValueError) as e:
            warnings.warn(f"Cannot read using Trident coords format ({str(e)}). Trying with CLAM/Fishing-Rod.")
            patcher = WSIPatcher.from_legacy_coords_file(self, coords_path, coords_only=True, pil=True)

        else:
            patcher = self.create_patcher(
                patch_size=patch_size,
                src_mag=level0_magnification,
                dst_mag=target_magnification,
                custom_coords=coords,
                coords_only=False,
                pil=True,
            )


        dataset = WSIPatcherDataset(patcher, patch_transforms)
        dataloader = DataLoader(dataset, batch_size=batch_limit, num_workers=get_num_workers(batch_limit, max_workers=self.max_workers), pin_memory=False)

        dataloader = tqdm(dataloader) if verbose else dataloader

        features = []
        for imgs, _ in dataloader:
            imgs = imgs.to(device)
            with torch.autocast(device_type='cuda', dtype=precision, enabled=(precision != torch.float32)):
                batch_features = patch_encoder(imgs)
            features.append(batch_features.cpu().numpy())

        # Concatenate features
        features = np.concatenate(features, axis=0)

        # Save the features to disk
        feature_path = os.path.join(save_features, f'{self.name}.{saveas}')
        os.makedirs(save_features, exist_ok=True)
        if saveas == 'h5':
            model_name = patch_encoder.enc_name if hasattr(patch_encoder, 'enc_name') else None

            # Prepare assets and attributes
            assets = {
                'features': features,
                'coords': coords,
            }
            attributes = {
                'features': {'name': self.name, 'savetodir': save_features, 'encoder': model_name},
                'coords': coords_attrs
            }

            # Add labels if they exist
            if labels is not None:
                assets['labels'] = labels

            save_h5(feature_path, assets=assets, attributes=attributes, mode='w')

        elif saveas == 'pt':
            torch.save(features, feature_path)
        else:
            raise ValueError(f'Invalid save_features_as: {saveas}. Only "h5" and "pt" are supported.')

        return feature_path

    @torch.inference_mode()
    def extract_slide_features(
        self,
        patch_features_path: str,
        slide_encoder: torch.nn.Module,
        save_features: str,
        device: str = 'cuda',
    ) -> str:
        """
        Extract slide-level features by encoding patch-level features using a pretrained slide encoder.

        This function processes patch-level features extracted from a whole-slide image (WSI) and
        generates a single feature vector representing the entire slide. The extracted features are
        saved to a specified directory in HDF5 format.

        Args:
            patch_features_path (str): Path to the HDF5 file containing patch-level features and coordinates.
            slide_encoder (torch.nn.Module): Pretrained slide encoder model for generating slide-level features.
            save_features (str): Directory where the extracted slide features will be saved.
            device (str, optional): Device to run computations on (e.g., 'cuda', 'cpu'). Defaults to 'cuda'.

        Returns:
            str: The absolute path to the slide-level features.

        Workflow:
            1. Load the pretrained slide encoder model and set it to evaluation mode.
            2. Load patch-level features and corresponding coordinates from the provided HDF5 file.
            3. Convert patch-level features into a tensor and move it to the specified device.
            4. Generate slide-level features using the slide encoder, with automatic mixed precision if supported.
            5. Save the slide-level features and associated metadata (e.g., coordinates) in an HDF5 file.
            6. Return the path to the saved slide features.

        Notes:
            - The `patch_features_path` must point to a valid HDF5 file containing datasets named `features` and `coords`.
            - The saved HDF5 file includes both the slide-level features and metadata such as patch coordinates.
            - Automatic mixed precision is enabled if the slide encoder supports precision lower than `torch.float32`.

        Raises:
            FileNotFoundError: If the `patch_features_path` does not exist.
            RuntimeError: If there is an issue with the slide encoder or tensor operations.

        Example:
            >>> slide_features = extract_slide_features(
            ...     patch_features_path='path/to/patch_features.h5',
            ...     slide_encoder=pretrained_model,
            ...     save_features='output/slide_features',
            ...     device='cuda'
            ... )
            >>> print(slide_features.shape)  # Outputs the shape of the slide-level feature vector.
        """
        import h5py

        # Set the slide encoder model to device and eval
        slide_encoder.to(device)
        slide_encoder.eval()
        
        # Load patch-level features from h5 file
        with h5py.File(patch_features_path, 'r') as f:
            coords = f['coords'][:]
            patch_features = f['features'][:]
            coords_attrs = dict(f['coords'].attrs)

        # Convert slide_features to tensor
        patch_features = torch.from_numpy(patch_features).float().to(device)
        patch_features = patch_features.unsqueeze(0)  # Add batch dimension

        coords = torch.from_numpy(coords).to(device)
        coords = coords.unsqueeze(0)  # Add batch dimension

        # Prepare input batch dictionary
        batch = {
            'features': patch_features,
            'coords': coords,
            'attributes': coords_attrs
        }

        # Generate slide-level features
        with torch.autocast(device_type='cuda', enabled=(slide_encoder.precision != torch.float32)):
            features = slide_encoder(batch, device)
        features = features.float().cpu().numpy().squeeze()

        # Save slide-level features if save path is provided
        os.makedirs(save_features, exist_ok=True)
        save_path = os.path.join(save_features, f'{self.name}.h5')

        save_h5(os.path.join(save_features, f'{self.name}.h5'),
                    assets = {
                        'features' : features,
                        'coords': coords.cpu().numpy().squeeze(),
                    },
                    attributes = {
                        'features': {'name': self.name, 'savetodir': save_features},
                        'coords': coords_attrs
                    },
                    mode='w')

        return save_path

    def release(self) -> None:
        """
        Release internal data (CPU/GPU/memory) and clear heavy references in the WSI instance.
        Call this method after you're done processing to avoid memory/GPU leaks.
        """
        # Clear backend image object

        if hasattr(self, "close"):
            self.close()

        if hasattr(self, "img"):
            try:
                if hasattr(self.img, "close"):
                    self.img.close()
            except Exception:
                pass
            self.img = None

        # Clear segmentation results and coordinates
        for attr in ["gdf_contours", "tissue_seg_path"]:
            if hasattr(self, attr):
                setattr(self, attr, None)

        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
