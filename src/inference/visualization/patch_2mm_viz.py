"""
2mm patch prediction visualization (colored grid overlay on WSI).
"""

import numpy as np
import pandas as pd
import cv2
from PIL import Image
from pathlib import Path
from typing import Dict, Optional, List
from tqdm import tqdm

from ..wsi_objects import load_wsi
from ..utils.wsi_utils import find_wsi_path


def get_class_colors(num_classes: int) -> Dict[int, tuple]:
    """
    Get BGR color mapping for classes.
    Colors: Green (benign) → Yellow → Orange → Red → Dark Red (malignant)
    """
    colors = {}

    if num_classes == 2:
        colors[0] = (0, 255, 0)      # Green
        colors[1] = (0, 0, 139)      # Dark Red
    elif num_classes == 3:
        colors[0] = (0, 255, 0)      # Green
        colors[1] = (0, 165, 255)    # Orange
        colors[2] = (0, 0, 139)      # Dark Red
    elif num_classes == 4:
        colors[0] = (0, 255, 0)      # Green
        colors[1] = (0, 255, 255)    # Yellow
        colors[2] = (0, 165, 255)    # Orange
        colors[3] = (0, 0, 139)      # Dark Red
    else:  # 5 or more
        colors[0] = (0, 255, 0)      # Green
        colors[1] = (0, 255, 255)    # Yellow
        colors[2] = (0, 165, 255)    # Orange
        colors[3] = (0, 0, 255)      # Red
        colors[4] = (0, 0, 139)      # Dark Red
        # Add more colors if needed
        for i in range(5, num_classes):
            colors[i] = (0, 0, max(50, 139 - (i-4)*20))  # Darker reds

    return colors


def visualize_patch_2mm_predictions(
    predictions_tsv: str,
    wsi_dir: str,
    save_dir: str,
    patch_2mm_size: int = 4096,
    extract_mag: int = 20,
    class_names: Optional[List[str]] = None,
    max_thumbnail_dim: int = 2000,
    overlay_alpha: float = 0.4,
    border_thickness: int = 2,
    slide_ids: Optional[List[str]] = None,
):
    """
    Visualize 2mm patch predictions as colored grid overlay on WSI.

    Args:
        predictions_tsv: Path to predictions TSV from inference
        wsi_dir: Directory containing WSI files
        save_dir: Output directory for visualizations
        patch_2mm_size: 2mm patch size in pixels
        extract_mag: Extraction magnification
        class_names: List of class names for legend
        max_thumbnail_dim: Maximum thumbnail dimension
        overlay_alpha: Transparency for overlay
        border_thickness: Border thickness for patches
        slide_ids: Specific slides to visualize (None = all)
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Load predictions
    pred_df = pd.read_csv(predictions_tsv, sep='\t')

    if slide_ids:
        pred_df = pred_df[pred_df['slide_id'].isin(slide_ids)]

    # Detect number of classes
    num_classes = pred_df['pred_label'].max() + 1
    class_colors = get_class_colors(num_classes)

    # Process each slide
    unique_slides = pred_df['slide_id'].unique()

    for slide_id in tqdm(unique_slides, desc="Visualizing 2mm patches"):
        try:
            _visualize_single_slide(
                slide_id=slide_id,
                pred_df=pred_df[pred_df['slide_id'] == slide_id],
                wsi_dir=wsi_dir,
                save_dir=save_dir,
                patch_2mm_size=patch_2mm_size,
                extract_mag=extract_mag,
                class_colors=class_colors,
                class_names=class_names,
                max_thumbnail_dim=max_thumbnail_dim,
                overlay_alpha=overlay_alpha,
                border_thickness=border_thickness,
            )
        except Exception as e:
            print(f"Error visualizing {slide_id}: {e}")


def _visualize_single_slide(
    slide_id: str,
    pred_df: pd.DataFrame,
    wsi_dir: str,
    save_dir: Path,
    patch_2mm_size: int,
    extract_mag: int,
    class_colors: Dict,
    class_names: Optional[List[str]],
    max_thumbnail_dim: int,
    overlay_alpha: float,
    border_thickness: int,
):
    """Visualize predictions for a single slide."""

    # Find WSI file
    wsi_path = find_wsi_path(wsi_dir, slide_id)
    if wsi_path is None:
        print(f"Warning: WSI not found for {slide_id}")
        return

    # Load WSI
    wsi = load_wsi(str(wsi_path))

    # Get thumbnail
    level0_width, level0_height = wsi.level_dimensions[0]
    scale_factor = min(max_thumbnail_dim / level0_width, max_thumbnail_dim / level0_height)
    thumbnail_width = int(level0_width * scale_factor)
    thumbnail_height = int(level0_height * scale_factor)

    thumbnail = wsi.get_thumbnail((thumbnail_width, thumbnail_height))
    canvas = np.array(thumbnail.convert('RGB'))

    # Calculate scale for patch coordinates
    coord_scale = scale_factor

    # Draw each 2mm patch
    for _, row in pred_df.iterrows():
        x_2mm = int(row['x_2mm'])
        y_2mm = int(row['y_2mm'])
        pred_label = int(row['pred_label'])

        # Scale coordinates to thumbnail
        x = int(x_2mm * coord_scale)
        y = int(y_2mm * coord_scale)
        w = int(patch_2mm_size * coord_scale)
        h = int(patch_2mm_size * coord_scale)

        # Get color for this class
        color = class_colors.get(pred_label, (128, 128, 128))  # Gray default

        # Draw filled rectangle with alpha blending
        overlay = canvas.copy()
        cv2.rectangle(overlay, (x, y), (x+w, y+h), color, -1)
        canvas = cv2.addWeighted(overlay, overlay_alpha, canvas, 1-overlay_alpha, 0)

        # Draw border
        cv2.rectangle(canvas, (x, y), (x+w, y+h), color, border_thickness)

    # Create legend
    legend_img = _create_legend(
        class_colors,
        class_names,
        num_classes=len(class_colors)
    )

    # Combine canvas and legend
    canvas_pil = Image.fromarray(canvas)
    legend_pil = Image.fromarray(legend_img)

    # Create final image with legend on the right
    final_width = canvas_pil.width + legend_pil.width + 20
    final_height = max(canvas_pil.height, legend_pil.height)
    final_img = Image.new('RGB', (final_width, final_height), (255, 255, 255))

    final_img.paste(canvas_pil, (0, 0))
    final_img.paste(legend_pil, (canvas_pil.width + 20, 0))

    # Save
    output_path = save_dir / f"{slide_id}_patch_2mm_predictions.png"
    final_img.save(output_path, optimize=True, quality=85)


def _create_legend(
    class_colors: Dict[int, tuple],
    class_names: Optional[List[str]],
    num_classes: int,
) -> np.ndarray:
    """Create legend image."""

    # Legend parameters
    box_size = 30
    text_offset = 40
    line_height = 40
    padding = 20

    # Calculate dimensions
    legend_height = padding * 2 + line_height * num_classes
    legend_width = 300

    # Create legend canvas
    legend = np.ones((legend_height, legend_width, 3), dtype=np.uint8) * 255

    # Draw each class
    for i in range(num_classes):
        y_start = padding + i * line_height

        # Draw color box
        color = class_colors.get(i, (128, 128, 128))
        cv2.rectangle(
            legend,
            (padding, y_start),
            (padding + box_size, y_start + box_size),
            color,
            -1
        )
        cv2.rectangle(
            legend,
            (padding, y_start),
            (padding + box_size, y_start + box_size),
            (0, 0, 0),
            1
        )

        # Draw text
        text = class_names[i] if class_names and i < len(class_names) else f"Class {i}"
        cv2.putText(
            legend,
            text,
            (padding + text_offset, y_start + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            1,
            cv2.LINE_AA
        )

    return legend
