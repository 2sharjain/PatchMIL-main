import openslide
import cv2
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MatplotlibPolygon
import os

def plot_wsi_with_geojson(wsi_path, geojson_path, downsample_factor=32, figsize=(12, 12)):
    """
    Extracts a thumbnail from a WSI and overlays GeoJSON polygon annotations.
    """
    print(f"Loading WSI from {wsi_path}...")
    slide = openslide.OpenSlide(wsi_path)
    
    # Calculate target thumbnail dimensions
    thumb_w = int(slide.dimensions[0] / downsample_factor)
    thumb_h = int(slide.dimensions[1] / downsample_factor)
    
    print(f"Extracting thumbnail (Downsample: {downsample_factor}x, Size: {thumb_w}x{thumb_h})...")
    thumbnail = slide.get_thumbnail((thumb_w, thumb_h))
    
    print(f"Loading GeoJSON annotations from {geojson_path}...")
    gdf = gpd.read_file(geojson_path)
    
    # Set up matplotlib figure
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(thumbnail)
    
    print("Overlaying polygons...")
    for idx, row in gdf.iterrows():
        geom = row['geometry']
        if geom is None:
            continue
            
        # Handle single Polygons
        if geom.type == 'Polygon':
            # Scale coordinates to match the thumbnail's downsample factor
            coords = np.array(geom.exterior.coords) / downsample_factor
            patch = MatplotlibPolygon(coords, closed=True, fill=False, edgecolor='lime', linewidth=1.5)
            ax.add_patch(patch)
            
        # Handle MultiPolygons
        elif geom.type == 'MultiPolygon':
            for poly in geom.geoms:
                coords = np.array(poly.exterior.coords) / downsample_factor
                patch = MatplotlibPolygon(coords, closed=True, fill=False, edgecolor='lime', linewidth=1.5)
                ax.add_patch(patch)
                
    ax.axis('off')
    plt.title(f"WSI with GeoJSON Annotations\n{os.path.basename(wsi_path)}")
    plt.tight_layout()
    plt.show()

def plot_wsi_with_mask(wsi_path, mask_path, downsample_factor=32, figsize=(18, 6)):
    """
    Extracts a thumbnail from a WSI and overlays a PNG binary/categorical mask.
    """
    print(f"Loading WSI from {wsi_path}...")
    slide = openslide.OpenSlide(wsi_path)
    
    thumb_w = int(slide.dimensions[0] / downsample_factor)
    thumb_h = int(slide.dimensions[1] / downsample_factor)
    thumbnail = slide.get_thumbnail((thumb_w, thumb_h))
    
    print(f"Loading mask from {mask_path}...")
    # Load mask in grayscale
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    # Resize mask to exactly match the thumbnail
    mask_resized = cv2.resize(mask, (thumb_w, thumb_h), interpolation=cv2.INTER_NEAREST)
    
    # Set up side-by-side plots: Original, Mask, Overlay
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    axes[0].imshow(thumbnail)
    axes[0].set_title("WSI Thumbnail")
    axes[0].axis('off')
    
    axes[1].imshow(mask_resized, cmap='jet')
    axes[1].set_title("Annotation Mask")
    axes[1].axis('off')
    
    # Overlay (thumbnail as base, mask with transparency on top)
    axes[2].imshow(thumbnail)
    axes[2].imshow(mask_resized, cmap='jet', alpha=0.4) # 40% transparency
    axes[2].set_title("Overlay")
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.show()
