"""
Dataloader builder for creating dataloaders with configuration files.

This module provides a unified interface for creating dataloaders for training
and inference, similar to the model builder pattern.
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, Union
from torch.utils.data import DataLoader
from loguru import logger

from src.builders.DataloaderConfig import DataloaderConfig
from src._global_mappings import REPO_PATH


# Path to dataloader configs
DATALOADER_CONFIG_PATH = os.path.join(REPO_PATH, 'dataloader_configs')


def create_dataloader(
    dataloader_name: str,
    feats_path: Optional[str] = None,
    labels_tsv: Optional[str] = None,
    processing_dir: Optional[str] = None,
    encoder_name: Optional[str] = None,
    slide_list: Optional[Union[list, str]] = None,
    patches_2mm_labels_tsv: Optional[str] = None,
    config_override: Optional[Dict[str, Any]] = None,
    **kwargs
) -> Union[Dict[str, DataLoader], DataLoader]:
    """
    Create dataloader(s) based on a configuration name.

    This is the main entry point for creating dataloaders, similar to create_model().

    Args:
        dataloader_name (str): Name in format 'dataloader_type.mode' (e.g., 'slide.training', 'patch_2mm.inference')
        feats_path (str, optional): Path to features directory (for slide dataloaders)
        labels_tsv (str, optional): Path to labels TSV file (for slide training)
        processing_dir (str, optional): Processing directory (for patch_2mm dataloaders)
        encoder_name (str, optional): Encoder name (for patch_2mm dataloaders)
        slide_list (list or str, optional): List of slide IDs or path to TSV file with slide_id column (for inference)
        patches_2mm_labels_tsv (str, optional): Path to 2mm patches labels TSV (for patch_2mm training)
        config_override (Dict[str, Any], optional): Override config values
        **kwargs: Additional arguments to override config values

    Returns:
        For training mode: Dict[str, DataLoader] with keys 'train', 'val', 'test'
        For inference mode: DataLoader

    Examples:
        >>> # Training dataloader
        >>> loaders = create_dataloader(
        ...     'slide.training',
        ...     feats_path='./features',
        ...     labels_tsv='./labels.tsv'
        ... )
        >>> train_loader = loaders['train']

        >>> # Inference dataloader with slide list
        >>> loader = create_dataloader(
        ...     'patch_2mm.inference',
        ...     processing_dir='./processing',
        ...     encoder_name='uni_v2',
        ...     slide_list=['BRACS_001', 'BRACS_002']
        ... )

        >>> # Inference dataloader with TSV file
        >>> loader = create_dataloader(
        ...     'patch_2mm.inference',
        ...     processing_dir='./processing',
        ...     encoder_name='uni_v2',
        ...     slide_list='./slides_for_inference.tsv'
        ... )

        >>> # 2mm patch training dataloader
        >>> loaders = create_dataloader(
        ...     'patch_2mm.training',
        ...     processing_dir='./processing',
        ...     encoder_name='uni_v2',
        ...     patches_2mm_labels_tsv='./patches_2mm_labels.tsv'
        ... )

        >>> # Slide inference dataloader
        >>> loader = create_dataloader(
        ...     'slide.inference',
        ...     feats_path='./features',
        ...     slide_list=['slide_001', 'slide_002']
        ... )

        >>> # Override config
        >>> loaders = create_dataloader(
        ...     'slide.training',
        ...     feats_path='./features',
        ...     labels_tsv='./labels.tsv',
        ...     config_override={'batch_size': 2, 'num_workers': 8}
        ... )
    """
    # Parse dataloader name
    dl_config = DataloaderConfig.from_string(dataloader_name)

    # Load base configuration
    config = _load_dataloader_config(dl_config.dataloader_type, dl_config.mode)

    # Apply overrides
    if config_override:
        config.update(config_override)
    config.update(kwargs)

    # Build dataloader based on type and mode
    logger.info(f"Creating dataloader: {dl_config.to_string()}")

    if dl_config.dataloader_type == 'slide' and dl_config.mode == 'training':
        return _build_slide_training_dataloader(
            feats_path=feats_path,
            labels_tsv=labels_tsv,
            config=config
        )
    elif dl_config.dataloader_type == 'slide' and dl_config.mode == 'inference':
        return _build_slide_inference_dataloader(
            feats_path=feats_path,
            slide_list=slide_list,
            config=config
        )
    elif dl_config.dataloader_type == 'patch_2mm' and dl_config.mode == 'training':
        return _build_patchmil_training_dataloader(
            processing_dir=processing_dir,
            encoder_name=encoder_name,
            patches_2mm_labels_tsv=patches_2mm_labels_tsv,
            config=config
        )
    elif dl_config.dataloader_type == 'patch_2mm' and dl_config.mode == 'inference':
        return _build_patchmil_inference_dataloader(
            processing_dir=processing_dir,
            encoder_name=encoder_name,
            slide_list=slide_list,
            config=config
        )
    else:
        raise NotImplementedError(
            f"Dataloader type '{dl_config.dataloader_type}' with mode '{dl_config.mode}' "
            f"is not yet implemented. Available combinations: "
            f"'slide.training', 'slide.inference', 'patch_2mm.training', 'patch_2mm.inference'"
        )


def _load_dataloader_config(dataloader_type: str, mode: str) -> Dict[str, Any]:
    """
    Load the configuration dictionary for a given dataloader type and mode.

    Args:
        dataloader_type (str): The dataloader type (e.g., 'slide', 'patch_2mm')
        mode (str): The mode (e.g., 'training', 'inference')

    Returns:
        Dict[str, Any]: The configuration dictionary loaded from the YAML file

    Raises:
        FileNotFoundError: If the config file doesn't exist
    """
    config_path = os.path.join(
        DATALOADER_CONFIG_PATH,
        dataloader_type,
        f'{mode}.yaml'
    )

    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Dataloader config not found at: {config_path}\n"
            f"Expected format: dataloader_configs/{dataloader_type}/{mode}.yaml"
        )

    with open(config_path, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    logger.debug(f"Loaded dataloader config from: {config_path}")
    return config


def _build_slide_training_dataloader(
    feats_path: str,
    labels_tsv: str,
    config: Dict[str, Any]
) -> Dict[str, DataLoader]:
    """
    Build slide-level training dataloaders.

    Args:
        feats_path (str): Path to features directory
        labels_tsv (str): Path to labels TSV file
        config (Dict[str, Any]): Configuration dictionary

    Returns:
        Dict[str, DataLoader]: Dictionary with 'train', 'val', 'test' dataloaders
    """
    from src.dataloaders.slide_dataloader import create_slide_training_dataloaders

    if not feats_path:
        raise ValueError("feats_path is required for slide training dataloader")
    if not labels_tsv:
        raise ValueError("labels_tsv is required for slide training dataloader")

    logger.info(
        f"Building slide training dataloader: "
        f"feats_path={feats_path}, labels_tsv={labels_tsv}"
    )

    return create_slide_training_dataloaders(
        feats_path=feats_path,
        labels_tsv=labels_tsv,
        batch_size=config.get('batch_size', 1),
        num_workers=config.get('num_workers', 4),
        num_features=config.get('num_features', None),
        random_sampling=config.get('random_sampling', True),
        seed=config.get('seed', 42)
    )


def _build_patchmil_inference_dataloader(
    processing_dir: str,
    encoder_name: str,
    slide_list: Optional[Union[list, str]],
    config: Dict[str, Any]
) -> DataLoader:
    """
    Build patch-level MIL inference dataloader (supports any patch size, not just 2mm).

    Args:
        processing_dir (str): Processing directory
        encoder_name (str): Encoder name
        slide_list (list or str, optional): List of slide IDs or path to TSV with slide_id column (None = all slides)
        config (Dict[str, Any]): Configuration dictionary

    Returns:
        DataLoader: Inference dataloader for patches
    """
    import pandas as pd
    from pathlib import Path
    from src.dataloaders.utils.patch_utils import generate_patch_inference_h5, get_features_path
    from src.dataloaders.patch_dataloader import create_patchmil_inference_dataloader

    if not processing_dir:
        raise ValueError("processing_dir is required for patch_2mm inference dataloader")
    if not encoder_name:
        raise ValueError("encoder_name is required for patch_2mm inference dataloader")

    # Get patch size from config (default to 4096 for backwards compatibility with 2mm @ 20x)
    patch_size = config.get('patch_2mm_size', 4096)  # Keep legacy param name for compatibility
    extract_mag = config.get('extract_mag', 20)
    unit_patch_size = config.get('unit_patch_size', 256)
    overlap = config.get('overlap', 0)

    # Parse slide_list - can be a list or path to TSV file
    slides = None
    if slide_list is not None:
        if isinstance(slide_list, str):
            # Assume it's a path to TSV file
            logger.info(f"Loading slide list from: {slide_list}")
            df = pd.read_csv(slide_list, sep='\t')
            if 'slide_id' not in df.columns:
                raise ValueError(f"TSV file must contain 'slide_id' column, found: {df.columns.tolist()}")
            slides = df['slide_id'].tolist()
        elif isinstance(slide_list, list):
            slides = slide_list
        else:
            raise ValueError(f"slide_list must be a list or path to TSV file, got {type(slide_list)}")

    # Get features path
    feats_path = get_features_path(
        processing_dir=processing_dir,
        encoder_name=encoder_name,
        extract_mag=extract_mag,
        unit_patch_size=unit_patch_size,
        overlap=overlap,
    )

    # Generate patch mapping H5 files (one per slide)
    processing_path = Path(processing_dir)
    patch_config = f"{extract_mag}x_{unit_patch_size}px_{overlap}px_overlap"
    mapping_dir = processing_path / patch_config / f"patch_mapping_{encoder_name}"

    logger.info(
        f"Building patch inference dataloader: "
        f"processing_dir={processing_dir}, encoder={encoder_name}, "
        f"patch_size={patch_size}px, slides={len(slides) if slides else 'all'}"
    )

    # Generate mapping if it doesn't exist
    if not mapping_dir.exists():
        logger.info(f"Generating patch mapping H5 files at {mapping_dir}")
        generate_patch_inference_h5(
            feats_path=str(feats_path),
            save_dir=str(mapping_dir),
            patch_size=patch_size,
            extract_mag=extract_mag,
            unit_patch_size=unit_patch_size,
            overlap=overlap,
            slide_ids=slides,
            verbose=True,
        )

    # Create DataFrame for inference
    # If slide_list provided, use those slides; otherwise use all slides in mapping
    if slides:
        df = pd.DataFrame({'slide_id': slides})
    else:
        # Get all slides from mapping directory
        mapping_files = list(Path(mapping_dir).glob("*.h5"))
        slide_ids = [f.stem for f in mapping_files]
        df = pd.DataFrame({'slide_id': slide_ids})

    return create_patchmil_inference_dataloader(
        feats_path=str(feats_path),
        df=df,
        batch_size=config.get('batch_size', 8),
        num_workers=config.get('num_workers', 4),
        patch_mapping_dir=str(mapping_dir),
        cache_h5=True,
    )


def list_available_dataloaders() -> Dict[str, list]:
    """
    List all available dataloader configurations.

    Returns:
        Dict[str, list]: Dictionary mapping dataloader types to available modes

    Example:
        >>> configs = list_available_dataloaders()
        >>> print(configs)
        {'slide': ['training'], 'patch_2mm': ['inference']}
    """
    available = {}

    if not os.path.exists(DATALOADER_CONFIG_PATH):
        logger.warning(f"Dataloader config path not found: {DATALOADER_CONFIG_PATH}")
        return available

    for dataloader_type in os.listdir(DATALOADER_CONFIG_PATH):
        type_path = os.path.join(DATALOADER_CONFIG_PATH, dataloader_type)
        if os.path.isdir(type_path):
            modes = []
            for config_file in os.listdir(type_path):
                if config_file.endswith('.yaml'):
                    mode = config_file.replace('.yaml', '')
                    modes.append(mode)
            if modes:
                available[dataloader_type] = sorted(modes)

    return available


def _build_slide_inference_dataloader(
    feats_path: str,
    slide_list: Optional[Union[list, str]],
    config: Dict[str, Any]
) -> DataLoader:
    """
    Build slide-level inference dataloader.

    Args:
        feats_path (str): Path to features directory
        slide_list (list or str, optional): List of slide IDs or path to TSV with slide_id column (None = all slides)
        config (Dict[str, Any]): Configuration dictionary

    Returns:
        DataLoader: Inference dataloader for slides
    """
    import pandas as pd
    from src.dataloaders.slide_dataloader import create_slide_inference_dataloader

    if not feats_path:
        raise ValueError("feats_path is required for slide inference dataloader")

    # Parse slide_list - can be a list or path to TSV file
    slides = None
    if slide_list is not None:
        if isinstance(slide_list, str):
            # Assume it's a path to TSV file
            logger.info(f"Loading slide list from: {slide_list}")
            df = pd.read_csv(slide_list, sep='\t')
            if 'slide_id' not in df.columns:
                raise ValueError(f"TSV file must contain 'slide_id' column, found: {df.columns.tolist()}")
            slides = df['slide_id'].tolist()
        elif isinstance(slide_list, list):
            slides = slide_list
        else:
            raise ValueError(f"slide_list must be a list or path to TSV file, got {type(slide_list)}")

    logger.info(
        f"Building slide inference dataloader: "
        f"feats_path={feats_path}, slides={len(slides) if slides else 'all'}"
    )

    return create_slide_inference_dataloader(
        feats_path=feats_path,
        slide_list=slides,
        batch_size=config.get('batch_size', 1),
        num_workers=config.get('num_workers', 4),
        num_features=config.get('num_features', None),
        cache_h5=config.get('cache_h5', True),
    )


def _build_patchmil_training_dataloader(
    processing_dir: str,
    encoder_name: str,
    patches_2mm_labels_tsv: str,
    config: Dict[str, Any]
) -> Dict[str, DataLoader]:
    """
    Build patch-level MIL training dataloaders (supports any patch size, not just 2mm).

    Args:
        processing_dir (str): Processing directory
        encoder_name (str): Encoder name
        patches_2mm_labels_tsv (str): Path to patches labels TSV (supports 'h5_idx', 'patch_idx', and 'patch_2mm_idx' columns)
        config (Dict[str, Any]): Configuration dictionary

    Returns:
        Dict[str, DataLoader]: Dictionary with 'train', 'val', 'test' dataloaders
    """
    from pathlib import Path
    from src.dataloaders.utils.patch_utils import generate_patch_inference_h5, get_features_path
    from src.dataloaders.patch_dataloader import create_patchmil_training_dataloaders

    if not processing_dir:
        raise ValueError("processing_dir is required for patch_2mm training dataloader")
    if not encoder_name:
        raise ValueError("encoder_name is required for patch_2mm training dataloader")
    if not patches_2mm_labels_tsv:
        raise ValueError("patches_2mm_labels_tsv is required for patch_2mm training dataloader")

    # Get patch size from config (default to 4096 for backwards compatibility with 2mm @ 20x)
    patch_size = config.get('patch_2mm_size', 4096)  # Keep legacy param name for compatibility
    extract_mag = config.get('extract_mag', 20)
    unit_patch_size = config.get('unit_patch_size', 256)
    overlap = config.get('overlap', 0)

    # Get features path
    feats_path = get_features_path(
        processing_dir=processing_dir,
        encoder_name=encoder_name,
        extract_mag=extract_mag,
        unit_patch_size=unit_patch_size,
        overlap=overlap,
    )

    # Generate patch mapping H5 files (one per slide)
    processing_path = Path(processing_dir)
    patch_config = f"{extract_mag}x_{unit_patch_size}px_{overlap}px_overlap"
    mapping_dir = processing_path / patch_config / f"patch_mapping_{encoder_name}"

    logger.info(
        f"Building patch training dataloader: "
        f"processing_dir={processing_dir}, encoder={encoder_name}, "
        f"patch_size={patch_size}px, labels_tsv={patches_2mm_labels_tsv}"
    )

    # Generate mapping if it doesn't exist
    if not mapping_dir.exists():
        logger.info(f"Generating patch mapping H5 files at {mapping_dir}")
        generate_patch_inference_h5(
            feats_path=str(feats_path),
            save_dir=str(mapping_dir),
            patch_size=patch_size,
            extract_mag=extract_mag,
            unit_patch_size=unit_patch_size,
            overlap=overlap,
            slide_ids=None,  # Generate for all slides
            verbose=True,
        )

    return create_patchmil_training_dataloaders(
        feats_path=str(feats_path),
        labels_tsv=patches_2mm_labels_tsv,
        batch_size=config.get('batch_size', 1),
        num_workers=config.get('num_workers', 4),
        patch_mapping_dir=str(mapping_dir),
        seed=config.get('seed', 42),
    )
