"""
test training script for PatchMIL models.

This script demonstrates how to:
1. Load a PatchMIL model
2. Create dataloaders from H5 features
3. Train the model with single-split or k-fold cross-validation
4. Run inference on test data
"""

import os
import torch
from src.builder import create_model
from src.dataloaders import create_dataloader, create_slide_training_dataloaders, list_available_dataloaders
from src.training import train_model
from src.training.trainer import train_kfold_cv
from src.inference.inference import load_checkpoint_and_infer


# ============================================================================
# Configuration
# ============================================================================

# Paths
FEATURES_PATH = '/usr/sci/cedmav/data/ARPA-H/Breast_HnE/BRACS/processing/20x_256px_0px_overlap/features_uni_v2'  # Directory containing BRACS slide .h5 feature files
LABELS_TSV = '/usr/sci/cedmav/data/ARPA-H/Breast_HnE/Code/TRIDENT/dataset/BRACS/bracs_labels.tsv'
OUTPUT_DIR = './results/bracs'

# Model configuration
MODEL_NAME = 'abmil.base.uni_v2.none'  # or 'transmil', 'clam', etc.
NUM_CLASSES = 5  # BRACS has 5 classes: Normal, Benign, Atypia, InSitu, Invasive
ENCODER = 'uni_v2'  # Feature encoder used (affects input dimension)

# Training hyperparameters
BATCH_SIZE = 1  # Recommended for MIL
NUM_WORKERS = 4
NUM_FEATURES = 512  # Max patches per slide (None = use all)
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.0
EPOCHS = 3
EARLY_STOPPING_PATIENCE = 10
DEVICE = 'cuda'  # or 'cpu'
SEED = 42

# K-fold cross-validation
USE_KFOLD = False  # Set to True for k-fold CV
K_FOLDS = 5


# ============================================================================
# test 1: Single-Split Training
# ============================================================================

def test_single_split_training():
    """Train model using predefined train/val/test splits from labels TSV."""

    print("\n" + "="*80)
    print("test 1: Single-Split Training (Using Dataloader Builder)")
    print("="*80 + "\n")

    # Create model
    print("Creating model...")
    model = create_model(
        MODEL_NAME,
        num_classes=NUM_CLASSES
    )

    # Create dataloaders using builder pattern
    print("Creating dataloaders with builder...")
    loaders = create_dataloader(
        'slide.training',
        feats_path=FEATURES_PATH,
        labels_tsv=LABELS_TSV,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        num_features=NUM_FEATURES,
        random_sampling=True,
        seed=SEED
    )

    # Train model
    print("Starting training...")
    results = train_model(
        model=model,
        loaders=loaders,
        out_dir=OUTPUT_DIR,
        num_classes=NUM_CLASSES,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        epochs=EPOCHS,
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
        device=DEVICE,
        seed=SEED
    )

    print("\n" + "="*80)
    print("Training Complete!")
    print("="*80)
    print(f"Best Val Spec@98Sens: {results['best_val_spec_at_98sens']:.4f}")
    print(f"Test Accuracy:        {results['test_acc']:.4f}")
    print(f"Test AUC:             {results['test_auc']:.4f}")
    print(f"Test Spec@98Sens:     {results['test_spec_at_98sens']:.4f}")
    print(f"\nCheckpoints saved to: {OUTPUT_DIR}/checkpoints/")
    print(f"Training stats saved to: {OUTPUT_DIR}/training_stats.csv")

    return results


# ============================================================================
# test 2: K-Fold Cross-Validation Training
# ============================================================================

def test_kfold_training():
    """Train model using k-fold cross-validation."""

    print("\n" + "="*80)
    print(f"test 2: {K_FOLDS}-Fold Cross-Validation Training")
    print("="*80 + "\n")

    # Define model factory function (creates new model for each fold)
    def model_fn():
        return create_model(MODEL_NAME, num_classes=NUM_CLASSES)

    # Run k-fold cross-validation
    fold_results = train_kfold_cv(
        model_fn=model_fn,
        feats_path=FEATURES_PATH,
        labels_tsv=LABELS_TSV,
        out_dir=OUTPUT_DIR,
        num_classes=NUM_CLASSES,
        k_folds=K_FOLDS,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        num_features=NUM_FEATURES,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        epochs=EPOCHS,
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
        device=DEVICE,
        seed=SEED
    )

    print("\n" + "="*80)
    print("K-Fold Cross-Validation Complete!")
    print("="*80)

    # Print fold-specific results
    for result in fold_results:
        print(f"\nFold {result['fold']}:")
        print(f"  Val Spec@98Sens:  {result['best_val_spec_at_98sens']:.4f}")
        print(f"  Test Acc:         {result['test_acc']:.4f}")
        print(f"  Test AUC:         {result['test_auc']:.4f}")
        print(f"  Test Spec@98Sens: {result['test_spec_at_98sens']:.4f}")

    # Print average results
    import numpy as np
    avg_val_spec = np.mean([r['best_val_spec_at_98sens'] for r in fold_results])
    avg_test_acc = np.mean([r['test_acc'] for r in fold_results])
    avg_test_auc = np.mean([r['test_auc'] for r in fold_results])
    avg_test_spec = np.mean([r['test_spec_at_98sens'] for r in fold_results])

    print(f"\nAverage Across {K_FOLDS} Folds:")
    print(f"  Val Spec@98Sens:  {avg_val_spec:.4f}")
    print(f"  Test Acc:         {avg_test_acc:.4f}")
    print(f"  Test AUC:         {avg_test_auc:.4f}")
    print(f"  Test Spec@98Sens: {avg_test_spec:.4f}")

    return fold_results


# ============================================================================
# test 3: Inference with Trained Model
# ============================================================================

def test_inference():
    """Run inference using a trained model checkpoint."""

    print("\n" + "="*80)
    print("test 3: Inference with Trained Model")
    print("="*80 + "\n")

    # Create model
    model = create_model(MODEL_NAME, num_classes=NUM_CLASSES)

    # Create test dataloader using builder
    loaders = create_dataloader(
        'slide.training',
        feats_path=FEATURES_PATH,
        labels_tsv=LABELS_TSV,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        num_features=NUM_FEATURES,
        seed=SEED
    )

    # Path to trained checkpoint
    checkpoint_path = os.path.join(OUTPUT_DIR, 'checkpoints', 'best_model.pt')

    # BRACS class names
    class_names = {
        0: 'Normal',
        1: 'Benign',
        2: 'Atypia',
        3: 'InSitu',
        4: 'Invasive'
    }

    # Run inference
    results = load_checkpoint_and_infer(
        model=model,
        checkpoint_path=checkpoint_path,
        loader=loaders['test'],
        save_predictions_path=os.path.join(OUTPUT_DIR, 'test_predictions.csv'),
        class_names=class_names,
        device=DEVICE,
        return_attention=True
    )

    print("\n" + "="*80)
    print("Inference Complete!")
    print("="*80)
    print(f"Predictions saved to: {OUTPUT_DIR}/test_predictions.csv")

    return results


# ============================================================================
# test 4: Custom Training Loop with Custom Classifier
# ============================================================================

def test_custom_classifier():
    """test of using a custom classifier head."""

    print("\n" + "="*80)
    print("test 4: Custom Classifier Head")
    print("="*80 + "\n")

    # Create model
    model = create_model(MODEL_NAME, num_classes=2)  # Start with 2 classes

    # Replace classifier with custom head
    import torch.nn as nn
    custom_classifier = nn.Sequential(
        nn.Linear(model.model.embed_dim, 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, NUM_CLASSES)
    )

    model.model.classifier = custom_classifier

    print("Created model with custom classifier:")
    print(f"  Input dim: {model.model.embed_dim}")
    print(f"  Hidden dim: 512")
    print(f"  Output classes: {NUM_CLASSES}")

    # Rest of training is the same as test 1 (using builder)
    loaders = create_dataloader(
        'slide.training',
        feats_path=FEATURES_PATH,
        labels_tsv=LABELS_TSV,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        num_features=NUM_FEATURES,
        seed=SEED
    )

    results = train_model(
        model=model,
        loaders=loaders,
        out_dir=os.path.join(OUTPUT_DIR, 'custom_classifier'),
        num_classes=NUM_CLASSES,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        epochs=EPOCHS,
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
        device=DEVICE,
        seed=SEED
    )

    return results


# ============================================================================
# test 5: Dataloader Builder Pattern
# ============================================================================

def test_dataloader_builder():
    """Test the new dataloader builder pattern and demonstrate its features."""

    print("\n" + "="*80)
    print("test 5: Dataloader Builder Pattern")
    print("="*80 + "\n")

    # Show available dataloaders
    print("Available dataloader configurations:")
    print("-" * 40)
    available = list_available_dataloaders()
    for dataloader_type, modes in available.items():
        print(f"\n  {dataloader_type}:")
        for mode in modes:
            print(f"    ✓ {dataloader_type}.{mode}")

    print("\n" + "-"*80)
    print("test 5.1: Basic Builder Usage")
    print("-"*80 + "\n")

    # Create slide training dataloaders using builder
    loaders = create_dataloader(
        'slide.training',
        feats_path=FEATURES_PATH,
        labels_tsv=LABELS_TSV,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        num_features=NUM_FEATURES
    )

    print(f"✓ Created training dataloaders using builder pattern:")
    print(f"  Train: {len(loaders['train'])} batches")
    print(f"  Val:   {len(loaders['val'])} batches")
    print(f"  Test:  {len(loaders['test'])} batches")

    print("\n" + "-"*80)
    print("test 5.2: Config Override")
    print("-"*80 + "\n")

    # Test config override dict
    config_override = {
        'batch_size': 2,
        'num_workers': 8,
        'num_features': 1024,
        'random_sampling': False
    }

    loaders = create_dataloader(
        'slide.training',
        feats_path=FEATURES_PATH,
        labels_tsv=LABELS_TSV,
        config_override=config_override
    )

    print(f"✓ Created dataloaders with config override:")
    print(f"  Config: {config_override}")
    print(f"  Train: {len(loaders['train'])} batches")

    print("\n" + "-"*80)
    print("test 5.3: Inline Parameter Override")
    print("-"*80 + "\n")

    # Test inline parameter override
    loaders = create_dataloader(
        'slide.training',
        feats_path=FEATURES_PATH,
        labels_tsv=LABELS_TSV,
        batch_size=4,
        num_features=256
    )

    print(f"✓ Created dataloaders with inline parameter override:")
    print(f"  batch_size=4, num_features=256")
    print(f"  Train: {len(loaders['train'])} batches")

    print("\n" + "-"*80)
    print("test 5.4: Equivalence Test (Builder vs Direct API)")
    print("-"*80 + "\n")

    # Create using builder
    loaders_builder = create_dataloader(
        'slide.training',
        feats_path=FEATURES_PATH,
        labels_tsv=LABELS_TSV,
        batch_size=1,
        num_workers=4,
        num_features=512,
        seed=42
    )

    # Create using direct API
    loaders_direct = create_slide_training_dataloaders(
        feats_path=FEATURES_PATH,
        labels_tsv=LABELS_TSV,
        batch_size=1,
        num_workers=4,
        num_features=512,
        seed=42
    )

    # Compare
    builder_train_len = len(loaders_builder['train'])
    direct_train_len = len(loaders_direct['train'])
    match = builder_train_len == direct_train_len

    print(f"Builder pattern - Train batches: {builder_train_len}")
    print(f"Direct API      - Train batches: {direct_train_len}")
    print(f"Match: {match} {'✓' if match else '✗'}")

    print("\n" + "="*80)
    print("Dataloader Builder Tests Complete!")
    print("="*80)
    print("\nThe new builder pattern provides:")
    print("  ✓ Consistent interface similar to create_model()")
    print("  ✓ Configuration files for default parameters")
    print("  ✓ Easy override of config values (dict or inline)")
    print("  ✓ Backward compatible with direct API")
    print("  ✓ Extensible for new dataloader types")

    return loaders


# ============================================================================
# test 6: Attention Heatmap Generation and Visualization
# ============================================================================

def test_attention_heatmap():
    """Test attention heatmap generation and visualization using inference results."""

    print("\n" + "="*80)
    print("test 6: Attention Heatmap Generation and Visualization")
    print("="*80 + "\n")

    # Import required modules
    from src.inference.slide_inference import run_slide_inference_pipeline
    from src.inference.visualization.slide_pipeline import run_slide_visualization_pipeline

    # Paths
    processing_dir = '/usr/sci/cedmav/data/ARPA-H/Breast_HnE/BRACS/processing'
    wsi_dir = '/usr/sci/cedmav/data/ARPA-H/Breast_HnE/BRACS/BRACS_WSI'
    checkpoint_path = os.path.join(OUTPUT_DIR, 'checkpoints', 'best_model.pt')
    viz_output_dir = os.path.join(OUTPUT_DIR, 'visualizations')

    # BRACS class names
    class_names = ['Normal', 'Benign', 'Atypia', 'InSitu', 'Invasive']

    # Create model
    print("Creating model...")
    model = create_model(MODEL_NAME, num_classes=NUM_CLASSES)

    # Optional: specify a subset of slides to visualize (None = all slides)
    # For testing, limit to 5 slides
    print("\n" + "-"*80)
    print("Step 0: Selecting subset of slides for testing")
    print("-"*80)

    from src.inference.utils.wsi_utils import get_slide_ids_from_wsi_dir
    all_slide_ids = get_slide_ids_from_wsi_dir(wsi_dir, recursive=True)
    print(f"Found {len(all_slide_ids)} total slides in WSI directory")

    # Limit to first 5 slides for testing
    test_slide_ids = all_slide_ids[:5]
    print(f"Selected {len(test_slide_ids)} slides for testing: {test_slide_ids}")

    print("\n" + "-"*80)
    print("Step 1: Running Slide-Level Inference")
    print("-"*80)

    # Run slide inference with attention collection
    inference_results = run_slide_inference_pipeline(
        model=model,
        checkpoint_path=checkpoint_path,
        processing_dir=processing_dir,
        wsi_dir=wsi_dir,
        save_dir=os.path.join(OUTPUT_DIR, 'inference_output'),
        encoder_name=ENCODER,
        extract_mag=20,
        unit_patch_size=256,
        overlap=0,
        slide_ids=test_slide_ids,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        device=DEVICE,
        class_names=class_names,
        return_attention=True,
    )

    print("\n" + "-"*80)
    print("Step 2: Generating Attention Heatmaps")
    print("-"*80)

    # Verify attention data was collected
    if not inference_results['attention_path']:
        print("ERROR: No attention data was collected during inference!")
        print("Make sure your model supports attention extraction.")
        return None

    # Run visualization pipeline
    run_slide_visualization_pipeline(
        attention_pkl=str(inference_results['attention_path']),
        predictions_tsv=str(inference_results['predictions_path']),
        processing_dir=processing_dir,
        encoder_name=ENCODER,
        wsi_dir=wsi_dir,
        save_dir=viz_output_dir,
        extract_mag=20,
        unit_patch_size=256,
        overlap=0,
        vis_mag=2.5,
        max_dimension=2500,
        cmap='coolwarm',
        slide_ids=test_slide_ids,
    )

    print("\n" + "="*80)
    print("Attention Heatmap Test Complete!")
    print("="*80)
    print(f"\nInference Results:")
    print(f"  Predictions TSV: {inference_results['predictions_path']}")
    print(f"  Attention Data:  {inference_results['attention_path']}")
    print(f"\nVisualizations:")
    print(f"  Heatmaps saved to: {viz_output_dir}")
    print(f"\nSummary:")
    print(f"  Total slides processed: {len(inference_results['predictions'])}")
    print(f"  Prediction accuracy:    {(inference_results['predictions'] == inference_results['labels']).mean():.4f}")

    return inference_results


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="PatchMIL Training tests")
    parser.add_argument(
        "--test",
        type=str,
        choices=['single', 'kfold', 'inference', 'custom', 'builder', 'heatmap'],
        default='single',
        help="Add more tasks as we go!!"
    )
    parser.add_argument("--features_path", type=str, help="Path to features directory")
    parser.add_argument("--output_dir", type=str, help="Output directory")

    args = parser.parse_args()

    # Override paths if provided
    if args.features_path:
        FEATURES_PATH = args.features_path
    if args.output_dir:
        OUTPUT_DIR = args.output_dir

    # Run selected test
    if args.test == 'single':
        test_single_split_training()
    elif args.test == 'kfold':
        test_kfold_training()
    elif args.test == 'inference':
        test_inference()
    elif args.test == 'custom':
        test_custom_classifier()
    elif args.test == 'builder':
        test_dataloader_builder()
    elif args.test == 'heatmap':
        test_attention_heatmap()
