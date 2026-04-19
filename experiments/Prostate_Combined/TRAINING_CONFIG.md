# Prostate Combined Training Configuration

## Overview

This document describes the training configuration used for the Prostate Combined multi-dataset MIL experiments. The Prostate Combined dataset merges labels from four datasets (AGGC2022, GTEx_Prostate, PRAD, and DiagSet) into a unified 4-category classification system.

## Training Configuration

### Optimizer
- **Type**: AdamW
- **Learning Rate**: 1 × 10⁻⁴
- **Weight Decay**: 1 × 10⁻⁵

### Learning Rate Scheduler
- **Type**: Cosine Annealing Scheduler
- **T_max**: Number of epochs
- **eta_min**: 0 (minimum learning rate)

### Mixed Precision Training
- **Enabled by default**: Yes
- **Implementation**: PyTorch native AMP (Automatic Mixed Precision)
- **Benefits**: Faster training, reduced memory usage
- **Disable with**: `--no_mixed_precision`

### Loss Function
- **Type**: Cross-Entropy Loss with Class Weighting
- **Class Weighting**: Enabled by default
  - Weights computed as inverse class frequency
  - Formula: `weight[i] = total_samples / (num_classes * class_count[i])`
  - Handles class imbalance across the 4 unified categories
- **Disable class weights with**: `--no_class_weights`
- **Note**: Balanced accuracy is used as a reporting metric only, not as a loss function

### Training Epochs
- **Maximum Epochs**: 20 (for datasets with validation set)
- **Minimum Epochs**: 10 (before early stopping can trigger)
- **Early Stopping Patience**: 5 epochs
- **Early Stopping Metric**: Validation Balanced Accuracy

### Regularization
- **Weight Decay**: 1 × 10⁻⁵ (L2 regularization via AdamW)
- **Model-level Dropout**:
  - 0.25 at feedforward layers (configured in model)
  - 0.1 on pretrained encoder features (configured in model)

### Data Loading
- **Batch Size**: 1 (recommended for MIL)
- **Random Class-Weighted Sampling**: Enabled via class-weighted loss
- **Workers**: 4
- **Multi-Dataset Support**: Automatically handles features from 4 different datasets
  - AGGC2022: Gleason grading from H&E WSI
  - GTEx_Prostate: Normal prostate tissue
  - PRAD: TCGA prostate adenocarcinoma
  - DiagSet: Prostate features from .npy files

### Unified Label System
- **4-Category Classification**:
  - **0: Non-Cancer** (Normal tissue, stroma, benign)
  - **1: G3** (Gleason pattern 3 or G3-dominant)
  - **2: G4** (Gleason pattern 4 or G4-dominant)
  - **3: G5** (Gleason pattern 5 or G5-dominant)

### Evaluation Metrics
- **Standard Metrics**: Accuracy, AUC, Loss, Confusion Matrix
- **Balanced Accuracy**: Macro-averaged recall across all classes (handles class imbalance)
- **Stratified Metrics**: Performance broken down by:
  - Per-dataset accuracy (AGGC2022, GTEx_Prostate, PRAD, DiagSet)
  - Per-dataset balanced accuracy
  - Per-class accuracy (for each of the 4 categories)
  - Per-dataset per-class accuracy (dataset × class breakdown)
- **Specificity at 98% Sensitivity**: Reported for reference
- **Validation Balanced Accuracy**: Used for early stopping and model selection

### GPU Configuration
- **Single GPU**: Specify with `--gpu_id 0` (default: GPU 0)
- **Multi-GPU**: Not supported (MIL with batch_size=1 is incompatible with DataParallel)
- **CPU Mode**: Use `--device cpu`

## Label Generation

### Step 1: Generate Combined Labels

First, generate combined labels from the four individual datasets:

```bash
cd /sci-it/projects/cedmav/data/ARPA-H/Breast_HnE/PatchMIL/src/dataloaders/datasets/Prostate_Combined

# Generate combined slide labels
python prostate_combined_main.py \
    --aggc2022_labels /path/to/aggc2022/slide_labels.tsv \
    --gtex_labels /path/to/gtex/slide_labels.tsv \
    --prad_labels /path/to/prad/slide_labels.tsv \
    --diagset_labels /path/to/diagset/category_labels.tsv \
    --output_dir ./labels/Prostate_Combined \
    --generate_slide_labels

# Generate combined patch labels with benign class balancing
python prostate_combined_main.py \
    --aggc2022_labels /path/to/aggc2022/patch_2mm_labels.tsv \
    --gtex_labels /path/to/gtex/patch_2mm_labels.tsv \
    --prad_labels /path/to/prad/patch_2mm_labels.tsv \
    --diagset_labels /path/to/diagset/category_labels.tsv \
    --output_dir ./labels/Prostate_Combined \
    --generate_patch_labels \
    --balance_benign \
    --max_benign_ratio 0.5
```

**Important Notes on Label Generation**:
- The `Prostate_Combined_Labels` class implements three abstract methods (`create_slide_labels`, `create_patch_2mm_labels`, `create_mlp_labels`) as stub methods that raise `NotImplementedError`
- Use `create_combined_slide_labels()` and `create_combined_patch_labels()` instead via the main script
- The `--balance_benign` flag caps benign (Non-Cancer) class at 50% of total samples to handle class imbalance

## Usage Examples

### Single-Split Training (Multi-Dataset)
```bash
python patchmil.py --mode train \
    --model abmil.base.uni_v2.none \
    --labels_tsv /path/to/combined_patch_labels.tsv \
    --aggc2022_features_path /path/to/aggc2022/features \
    --aggc2022_mapping_dir /path/to/aggc2022/patch_2mm_mapping \
    --gtex_features_path /path/to/gtex/features \
    --gtex_mapping_dir /path/to/gtex/patch_2mm_mapping \
    --prad_features_path /path/to/prad/features \
    --prad_mapping_dir /path/to/prad/patch_2mm_mapping \
    --diagset_features_path /path/to/diagset/features \
    --output_dir ./results/prostate_combined_abmil \
    --lr 1e-4 \
    --weight_decay 1e-5 \
    --epochs 20 \
    --min_epochs 10 \
    --early_stopping_patience 5
```

### K-Fold Cross-Validation (Multi-Dataset)
```bash
python patchmil.py --mode kfold \
    --model abmil.base.uni_v2.none \
    --labels_tsv /path/to/combined_patch_labels.tsv \
    --aggc2022_features_path /path/to/aggc2022/features \
    --aggc2022_mapping_dir /path/to/aggc2022/patch_2mm_mapping \
    --gtex_features_path /path/to/gtex/features \
    --gtex_mapping_dir /path/to/gtex/patch_2mm_mapping \
    --prad_features_path /path/to/prad/features \
    --prad_mapping_dir /path/to/prad/patch_2mm_mapping \
    --diagset_features_path /path/to/diagset/features \
    --output_dir ./results/prostate_combined_abmil_kfold \
    --k_folds 5 \
    --lr 1e-4 \
    --weight_decay 1e-5 \
    --epochs 20 \
    --min_epochs 10 \
    --early_stopping_patience 5
```

### Specify GPU (e.g., GPU 1)
```bash
python patchmil.py --mode train \
    --model abmil.base.uni_v2.none \
    --labels_tsv /path/to/combined_patch_labels.tsv \
    --aggc2022_features_path /path/to/aggc2022/features \
    --aggc2022_mapping_dir /path/to/aggc2022/patch_2mm_mapping \
    --gtex_features_path /path/to/gtex/features \
    --gtex_mapping_dir /path/to/gtex/patch_2mm_mapping \
    --prad_features_path /path/to/prad/features \
    --prad_mapping_dir /path/to/prad/patch_2mm_mapping \
    --diagset_features_path /path/to/diagset/features \
    --output_dir ./results/prostate_combined_abmil \
    --gpu_id 1
```

## Training Process

### Epoch Loop
1. **Training Phase**:
   - Forward pass with mixed precision (if enabled)
   - Compute class-weighted cross-entropy loss
   - Backward pass with gradient scaling (if mixed precision)
   - AdamW optimizer step
   - Capture metadata (dataset names) for each batch
   - **Standard Metrics**: loss, accuracy, AUC
   - **Balanced Accuracy**: Macro-averaged recall across 4 classes
   - **Stratified Metrics**:
     - Per-dataset accuracy (AGGC2022, GTEx_Prostate, PRAD, DiagSet)
     - Per-dataset balanced accuracy
     - Per-class accuracy (Non-Cancer, G3, G4, G5)
     - Per-dataset per-class accuracy breakdown

2. **Validation Phase**:
   - Evaluate on validation set
   - Calculate Spec@98Sens metric
   - Same stratified metrics as training phase
   - **Metrics**: loss, accuracy, AUC, Spec@98Sens, balanced accuracy, stratified breakdowns

3. **Console Output Each Epoch**:
   ```
   Epoch 1/20
   Train Loss: 1.234, Acc: 0.567, AUC: 0.789
   Train Balanced Acc: 0.5234, Val Balanced Acc: 0.5678

   Train Per-Dataset Balanced Accuracy:
   --------------------------------------------------
     AGGC2022             0.5891
     DiagSet              0.4823
     GTEx_Prostate        0.7234
     PRAD                 0.5987

   [Additional stratified metrics printed...]
   ```

4. **Scheduler Step**:
   - Cosine annealing learning rate update
   - Learning rate printed each epoch

5. **Early Stopping Check**:
   - Only applied after `min_epochs` epochs
   - Triggered if no improvement in balanced accuracy for `patience` epochs
   - Best model saved based on validation balanced accuracy

6. **Checkpoint Saving**:
   - Every epoch: `epoch_{N}.pt`
   - Best model: `best_model.pt` (based on validation balanced accuracy)

### Final Evaluation
- Load best checkpoint
- Evaluate on test set
- Report comprehensive metrics including:
  - Overall test accuracy, AUC, balanced accuracy
  - Per-dataset test balanced accuracy
  - Full stratified breakdown (per-dataset, per-class, per-dataset-per-class)

## Output Files

### Single-Split Training
```
output_dir/
├── config.txt                 # Configuration parameters
├── training_stats.csv         # Per-epoch training statistics
└── checkpoints/
    ├── best_model.pt          # Best model (Balanced Accuracy)
    ├── epoch_001.pt
    ├── epoch_002.pt
    └── ...
```

### K-Fold Cross-Validation
```
output_dir/
├── config.txt                 # Configuration parameters
├── kfold_results.csv          # Per-fold results
├── kfold_summary.txt          # Aggregate statistics
├── fold_0/
│   ├── training_stats.csv
│   └── checkpoints/
│       └── best_model.pt
├── fold_1/
│   └── ...
└── ...
```

## Implementation Details

### Modified Files

1. **`src/training/metrics.py`**:
   - Added `calculate_balanced_accuracy()`: Computes macro-averaged recall
   - Added `calculate_stratified_balanced_accuracy()`: Per-dataset balanced accuracy
   - Added `calculate_stratified_accuracy()`: Per-dataset or per-class accuracy
   - Added `calculate_per_dataset_per_class_accuracy()`: Nested breakdown
   - Added `print_stratified_metrics()`: Pretty-print utility for stratified results

2. **`src/training/trainer.py`**:
   - Updated `MILTrainer.__init__()`:
     - Changed optimizer from Adam to AdamW
     - Added cosine annealing scheduler
     - Added mixed precision scaler
     - Added class weight computation
     - Added `self.class_names` mapping for pretty printing
     - Updated default hyperparameters
   - Updated `train_one_epoch()`:
     - Changed `_` to `metadata_list` to capture batch metadata
     - Accumulate `all_datasets` list for stratified metrics
     - Calculate balanced accuracy and all stratified metrics
     - Return 8 values instead of 3 (added balanced_acc, per_dataset_acc, per_dataset_bal_acc, per_class_acc, per_dataset_per_class)
   - Updated `eval_one_epoch()`:
     - Same metadata capture and stratified metrics calculation
     - Return 10 values when `return_predictions=True` (added 6 new metrics)
     - Return 8 values when `return_predictions=False`
   - Updated `train()`:
     - Unpack 8 values from `train_one_epoch()` and `eval_one_epoch()`
     - Print balanced accuracy each epoch
     - Print per-dataset balanced accuracy
     - Call `print_stratified_metrics()` for full breakdown
     - Same updates for test evaluation
     - Added scheduler step after each epoch
     - Updated early stopping to respect min_epochs
     - Save scheduler state in checkpoints

3. **`src/dataloaders/datasets/Prostate_Combined/prostate_combined_labels.py`**:
   - Implements `Prostate_Combined_Labels` class inheriting from `Labels`
   - Added stub implementations of abstract methods:
     - `create_slide_labels()`: Raises `NotImplementedError` with helpful message
     - `create_patch_2mm_labels()`: Raises `NotImplementedError` with helpful message
     - `create_mlp_labels()`: Raises `NotImplementedError` with helpful message
   - Implements actual functionality via:
     - `create_combined_slide_labels()`: Combines slide labels from 4 datasets
     - `create_combined_patch_labels()`: Combines patch labels with optional benign balancing
   - Helper methods:
     - `_balance_benign_class()`: Stratified sampling to cap benign class
     - `_print_patch_statistics()`: Detailed statistics output

4. **`src/dataloaders/datasets/Prostate_Combined/prostate_combined_main.py`**:
   - Command-line interface for label generation
   - Supports separate slide/patch label paths or unified paths
   - Calls `create_combined_slide_labels()` and `create_combined_patch_labels()`
   - Options for benign class balancing

5. **`experiments/Prostate_Combined/patchmil.py`**:
   - Multi-dataset training script
   - Updated argument parser:
     - Separate feature paths for each dataset (AGGC2022, GTEx, PRAD, DiagSet)
     - Separate mapping directories for each dataset
     - Changed default `weight_decay` from 0.0 to 1e-5
     - Changed default `epochs` from 50 to 20
     - Added `--min_epochs` argument (default: 10)
     - Added `--use_mixed_precision` / `--no_mixed_precision` flags
     - Added `--use_class_weights` / `--no_class_weights` flags
   - Updated dataset creation:
     - Constructs `dataset_feats_paths` and `dataset_mapping_dirs` dictionaries
     - Passes to `PatchMILTrainingDataset` for multi-dataset support
   - Updated `train_single_split()` and `train_kfold()`:
     - Pass new parameters to `train_model()`
     - Handle stratified metrics in results

## Class Weighting Example

For Prostate Combined with unified 4-category distribution:
- Non-Cancer (0): 5000 samples (from GTEx, benign samples)
- G3 (1): 2000 samples
- G4 (2): 1500 samples
- G5 (3): 500 samples

Total: 9000 samples, 4 classes

Weights calculated as:
- weight[0] = 9000 / (4 * 5000) = 0.45
- weight[1] = 9000 / (4 * 2000) = 1.13
- weight[2] = 9000 / (4 * 1500) = 1.50
- weight[3] = 9000 / (4 * 500) = 4.50

This ensures the model pays more attention to rare classes (G5, G4).

**Note**: If using `--balance_benign` with `--max_benign_ratio 0.5` during label generation, the Non-Cancer class will be downsampled to approximately match the cancer classes, reducing the class imbalance before training.

## Notes

- The dropout rates (0.25 for feedforward, 0.1 for encoder features) are configured in the model architecture, not in the training script
- Mixed precision training is automatically disabled on CPU
- Class weights are computed once at initialization based on the training set
- The cosine scheduler gradually reduces the learning rate from `lr` to 0 over the training period
- **Balanced Accuracy vs Standard Accuracy**:
  - Standard accuracy can be misleading with class imbalance (e.g., 90% Non-Cancer samples → 90% accuracy by always predicting Non-Cancer)
  - Balanced accuracy gives equal weight to each class (macro-averaged recall)
  - A model with 90% standard accuracy might have only 25% balanced accuracy if it ignores minority classes
- **Stratified Metrics Benefits**:
  - Identify which datasets the model performs poorly on (e.g., DiagSet vs AGGC2022)
  - Identify which cancer grades are hardest to classify (e.g., G3 vs G4 distinction)
  - Debug cross-dataset generalization issues
- **Multi-Dataset Architecture**:
  - Each dataset can have different feature files and mapping directories
  - Features are loaded dynamically based on the `dataset` field in the labels TSV
  - All datasets must use the same unified 4-category label system (0-3)
- **Abstract Method Implementation**:
  - The `Prostate_Combined_Labels` class inherits from `Labels` abstract base class
  - Standard methods (`create_slide_labels`, `create_patch_2mm_labels`, `create_mlp_labels`) are implemented as stubs that raise `NotImplementedError`
  - This is intentional design - the class is meant to combine existing labels, not generate new ones from raw data
  - Use `create_combined_slide_labels()` and `create_combined_patch_labels()` instead
