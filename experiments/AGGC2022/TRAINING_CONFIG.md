# AGGC2022 Training Configuration

## Overview

This document describes the training configuration used for the AGGC2022 MIL experiments, following best practices for histopathology classification.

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
- **Type**: Cross-Entropy Loss
- **Class Weighting**: Enabled by default
  - Weights computed as inverse class frequency
  - Formula: `weight[i] = total_samples / (num_classes * class_count[i])`
- **Disable class weights with**: `--no_class_weights`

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

### GPU Configuration
- **Single GPU**: Specify with `--gpu_id 0` (default: GPU 0)
- **Multi-GPU**: Not supported (MIL with batch_size=1 is incompatible with DataParallel)
- **CPU Mode**: Use `--device cpu`

## Usage Examples

### Single-Split Training
```bash
python patchmil.py --mode train \
    --model abmil.base.uni_v2.none \
    --features_path /path/to/features_uni_v2 \
    --labels_tsv /path/to/2mm_labels.tsv \
    --mapping_dir /path/to/patch_2mm_mapping \
    --output_dir ./results/aggc2022_abmil \
    --lr 1e-4 \
    --weight_decay 1e-5 \
    --epochs 20 \
    --min_epochs 10 \
    --early_stopping_patience 5
```

### K-Fold Cross-Validation
```bash
python patchmil.py --mode kfold \
    --model abmil.base.uni_v2.none \
    --features_path /path/to/features_uni_v2 \
    --labels_tsv /path/to/2mm_labels.tsv \
    --mapping_dir /path/to/patch_2mm_mapping \
    --output_dir ./results/aggc2022_abmil_kfold \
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
    --features_path /path/to/features_uni_v2 \
    --labels_tsv /path/to/2mm_labels.tsv \
    --mapping_dir /path/to/patch_2mm_mapping \
    --output_dir ./results/aggc2022_abmil \
    --gpu_id 1
```

### Disable Mixed Precision (if needed)
```bash
python patchmil.py --mode train \
    --model abmil.base.uni_v2.none \
    --features_path /path/to/features_uni_v2 \
    --labels_tsv /path/to/2mm_labels.tsv \
    --mapping_dir /path/to/patch_2mm_mapping \
    --output_dir ./results/aggc2022_abmil \
    --no_mixed_precision
```

### Disable Class Weighting (if needed)
```bash
python patchmil.py --mode train \
    --model abmil.base.uni_v2.none \
    --features_path /path/to/features_uni_v2 \
    --labels_tsv /path/to/2mm_labels.tsv \
    --mapping_dir /path/to/patch_2mm_mapping \
    --output_dir ./results/aggc2022_abmil \
    --no_class_weights
```

## Training Process

### Epoch Loop
1. **Training Phase**:
   - Forward pass with mixed precision (if enabled)
   - Compute class-weighted cross-entropy loss
   - Backward pass with gradient scaling (if mixed precision)
   - AdamW optimizer step
   - Metrics: loss, accuracy, AUC

2. **Validation Phase**:
   - Evaluate on validation set
   - Calculate Spec@98Sens metric
   - Metrics: loss, accuracy, AUC, Spec@98Sens

3. **Scheduler Step**:
   - Cosine annealing learning rate update
   - Learning rate printed each epoch

4. **Early Stopping Check**:
   - Only applied after `min_epochs` epochs
   - Triggered if no improvement in balanced accuracy for `patience` epochs
   - Best model saved based on validation balanced accuracy

5. **Checkpoint Saving**:
   - Every epoch: `epoch_{N}.pt`
   - Best model: `best_model.pt` (based on validation balanced accuracy)

### Final Evaluation
- Load best checkpoint
- Evaluate on test set
- Report comprehensive metrics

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

1. **`src/training/trainer.py`**:
   - Updated `MILTrainer.__init__()`:
     - Changed optimizer from Adam to AdamW
     - Added cosine annealing scheduler
     - Added mixed precision scaler
     - Added class weight computation
     - Updated default hyperparameters
   - Updated `train_one_epoch()`:
     - Added mixed precision training logic
     - Support for both mixed precision and standard training
   - Updated `train()`:
     - Added scheduler step after each epoch
     - Updated early stopping to respect min_epochs
     - Save scheduler state in checkpoints
     - Print current learning rate each epoch

2. **`experiments/AGGC2022/patchmil.py`**:
   - Updated argument parser:
     - Changed default `weight_decay` from 0.0 to 1e-5
     - Changed default `epochs` from 50 to 20
     - Added `--min_epochs` argument (default: 10)
     - Added `--use_mixed_precision` / `--no_mixed_precision` flags
     - Added `--use_class_weights` / `--no_class_weights` flags
   - Updated `train_single_split()` and `train_kfold()`:
     - Pass new parameters to `train_model()`

## Class Weighting Example

For AGGC2022 with class distribution:
- Stroma (1): 1000 samples
- Normal (2): 800 samples
- G3 (3): 500 samples
- G4 (4): 300 samples
- G5 (5): 200 samples

Total: 2800 samples, 5 classes

Weights calculated as:
- weight[0] = 2800 / (5 * 1000) = 0.56
- weight[1] = 2800 / (5 * 800) = 0.70
- weight[2] = 2800 / (5 * 500) = 1.12
- weight[3] = 2800 / (5 * 300) = 1.87
- weight[4] = 2800 / (5 * 200) = 2.80

This ensures the model pays more attention to rare classes (G4, G5).

## Notes

- The dropout rates (0.25 for feedforward, 0.1 for encoder features) are configured in the model architecture, not in the training script
- Mixed precision training is automatically disabled on CPU
- Class weights are computed once at initialization based on the training set
- The cosine scheduler gradually reduces the learning rate from `lr` to 0 over the training period
