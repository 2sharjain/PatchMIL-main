#!/bin/bash

# Configuration
CHECKPOINT_DIR="/home/toshitjain/MIL-Lab/mymodels/checkpoints"
FEATURES_DIRS=(
    "/sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/AGGC22_new/20x_256px_0px_overlap/features_uni_v2"
    "/sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/GTEx_Prostate/20x_256px_0px_overlap/features_uni_v2"
    "/sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/Gleason2019/20x_256px_0px_overlap/features_uni_v2"
    "/sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/TCGA-PRAD/20x_256px_0px_overlap/features_uni_v2"
)
OUTPUT_BASE_DIR="/local/scratch/nvme/hiddenreps/aggc22_gleason19_gtex_prad/20x_256px_0px_overlap"
IN_DIM=1536
NUM_CLASSES=2

# Ensure output directory exists
mkdir -p "$OUTPUT_BASE_DIR"

# Loop through potential epochs (0 to 14 covers typical ranges like 0-13 or 1-14)
# Adjust the range {0..14} if you have more epochs.
for i in {0..14}; do
# for i in 1 7 14; do
    # Format epoch number with 3 digits (e.g., 000, 001, ..., 014)
    EPOCH_STR=$(printf "%03d" "$i")
    WEIGHTS_PATH="${CHECKPOINT_DIR}/epoch_${EPOCH_STR}.pt"
    
    # Check if checkpoint exists before running
    if [ -f "$WEIGHTS_PATH" ]; then
        OUTPUT_PATH="${OUTPUT_BASE_DIR}/extracted_features_epoch_${EPOCH_STR}.pt"
        
        echo "--------------------------------------------------"
        echo "Processing Epoch ${EPOCH_STR}..."
        echo "  Weights: ${WEIGHTS_PATH}"
        echo "  Output:  ${OUTPUT_PATH}"
        
        python extract_features.py \
            --weights_path "$WEIGHTS_PATH" \
            --features_dirs "${FEATURES_DIRS[@]}" \
            --output_path "$OUTPUT_PATH" \
            --in_dim "$IN_DIM" \
            --num_classes "$NUM_CLASSES"
            
    else
        echo "Skipping Epoch ${EPOCH_STR} (Checkpoint not found)"
    fi
done
