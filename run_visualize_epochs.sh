#!/bin/bash

# Configuration
FEATURES_DIR="/local/scratch/nvme/hiddenreps/aggc22_gleason19_gtex_prad/20x_256px_0px_overlap"
LABELS_TSV="/home/toshitjain/PatchMIL-main/labels/aggc22_gleason19_gtex_prad_labels.tsv"
OUTPUT_DIR="/local/scratch/nvme/hiddenreps/aggc22_gleason19_gtex_prad/20x_256px_0px_overlap"

# Loop through epochs 1 to 14
# for i in {1..14}; do
for i in 1 7 14; do
    # Format epoch number with 3 digits (e.g., 001, ..., 014)
    EPOCH_STR=$(printf "%03d" "$i")
    
    FEATURES_PATH="${FEATURES_DIR}/extracted_features_epoch_${EPOCH_STR}.pt"
    OUTPUT_PATH="${OUTPUT_DIR}/kmapper_epoch_${EPOCH_STR}.html"
    
    # Check if feature file exists before running
    if [ -f "$FEATURES_PATH" ]; then
        echo "--------------------------------------------------"
        echo "Processing Epoch ${EPOCH_STR}..."
        echo "  Input:  ${FEATURES_PATH}"
        echo "  Output: ${OUTPUT_PATH}"
        
        python visualize_features.py \
            --features_path "$FEATURES_PATH" \
            --labels_tsv "$LABELS_TSV" \
            --output_path "$OUTPUT_PATH"
    else
        echo "Skipping Epoch ${EPOCH_STR} (File not found: ${FEATURES_PATH})"
    fi
done
