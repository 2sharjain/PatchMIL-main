### Step 1: feature extraction
**This is done using attention aggregator, can use a different aggregator**
```
python extract_features.py \
    --weights_path /home/toshitjain/MIL-Lab/mymodels/checkpoints/epoch_014.pt \
    --features_dir  /sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/AGGC22_new/10x_256px_0px_overlap/features_uni_v2 \
    --output_path /local/scratch/nvme/hiddenreps/AGGC22_new/10x_256px_0px_overlap/extracted_features.pt \
    --in_dim 1536 \
    --num_classes 2

```

For bulk generation: `./extract_features.sh`

### Step 2: Generate Mapper
```
python visualize_features.py \
    --features_path /local/scratch/nvme/hiddenreps/AGGC22_new/10x_256px_0px_overlap/extracted_features_epoch_014.pt \
    --labels_tsv /sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/AGGC22_new/ann_labels_binary.tsv \
    --output_path /local/scratch/nvme/hiddenreps/AGGC22_new/10x_256px_0px_overlap/kmapper_epoch_014.html
```

Bulk generation for all epochs: `./run_visualize_epoch.sh`

### Step 3: Get Metrics:

Mapper with colormap from two epochs

```
python visualize_movement.py \
    --features_a /local/scratch/nvme/hiddenreps/AGGC22_new/10x_256px_0px_overlap/extracted_features_epoch_001.pt \
    --features_b /local/scratch/nvme/hiddenreps/AGGC22_new/10x_256px_0px_overlap/extracted_features_epoch_014.pt \
    --labels_tsv /sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/AGGC22_new/ann_labels_binary.tsv \
    --output_path /local/scratch/nvme/hiddenreps/AGGC22_new/10x_256px_0px_overlap/movement_epoch_1_to_14.html \
    --n_clusters 8
```

```
python calculate_movement_scores.py \
    --features_dir /local/scratch/nvme/hiddenreps/aggc22_gleason19_gtex_prad/20x_256px_0px_overlap \
    --labels_tsv /home/toshitjain/PatchMIL-main/labels/aggc22_gleason19_gtex_prad_labels.tsv \
    --output_csv /local/scratch/nvme/hiddenreps/aggc22_gleason19_gtex_prad/20x_256px_0px_overlap/movement_scores.csv
```
```
python /home/toshitjain/PatchMIL-main/plot_top_confused.py \
    --csv_path /local/scratch/nvme/hiddenreps/aggc22_gleason19_gtex_prad/20x_256px_0px_overlap/movement_scores.csv \
    --output_path /local/scratch/nvme/hiddenreps/aggc22_gleason19_gtex_prad/20x_256px_0px_overlap/top_confused_heatmap.png
```
```
python plot_movement_scores.py \
    --csv_path /local/scratch/nvme/hiddenreps/aggc22_gleason19_gtex_prad/20x_256px_0px_overlap/movement_scores.csv \
    --output_path /local/scratch/nvme/hiddenreps/aggc22_gleason19_gtex_prad/20x_256px_0px_overlap/movement_scores_plot.png
```


















# temp
python calculate_movement_scores.py \
    --features_dir /local/scratch/nvme/hiddenreps/GTEx_Prostate/20x_256px_0px_overlap \
    --labels_tsv /local/scratch/nvme/GTEx_Prostate/GTEx_prostate_labels.tsv \
    --output_csv /local/scratch/nvme/hiddenreps/GTEx_Prostate/20x_256px_0px_overlap/movement_scores.csv