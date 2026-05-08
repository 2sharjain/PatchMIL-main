import torch
import pandas as pd
import numpy as np
import argparse
import os
import glob
import re
from tqdm import tqdm
import kmapper as km
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN

def calculate_jaccard_distance(set_a, set_b):
    """Calculates the Jaccard distance between two sets (1 - intersection/union)."""
    if not set_a and not set_b:
        return 0.0
    intersection = len(set_a.intersection(set_b))
    union = len(set_a.union(set_b))
    return 1.0 - (intersection / union)

def calculate_movement_scores(features_dir, labels_tsv_path, output_csv):
    """
    Calculates a volatility/movement score for each slide across all available epochs
    based on changes in their Kepler Mapper topological neighborhoods.
    """
    # 1. Find and sort feature files by epoch
    feature_files = glob.glob(os.path.join(features_dir, "extracted_features_epoch_*.pt"))
    if not feature_files:
        print(f"No epoch feature files found in {features_dir}.")
        return
        
    # Sort files by epoch number extracted from the filename
    feature_files.sort(key=lambda f: int(re.search(r"epoch_(\d+)", f).group(1)))
    print(f"Found {len(feature_files)} consecutive epoch files.")

    # 2. Identify common slide IDs across ALL epochs to ensure a fair comparison
    common_sids = None
    for f_path in feature_files:
        data = torch.load(f_path, map_location='cpu', weights_only=False)
        sids = set(data['slide_ids'])
        if common_sids is None:
            common_sids = sids
        else:
            common_sids = common_sids.intersection(sids)
            
    common_sids = sorted(list(common_sids))
    print(f"Tracking {len(common_sids)} common slides across all epochs.")
    
    # 3. Load labels if provided
    labels_dict = {}
    if labels_tsv_path and os.path.exists(labels_tsv_path):
        if labels_tsv_path.lower().endswith('.csv'):
            labels_df = pd.read_csv(labels_tsv_path)
        else:
            labels_df = pd.read_csv(labels_tsv_path, sep='\t')
            
        if 'file_name' in labels_df.columns:
            labels_df = labels_df.rename(columns={'file_name': 'slide_id'})
            
        if 'slide_id' not in labels_df.columns:
            print("Warning: 'slide_id' (or 'file_name') column not found. Labels will be ignored.")
        else:
            # Strip whitespace from column names to prevent matching errors
            labels_df.columns = labels_df.columns.str.strip()
            
            # Find the class_name column (handle variations like 'class_name', 'output', 'label_name')
            class_col = 'class_name'
            # for col in ['class_name', 'label_name', 'output', 'class', 'diagnosis']:
            #     if col in labels_df.columns:
            #         class_col = col
            #         break
                    
            # Strip file extensions (like .svs, .tiff) so they match the feature filenames
            labels_df['slide_id'] = labels_df['slide_id'].astype(str).apply(lambda x: os.path.splitext(x)[0])
            
            labels_df = labels_df.drop_duplicates('slide_id').set_index('slide_id')
            matched_count = 0
            for sid in common_sids:
                if sid in labels_df.index:
                    row = labels_df.loc[sid]
                    c_name = row.get(class_col, 'Unknown')
                    labels_dict[sid] = {
                        'label': row.get('label', 'Unknown'),
                        'class_name': str(c_name) if pd.notna(c_name) else 'Unknown'
                    }
                    matched_count += 1
            print(f"Matched {matched_count} out of {len(common_sids)} slides with labels.")
    print(labels_dict)
            

    # 4. Process each epoch and extract neighborhoods
    # neighborhood_history[epoch_idx][slide_id] = set of neighbor slide_ids
    neighborhood_history = []
    
    # Kepler Mapper params
    cover = km.Cover(n_cubes=20, perc_overlap=0.3)
    clusterer = DBSCAN(eps=0.5, min_samples=3, metric='cosine')
    mapper = km.KeplerMapper(verbose=0) # Turn off verbose so it doesn't spam the console

    for f_path in tqdm(feature_files, desc="Building Mapper Graphs per Epoch"):
        data = torch.load(f_path, map_location='cpu', weights_only=False)
        feat_dict = {sid: feat for sid, feat in zip(data['slide_ids'], data['slide_features'].numpy())}
        
        # Ensure ordered arrays
        features = np.array([feat_dict[sid] for sid in common_sids])
        
        # Build lens and graph
        lens = mapper.fit_transform(features, projection=PCA(n_components=2), scaler=None)
        graph = mapper.map(lens, features, cover=cover, clusterer=clusterer)
        
        # Determine neighbors for each slide in this epoch
        # graph['nodes'] is a dict mapping node_id -> list of indices
        epoch_neighbors = {sid: set([sid]) for sid in common_sids} # Always a neighbor to itself
        
        for node_id, indices in graph['nodes'].items():
            node_sids = [common_sids[idx] for idx in indices]
            # Everyone in this node is a neighbor to everyone else in this node
            for sid in node_sids:
                epoch_neighbors[sid].update(node_sids)
                
        neighborhood_history.append(epoch_neighbors)

    # 5. Calculate step-by-step movement (Jaccard Distance)
    print("\nCalculating movement scores...")
    movement_records = []
    
    for sid in common_sids:
        total_distance = 0.0
        distances_per_step = []
        purity_per_epoch = []

        sid_label = labels_dict.get(sid, {}).get('label', 'Unknown')
        
        # Evaluate each epoch
        for t in range(len(neighborhood_history)):
            neighbors_t = neighborhood_history[t][sid]
            
            if sid_label != 'Unknown' and not pd.isna(sid_label):
                same_label_count = sum(1 for n in neighbors_t if labels_dict.get(n, {}).get('label', 'Unknown') == sid_label)
                purity_t = same_label_count / len(neighbors_t) if neighbors_t else 0.0
                purity_per_epoch.append(purity_t)
            else:
                purity_per_epoch.append(np.nan)
            
            # Compare epoch t to epoch t+1 for movement
            if t < len(neighborhood_history) - 1:
                neighbors_t_plus_1 = neighborhood_history[t+1][sid]
                dist = calculate_jaccard_distance(neighbors_t, neighbors_t_plus_1)
                distances_per_step.append(dist)
                total_distance += dist
            
        avg_distance = total_distance / len(distances_per_step) if distances_per_step else 0.0
        valid_purities = [p for p in purity_per_epoch if not pd.isna(p)]
        avg_purity = sum(valid_purities) / len(valid_purities) if valid_purities else np.nan
        
        record = {
            'slide_id': sid,
            'total_movement_score': total_distance,
            'avg_step_movement': avg_distance,
            'avg_neighborhood_purity': avg_purity,
        }
        
        # Add epoch-by-epoch purity
        for i, p in enumerate(purity_per_epoch):
            record[f'purity_epoch_{i+1}'] = p
            
        # Add step-by-step movement
        for i, d in enumerate(distances_per_step):
            record[f'movement_step_{i+1}_to_{i+2}'] = d
        
        if sid in labels_dict:
            record['label'] = labels_dict[sid]['label']
            record['class_name'] = labels_dict[sid]['class_name']
        else:
            record['label'] = 'Unknown'
            record['class_name'] = 'Unknown'
            
        movement_records.append(record)

    # 6. Sort and save
    results_df = pd.DataFrame(movement_records)
    # Sort by neighborhood purity ascending (lowest purity slides at the top)
    results_df = results_df.sort_values(by=['avg_neighborhood_purity', 'total_movement_score'], ascending=[True, False])
    
    output_dir = os.path.dirname(output_csv)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        
    results_df.to_csv(output_csv, index=False)
    print(f"\nDone! Movement scores saved to: {output_csv}")
    print("\nTop 5 Lowest Purity Slides (Most Confused):")
    print(results_df.head(5)[['slide_id', 'class_name', 'avg_neighborhood_purity', 'total_movement_score']].to_string(index=False))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Calculate datapoint movement across epochs.")
    parser.add_argument('--features_dir', type=str, required=True, help='Directory containing the epoch_XXX.pt feature files.')
    parser.add_argument('--labels_tsv', type=str, default=None, help='Optional labels file.')
    parser.add_argument('--output_csv', type=str, required=True, help='Path to save the resulting CSV file.')
    
    args = parser.parse_args()
    
    calculate_movement_scores(args.features_dir, args.labels_tsv, args.output_csv)




'''
python calculate_movement_scores.py \
    --features_dir /local/scratch/nvme/hiddenreps/AGGC22_new/10x_256px_0px_overlap/ \
    --labels_tsv /local/scratch/nvme/GTEx_Prostate/GTEx_prostate_labels.csv \
    --output_csv /local/scratch/nvme/hiddenreps/GTEx_Prostate/20x_256px_0px_overlap/movement_scores.csv
'''