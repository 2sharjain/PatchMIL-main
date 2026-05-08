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

def get_connected_components(nodes, links, common_sids):
    """
    Traverses the Kepler Mapper graph to find disconnected topological islands.
    Returns a list of lists, where each inner list contains the slide_ids 
    belonging to that connected component.
    """
    visited = set()
    components = []
    
    # Ensure bidirectional links for our adjacency list
    adj = {node: set() for node in nodes.keys()}
    for node, neighbors in links.items():
        if node not in adj:
            adj[node] = set()
        for neighbor in neighbors:
            adj[node].add(neighbor)
            if neighbor not in adj:
                adj[neighbor] = set()
            adj[neighbor].add(node)
            
    # Breadth-First Search (BFS) to find all components
    for node in nodes.keys():
        if node not in visited:
            queue = [node]
            visited.add(node)
            comp_nodes = []
            
            while queue:
                curr = queue.pop(0)
                comp_nodes.append(curr)
                for neighbor in adj[curr]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)
                        
            # Map the graph nodes back to actual Slide IDs
            comp_sids = set()
            for cn in comp_nodes:
                for idx in nodes[cn]:
                    comp_sids.add(common_sids[idx])
            
            if comp_sids:
                components.append(sorted(list(comp_sids)))
            
    # Sort components by size (largest first)
    return sorted(components, key=len, reverse=True)

def track_components_and_movement(features_dir, labels_path, movement_csv, components_csv):
    """
    Calculates movement scores AND tracks the connected component membership 
    for each slide across all epochs.
    """
    # 1. Find and sort feature files by epoch
    feature_files = glob.glob(os.path.join(features_dir, "extracted_features_epoch_*.pt"))
    if not feature_files:
        print(f"No epoch feature files found in {features_dir}.")
        return
        
    feature_files.sort(key=lambda f: int(re.search(r"epoch_(\d+)", f).group(1)))
    print(f"Found {len(feature_files)} consecutive epoch files.")

    # 2. Identify common slide IDs
    common_sids = None
    for f_path in feature_files:
        data = torch.load(f_path, map_location='cpu', weights_only=False)
        sids = set(data['slide_ids'])
        print(f"  - {os.path.basename(f_path)} contains {len(sids)} slides.")
        if common_sids is None:
            common_sids = sids
        else:
            common_sids = common_sids.intersection(sids)
            
    common_sids = sorted(list(common_sids))
    print(f"Tracking {len(common_sids)} common slides across all epochs.")
    
    # 3. Load labels (with robust column matching)
    labels_dict = {}
    if labels_path and os.path.exists(labels_path):
        if labels_path.lower().endswith('.csv'):
            labels_df = pd.read_csv(labels_path)
        else:
            labels_df = pd.read_csv(labels_path, sep='\t')
            
        # 1. Clean columns first to prevent header mismatch
        labels_df.columns = labels_df.columns.str.strip()
            
        if 'file_name' in labels_df.columns:
            labels_df = labels_df.rename(columns={'file_name': 'slide_id'})
            
        if 'slide_id' in labels_df.columns:
            class_col = 'class_name'
            for col in ['class_name', 'label_name', 'output', 'class', 'diagnosis']:
                if col in labels_df.columns:
                    class_col = col
                    break
                    
            # 2. Safely strip extensions without breaking TCGA UUIDs that contain dots
            def clean_ext(x):
                x = str(x).strip()
                for ext in ['.svs', '.tif', '.tiff', '.ndpi', '.vms', '.vmu', '.scn', '.mrxs', '.bif', '.czi', '.h5', '.png', '.jpg']:
                    if x.lower().endswith(ext):
                        return x[:-len(ext)]
                return x
                
            labels_df['slide_id'] = labels_df['slide_id'].apply(clean_ext)
            labels_df = labels_df.drop_duplicates('slide_id').set_index('slide_id')
            
            matched_count = 0
            for sid in common_sids:
                clean_sid = clean_ext(sid)
                match_id = None
                if clean_sid in labels_df.index:
                    match_id = clean_sid
                else:
                    # Fallback: check if the feature ID starts with the label ID (e.g., truncated TCGA barcodes)
                    for l_id in labels_df.index:
                        if clean_sid.startswith(str(l_id)):
                            match_id = l_id
                            break
                            
                if match_id is not None:
                    row = labels_df.loc[match_id]
                    c_name = row.get(class_col, 'Unknown')
                    labels_dict[sid] = {
                        'label': row.get('label', 'Unknown'),
                        'class_name': str(c_name) if pd.notna(c_name) else 'Unknown'
                    }
                    matched_count += 1
            print(f"Matched {matched_count} out of {len(common_sids)} slides with labels.")
            
            if matched_count == 0:
                print("\n[DEBUG] ZERO slides matched! Here is what the IDs look like:")
                print(f"  First 3 IDs in your .pt features: {common_sids[:3]}")
                print(f"  First 3 IDs in your labels file:  {list(labels_df.index[:3])}\n")
        else:
            print("Warning: 'slide_id' column not found in labels file. Labels will be ignored.")

    # 4. Extract graphs, neighborhoods, and connected components
    neighborhood_history = []
    components_records = []
    
    cover = km.Cover(n_cubes=20, perc_overlap=0.5)
    clusterer = DBSCAN(eps=0.5, min_samples=3, metric='cosine')
    mapper = km.KeplerMapper(verbose=0) 

    for f_path in tqdm(feature_files, desc="Building Mapper Graphs"):
        epoch_num = int(re.search(r"epoch_(\d+)", f_path).group(1))
        
        data = torch.load(f_path, map_location='cpu', weights_only=False)
        feat_dict = {sid: feat for sid, feat in zip(data['slide_ids'], data['slide_features'].numpy())}
        features = np.array([feat_dict[sid] for sid in common_sids])
        
        lens = mapper.fit_transform(features, projection=PCA(n_components=2), scaler=None)
        graph = mapper.map(lens, features, cover=cover, clusterer=clusterer)
        
        # --- Movement Setup ---
        epoch_neighbors = {sid: set([sid]) for sid in common_sids} 
        for node_id, indices in graph['nodes'].items():
            node_sids = [common_sids[idx] for idx in indices]
            for sid in node_sids:
                epoch_neighbors[sid].update(node_sids)
        neighborhood_history.append(epoch_neighbors)
        
        # --- Connected Components Setup ---
        epoch_components = get_connected_components(graph['nodes'], graph['links'], common_sids)
        for comp_id, comp_sids in enumerate(epoch_components):
            for sid in comp_sids:
                components_records.append({
                    'epoch': epoch_num,
                    'component_id': comp_id,
                    'component_size': len(comp_sids),
                    'slide_id': sid,
                    'class_name': labels_dict.get(sid, {}).get('class_name', 'Unknown')
                })

    # 5. Calculate Movement Scores
    print("\nCalculating movement scores...")
    movement_records = []
    for sid in common_sids:
        total_distance = 0.0
        distances_per_step = []

        for t in range(len(neighborhood_history)):
            neighbors_t = neighborhood_history[t][sid]
            if t < len(neighborhood_history) - 1:
                neighbors_t_plus_1 = neighborhood_history[t+1][sid]
                dist = calculate_jaccard_distance(neighbors_t, neighbors_t_plus_1)
                distances_per_step.append(dist)
                total_distance += dist
            
        avg_distance = total_distance / len(distances_per_step) if distances_per_step else 0.0
        
        record = {
            'slide_id': sid,
            'total_movement_score': total_distance,
            'avg_step_movement': avg_distance,
        }
        if sid in labels_dict:
            record['label'] = labels_dict[sid]['label']
            record['class_name'] = labels_dict[sid]['class_name']
            
        movement_records.append(record)

    # 6. Save Data
    os.makedirs(os.path.dirname(movement_csv), exist_ok=True)
    os.makedirs(os.path.dirname(components_csv), exist_ok=True)
    
    # Save Movement CSV
    mov_df = pd.DataFrame(movement_records).sort_values(by='total_movement_score', ascending=False)
    mov_df.to_csv(movement_csv, index=False)
    
    # Save Components CSV (Tidy Format)
    comp_df = pd.DataFrame(components_records)
    comp_df.to_csv(components_csv, index=False)
    
    print(f"\nDone!")
    print(f"  - Movement scores saved to: {movement_csv}")
    print(f"  - Connected components saved to: {components_csv}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Calculate movement and track connected components.")
    parser.add_argument('--features_dir', type=str, required=True, help='Directory containing epoch_XXX.pt feature files.')
    parser.add_argument('--labels_file', type=str, default=None, help='Optional labels file (.csv or .tsv).')
    parser.add_argument('--movement_csv', type=str, required=True, help='Path to save the movement scores CSV.')
    parser.add_argument('--components_csv', type=str, required=True, help='Path to save the connected components CSV.')
    
    args = parser.parse_args()
    
    track_components_and_movement(
        features_dir=args.features_dir,
        labels_path=args.labels_file,
        movement_csv=args.movement_csv,
        components_csv=args.components_csv
    )

'''
python /home/toshitjain/PatchMIL-main/track_components_and_movement.py \
    --features_dir /local/scratch/nvme/hiddenreps/aggc22_gleason19_gtex_prad/20x_256px_0px_overlap/ \
    --labels_file /home/toshitjain/PatchMIL-main/labels/aggc22_gleason19_gtex_prad_labels.tsv \
    --movement_csv /local/scratch/nvme/hiddenreps/aggc22_gleason19_gtex_prad/20x_256px_0px_overlap/movement_scores_updated.csv \
    --components_csv /local/scratch/nvme/hiddenreps/aggc22_gleason19_gtex_prad/20x_256px_0px_overlap/connected_components.csv
'''