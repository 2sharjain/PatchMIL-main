import torch
import pandas as pd
import numpy as np
import argparse
import os
import kmapper as km
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN, AgglomerativeClustering
import re

def visualize_movement(features_path_a, features_path_b, labels_tsv_path, output_path, n_clusters):
    """
    Tracks the movement of datapoints between two epochs. 
    Clusters the features from Epoch A into distinct origin groups, 
    builds a Kepler Mapper graph for Epoch B, and colors Epoch B's graph 
    based on the origin clusters from Epoch A.
    """
    epochA = re.search(r"epoch_(\d+)", features_path_a).group(1)
    epochB = re.search(r"epoch_(\d+)", features_path_b).group(1)

    # 1. Load Features
    print(f"Loading Epoch {epochA} features from {features_path_a}...")
    data_a = torch.load(features_path_a, map_location='cpu')
    dict_a = {sid: feat for sid, feat in zip(data_a['slide_ids'], data_a['slide_features'].numpy())}
    
    print(f"Loading Epoch {epochB} features from {features_path_b}...")
    data_b = torch.load(features_path_b, map_location='cpu')
    dict_b = {sid: feat for sid, feat in zip(data_b['slide_ids'], data_b['slide_features'].numpy())}

    # 2. Find common slide IDs to ensure perfect alignment
    common_sids = sorted(list(set(dict_a.keys()).intersection(set(dict_b.keys()))))
    print(f"Found {len(common_sids)} common slides between both epochs.")
    
    if not common_sids:
        print("Error: No common slide IDs found. Exiting.")
        return

    # 3. Load Labels (Optional) and further align
    labels_df = None
    if labels_tsv_path:
        print(f"Loading labels from {labels_tsv_path}...")
        raw_df = pd.read_csv(labels_tsv_path, sep='\t')
        if 'slide_id' not in raw_df.columns:
            raise ValueError("Labels TSV must contain a 'slide_id' column.")
        
        labels_df = raw_df.drop_duplicates('slide_id').set_index('slide_id')
        # Filter common_sids to only those present in the labels file
        common_sids = [sid for sid in common_sids if sid in labels_df.index]
        print(f"Aligned {len(common_sids)} slides with labels.")

    # Extract ordered feature arrays
    features_a = np.array([dict_a[sid] for sid in common_sids])
    features_b = np.array([dict_b[sid] for sid in common_sids])

    # 4. Define Source Clusters on Epoch A
    # We use AgglomerativeClustering with Cosine metric which works well for high-dimensional hidden reps
    print(f"\nDefining {n_clusters} source clusters on Epoch {epochA}...")
    clusterer_a = AgglomerativeClustering(n_clusters=n_clusters, metric='cosine', linkage='average')
    source_clusters = clusterer_a.fit_predict(features_a)
    
    # Count distribution of source clusters
    unique, counts = np.unique(source_clusters, return_counts=True)
    cluster_dist = dict(zip(unique, counts))
    print(f"Epoch {epochA} Cluster Distribution: {cluster_dist}")

    # # Define global Destination Clusters on Epoch B for tooltip comparison
    # print(f"\nDefining {n_clusters} destination clusters on Epoch {epochB}...")
    # clusterer_b_global = AgglomerativeClustering(n_clusters=n_clusters, metric='cosine', linkage='average')
    # destination_clusters = clusterer_b_global.fit_predict(features_b)

    # 5. Build Kepler Mapper Graph for Epoch B
    print(f"\nRunning Kepler Mapper on Epoch {epochB}...")
    mapper = km.KeplerMapper(verbose=1)

    print("  - Creating lens with PCA...")
    lens_b = mapper.fit_transform(features_b, projection=PCA(n_components=2), scaler=None)

    print("  - Mapping to a topological graph...")
    cover = km.Cover(n_cubes=20, perc_overlap=0.5)
    clusterer_b = DBSCAN(eps=0.5, min_samples=3, metric='cosine')
    
    graph_b = mapper.map(
        lens_b,
        features_b,
        cover=cover,
        clusterer=clusterer_b
    )

    # 6. Visualization Tooltips
    # Build tooltips so you can inspect individual points inside the nodes
    tooltips = []
    for i, sid in enumerate(common_sids):
        t = f"Slide: {sid}<br><b>Epoch {epochA} Source Cluster: {source_clusters[i]}</b>"
        # t += f"<br><b>Epoch {epochB} Destination Cluster: {destination_clusters[i]}</b>"
        if labels_df is not None:
            row = labels_df.loc[sid]
            if 'class_name' in row and pd.notna(row['class_name']):
                t += f"<br>Class: {row['class_name']}"
            if 'label' in row:
                t += f"<br>True Label: {row['label']}"
        tooltips.append(t)
    tooltips = np.array(tooltips)

    # 7. Generate Output
    if not output_path.lower().endswith('.html'):
        output_path_html = output_path + '.html'
    else:
        output_path_html = output_path

    output_dir = os.path.dirname(output_path_html)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    print(f"\nGenerating interactive HTML graph and saving to {output_path_html}...")

    # Color the nodes based on the source clusters from Epoch A
    # average the numeric values if a node contains mixed clusters.
    mapper.visualize(
        graph_b,
        path_html=output_path_html,
        title=f"Epoch {epochB} mapped and colored by Epoch {epochA} Source Clusters",
        custom_tooltips=tooltips,
        color_function=source_clusters.astype(float),
        color_function_name=f"Epoch {epochA} Source Cluster"
    )

    print(f"Movement graph successfully saved to {output_path_html}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Track feature movement between two epochs using Kepler Mapper.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--features_a', type=str, required=True, 
                        help='Path to the .pt file for the FIRST epoch (Source).')
    parser.add_argument('--features_b', type=str, required=True, 
                        help='Path to the .pt file for the SECOND epoch (Destination).')
    parser.add_argument('--labels_tsv', type=str, default=None, 
                        help="Path to the TSV file containing slide labels. Optional.")
    parser.add_argument('--output_path', type=str, required=True, 
                        help='Path to save the output HTML file (e.g., plots/movement.html).')
    parser.add_argument('--n_clusters', type=int, default=5, 
                        help='Number of distinct origin clusters to compute in Epoch A.')

    args = parser.parse_args()

    visualize_movement(
        features_path_a=args.features_a,
        features_path_b=args.features_b,
        labels_tsv_path=args.labels_tsv,
        output_path=args.output_path,
        n_clusters=args.n_clusters
    )


'''
python visualize_movement.py \
    --features_a /local/scratch/nvme/hiddenreps/AGGC22_new/10x_256px_0px_overlap/extracted_features_epoch_001.pt \
    --features_b /local/scratch/nvme/hiddenreps/AGGC22_new/10x_256px_0px_overlap/extracted_features_epoch_014.pt \
    --labels_tsv /sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/AGGC22_new/ann_labels_binary.tsv \
    --output_path /local/scratch/nvme/hiddenreps/AGGC22_new/10x_256px_0px_overlap/movement_epoch_1_to_14.html \
    --n_clusters 8
'''