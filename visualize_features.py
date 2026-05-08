import torch
import pandas as pd
import numpy as np
import argparse
import os
import kmapper as km
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN

def visualize_features(features_path, labels_tsv_path, output_path):
    """
    Loads slide features, performs topological data analysis with Kepler Mapper,
    and creates an interactive HTML graph visualization.
    """
    # 1. Load features
    print(f"Loading features from {features_path}...")
    data = torch.load(features_path, map_location='cpu')
    features = data['slide_features'].numpy()
    slide_ids = data['slide_ids']
    print(f"Loaded {features.shape[0]} feature vectors with dimension {features.shape[1]}.")

    # 2. Load labels
    if labels_tsv_path:
        print(f"Loading labels from {labels_tsv_path}...")
        
        if labels_tsv_path.lower().endswith('.csv'):
            labels_df = pd.read_csv(labels_tsv_path)
        else:
            labels_df = pd.read_csv(labels_tsv_path, sep='\t')

        if 'file_name' in labels_df.columns:
            labels_df = labels_df.rename(columns={'file_name': 'slide_id'})

        if 'slide_id' not in labels_df.columns or 'label' not in labels_df.columns:
            raise ValueError("Labels file must contain 'slide_id' (or 'file_name') and 'label' columns.")

        # Create a slide-level lookup table.
        slide_level_df = labels_df.drop_duplicates('slide_id').set_index('slide_id')

        # 3. Align features and labels
        plot_df_rows = []
        slide_id_to_idx = {slide_id: i for i, slide_id in enumerate(slide_ids)}

        for slide_id, row in slide_level_df.iterrows():
            if slide_id in slide_id_to_idx:
                feature_idx = slide_id_to_idx[slide_id]
                entry = {
                    'slide_id': slide_id,
                    'feature': features[feature_idx],
                    'label': row['label']
                }
                if 'class_name' in row:
                    entry['class_name'] = row['class_name']
                plot_df_rows.append(entry)

        if not plot_df_rows:
            print("Error: No matching slide_ids found between features and labels file. Exiting.")
            return

        aligned_df = pd.DataFrame(plot_df_rows)
        aligned_features = np.stack(aligned_df['feature'].values)
        aligned_labels = np.array(aligned_df['label'].values, dtype=float)
        print(f"Aligned {len(aligned_features)} slides with labels.")
        color_function_name = "Average Class Label"
    else:
        print("No labels provided. Using all extracted features.")
        aligned_features = features
        aligned_df = pd.DataFrame({'slide_id': slide_ids})
        aligned_labels = None
        color_function_name = "PCA Component 1"

    # 4. Topological Data Analysis with Kepler Mapper
    print("Running Kepler Mapper for topological data analysis...")
    mapper = km.KeplerMapper(verbose=1)

    # Create a lens using PCA. This projects the high-dimensional data to 2D.
    print("  - Creating lens with PCA...")
    lens = mapper.fit_transform(aligned_features, projection=PCA(n_components=2), scaler=None)

    # If no labels were provided, use the first PCA component as the color function
    if aligned_labels is None:
        aligned_labels = lens[:, 0]

    # Define the cover (how to bin the projected data) and the clustering algorithm.
    # These parameters may need tuning for different datasets.
    cover = km.Cover(n_cubes=20, perc_overlap=0.3)
    clusterer = DBSCAN(eps=0.5, min_samples=3, metric='cosine')

    # Create the mapper graph
    print("  - Mapping to a topological graph...")
    graph = mapper.map(
        lens,
        aligned_features,
        cover=cover,
        clusterer=clusterer
    )

    # 5. Visualization
    # Check output path extension
    if not output_path.lower().endswith('.html'):
        output_path_html = output_path + '.html'
        print(f"Warning: Output path '{output_path}' does not end with .html. Saving to '{output_path_html}'.")
    else:
        output_path_html = output_path

    print(f"Generating interactive HTML graph and saving to {output_path_html}...")

    # Ensure output directory exists
    output_dir = os.path.dirname(output_path_html)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # Create tooltips that show the slide ID and labels for each point
    tooltips = []
    for idx, row in aligned_df.iterrows():
        t = f"Slide: {row['slide_id']}"
        if 'class_name' in row and pd.notna(row['class_name']):
            t += f"<br>Class: {row['class_name']}"
        if 'label' in row:
            t += f"<br>Label: {row['label']}"
        tooltips.append(t)
    tooltips = np.array(tooltips)

    # Generate the HTML visualization.
    # Node color will be the average of the labels of the points in the node.
    mapper.visualize(
        graph,
        path_html=output_path_html,
        title=f'Kepler Mapper of Slide Features ({os.path.basename(features_path)})',
        custom_tooltips=tooltips,
        color_function=aligned_labels,
        color_function_name=color_function_name,
        include_searchbar=True
    )

    # Inject custom CSS to make the background white and text black
    print("Applying white background theme...")
    with open(output_path_html, 'r', encoding='utf-8') as f:
        html_content = f.read()
    
    # custom_style = """
    # <style>
    #     body, #canvas, #panes, #header, #demo { background: white !important; background-color: rgba(150, 150, 150, 0.95) !important; color: black !important; }
    #     svg text { fill: black !important; text-shadow: none !important; }
    #     .meta, .pane_content, #search { color: black !important; }
    #     #tooltip { background-color: rgba(150, 150, 150, 0.95) !important; color: black !important; border: 1px solid black !important; }
    #     path.link { stroke: #999999 !important; }
    # </style>
    # """
    html_content = html_content.replace("</body>", custom_style + "\n</body>")
    
    with open(output_path_html, 'w', encoding='utf-8') as f:
        f.write(html_content)

    print(f"Graph saved to {output_path_html}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Visualize slide-level features using Kepler Mapper.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--features_path', type=str, required=True, help='Path to the .pt file with extracted slide features.')
    parser.add_argument('--labels_tsv', type=str, default=None, help="Path to the TSV/CSV file containing slide labels. Optional.")
    parser.add_argument('--output_path', type=str, required=True, help='Path to save the output Kepler Mapper HTML file (e.g., plots/kmapper.html).')

    args = parser.parse_args()

    visualize_features(
        features_path=args.features_path,
        labels_tsv_path=args.labels_tsv,
        output_path=args.output_path
    )


'''
python visualize_features.py \
    --features_path /local/scratch/nvme/hiddenreps/AGGC22_new/10x_256px_0px_overlap/extracted_features_epoch_014.pt \
    --labels_tsv /sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/AGGC22_new/ann_labels_binary.tsv \
    --output_path /local/scratch/nvme/hiddenreps/AGGC22_new/10x_256px_0px_overlap/kmapper_epoch_014.html
'''

'''
python visualize_features.py \
    --features_path /local/scratch/nvme/hiddenreps/AGGC22_new/10x_256px_0px_overlap/extracted_features_epoch_014.pt \
    --labels_tsv /home/toshitjain/PatchMIL-main/labels/aggc22_gleason19_gtex_prad_labels.tsv \
    --output_path /local/scratch/nvme/hiddenreps/aggc22_gleason19_gtex_prad/20x_256px_0px_overlap/kmapper_epoch_014.html
'''

# /sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/AGGC22_new/Annotations_geojson