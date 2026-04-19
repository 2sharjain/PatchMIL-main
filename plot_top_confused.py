import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import os

def plot_top_confused(csv_path, output_path, top_n=20):
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)

    # The CSV is already sorted by purity ascending, so head(top_n) gives the least pure.
    top_df = df.head(top_n).copy()

    # Set slide_id as index for heatmap labels
    # Append class_name if available for better labeling
    if 'class_name' in top_df.columns:
        top_df['label_name'] = top_df['slide_id'] + " (" + top_df['class_name'] + ")"
    else:
        top_df['label_name'] = top_df['slide_id']
    top_df.set_index('label_name', inplace=True)

    # Extract Purity and Movement columns
    purity_cols = [col for col in df.columns if col.startswith('purity_epoch_')]
    movement_cols = [col for col in df.columns if col.startswith('movement_step_')]
    
    purity_data = top_df[purity_cols]
    movement_data = top_df[movement_cols]

    # Clean up column names for the x-axis to make them fit nicely
    purity_data.columns = [col.replace('purity_epoch_', 'E') for col in purity_data.columns]
    movement_data.columns = [col.replace('movement_step_', 'S').replace('_to_', '-') for col in movement_data.columns]

    # Create plots
    fig, axes = plt.subplots(1, 2, figsize=(22, 10))

    # Purity Heatmap (Red/Yellow/Green scale - Red is bad/mixed, Green is pure)
    sns.heatmap(purity_data, annot=True, fmt=".2f", cmap="RdYlGn", ax=axes[0], vmin=0, vmax=1, cbar_kws={'label': 'Neighborhood Purity'})
    axes[0].set_title(f'Top {top_n} Least Pure Slides: Epoch-by-Epoch Purity', fontsize=14, pad=15)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Slide ID', fontsize=12)

    # Movement Heatmap (White to Red scale - White is stable, Red is highly volatile)
    sns.heatmap(movement_data, annot=True, fmt=".2f", cmap="Reds", ax=axes[1], vmin=0, vmax=1, cbar_kws={'label': 'Jaccard Distance (Movement)'})
    axes[1].set_title(f'Top {top_n} Least Pure Slides: Step-by-Step Movement', fontsize=14, pad=15)
    axes[1].set_xlabel('Step (Epoch to Epoch Transition)', fontsize=12)
    axes[1].set_ylabel('') # Hide y-axis labels for the second plot since they align with the first

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Plot saved successfully to {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Plot purity and movement heatmaps for the most confused slides.")
    parser.add_argument('--csv_path', type=str, required=True, help="Path to detailed_purity_movement_scores.csv")
    parser.add_argument('--output_path', type=str, required=True, help="Path to save the plot.")
    parser.add_argument('--top_n', type=int, default=10, help="Number of top confused slides to plot.")
    args = parser.parse_args()
    
    plot_top_confused(args.csv_path, args.output_path, args.top_n)



'''
python /home/toshitjain/PatchMIL-main/plot_top_confused.py
    --csv_path /local/scratch/nvme/hiddenreps/AGGC22_new/10x_256px_0px_overlap/detailed_purity_movement_scores.csv
    --output_path /local/scratch/nvme/hiddenreps/AGGC22_new/10x_256px_0px_overlap/top_confused_heatmap.png
'''