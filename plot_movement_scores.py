import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import os

def plot_movement(csv_path, output_path):
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)

    # Set up the matplotlib figure
    fig, axes = plt.subplots(1, 3, figsize=(24, 6))
    sns.set_theme(style="whitegrid")

    # Plot 1: Distribution of scores
    sns.histplot(data=df, x='total_movement_score', bins=20, kde=True, ax=axes[0], color='skyblue')
    axes[0].set_title('Distribution of TOTAL Movement Scores', fontsize=14)
    axes[0].set_xlabel('Total Movement Score (Sum of Jaccard Distances)', fontsize=12)
    axes[0].set_ylabel('Number of Slides', fontsize=12)

    # Plot 2: Scores by Class
    if 'class_name' in df.columns and df['class_name'].nunique() > 0:
        sns.boxplot(data=df, x='class_name', y='total_movement_score', ax=axes[1], palette='Set2')
        sns.stripplot(data=df, x='class_name', y='total_movement_score', ax=axes[1], color='black', alpha=0.3, jitter=True)
        axes[1].set_title('Movement Scores Boxplot', fontsize=14)
        axes[1].set_xlabel('Class', fontsize=12)
        axes[1].set_ylabel('Total Movement Score', fontsize=12)
    else:
        # Fallback if class_name is not useful
        sns.boxplot(data=df, x='label', y='total_movement_score', ax=axes[1], palette='Set2')
        axes[1].set_title('Movement Scores Boxplot', fontsize=14)
        axes[1].set_xlabel('Label', fontsize=12)
        axes[1].set_ylabel('Total Movement Score', fontsize=12)

    # Plot 3: Movement vs Purity Scatter Plot
    if 'avg_neighborhood_purity' in df.columns:
        if 'class_name' in df.columns and df['class_name'].nunique() > 0:
            sns.scatterplot(data=df, x='avg_neighborhood_purity', y='total_movement_score', hue='class_name', ax=axes[2], palette='Set2', alpha=0.7)
        else:
            sns.scatterplot(data=df, x='avg_neighborhood_purity', y='total_movement_score', hue='label', ax=axes[2], palette='Set2', alpha=0.7)
        axes[2].set_title('Movement vs. Neighborhood Purity', fontsize=14)
        axes[2].set_xlabel('Average Neighborhood Purity', fontsize=12)
        axes[2].set_ylabel('Total Movement Score', fontsize=12)
    else:
        axes[2].set_visible(False)

    plt.tight_layout()

    # Ensure the output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Plot saved successfully to {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Plot movement scores from CSV.")
    parser.add_argument('--csv_path', type=str, required=True, help="Path to movement_scores.csv")
    parser.add_argument('--output_path', type=str, required=True, help="Path to save the plot (e.g., plots/movement_dist.png)")
    args = parser.parse_args()
    
    plot_movement(args.csv_path, args.output_path)



'''
python plot_movement_scores.py \
    --csv_path /local/scratch/nvme/hiddenreps/AGGC22_new/10x_256px_0px_overlap/movement_scores.csv \
    --output_path /local/scratch/nvme/hiddenreps/AGGC22_new/10x_256px_0px_overlap/movement_scores_plot.png
'''