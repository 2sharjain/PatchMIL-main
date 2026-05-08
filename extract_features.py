import torch
import os
import h5py
import glob
from tqdm import tqdm
import argparse

from src.builder import create_model
from src.builder_utils import clean_state_dict

def extract_all_features(
    weights_path: str,
    features_dirs: list,
    output_path: str,
    in_dim: int,
    num_classes: int
):
    """
    Loads a custom-trained ABMIL model, iterates through multiple directories of H5
    feature files, extracts the hidden representation for each, and saves
    them to a single file.

    Args:
        weights_path (str): Path to your custom .pt model weights file.
        features_dirs (list): List of paths to directories containing .h5 feature files.
        output_path (str): Path to save the final .pt file with all features.
        in_dim (int): The input feature dimension of your model.
        num_classes (int): The number of output classes of your model.
    """
    # --- 1. Setup ---
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # --- 2. Instantiate Model ---
    print("Instantiating ABMIL model...")
    model = create_model(
        'abmil',
        in_dim=in_dim,
        num_classes=num_classes
    ).to(device)

    # --- 3. Load Your Custom Weights ---
    print(f"Loading custom weights from '{weights_path}'...")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Weight file not found at {weights_path}.")

    checkpoint = torch.load(weights_path, map_location='cpu', weights_only=False)

    # Find the state_dict within the checkpoint
    if isinstance(checkpoint, dict) and 'model_state' in checkpoint:
        state_dict = checkpoint['model_state']
    elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    elif isinstance(checkpoint, dict) and 'model' in checkpoint:
        state_dict = checkpoint['model']
    else:
        state_dict = checkpoint

    # Clean and prepare the state_dict
    state_dict = clean_state_dict(state_dict)
    if not all(k.startswith('model.') for k in state_dict.keys()):
        print("Adding 'model.' prefix to state_dict keys for compatibility.")
        state_dict = {f'model.{k}': v for k, v in state_dict.items()}

    try:
        model.load_state_dict(state_dict, strict=True)
        print("Custom weights loaded successfully!")
    except RuntimeError as e:
        print("\n--- Error loading state_dict ---")
        print(e)
        print("\nModel architecture does not match checkpoint. Check `in_dim` and `num_classes`.")
        return

    model.eval()

    # --- 4. Find and Process Feature Files ---
    feature_files = []
    for d in features_dirs:
        feature_files.extend(glob.glob(os.path.join(d, '*.h5')))

    if not feature_files:
        print(f"Error: No .h5 files found in the provided directories: {features_dirs}. Please check the paths.")
        return
    print(f"\nFound {len(feature_files)} feature files to process.")

    all_slide_features = []
    all_slide_ids = []

    for h5_path in tqdm(feature_files, desc="Extracting Features"):
        slide_id = os.path.basename(h5_path).replace('.h5', '')

        try:
            with h5py.File(h5_path, 'r') as f:
                # Assuming features are stored under the key 'features'
                patch_features = torch.from_numpy(f['features'][:])
        except Exception as e:
            print(f"\nWarning: Could not read features from {h5_path}. Skipping. Error: {e}")
            continue

        # Add batch dimension and move to device
        patch_features = patch_features.unsqueeze(0).to(device)

        # Perform inference to get slide-level features
        with torch.no_grad():
            _, log_dict = model(
                patch_features,
                return_slide_feats=True,
                return_attention=False  # We don't need attention for this task
            )

        slide_features = log_dict['slide_feats']
        all_slide_features.append(slide_features.cpu())
        all_slide_ids.append(slide_id)

    # --- 5. Combine and Save ---
    if not all_slide_features:
        print("No features were extracted. Exiting.")
        return

    combined_features = torch.cat(all_slide_features, dim=0)
    print(f"\nSuccessfully extracted features for {len(all_slide_ids)} slides.")
    print(f"Shape of combined feature matrix: {combined_features.shape}")

    # Save the outputs
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    torch.save({
        'slide_ids': all_slide_ids,
        'slide_features': combined_features,
    }, output_path)
    print(f"All hidden representations saved to '{output_path}'")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Extract slide-level features from a dataset using a custom ABMIL model."
    )
    parser.add_argument('--weights_path', type=str, required=True, help='Path to your custom .pt model weights file.')
    parser.add_argument('--features_dirs', type=str, nargs='+', required=True, help='One or more directories containing .h5 feature files.')
    parser.add_argument('--output_path', type=str, default='outputs/extracted_slide_features.pt', help='Path to save the final .pt file with all features.')
    parser.add_argument('--in_dim', type=int, default=1536, help='The input feature dimension of your model.')
    parser.add_argument('--num_classes', type=int, default=2, help='The number of output classes of your model.')

    args = parser.parse_args()

    extract_all_features(
        weights_path=args.weights_path,
        features_dirs=args.features_dirs,
        output_path=args.output_path,
        in_dim=args.in_dim,
        num_classes=args.num_classes
    )


"""
python extract_features.py \
    --weights_path /home/toshitjain/MIL-Lab/mymodels/checkpoints/epoch_014.pt \
    --features_dirs  /sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/AGGC22_new/10x_256px_0px_overlap/features_uni_v2 \
                     /sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/GTEx_Prostate/20x_256px_0px_overlap/features_uni_v2 \
    --output_path /local/scratch/nvme/hiddenreps/AGGC22_new/10x_256px_0px_overlap/extracted_features.pt \
    --in_dim 1536 \
    --num_classes 2



"""
"""
python extract_features.py \
    --weights_path /home/toshitjain/MIL-Lab/mymodels/checkpoints/epoch_014.pt \
    --features_dirs   /sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/AGGC22_new/10x_256px_0px_overlap/features_uni_v2\
                     /sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/GTEx_Prostate/20x_256px_0px_overlap/features_uni_v2 \
    --output_path /local/scratch/nvme/hiddenreps/AGGC22_new/10x_256px_0px_overlap/extracted_features.pt \
    --in_dim 1536 \
    --num_classes 2



"""