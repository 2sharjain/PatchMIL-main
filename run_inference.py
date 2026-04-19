import torch
import os
from src.builder import create_model
from src.builder_utils import clean_state_dict

def create_dummy_weights(filepath, in_dim, num_classes):
    """Creates a dummy weight file for demonstration purposes."""
    from src.models.abmil import ABMIL
    print(f"Creating a dummy weight file at '{filepath}'...")
    # This is the underlying ABMIL model, not the full PreTrainedModel wrapper
    dummy_model = ABMIL(in_dim=in_dim, num_classes=num_classes)
    # The state_dict will have keys like 'patch_embed.0.weight', not 'model.patch_embed.0.weight'
    torch.save(dummy_model.state_dict(), filepath)
    print("Dummy weights created.")

def run_inference_with_custom_abmil(weights_path: str,
                                    in_dim: int,
                                    num_classes: int,
                                    output_dir: str = 'outputs'):
    """
    Loads a custom-trained ABMIL model, performs inference, and saves
    slide-level features and attention scores.

    Args:
        weights_path (str): Path to your custom .pt model weights file.
        in_dim (int): The input feature dimension of your model (e.g., 1024).
        num_classes (int): The number of output classes of your model.
        output_dir (str): Directory to save the output files.
    """
    # --- 1. Setup ---
    os.makedirs(output_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # --- 2. Instantiate Model from the library ---
    # We use `create_model` to build the model structure.
    # The parameters (in_dim, num_classes, etc.) must match the architecture
    # of the model whose weights you are loading.
    print("Instantiating ABMIL model...")
    model = create_model(
        'abmil',
        in_dim=in_dim,
        num_classes=num_classes
    ).to(device)

    # --- 3. Load Your Custom Weights ---
    print(f"Loading custom weights from '{weights_path}'...")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Weight file not found at {weights_path}. "
                                "Please provide the correct path to your weights.")

    # Load the state dictionary from your file
    # It might be saved directly, or inside a dictionary (e.g., {'model': ..., 'epoch': ...})
    checkpoint = torch.load(weights_path, map_location='cpu', weights_only=False)

    # Extract the state_dict
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    elif isinstance(checkpoint, dict) and 'model' in checkpoint:
        state_dict = checkpoint['model']
    elif isinstance(checkpoint, dict) and 'model_state' in checkpoint:
        state_dict = checkpoint['model_state']
    else:
        state_dict = checkpoint # Assume the file is just the state_dict

    # The library's `create_model` function wraps the core model (e.g., ABMIL)
    # inside a Hugging Face PreTrainedModel wrapper (e.g., ABMILModel).
    # The core model is accessible via `model.model`.
    # Therefore, the keys in the state dictionary must be prefixed with `model.`
    # (e.g., `model.patch_embed.0.weight` instead of `patch_embed.0.weight`).

    # First, clean any 'module.' prefix from DDP training
    state_dict = clean_state_dict(state_dict)

    # Check if the 'model.' prefix is already present. If not, add it.
    if not all(k.startswith('model.') for k in state_dict.keys()):
        print("Adding 'model.' prefix to state_dict keys for compatibility.")
        state_dict = {f'model.{k}': v for k, v in state_dict.items()}

    # Load the state_dict into the model
    try:
        model.load_state_dict(state_dict, strict=True)
        print("Custom weights loaded successfully!")
    except RuntimeError as e:
        print("\n--- Error loading state_dict ---")
        print(e)
        print("\nThis usually means the model architecture defined here does not match")
        print("the architecture of the model from which the weights were saved.")
        print("Please check `in_dim`, `num_classes`, and other ABMIL hyperparameters.")
        return

    # --- 4. Perform Inference ---
    model.eval()

    # Create a dummy input tensor: (batch_size, num_patches, feature_dim)
    dummy_features = torch.randn(1, 200, in_dim).to(device)

    print("\nPerforming inference on dummy data...")
    # `return_slide_feats=True` gets the hidden representation before the final classifier.
    # `return_attention=True` gets the attention scores.
    # We don't need loss for inference, so we can omit `loss_fn` and `label`.
    with torch.no_grad():
        results_dict, log_dict = model(
            dummy_features,
            return_attention=True,
            return_slide_feats=True
        )

    # --- 5. Extract and Save Outputs ---
    logits = results_dict['logits']
    slide_features = log_dict['slide_feats']
    attention_scores = log_dict['attention']

    print(f"Logits shape: {logits.shape}")
    print(f"Slide-level features shape: {slide_features.shape}")
    print(f"Attention scores shape: {attention_scores.shape}")

    # Save the outputs to a file
    output_path = os.path.join(output_dir, 'inference_results.pt')
    torch.save({
        'logits': logits.cpu(),
        'slide_features': slide_features.cpu(),
        'attention_scores': attention_scores.cpu(),
    }, output_path)

    print(f"\nInference complete. Outputs saved to '{output_path}'")
    print("  - 'slide_features' contains the hidden layer representations.")
    print("  - 'attention_scores' contains the attention scores.")


if __name__ == '__main__':
    INPUT_DIM = 1536  # Corrected to match checkpoint's input dimension
    NUM_CLASSES = 2   # Corrected to match checkpoint's output classes
    CUSTOM_WEIGHTS_PATH = '/home/toshitjain/MIL-Lab/mymodels/checkpoints/epoch_014.pt' # Make sure this path is correct

    if not os.path.exists(CUSTOM_WEIGHTS_PATH):
        create_dummy_weights(CUSTOM_WEIGHTS_PATH, in_dim=INPUT_DIM, num_classes=NUM_CLASSES)

    run_inference_with_custom_abmil(
        weights_path=CUSTOM_WEIGHTS_PATH,
        in_dim=INPUT_DIM,
        num_classes=NUM_CLASSES,
        output_dir='inference_output'
    )