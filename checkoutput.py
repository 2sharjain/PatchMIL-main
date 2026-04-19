import torch
from pprint import pprint

# Path to your results file
results_path = 'inference_output/inference_results.pt'

# Load the data
data = torch.load(results_path)

print("--- Contents of inference_results.pt ---")
print(f"File contains a dictionary with keys: {list(data.keys())}\n")

for key, tensor in data.items():
    print(f"Key: '{key}'")
    print(f"  - Description: { {'logits': 'Raw model output scores for each class.','slide_features': 'The aggregated slide-level feature vector (hidden representation).', 'attention_scores': 'The importance weight assigned to each input patch.'}.get(key, 'N/A') }")
    print(f"  - Shape: {tensor.shape}")
    print(f"  - Dtype: {tensor.dtype}\n")
