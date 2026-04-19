# Patch MIL

Patch MIL provides functionality to train patch-level Multiple Instance Learning (MIL) models, as well as perform inference and visualization.


## Available MIL models
We provide the list of MIL model implementations available, adapted from original implementations. This list will be updated as and when we want to try new architecture! 

| Model | Code | Paper | Model Class | Initialization |
|:---|:---|:---|:---|:---|
| ABMIL | [Link](./src/models/abmil.py) | [Link](https://arxiv.org/abs/1802.04712) | `ABMILModel()` | `create_model('abmil')`|
| TransMIL | [Link](./src/models/transmil.py) | [Link](https://proceedings.neurips.cc/paper/2021/hash/10c272d06794d3e5785d5e7c5356e9ff-Abstract.html) | `TransMILModel()` | `create_model('transmil')`|
| Transformer | [Link](./src/models/transformer.py) | [Link](https://arxiv.org/abs/1706.03762) | `TransformerModel()` |  `create_model('transformer')`|
| WiKG | [Link](./src/models/wikg.py) | [Link](https://arxiv.org/abs/2403.07719) | `WIKGMILModel()` |  `create_model('wikg')`|
| DFTD | [Link](./src/models/dftd.py) | [Link](https://openaccess.thecvf.com/content/CVPR2022/papers/Zhang_DTFD-MIL_Double-Tier_Feature_Distillation_Multiple_Instance_Learning_for_Histopathology_Whole_CVPR_2022_paper.pdf) | `DFTDModel()` |  `create_model('dftd')`|
| DSMIL| [Link](./src/models/dsmil.py) | [Link](https://arxiv.org/abs/2011.08939) | `DSMILModel()` |  `create_model('dsmil')`|
| ILRA | [Link](./src/models/ilra.py) | [Link](https://openreview.net/pdf?id=01KmhBsEPFO) | `ILRAModel()`|  `create_model('ilra')`|
| RRT | [Link](./src/models/rrt.py) | [Link](https://arxiv.org/abs/2402.17228) | `RRTMILModel()`|  `create_model('rrt')`|
| CLAM | [Link](./src/models/clam.py) | [Link](https://www.nature.com/articles/s41551-020-00682-w) | `CLAMModel()` |  `create_model('clam')`|

 ---

# 🔨 1. Installation
```shell
conda create -n "patchmil" python=3.9 -y
conda activate patchmil
git clone https://github.com/MAGIC-SCAN/PatchMIL.git
cd PatchMIL
pip install -e .
pip install git+https://github.com/oval-group/smooth-topk  # Required for CLAM
```


# 🔨 2. **Loading a MIL model**

Models are named as `<model_name>.<config>.<encoder>.<pretrain_task>`, with corresponding weights that can be accessed from HuggingFace after [requesting permission](https://huggingface.co/collections/MahmoodLab/feather-6875570e0c755f6c9128a85d). 

*Pretrained* models can be initialized either with a `state_dict` or with `AutoModel` 
```python
from src.builder import create_model

# construct the model from src and load the state dict from HuggingFace
create_model('abmil.base.uni.pc108-24k', num_classes=5)

# or with HuggingFace's AutoModel using from_pretrained
create_model('abmil.base.uni.pc108-24k', from_pretrained=True, num_classes=5)
```
> [!Note]
> FEATHER models do not include a classification head. Obtain the appropriate output dimension for your needs by specifying `num_classes`
>

To initialize models with *random weights*, use `create_model` or the underlying model architecture implementations as standalone modules. 
```python
create_model('abmil.base.uni.none', num_classes=5)    # directly specify the task as "none"  

# or as a standalone module
from models.abmil import ABMILModel
from models.dsmil import DSMILModel
from models.transmil import TransMILModel

ABMILModel(in_dim=1024, num_classes=2)
DSMILModel(in_dim=1024, num_classes=2)
TransMILModel(in_dim=1024, num_classes=2)
...
```

> [!NOTE]
> Feeling lazy? `create_model` will also use default values if a shorter name is supplied
>
You can provide varying levels of detail in the model name. Default values of `config=base`, `encoder=uni`, `task=none` will be filled in
```python
# the following models are equivalent
create_model('abmil')
create_model('abmil.base')
create_model('abmil.base.uni')
create_model('abmil.base.uni.none')
```
## Model inference
Inference with an MIL model can be performed as follows:

```python
features = torch.randn(1,100,1024)

model = create_model('abmil')
results_dict, log_dict = model(features, 
                               loss_fn=nn.CrossEntropyLoss(), 
                               label=torch.LongTensor([1]), 
                               return_attention=True,
                               return_slide_feats=True
)
```
**Input** 
- Batch of patch features (`torch.Tensor`) of shape `(batch_size, num_patches, feature_dim)`.
- The patch features can be extracted from [TRIDENT](https://github.com/mahmoodlab/TRIDENT).

**Args**
- `loss_fn`: Optional loss function for computing loss based on the model output. Required for models with auxiliary losses.
- `label`: Ground truth label. Required if `loss_fn` is supplied. 
- `return_attention`: If True, returns attention scores indicating patch importance, with different definitions across MIL models.
- `return_slide_feats`: If True, returns slide-level features used for classification head.

**Output** 
- `results_dict`
    - `logits`: Output of the model in shape `(batch_size, num_classes)`
    - `loss`: If `label` and `loss_fn` are supplied, then loss will also be included in the output dict.
- `log_dict`: Contains logits and loss as numpy arrays for easier logging
    - `attention`: Predicted attention scores
    - `slide_feats`: Slide-level features
  
**Additional bits** 
- For models which use auxiliary loss, including CLAM and DFTD, the `label` and `loss_fn` arguments are required. Note that models with augmented loss will return both `loss` indicating a weighted loss between `loss_fn()` and the auxiliary loss. The loss from only `loss_fn` can be accessed via `log_dict['cls_loss']`


## New configurations
To create a new set of hyperparameters for your model, you can directly pass in the hyperparameters into create_model. For instance, apply a dropout of 0.3 with a embedding dimension of 256 

```python
create_model('abmil.base.uni.none', dropout=0.3, embed_dim=256, num_classes=2)
```
Alternatively, you can make a new config by creating a yaml file under `model_configs/{model_name}/{config_name}.yaml` and initialize it using this new `name`
```python
create_model('abmil.name.uni.none')
```

## New encoders
The encoder argument is used to infer the feature dimension, `in_dim`. New encoders can be supported by updating the following dict in `builders/_global_mappings.py`
```python
ENCODER_DIM_MAPPING = {
    'uni': 1024,
    'uni_v2': 1536,
    'ctranspath': 768,
    'conch': 512,
    'conch_v15': 768,
    'gigapath': 1536,
    'resnet50': 1024,
    'virchow': 2560,
    'virchow2': 2560,
    'phikon': 768,
    'phikon2': 1024,
    'hoptimus': 1536,
    'hoptimus1': 1536,
    'musk': 1024
}
```

## New MIL architecture

To add a new MIL architecture, follow the checklist below:
- [ ] Add a model class to `models` which inherits from `mil_template.MIL`
- [ ] Implement the forward functions (`forward_features`, `forward_attention`, `forward_head`, and `forward`)
- [ ] Add a config class inherting from `transformers.PretrainedConfig`
- [ ] Add a new config under `model_configs/{model_name}/base.yaml`
- [ ] Update `MODEL_ENTRYPOINTS` within `builders/_global_mappings.py` with a map between `{model_name}` and new class and config.



## Acknowledgements
The repository is built on top of amazing repositories such as [Timm](https://github.com/huggingface/pytorch-image-models/), [HuggingFace](https://huggingface.co/docs/datasets/en/index), [MIL-Lab](https://github.com/mahmoodlab/MIL-Lab) and open-source contributions for all MIL models from the community. We thank the authors and developers for their contribution. 