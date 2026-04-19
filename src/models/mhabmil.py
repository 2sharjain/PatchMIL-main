from src.models.mil_template import MIL
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from transformers import PretrainedConfig, PreTrainedModel
from transformers import AutoConfig, AutoModel

MODEL_TYPE = 'mhabmil'


class MHABMIL(nn.Module):
    """
    Multi-headed attention network with optional gating. Uses tanh-attention and sigmoid-gating as in ABMIL (https://arxiv.org/abs/1802.04712).
    Note that this is different from canonical attention in that the attention scores are computed directly by a linear layer rather than by a dot product between queries and keys.

    This implementation is based on the ABMIL reusable block from slide_encoder_models.

    Args:
        feature_dim (int): Input feature dimension
        head_dim (int): Hidden layer dimension for each attention head. Defaults to 256.
        n_heads (int): Number of attention heads. Defaults to 8.
        dropout (float): Dropout probability. Defaults to 0.
        n_branches (int): Number of attention branches. Defaults to 1, but can be set to n_classes to generate one set of attention scores for each class.
        gated (bool): If True, sigmoid gating is applied. Otherwise, the simple attention mechanism is used.
    """

    def __init__(self, feature_dim=1024, head_dim=256, n_heads=8, dropout=0., n_branches=1, gated=False):
        super().__init__()
        self.gated = gated
        self.n_heads = n_heads

        # Initialize attention head(s)
        self.attention_heads = nn.ModuleList([nn.Sequential(nn.Linear(feature_dim, head_dim),
                                                               nn.Tanh(),
                                                               nn.Dropout(dropout)) for _ in range(n_heads)])

        # Initialize gating layers if gating is used
        if self.gated:
            self.gating_layers = nn.ModuleList([nn.Sequential(nn.Linear(feature_dim, head_dim),
                                                                   nn.Sigmoid(),
                                                                   nn.Dropout(dropout)) for _ in range(n_heads)])

        # Initialize branching layers
        self.branching_layers = nn.ModuleList([nn.Linear(head_dim, n_branches) for _ in range(n_heads)])

        # Initialize condensing layer if multiple heads are used
        if n_heads > 1:
            self.condensing_layer = nn.Linear(n_heads * feature_dim, feature_dim)

    def forward(self, features, attn_mask=None):
        """
        Forward pass

        Args:
            features (torch.Tensor): Input features, acting as queries and values. Shape: batch_size x num_images x feature_dim
            attn_mask (torch.Tensor): Attention mask to enforce zero attention on empty images. Defaults to None. Shape: batch_size x num_images

        Returns:
            aggregated_features (torch.Tensor): Attention-weighted features aggregated across heads. Shape: batch_size x n_branches x feature_dim
            head_attentions (torch.Tensor): Attention scores for each head. Shape: batch_size x n_branches x n_heads x num_images
        """

        assert features.dim() == 3, f'Input features must be 3-dimensional (batch_size x num_images x feature_dim). Got {features.shape} instead.'
        if attn_mask is not None:
            assert attn_mask.dim() == 2, f'Attention mask must be 2-dimensional (batch_size x num_images). Got {attn_mask.shape} instead.'
            assert features.shape[:2] == attn_mask.shape, f'Batch size and number of images must match between features and mask. Got {features.shape[:2]} and {attn_mask.shape} instead.'

        # Get attention scores for each head
        head_attentions = []
        head_features = []
        for i in range(len(self.attention_heads)):
            attention_vectors = self.attention_heads[i](features)        # Main attention vectors (shape: batch_size x num_images x head_dim)

            if self.gated:
                gating_vectors = self.gating_layers[i](features)                # Gating vectors (shape: batch_size x num_images x head_dim)
                attention_vectors = attention_vectors.mul(gating_vectors)       # Element-wise multiplication to apply gating vectors

            attention_scores = self.branching_layers[i](attention_vectors)       # Attention scores for each branch (shape: batch_size x num_images x n_branches)

            # Set attention scores for empty images to -inf
            if attn_mask is not None:
                attention_scores = attention_scores.masked_fill(~attn_mask.unsqueeze(-1), -1e9) # Mask is automatically broadcasted to shape: batch_size x num_images x n_branches

            # Softmax attention scores over num_images
            attention_scores_softmax = F.softmax(attention_scores, dim=1) # Shape: batch_size x num_images x n_branches

            # Multiply features by attention scores
            weighted_features = torch.einsum('bnr,bnf->brf', attention_scores_softmax, features) # Shape: batch_size x n_branches x feature_dim

            head_attentions.append(attention_scores)
            head_features.append(weighted_features)

        # Concatenate multi-head outputs and condense
        aggregated_features = torch.cat(head_features, dim=-1) # Shape: batch_size x n_branches x (n_heads * feature_dim)
        if self.n_heads > 1:
            aggregated_features = self.condensing_layer(aggregated_features) # Shape: batch_size x n_branches x feature_dim

        # Stack attention scores
        head_attentions = torch.stack(head_attentions, dim=-1) # Shape: batch_size x num_images x n_branches x n_heads
        head_attentions = rearrange(head_attentions, 'b n r h -> b r h n') # Shape: batch_size x n_branches x n_heads x num_images

        return aggregated_features, head_attentions


class MHABMILSlideEncoder(MIL):
    """
    Multi-Headed ABMIL Slide Encoder model.

    This class implements the MH-ABMIL architecture, which uses pre-attention layers,
    multi-headed ABMIL attention pooling, and post-attention layers for slide-level encoding.

    Args:
        in_dim (int): Input feature dimension for each instance (default: 1024).
        embed_dim (int): Embedding dimension (not used in this implementation, kept for compatibility).
        n_heads (int): Number of attention heads (default: 8).
        head_dim (int): Hidden layer dimension for each attention head (default: 256).
        dropout (float): Dropout rate applied in the attention mechanism (default: 0.25).
        gated (bool): Whether to use gated attention (True) or standard attention (False) (default: True).
        num_classes (int): Number of output classes for the classification head (default: 2).
    """

    def __init__(
            self,
            in_dim: int = 1024,
            embed_dim: int = 512,
            n_heads: int = 8,
            head_dim: int = 256,
            dropout: float = 0.25,
            gated: bool = True,
            num_classes: int = 2,
    ):
        super().__init__(in_dim=in_dim, embed_dim=in_dim, num_classes=num_classes)

        # Pre-attention layers
        self.pre_attention_layers = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Dropout(0.1)
        )

        # MHABMIL attention pooler
        self.image_pooler = MHABMIL(
            n_heads=n_heads,
            feature_dim=in_dim,
            head_dim=head_dim,
            dropout=dropout,
            n_branches=1,
            gated=gated
        )

        # Post-attention layers
        self.post_attention_layers = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Dropout(0.1)
        )

        if num_classes > 0:
            self.classifier = nn.Linear(in_dim, num_classes)
        self.initialize_weights()

    def forward_attention(self, h: torch.Tensor, attn_mask=None, attn_only=True):
        """
        Compute the attention scores (and optionally the embedded features) for the input instances.

        Args:
            h (torch.Tensor): Input tensor of shape [B, M, D], where B is the batch size,
                M is the number of instances (patches), and D is the input feature dimension.
            attn_mask (torch.Tensor, optional): Optional attention mask of shape [B, M], where 1 indicates
                valid positions and 0 indicates masked positions.
            attn_only (bool, optional): If True, return only the attention scores (A).
                If False, return a tuple (h, A) where h is the embedded features and A is the attention scores.

        Returns:
            torch.Tensor or tuple: Attention scores or (features, attention scores)
        """
        h = self.pre_attention_layers(h)
        aggregated_features, head_attentions = self.image_pooler(h, attn_mask=attn_mask)
        # head_attentions shape: (batch_size, n_branches, n_heads, num_images)
        # For compatibility, we'll return in format similar to ABMIL: (batch_size, n_branches, num_images)
        # Average across attention heads for backward compatibility
        A = head_attentions.mean(dim=2)  # Shape: (batch_size, n_branches, num_images)

        if attn_only:
            return A
        return h, A

    def forward_features(self, h: torch.Tensor, attn_mask=None, return_attention: bool = True):
        """
        Compute bag-level features using multi-headed attention pooling.

        Args:
            h (torch.Tensor): [B, M, D] input features.
            attn_mask (torch.Tensor, optional): Attention mask.
            return_attention (bool): Whether to return attention weights.

        Returns:
            Tuple[torch.Tensor, dict]: Bag features [B, D] and log dictionary with attention.
        """
        h = self.pre_attention_layers(h)
        aggregated_features, head_attentions = self.image_pooler(h, attn_mask=attn_mask)
        # aggregated_features shape: (batch_size, n_branches, feature_dim)
        # Since n_branches = 1, we squeeze it out
        aggregated_features = rearrange(aggregated_features, 'b 1 f -> b f')
        h = self.post_attention_layers(aggregated_features)

        # Return averaged attention across heads for logging
        A = head_attentions.mean(dim=2) if return_attention else None  # Shape: (batch_size, n_branches, num_images)
        log_dict = {'attention': A}
        return h, log_dict

    def forward_head(self, h: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: [B x D]-dim torch.Tensor.

        Returns:
            logits: [B x num_classes]-dim torch.Tensor.
        """
        logits = self.classifier(h)
        return logits

    def forward(self, h: torch.Tensor,
                loss_fn: nn.Module = None,
                label: torch.LongTensor = None,
                attn_mask=None,
                return_attention: bool = False,
                return_slide_feats: bool = False) -> torch.Tensor:
        """
        Forward pass for MH-ABMIL.

        Args:
            h: [B, M, D] input features.
            loss_fn: Optional loss function.
            label: Optional labels.
            attn_mask: Optional attention mask.
            return_attention: Whether to return attention weights.
            return_slide_feats: Whether to return slide-level features.

        Returns:
            Tuple of (results_dict, log_dict) with logits and loss.
        """
        wsi_feats, log_dict = self.forward_features(h, attn_mask=attn_mask, return_attention=return_attention)
        logits = self.forward_head(wsi_feats)
        cls_loss = MIL.compute_loss(loss_fn, logits, label)
        results_dict = {'logits': logits, 'loss': cls_loss}
        log_dict['loss'] = cls_loss.item() if cls_loss is not None else -1
        if return_slide_feats:
            log_dict['slide_feats'] = wsi_feats
        return results_dict, log_dict


class MHABMILConfig(PretrainedConfig):
    """
    Configuration class for the MH-ABMIL (Multi-Headed ABMIL) model.

    This class stores the configuration parameters required to instantiate an MH-ABMIL model
    with multi-headed gated attention. It is compatible with Hugging Face's Transformers library and
    can be used to save, load, and share model configurations.

    Args:
        gated (bool): Whether to use gated attention (default: True).
        n_heads (int): Number of attention heads (default: 8).
        head_dim (int): Hidden layer dimension for each attention head (default: 256).
        dropout (float): Dropout rate applied in the attention mechanism (default: 0.25).
        in_dim (int): Input feature dimension for each instance (default: 1024).
        embed_dim (int): Embedding dimension (kept for compatibility, default: 512).
        num_classes (int): Number of output classes for the classification head (default: 2).
        **kwargs: Additional keyword arguments passed to the PretrainedConfig base class.

    Attributes:
        model_type (str): The model type identifier ("mhabmil").
        gated (bool): Whether to use gated attention.
        n_heads (int): Number of attention heads.
        head_dim (int): Hidden layer dimension for each attention head.
        dropout (float): Dropout rate.
        in_dim (int): Input feature dimension.
        embed_dim (int): Embedding dimension.
        num_classes (int): Number of output classes.
        auto_map (dict): Mapping for Hugging Face AutoConfig and AutoModel registration.
    """

    model_type = MODEL_TYPE

    def __init__(self,
                 gated: bool = True,
                 n_heads: int = 8,
                 head_dim: int = 256,
                 dropout: float = 0.25,
                 in_dim: int = 1024,
                 embed_dim: int = 512,
                 num_classes: int = 2,
                 **kwargs):
        super().__init__(**kwargs)
        self.gated = gated
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.dropout = dropout
        self.in_dim = in_dim
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.auto_map = {
            "AutoConfig": "modeling_mhabmil.MHABMILConfig",
            "AutoModel": "modeling_mhabmil.MHABMILModel",
        }


class MHABMILModel(PreTrainedModel):
    config_class = MHABMILConfig

    def __init__(self, config: MHABMILConfig, **kwargs):
        """
        Initialize MHABMILModel with the given config, allowing attribute overrides via kwargs.
        """

        self.config = config
        for k, v in kwargs.items():
            setattr(config, k, v)

        super().__init__(config)
        self.model = MHABMILSlideEncoder(
            in_dim=config.in_dim,
            embed_dim=config.embed_dim,
            n_heads=config.n_heads,
            head_dim=config.head_dim,
            dropout=config.dropout,
            gated=config.gated,
            num_classes=config.num_classes
        )
        self.forward = self.model.forward
        self.forward_attention = self.model.forward_attention
        self.forward_features = self.model.forward_features
        self.forward_head = self.model.forward_head
        self.initialize_classifier = self.model.initialize_classifier


AutoConfig.register(MHABMILConfig.model_type, MHABMILConfig)
AutoModel.register(MHABMILConfig, MHABMILModel)
