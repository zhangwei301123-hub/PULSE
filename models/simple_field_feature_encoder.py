import torch
import torch.nn as nn

from torch_cluster import radius
from torch_scatter import scatter


class SimpleFieldFeatureEncoder(nn.Module):
    """
    Simple no-attention field feature baseline for ablation.

    This module intentionally removes ElectronFieldFeatureEncoder's key
    mechanisms: no field query attention, no local frame, no direction-aware
    geometry bias, and no FFN refinement. Each field anchor receives the mean of
    nearby atom features, then a small projection maps atom_dim to field_dim.
    """

    def __init__(
        self,
        atom_dim: int,
        field_dim: int = 256,
        num_field_types: int = 4,
        interaction_radius: float = 5.0,
        max_num_neighbors: int = 128,
        dropout: float = 0.0,
        eps: float = 1.0e-8,
    ):
        super().__init__()

        self.atom_dim = atom_dim
        self.field_dim = field_dim
        self.num_field_types = num_field_types
        self.interaction_radius = interaction_radius
        self.max_num_neighbors = max_num_neighbors
        self.eps = eps

        self.atom_proj = nn.Linear(atom_dim, field_dim)
        self.field_type_embedding = nn.Embedding(
            num_embeddings=num_field_types,
            embedding_dim=field_dim,
        )
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(field_dim)

    def forward(
        self,
        atom_features: torch.Tensor,
        atom_pos: torch.Tensor,
        atom_batch: torch.Tensor,
        field_pos: torch.Tensor,
        field_type: torch.Tensor,
        field_batch: torch.Tensor,
    ):
        if atom_features.ndim != 2:
            raise ValueError(
                f"Expected atom_features shape [N, C], got {tuple(atom_features.shape)}"
            )

        if field_pos.ndim != 2 or field_pos.size(-1) != 3:
            raise ValueError(
                f"Expected field_pos shape [M, 3], got {tuple(field_pos.shape)}"
            )

        if field_type.ndim != 1:
            raise ValueError(
                f"Expected field_type shape [M], got {tuple(field_type.shape)}"
            )

        if field_batch.ndim != 1:
            raise ValueError(
                f"Expected field_batch shape [M], got {tuple(field_batch.shape)}"
            )

        if field_pos.size(0) != field_type.size(0):
            raise ValueError(
                "field_pos and field_type must have same first dimension. "
                f"Got {field_pos.size(0)} and {field_type.size(0)}."
            )

        if field_pos.size(0) != field_batch.size(0):
            raise ValueError(
                "field_pos and field_batch must have same first dimension. "
                f"Got {field_pos.size(0)} and {field_batch.size(0)}."
            )

        num_field = field_pos.size(0)
        field_type = field_type.long().clamp(
            min=0,
            max=self.num_field_types - 1,
        )

        edge_index = radius(
            x=atom_pos,
            y=field_pos,
            r=self.interaction_radius,
            batch_x=atom_batch,
            batch_y=field_batch,
            max_num_neighbors=self.max_num_neighbors,
        )

        idx_field = edge_index[0]
        idx_atom = edge_index[1]

        pooled_atom = atom_features.new_zeros(num_field, atom_features.size(-1))

        if idx_field.numel() > 0:
            pooled_atom = scatter(
                atom_features[idx_atom],
                idx_field,
                dim=0,
                dim_size=num_field,
                reduce="mean",
            )

        field_features = self.atom_proj(pooled_atom)
        field_features = field_features + self.field_type_embedding(field_type)
        field_features = self.norm(self.dropout(field_features))

        return {
            "field_pos": field_pos,
            "field_features": field_features,
            "field_batch": field_batch,
            "field_type": field_type,
        }
