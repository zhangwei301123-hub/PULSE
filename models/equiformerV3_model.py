import copy
import os
import sys
from typing import Dict, List

import torch
import torch.nn as nn
from torch_scatter import scatter


current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)

if project_root in sys.path:
    sys.path.remove(project_root)
sys.path.insert(0, project_root)


try:
    from models.EquiformerV3.graph_to_atom_features import EquiformerV3NodeEncoder
except ImportError:
    from EquiformerV3.graph_to_atom_features import EquiformerV3NodeEncoder


class EquiformerV3Model(nn.Module):
    """
    EquiformerV3 atom-only property prediction model:

        molecular graph -> EquiformerV3 atom features -> graph pooling -> MLP head

    This model intentionally does not build field anchors, use FieldEncoder, or
    predict electron density. It is the plain EquiformerV3 baseline for
    comparing against EquiformerV3 + PULSE.
    """

    def __init__(
        self,
        config: Dict,
        output_dim: int,
        normalizer=None,
    ):
        super().__init__()

        equiformer_v3_args = copy.deepcopy(
            config.get("equiformer_v3_args", {})
        )

        self.atom_encoder = EquiformerV3NodeEncoder(
            equiformer_v3_args=equiformer_v3_args,
        )

        atom_dim = self.atom_encoder.out_dim
        requested_dim = config.get("atom_feature_dim", None)

        if requested_dim is None or requested_dim == atom_dim:
            self.atom_adapter = nn.Identity()
            self.atom_dim = atom_dim
        else:
            self.atom_adapter = nn.Sequential(
                nn.LayerNorm(atom_dim),
                nn.Linear(atom_dim, requested_dim),
            )
            self.atom_dim = requested_dim

        head_args = copy.deepcopy(config.get("property_head_args", {}))

        self.pooling = head_args.get("pooling", ["sum", "mean", "max"])
        if isinstance(self.pooling, str):
            self.pooling = [self.pooling]

        allowed_pooling = {"sum", "mean", "max"}
        invalid_pooling = sorted(set(self.pooling) - allowed_pooling)
        if invalid_pooling:
            raise ValueError(
                "Unsupported pooling modes: "
                f"{invalid_pooling}. Expected subset of {sorted(allowed_pooling)}."
            )

        if len(self.pooling) == 0:
            raise ValueError("property_head_args.pooling cannot be empty.")

        hidden_dims = head_args.get("hidden_dims", [256, 128])
        dropout = float(head_args.get("dropout", 0.1))

        pooled_dim = self.atom_dim * len(self.pooling)
        self.property_head = self._build_mlp(
            input_dim=pooled_dim,
            hidden_dims=hidden_dims,
            output_dim=output_dim,
            dropout=dropout,
        )

        self.output_dim = output_dim

    @staticmethod
    def _build_mlp(
        input_dim: int,
        hidden_dims: List[int],
        output_dim: int,
        dropout: float,
    ) -> nn.Module:
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.LayerNorm(prev_dim),
                    nn.Linear(prev_dim, hidden_dim),
                    nn.SiLU(),
                ]
            )
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        layers.extend(
            [
                nn.LayerNorm(prev_dim),
                nn.Linear(prev_dim, output_dim),
            ]
        )

        return nn.Sequential(*layers)

    def _pool_atom_features(
        self,
        atom_features: torch.Tensor,
        atom_batch: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        pooled = []

        if "sum" in self.pooling:
            pooled.append(
                scatter(
                    atom_features,
                    atom_batch,
                    dim=0,
                    dim_size=num_graphs,
                    reduce="sum",
                )
            )

        if "mean" in self.pooling:
            pooled.append(
                scatter(
                    atom_features,
                    atom_batch,
                    dim=0,
                    dim_size=num_graphs,
                    reduce="mean",
                )
            )

        if "max" in self.pooling:
            pooled.append(
                scatter(
                    atom_features,
                    atom_batch,
                    dim=0,
                    dim_size=num_graphs,
                    reduce="max",
                )
            )

        return torch.cat(pooled, dim=-1)

    def forward(self, input_data) -> torch.Tensor:
        if isinstance(input_data, dict):
            graph_batch = input_data["graph"]
        else:
            graph_batch = input_data

        atom_features = self.atom_encoder(
            z=graph_batch.z,
            pos=graph_batch.pos,
            batch=graph_batch.batch,
        )
        atom_features = self.atom_adapter(atom_features)

        if hasattr(graph_batch, "num_graphs"):
            num_graphs = graph_batch.num_graphs
        else:
            num_graphs = int(graph_batch.batch.max().item()) + 1

        graph_features = self._pool_atom_features(
            atom_features=atom_features,
            atom_batch=graph_batch.batch,
            num_graphs=num_graphs,
        )

        return self.property_head(graph_features)


# Backward-compatible alias for old configs and checkpoints.
EquiformerV3PropertyModel = EquiformerV3Model
