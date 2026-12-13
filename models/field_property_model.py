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
    from models.EquiformerV3.graph_to_atom_features import MolecularGraphToAtomFeatures
except ImportError:
    from EquiformerV3.graph_to_atom_features import MolecularGraphToAtomFeatures

try:
    from models.electron_field_feature_encoder import ElectronFieldFeatureEncoder
except ImportError:
    from electron_field_feature_encoder import ElectronFieldFeatureEncoder

try:
    from models.simple_field_feature_encoder import SimpleFieldFeatureEncoder
except ImportError:
    from simple_field_feature_encoder import SimpleFieldFeatureEncoder


class PULSEFieldPropertyModel(nn.Module):
    """
    Field-feature property prediction model:

        molecular graph
            -> EquiformerV3 atom features
            -> atom/bond field anchors
            -> FieldEncoder
            -> field feature pooling
            -> property head

    This is experiment C when field_encoder_type="electron": Full FieldEncoder
    is trained directly with molecular property labels, without ED decoder or
    electron-density supervision.
    """

    def __init__(
        self,
        config: Dict,
        output_dim: int,
        normalizer=None,
    ):
        super().__init__()

        self.config = copy.deepcopy(config)

        self.graph_encoder = MolecularGraphToAtomFeatures(
            config=copy.deepcopy(config),
        )
        atom_dim = self.graph_encoder.output_dim

        field_encoder_type = config.get("field_encoder_type", "electron")
        self.field_encoder_type = field_encoder_type

        if field_encoder_type == "electron":
            field_encoder_cls = ElectronFieldFeatureEncoder
            field_encoder_args = copy.deepcopy(
                config.get("electron_field_encoder_args", {})
            )
        elif field_encoder_type in ["simple", "simple_mean", "no_field_encoder"]:
            field_encoder_cls = SimpleFieldFeatureEncoder
            field_encoder_args = copy.deepcopy(
                config.get("simple_field_encoder_args", {})
            )
        else:
            raise ValueError(
                "Unsupported field_encoder_type: "
                f"{field_encoder_type}. Expected one of "
                "'electron', 'simple', 'simple_mean', 'no_field_encoder'."
            )

        field_encoder_args.setdefault("atom_dim", atom_dim)
        field_encoder_args.setdefault("field_dim", 256)
        field_encoder_args.setdefault("num_field_types", 4)
        field_encoder_args.setdefault("interaction_radius", 5.0)
        field_encoder_args.setdefault("dropout", 0.1)
        field_encoder_args.setdefault("max_num_neighbors", 128)
        field_encoder_args.setdefault("eps", 1.0e-8)

        if field_encoder_type == "electron":
            field_encoder_args.setdefault("num_heads", 8)
            field_encoder_args.setdefault("num_gaussians", 32)
            field_encoder_args.setdefault("frame_radius", 5.0)
            field_encoder_args.setdefault("frame_max_num_neighbors", 32)
            field_encoder_args.setdefault("use_local_frame", False)

        self.field_encoder = field_encoder_cls(**field_encoder_args)
        self.field_dim = self.field_encoder.field_dim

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

        pooled_dim = self.field_dim * len(self.pooling)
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

    def _pool_field_features(
        self,
        field_features: torch.Tensor,
        field_batch: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        pooled = []

        if "sum" in self.pooling:
            pooled.append(
                scatter(
                    field_features,
                    field_batch,
                    dim=0,
                    dim_size=num_graphs,
                    reduce="sum",
                )
            )

        if "mean" in self.pooling:
            pooled.append(
                scatter(
                    field_features,
                    field_batch,
                    dim=0,
                    dim_size=num_graphs,
                    reduce="mean",
                )
            )

        if "max" in self.pooling:
            pooled.append(
                scatter(
                    field_features,
                    field_batch,
                    dim=0,
                    dim_size=num_graphs,
                    reduce="max",
                )
            )

        return torch.cat(pooled, dim=-1)

    def forward(self, input_data) -> torch.Tensor:
        if isinstance(input_data, dict):
            if "graph" not in input_data:
                raise KeyError("input_data must contain key 'graph'.")
            graph_batch = input_data["graph"]
            labels = input_data.get("labels", None)
        else:
            graph_batch = input_data
            labels = None

        graph_output = self.graph_encoder(
            {
                "graph": graph_batch,
                "labels": labels,
            }
        )

        field_output = self.field_encoder(
            atom_features=graph_output["atom_features"],
            atom_pos=graph_output["atom_pos"],
            atom_batch=graph_output["atom_batch"],
            field_pos=graph_output["field_pos"],
            field_type=graph_output["field_type"],
            field_batch=graph_output["field_batch"],
        )

        graph_features = self._pool_field_features(
            field_features=field_output["field_features"],
            field_batch=field_output["field_batch"],
            num_graphs=graph_output["num_graphs"],
        )

        return self.property_head(graph_features)
