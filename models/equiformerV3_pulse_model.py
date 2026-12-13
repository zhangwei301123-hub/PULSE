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


class EquiformerV3PULSEModel(nn.Module):
    """
    EquiformerV3 + PULSE property model.

    PULSE = Plug-in Unified Local Spatial Electron-density Encoder.

        molecular graph
            -> one shared EquiformerV3 atom encoder
            -> atom_features and atom/bond field anchors

        atom branch:
            atom_features -> atom pooling -> atom_graph_embedding

        field branch:
            atom_features + field anchors -> FieldEncoder
            -> field pooling -> field_graph_embedding

        fusion:
            adaptive gate(atom_graph_embedding, field_graph_embedding)
            -> property head

    This model keeps the EquiformerV3 atom branch and adds PULSE as a
    density-informed spatial field branch.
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
        self.atom_dim = atom_dim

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
        field_encoder_args.setdefault("num_field_types", 6)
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
        default_pooling = head_args.get("pooling", ["sum", "mean", "max"])
        self.atom_pooling = self._normalize_pooling(
            head_args.get("atom_pooling", default_pooling),
            name="atom_pooling",
        )
        self.field_pooling = self._normalize_pooling(
            head_args.get("field_pooling", default_pooling),
            name="field_pooling",
        )

        hidden_dims = head_args.get("hidden_dims", [256, 128])
        dropout = float(head_args.get("dropout", 0.1))

        atom_graph_dim = self.atom_dim * len(self.atom_pooling)
        field_graph_dim = self.field_dim * len(self.field_pooling)

        self.fusion_type = head_args.get("fusion_type", "adaptive_gate")
        if self.fusion_type == "concat":
            fusion_dim = atom_graph_dim + field_graph_dim
            self.atom_fusion_proj = nn.Identity()
            self.field_fusion_proj = nn.Identity()
            self.gate_mlp = None
        elif self.fusion_type == "adaptive_gate":
            default_fusion_dim = hidden_dims[0] if len(hidden_dims) > 0 else 256
            fusion_dim = int(head_args.get("fusion_dim", default_fusion_dim))
            gate_hidden_dim = int(head_args.get("gate_hidden_dim", fusion_dim))
            gate_dropout = float(head_args.get("gate_dropout", dropout))

            self.atom_fusion_proj = nn.Sequential(
                nn.LayerNorm(atom_graph_dim),
                nn.Linear(atom_graph_dim, fusion_dim),
            )
            self.field_fusion_proj = nn.Sequential(
                nn.LayerNorm(field_graph_dim),
                nn.Linear(field_graph_dim, fusion_dim),
            )

            gate_layers = [
                nn.LayerNorm(2 * fusion_dim),
                nn.Linear(2 * fusion_dim, gate_hidden_dim),
                nn.SiLU(),
            ]
            if gate_dropout > 0:
                gate_layers.append(nn.Dropout(gate_dropout))
            gate_layers.append(nn.Linear(gate_hidden_dim, fusion_dim))
            self.gate_mlp = nn.Sequential(*gate_layers)
        elif self.fusion_type == "field_only":
            default_fusion_dim = hidden_dims[0] if len(hidden_dims) > 0 else 256
            fusion_dim = int(head_args.get("fusion_dim", default_fusion_dim))
            self.atom_fusion_proj = None
            self.field_fusion_proj = nn.Sequential(
                nn.LayerNorm(field_graph_dim),
                nn.Linear(field_graph_dim, fusion_dim),
            )
            self.gate_mlp = None
        else:
            raise ValueError(
                "Unsupported property_head_args.fusion_type: "
                f"{self.fusion_type}. Expected 'adaptive_gate', 'concat', "
                "or 'field_only'."
            )

        self.fusion_dim = fusion_dim
        self.latest_fusion_gate = None

        self.property_head = self._build_mlp(
            input_dim=fusion_dim,
            hidden_dims=hidden_dims,
            output_dim=output_dim,
            dropout=dropout,
        )
        self.output_dim = output_dim

    @staticmethod
    def _normalize_pooling(pooling, name: str) -> List[str]:
        if isinstance(pooling, str):
            pooling = [pooling]

        allowed_pooling = {"sum", "mean", "max"}
        invalid_pooling = sorted(set(pooling) - allowed_pooling)
        if invalid_pooling:
            raise ValueError(
                f"Unsupported {name} modes: {invalid_pooling}. "
                f"Expected subset of {sorted(allowed_pooling)}."
            )
        if len(pooling) == 0:
            raise ValueError(f"property_head_args.{name} cannot be empty.")

        return list(pooling)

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

    @staticmethod
    def _pool_features(
        features: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
        pooling: List[str],
    ) -> torch.Tensor:
        pooled = []

        if "sum" in pooling:
            pooled.append(
                scatter(
                    features,
                    batch,
                    dim=0,
                    dim_size=num_graphs,
                    reduce="sum",
                )
            )

        if "mean" in pooling:
            pooled.append(
                scatter(
                    features,
                    batch,
                    dim=0,
                    dim_size=num_graphs,
                    reduce="mean",
                )
            )

        if "max" in pooling:
            pooled.append(
                scatter(
                    features,
                    batch,
                    dim=0,
                    dim_size=num_graphs,
                    reduce="max",
                )
            )

        return torch.cat(pooled, dim=-1)

    def _fuse_graph_features(
        self,
        atom_graph_features: torch.Tensor,
        field_graph_features: torch.Tensor,
    ) -> torch.Tensor:
        if self.fusion_type == "concat":
            return torch.cat(
                [atom_graph_features, field_graph_features],
                dim=-1,
            )
        if self.fusion_type == "field_only":
            return self.field_fusion_proj(field_graph_features)

        atom_proj = self.atom_fusion_proj(atom_graph_features)
        field_proj = self.field_fusion_proj(field_graph_features)
        gate = torch.sigmoid(
            self.gate_mlp(torch.cat([atom_proj, field_proj], dim=-1))
        )
        self.latest_fusion_gate = gate.detach()

        return gate * atom_proj + (1.0 - gate) * field_proj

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

        atom_graph_features = self._pool_features(
            features=graph_output["atom_features"],
            batch=graph_output["atom_batch"],
            num_graphs=graph_output["num_graphs"],
            pooling=self.atom_pooling,
        )

        field_output = self.field_encoder(
            atom_features=graph_output["atom_features"],
            atom_pos=graph_output["atom_pos"],
            atom_batch=graph_output["atom_batch"],
            field_pos=graph_output["field_pos"],
            field_type=graph_output["field_type"],
            field_batch=graph_output["field_batch"],
        )

        field_graph_features = self._pool_features(
            features=field_output["field_features"],
            batch=field_output["field_batch"],
            num_graphs=graph_output["num_graphs"],
            pooling=self.field_pooling,
        )

        fusion_features = self._fuse_graph_features(
            atom_graph_features=atom_graph_features,
            field_graph_features=field_graph_features,
        )

        return self.property_head(fusion_features)


# Backward-compatible alias for old configs and checkpoints.
PULSEFusionPropertyModel = EquiformerV3PULSEModel
