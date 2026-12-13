import copy
import os
import sys
from typing import Dict, Union

import torch
import torch.nn as nn
from torch_geometric.data import Batch


current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))

if project_root not in sys.path:
    sys.path.insert(0, project_root)

if current_dir not in sys.path:
    sys.path.insert(0, current_dir)


try:
    from .nets.graph_attention_transformer import GraphAttentionTransformer
except ImportError:
    from nets.graph_attention_transformer import GraphAttentionTransformer

try:
    from models.modules.field_anchor_builder import AtomBondFieldAnchorBuilder
except ImportError:
    from modules.field_anchor_builder import AtomBondFieldAnchorBuilder


class EquiformerNodeEncoder(nn.Module):
    """
    Thin wrapper around the local Equiformer implementation.

    Inputs:
        z:     [N_total_atom]
        pos:   [N_total_atom, 3]
        batch: [N_total_atom]

    Returns:
        atom_features: [N_total_atom, irreps_feature.dim]
    """

    def __init__(self, equiformer_args: Dict):
        super().__init__()

        cfg = copy.deepcopy(equiformer_args)
        cfg.pop("output_dim", None)
        cfg.pop("head_input_dim", None)

        self.backbone = GraphAttentionTransformer(**cfg)
        self.out_dim = self.backbone.irreps_feature.dim

    def forward(
        self,
        z: torch.Tensor,
        pos: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        if z.ndim != 1:
            raise ValueError(f"Expected z shape [N_atom], got {tuple(z.shape)}.")

        if pos.ndim != 2 or pos.size(-1) != 3:
            raise ValueError(f"Expected pos shape [N_atom, 3], got {tuple(pos.shape)}.")

        if batch.ndim != 1:
            raise ValueError(f"Expected batch shape [N_atom], got {tuple(batch.shape)}.")

        if z.size(0) != pos.size(0) or z.size(0) != batch.size(0):
            raise ValueError(
                "z, pos and batch must contain the same number of atoms. "
                f"Got z={z.size(0)}, pos={pos.size(0)}, batch={batch.size(0)}."
            )

        atom_features = self.backbone(
            f_in=None,
            pos=pos,
            batch=batch.long(),
            node_atom=z.long(),
            return_node_feats=True,
        )

        if not torch.is_tensor(atom_features):
            raise TypeError(
                "Equiformer return_node_feats=True should return a Tensor, "
                f"got {type(atom_features)}."
            )

        if atom_features.ndim != 2:
            raise ValueError(
                "Expected atom_features shape [N_total_atom, C_atom], "
                f"got {tuple(atom_features.shape)}."
            )

        return atom_features


class MolecularGraphToAtomFeatures(nn.Module):
    """
    Equiformer graph encoder plus structural field anchor construction.
    This mirrors models/EquiformerV3/graph_to_atom_features.py so the same
    PULSE field branch can be reused with a different atom backbone.
    """

    def __init__(self, config: Dict):
        super().__init__()

        equiformer_args = copy.deepcopy(config.get("equiformer_args", {}))

        self.atom_encoder = EquiformerNodeEncoder(
            equiformer_args=equiformer_args,
        )
        self.atom_feature_dim = self.atom_encoder.out_dim

        requested_dim = config.get("atom_feature_dim", None)
        if requested_dim is None or requested_dim == self.atom_feature_dim:
            self.atom_adapter = nn.Identity()
            self.output_dim = self.atom_feature_dim
        else:
            self.atom_adapter = nn.Sequential(
                nn.LayerNorm(self.atom_feature_dim),
                nn.Linear(self.atom_feature_dim, requested_dim),
            )
            self.output_dim = requested_dim

        field_anchor_args = copy.deepcopy(config.get("field_anchor_args", {}))
        field_anchor_args.setdefault("coord_unit", "bohr")
        field_anchor_args.setdefault("bond_tolerance", 1.20)
        field_anchor_args.setdefault("add_atom_anchors", True)
        field_anchor_args.setdefault("add_bond_anchors", True)

        self.anchor_builder = AtomBondFieldAnchorBuilder(**field_anchor_args)

    def forward(
        self,
        input_data: Union[Dict[str, Batch], Batch],
    ) -> Dict[str, torch.Tensor]:
        if isinstance(input_data, dict):
            atom_batch = input_data["graph"]
        else:
            atom_batch = input_data

        required_fields = ["z", "pos", "batch"]
        for field in required_fields:
            if not hasattr(atom_batch, field):
                raise AttributeError(
                    f"Input graph batch does not contain required field: {field}"
                )

        raw_atom_features = self.atom_encoder(
            z=atom_batch.z,
            pos=atom_batch.pos,
            batch=atom_batch.batch,
        )
        atom_features = self.atom_adapter(raw_atom_features)

        anchor_output = self.anchor_builder(
            z=atom_batch.z,
            pos=atom_batch.pos,
            batch=atom_batch.batch,
        )

        if hasattr(atom_batch, "num_graphs"):
            num_graphs = atom_batch.num_graphs
        else:
            num_graphs = int(atom_batch.batch.max().item()) + 1

        output_dict = {
            "atom_features": atom_features,
            "raw_atom_features": raw_atom_features,
            "atom_pos": atom_batch.pos,
            "atom_z": atom_batch.z,
            "atom_batch": atom_batch.batch,
            "ptr": atom_batch.ptr,
            "num_graphs": num_graphs,
        }
        output_dict.update(anchor_output)

        return output_dict
