import copy
import os
import sys
from typing import Dict, Union

import torch
import torch.nn as nn
from torch_geometric.data import Batch, Data


current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))

if project_root not in sys.path:
    sys.path.insert(0, project_root)

if current_dir not in sys.path:
    sys.path.insert(0, current_dir)


try:
    from .nets.equiformer_v2.equiformer_v2 import EquiformerV2
except ImportError:
    from nets.equiformer_v2.equiformer_v2 import EquiformerV2

try:
    from models.modules.field_anchor_builder import AtomBondFieldAnchorBuilder
except ImportError:
    from modules.field_anchor_builder import AtomBondFieldAnchorBuilder


class EquiformerV2NodeEncoder(nn.Module):
    """
    Thin wrapper around the local EquiformerV2 implementation.

    The local EquiformerV2 backbone returns node SO(3) embeddings with shape
    [N_atom, num_spherical_coefficients, sphere_channels]. For scalar molecular
    property prediction and PULSE, we use the l=0 scalar channel:
    atom_features = node_embedding[:, 0, :].
    """

    def __init__(self, equiformer_v2_args: Dict):
        super().__init__()

        cfg = copy.deepcopy(equiformer_v2_args)
        cfg.pop("output_dim", None)
        cfg.pop("head_input_dim", None)

        cfg.setdefault("num_targets", 1)
        cfg.setdefault("use_pbc", False)
        cfg.setdefault("otf_graph", True)
        cfg.setdefault("max_neighbors", 20)
        cfg.setdefault("max_radius", 12.0)
        cfg.setdefault("max_num_elements", 90)

        cfg.setdefault("num_layers", 4)
        cfg.setdefault("sphere_channels", 64)
        cfg.setdefault("attn_hidden_channels", 64)
        cfg.setdefault("num_heads", 8)
        cfg.setdefault("attn_alpha_channels", 64)
        cfg.setdefault("attn_value_channels", 16)
        cfg.setdefault("ffn_hidden_channels", 128)
        cfg.setdefault("norm_type", "layer_norm_sh")

        cfg.setdefault("lmax_list", [4])
        cfg.setdefault("mmax_list", [2])
        cfg.setdefault("grid_resolution", 18)
        cfg.setdefault("num_sphere_samples", 128)

        cfg.setdefault("edge_channels", 128)
        cfg.setdefault("use_atom_edge_embedding", True)
        cfg.setdefault("share_atom_edge_embedding", False)
        cfg.setdefault("use_m_share_rad", False)
        cfg.setdefault("distance_function", "gaussian")
        cfg.setdefault("num_distance_basis", 512)

        cfg.setdefault("attn_activation", "silu")
        cfg.setdefault("use_s2_act_attn", False)
        cfg.setdefault("use_attn_renorm", True)
        cfg.setdefault("ffn_activation", "silu")
        cfg.setdefault("use_gate_act", False)
        cfg.setdefault("use_grid_mlp", True)
        cfg.setdefault("use_sep_s2_act", True)

        cfg.setdefault("alpha_drop", 0.1)
        cfg.setdefault("drop_path_rate", 0.05)
        cfg.setdefault("proj_drop", 0.0)
        cfg.setdefault("weight_init", "uniform")

        self.backbone = EquiformerV2(**cfg)
        # OCP/FairChem BaseModel's conditional_grad wrapper expects these
        # attributes even though this project only predicts scalar properties.
        self.backbone.regress_forces = False
        self.backbone.direct_forces = False
        self.backbone.grad_forces = False
        self.out_dim = int(cfg["sphere_channels"])

    @staticmethod
    def _build_backbone_data(
        z: torch.Tensor,
        pos: torch.Tensor,
        batch: torch.Tensor,
    ) -> Data:
        data = Data(
            z=z.long(),
            atomic_numbers=z.long(),
            pos=pos,
            batch=batch.long(),
        )
        data.natoms = torch.bincount(batch.long()).to(batch.device)
        return data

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

        backbone_data = self._build_backbone_data(z=z, pos=pos, batch=batch)
        node_embeddings = self.backbone(backbone_data)

        if not torch.is_tensor(node_embeddings):
            raise TypeError(
                "EquiformerV2 backbone should return a Tensor, "
                f"got {type(node_embeddings)}."
            )

        if node_embeddings.ndim == 3:
            atom_features = node_embeddings[:, 0, :]
        elif node_embeddings.ndim == 2:
            atom_features = node_embeddings
        else:
            raise ValueError(
                "Expected EquiformerV2 node embeddings with shape "
                "[N_atom, C] or [N_atom, C_sh, C], "
                f"got {tuple(node_embeddings.shape)}."
            )

        return atom_features


class MolecularGraphToAtomFeatures(nn.Module):
    """
    EquiformerV2 graph encoder plus structural field anchor construction.
    This mirrors the EquiformerV3 wrapper so PULSE can reuse the same field
    branch with a different atom backbone.
    """

    def __init__(self, config: Dict):
        super().__init__()

        equiformer_v2_args = copy.deepcopy(config.get("equiformer_v2_args", {}))

        self.atom_encoder = EquiformerV2NodeEncoder(
            equiformer_v2_args=equiformer_v2_args,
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
