import copy
import math
import os
import sys
from typing import Dict, Union

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Batch
from torch_geometric.nn import radius_graph
from torch_scatter import scatter


if not hasattr(np, "math"):
    np.math = math


current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))

if project_root not in sys.path:
    sys.path.insert(0, project_root)

if current_dir not in sys.path:
    sys.path.insert(0, current_dir)


try:
    from .dig.threedgraph.method.spherenet.spherenet import SphereNet
    from .dig.threedgraph.utils import xyz_to_dat
except ImportError:
    from dig.threedgraph.method.spherenet.spherenet import SphereNet
    from dig.threedgraph.utils import xyz_to_dat

try:
    from models.modules.field_anchor_builder import AtomBondFieldAnchorBuilder
except ImportError:
    from modules.field_anchor_builder import AtomBondFieldAnchorBuilder


class SphereNetNodeEncoder(nn.Module):
    """
    Thin wrapper around the local SphereNet implementation.

    The bundled SphereNet returns graph-level predictions. For PULSE and
    atom-only graph pooling, this wrapper reuses its spherical message passing
    and aggregates the final edge messages to atom features:

        final edge messages e2 [E, hidden_channels]
        -> scatter over target atom i
        -> atom_features [N_atom, hidden_channels]
    """

    def __init__(self, spherenet_args: Dict):
        super().__init__()

        cfg = copy.deepcopy(spherenet_args)
        cfg.pop("output_dim", None)
        cfg.pop("head_input_dim", None)

        if "basis_emb_size" in cfg:
            basis_emb_size = cfg.pop("basis_emb_size")
            cfg.setdefault("basis_emb_size_dist", basis_emb_size)
            cfg.setdefault("basis_emb_size_angle", basis_emb_size)
            cfg.setdefault("basis_emb_size_torsion", basis_emb_size)

        cfg.setdefault("energy_and_force", False)
        cfg.setdefault("cutoff", 8.0)
        cfg.setdefault("num_layers", 6)
        cfg.setdefault("hidden_channels", 256)
        cfg.setdefault("out_channels", 1)
        cfg.setdefault("int_emb_size", 64)
        cfg.setdefault("basis_emb_size_dist", 8)
        cfg.setdefault("basis_emb_size_angle", 8)
        cfg.setdefault("basis_emb_size_torsion", 8)
        cfg.setdefault("out_emb_channels", 256)
        cfg.setdefault("num_spherical", 7)
        cfg.setdefault("num_radial", 6)
        cfg.setdefault("envelope_exponent", 5)
        cfg.setdefault("num_before_skip", 1)
        cfg.setdefault("num_after_skip", 2)
        cfg.setdefault("num_output_layers", 3)
        cfg.setdefault("output_init", "GlorotOrthogonal")
        cfg.setdefault("use_node_features", True)
        cfg.setdefault("use_extra_node_feature", False)
        cfg.setdefault("extra_node_feature_dim", 1)

        self.backbone = SphereNet(**cfg)
        self.out_dim = int(cfg["hidden_channels"])
        self.cutoff = float(cfg["cutoff"])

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

        z = z.long()
        batch = batch.long()
        num_nodes = z.size(0)

        edge_index = radius_graph(pos, r=self.cutoff, batch=batch)
        if edge_index.numel() == 0:
            return pos.new_zeros((num_nodes, self.out_dim))

        dist, angle, torsion, i, j, idx_kj, idx_ji = xyz_to_dat(
            pos,
            edge_index,
            num_nodes,
            use_torsion=True,
        )

        emb = self.backbone.emb(dist, angle, torsion, idx_kj)
        edge_features = self.backbone.init_e(z, None, emb, i, j)

        for update_e in self.backbone.update_es:
            edge_features = update_e(edge_features, emb, idx_kj, idx_ji)

        final_edge_messages = edge_features[1]
        atom_features = scatter(
            final_edge_messages,
            i,
            dim=0,
            dim_size=num_nodes,
            reduce="sum",
        )

        return atom_features


class MolecularGraphToAtomFeatures(nn.Module):
    """
    SphereNet graph encoder plus structural field anchor construction.
    """

    def __init__(self, config: Dict):
        super().__init__()

        spherenet_args = copy.deepcopy(config.get("spherenet_args", {}))

        self.atom_encoder = SphereNetNodeEncoder(
            spherenet_args=spherenet_args,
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
