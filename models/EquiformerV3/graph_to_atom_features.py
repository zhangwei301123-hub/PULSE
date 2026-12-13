import os
import sys
import copy
from typing import Dict, Union

import torch
import torch.nn as nn
from torch_geometric.data import Data, Batch

# ================== 动态挂载路径 ==================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))

if project_root not in sys.path:
    sys.path.insert(0, project_root)

if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

try:
    from .equiformer_v3.equiformer_v3 import EquiformerV3_OC
except ImportError:
    from equiformer_v3.equiformer_v3 import EquiformerV3_OC

try:
    from models.modules.field_anchor_builder import AtomBondFieldAnchorBuilder
except ImportError:
    from modules.field_anchor_builder import AtomBondFieldAnchorBuilder


class EquiformerV3NodeEncoder(nn.Module):
    """
    FairChem-style EquiformerV3_OC wrapper.

    输入:
        z:     [N_total_atom]
        pos:   [N_total_atom, 3]
        batch: [N_total_atom]

    输出:
        atom_features: [N_total_atom, num_channels]

    说明:
        1. ED5-OE 为孤立小分子任务，因此关闭周期性边界条件。
        2. 当前阶段只提取原子级特征，不使用 energy / force / stress head。
        3. 后续 Electron Field Latent Module 将直接使用:
               atom_features
               atom_pos
               atom_batch
    """

    def __init__(self, equiformer_v3_args: Dict):
        super().__init__()

        cfg = copy.deepcopy(equiformer_v3_args)

        # ================== 小分子非周期体系设置 ==================
        cfg.setdefault("use_pbc", False)
        cfg.setdefault("use_pbc_single", False)
        cfg.setdefault("otf_graph", True)

        # ================== 当前不预测 energy / force / stress ==================
        cfg.setdefault("regress_forces", False)
        cfg.setdefault("regress_stress", False)
        cfg.setdefault("direct_prediction", True)

        self.backbone = EquiformerV3_OC(**cfg)
        self.out_dim = self.backbone.num_channels

    def _build_fairchem_data(
        self,
        z: torch.Tensor,
        pos: torch.Tensor,
        batch: torch.Tensor,
    ) -> Data:
        """
        将 PyG Batch 中的图数据转换为 EquiformerV3_OC 所需的数据格式。

        输入:
            z:     [N_total_atom]
            pos:   [N_total_atom, 3]
            batch: [N_total_atom]

        输出字段:
            atomic_numbers
            pos
            batch
            natoms
            cell
            pbc
        """

        if z.ndim != 1:
            raise ValueError(f"Expected z shape [N_atom], but got {tuple(z.shape)}.")

        if pos.ndim != 2 or pos.size(-1) != 3:
            raise ValueError(
                f"Expected pos shape [N_atom, 3], but got {tuple(pos.shape)}."
            )

        if batch.ndim != 1:
            raise ValueError(
                f"Expected batch shape [N_atom], but got {tuple(batch.shape)}."
            )

        if z.size(0) != pos.size(0) or z.size(0) != batch.size(0):
            raise ValueError(
                "z, pos and batch must contain the same number of atoms. "
                f"Got z={z.size(0)}, pos={pos.size(0)}, batch={batch.size(0)}."
            )

        if batch.numel() == 0:
            raise ValueError("Empty molecular batch is not allowed.")

        z = z.long()
        batch = batch.long()

        device = pos.device
        dtype = pos.dtype

        batch_size = int(batch.max().item()) + 1

        natoms = torch.bincount(
            batch,
            minlength=batch_size,
        ).long()

        # 非周期孤立分子仍构造 dummy cell / pbc，
        # 以满足 FairChem-style EquiformerV3 的输入接口。
        cell = torch.eye(
            3,
            device=device,
            dtype=dtype,
        ).unsqueeze(0).repeat(batch_size, 1, 1)

        pbc = torch.zeros(
            batch_size,
            3,
            device=device,
            dtype=torch.bool,
        )

        data = Data(
            atomic_numbers=z,
            pos=pos,
            batch=batch,
            natoms=natoms,
            cell=cell,
            pbc=pbc,
        )

        return data

    def forward(
        self,
        z: torch.Tensor,
        pos: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        """
        返回 EquiformerV3 提取的原子级 scalar features。

        输出:
            atom_features: [N_total_atom, C_atom]
        """

        fairchem_data = self._build_fairchem_data(
            z=z,
            pos=pos,
            batch=batch,
        )

        atom_features = self.backbone.forward_node_features(
            fairchem_data,
            return_equivariant=False,
        )

        if not torch.is_tensor(atom_features):
            raise TypeError(
                "forward_node_features(..., return_equivariant=False) "
                "should return a Tensor, but got "
                f"{type(atom_features)}."
            )

        if atom_features.ndim != 2:
            raise ValueError(
                "Expected atom_features shape [N_total_atom, C_atom], "
                f"but got {tuple(atom_features.shape)}."
            )

        return atom_features


class MolecularGraphToAtomFeatures(nn.Module):
    """
    新 idea 的第一阶段模型：

        3D Molecular Graph
                ↓
        EquiformerV3
                ↓
        Atom Features
                ↓
        Field Anchor Builder
                ↓
        Atomic-center anchors + Bond-center anchors

    输入:
        input_dict["graph"] 或 PyG Batch

    输出:
        output_dict = {
            # atom-level output
            "atom_features":      [N_total_atom, C_atom],
            "raw_atom_features":  [N_total_atom, C_equiformer],
            "atom_pos":           [N_total_atom, 3],
            "atom_z":             [N_total_atom],
            "atom_batch":         [N_total_atom],
            "ptr":                [B + 1],
            "num_graphs":         int,

            # field-anchor output
            "field_pos":          [M_total, 3],
            "field_type":         [M_total],
            "field_batch":        [M_total],
            "field_ptr":          [B + 1],

            # inferred bond output
            "bond_index":         [2, E_total],
            "bond_batch":         [E_total],

            # statistics
            "num_atom_anchors_per_graph":   [B],
            "num_bond_anchors_per_graph":   [B],
            "num_field_anchors_per_graph":  [B],
        }

    field_type:
        0 = atomic-center anchor
        1 = inferred bond-center anchor

    重要说明:
        当前模型不做:
            - graph-level pooling
            - molecular property prediction
            - electron density prediction

        它只负责生成后续 Electron Field Latent Module 所需的:
            1. 原子级表示
            2. 结构派生的 field anchor 位置
    """

    def __init__(self, config: Dict):
        super().__init__()

        # ============================================================
        # 1. EquiformerV3 atom encoder
        # ============================================================
        equiformer_v3_args = copy.deepcopy(
            config.get("equiformer_v3_args", {})
        )

        self.atom_encoder = EquiformerV3NodeEncoder(
            equiformer_v3_args=equiformer_v3_args
        )

        self.atom_feature_dim = self.atom_encoder.out_dim

        # 当前阶段默认不压缩 EquiformerV3 原始 atom features。
        # 后续当 Electron Field Module 确定后，再决定是否增加 adapter。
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

        # ============================================================
        # 2. Field Anchor Builder
        # ============================================================
        field_anchor_args = copy.deepcopy(
            config.get("field_anchor_args", {})
        )

        field_anchor_args.setdefault("coord_unit", "bohr")
        field_anchor_args.setdefault("bond_tolerance", 1.20)
        field_anchor_args.setdefault("add_atom_anchors", True)
        field_anchor_args.setdefault("add_bond_anchors", True)

        self.anchor_builder = AtomBondFieldAnchorBuilder(
            **field_anchor_args
        )

    def forward(
        self,
        input_data: Union[Dict[str, Batch], Batch],
    ) -> Dict[str, torch.Tensor]:
        """
        输入:
            input_data:
                形式 1:
                    {
                        "graph": PyG Batch,
                        "labels": Tensor
                    }

                形式 2:
                    PyG Batch

        输出:
            包含:
                atom features
                atom positions
                atom batch index
                field anchor positions
                field anchor types
                inferred bond index
        """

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

        # ============================================================
        # 1. EquiformerV3 atom encoding
        # ============================================================
        raw_atom_features = self.atom_encoder(
            z=atom_batch.z,
            pos=atom_batch.pos,
            batch=atom_batch.batch,
        )

        atom_features = self.atom_adapter(raw_atom_features)

        # ============================================================
        # 2. Build field anchors from z,pos,batch
        # ============================================================
        anchor_output = self.anchor_builder(
            z=atom_batch.z,
            pos=atom_batch.pos,
            batch=atom_batch.batch,
        )

        # ============================================================
        # 3. Unified output
        # ============================================================
        output_dict = {
            # atom-level information
            "atom_features": atom_features,
            "raw_atom_features": raw_atom_features,
            "atom_pos": atom_batch.pos,
            "atom_z": atom_batch.z,
            "atom_batch": atom_batch.batch,
            "ptr": atom_batch.ptr,
            "num_graphs": atom_batch.num_graphs,
        }

        # add field-anchor outputs
        output_dict.update(anchor_output)

        return output_dict