import os
import sys
import copy
import torch
import torch.nn as nn
from torch_scatter import scatter
from torch_geometric.data import Data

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


class EquiformerV3NodeEncoder(nn.Module):
    """
    Wrapper for FairChem-style EquiformerV3_OC.

    输入:
        z:     [N_atom]
        pos:   [N_atom, 3]
        batch: [N_atom]

    输出:
        x_scalar: [N_atom, num_channels]

    说明:
        1. ED5-OE 是小分子任务，所以 use_pbc=False。
        2. 这里只提取 node feature，不使用原始 energy/force/stress head。
        3. 内部调用 EquiformerV3_OC.forward_node_features()。
    """

    def __init__(self, equiformer_v3_args):
        super().__init__()

        cfg = copy.deepcopy(equiformer_v3_args)

        # ================== 小分子任务默认设置 ==================
        cfg.setdefault("use_pbc", False)
        cfg.setdefault("use_pbc_single", False)
        cfg.setdefault("otf_graph", True)

        # ================== ED5-OE 只做 property prediction ==================
        cfg.setdefault("regress_forces", False)
        cfg.setdefault("regress_stress", False)
        cfg.setdefault("direct_prediction", True)

        self.backbone = EquiformerV3_OC(**cfg)
        self.out_dim = self.backbone.num_channels

        # 兼容你原来 UniField 代码中的 self.equiformer.scale
        self.scale = None

    def _build_fairchem_data(self, z, pos, batch):
        """
        将 PyG atom_batch 转成 FairChem / OC 风格 data。

        需要字段:
            data.atomic_numbers
            data.pos
            data.batch
            data.natoms
            data.cell
            data.pbc
        """

        z = z.long()
        batch = batch.long()

        device = pos.device
        dtype = pos.dtype

        if batch.numel() == 0:
            raise ValueError("Empty molecular batch is not allowed.")

        batch_size = int(batch.max().item()) + 1

        natoms = torch.bincount(
            batch,
            minlength=batch_size,
        ).long()

        # 小分子无 PBC，构造 dummy cell / pbc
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

    def forward(self, z, pos, batch, return_equivariant=False):
        data = self._build_fairchem_data(
            z=z,
            pos=pos,
            batch=batch,
        )

        return self.backbone.forward_node_features(
            data,
            return_equivariant=return_equivariant,
        )

    def scale_scatter(self, x, batch, dim=0):
        """
        兼容你原来代码中的:
            self.equiformer.scale_scatter(...)
        """
        return scatter(
            x,
            batch,
            dim=dim,
            reduce="sum",
        )


class ED5EquiformerV3Net(nn.Module):
    """
    EquiformerV3 atom-only baseline for ED5-OE.

    输入:
        input_dict["graph"]

    忽略:
        input_dict["point_cloud"]

    输出:
        [B, output_dim]
    """

    def __init__(self, config, output_dim=7, normalizer=None):
        super().__init__()

        # ================== normalizer buffer ==================
        if normalizer is not None:
            self.register_buffer("mean", normalizer["mean"])
            self.register_buffer("std", normalizer["std"])
        else:
            self.register_buffer("mean", torch.zeros(output_dim))
            self.register_buffer("std", torch.ones(output_dim))

        equiformer_v3_args = copy.deepcopy(config.get("equiformer_v3_args", {}))

        # ================== EquiformerV3 atomic encoder ==================
        self.equiformer = EquiformerV3NodeEncoder(equiformer_v3_args)
        self.equiformer_dim = self.equiformer.out_dim

        self.num_tasks = output_dim
        self.head_input_dim = config.get("head_input_dim", 64)

        # ================== atom-level projection ==================
        self.atom_proj = nn.Sequential(
            nn.Linear(self.equiformer_dim, self.equiformer_dim // 2),
            nn.SiLU(),
            nn.Linear(self.equiformer_dim // 2, self.head_input_dim),
        )

        # ================== independent multi-task heads ==================
        self.independent_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.head_input_dim * 3, 64),
                nn.SiLU(),
                nn.Linear(64, 32),
                nn.SiLU(),
                nn.Linear(32, 1),
            )
            for _ in range(self.num_tasks)
        ])

    def forward(self, input_dict):

        if isinstance(input_dict, dict):
            atom_batch = input_dict["graph"]
        else:
            atom_batch = input_dict

        # ================== EquiformerV3 atom encoding ==================
        x_atom = self.equiformer(
            z=atom_batch.z,
            pos=atom_batch.pos,
            batch=atom_batch.batch,
        )

        # x_atom: [N_atom, equiformer_dim]
        pred_atom = self.atom_proj(x_atom)

        # ================== graph-level pooling ==================
        out_sum = self.equiformer.scale_scatter(
            pred_atom,
            atom_batch.batch,
            dim=0,
        )

        out_mean = scatter(
            pred_atom,
            atom_batch.batch,
            dim=0,
            reduce="mean",
        )

        out_max = scatter(
            pred_atom,
            atom_batch.batch,
            dim=0,
            reduce="max",
        )

        out = torch.cat(
            [out_sum, out_mean, out_max],
            dim=-1,
        )

        task_outputs = [head(out) for head in self.independent_heads]
        out = torch.cat(task_outputs, dim=1)

        return out