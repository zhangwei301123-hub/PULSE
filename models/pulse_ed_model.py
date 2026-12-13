import os
import sys
import copy
from typing import Dict, Any, Union

import torch
import torch.nn as nn
from torch_geometric.data import Batch


# ============================================================
# 动态挂载项目路径
# 当前文件:
#   PULSE/models/pulse_ed_model.py
# 项目根目录:
#   PULSE
# ============================================================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)

if project_root not in sys.path:
    sys.path.insert(0, project_root)

if current_dir not in sys.path:
    sys.path.insert(0, current_dir)


try:
    from models.EquiformerV3.graph_to_atom_features import (
        MolecularGraphToAtomFeatures,
    )
except ImportError:
    from EquiformerV3.graph_to_atom_features import (
        MolecularGraphToAtomFeatures,
    )


try:
    from models.electron_field_feature_encoder import (
        ElectronFieldFeatureEncoder,
    )
except ImportError:
    from electron_field_feature_encoder import (
        ElectronFieldFeatureEncoder,
    )


try:
    from models.simple_field_feature_encoder import (
        SimpleFieldFeatureEncoder,
    )
except ImportError:
    from simple_field_feature_encoder import (
        SimpleFieldFeatureEncoder,
    )


try:
    from models.continuous_ed_decoder import (
        ContinuousEDDecoder,
    )
except ImportError:
    from continuous_ed_decoder import (
        ContinuousEDDecoder,
    )


class PULSEEDModel(nn.Module):
    """
    PULSE electron-density prediction model.

    完整流程:

        3D Molecular Graph
            ↓
        MolecularGraphToAtomFeatures
            ↓
        atom_features + field anchors
            ↓
        ElectronFieldFeatureEncoder
            ↓
        field_features
            ↓
        ContinuousEDDecoder(query_pos)
            ↓
        density_pred

    输入:
        input_dict = {
            "graph": PyG Batch,

            "query_pos":   [K_total, 3],
            "query_batch": [K_total],

            # optional
            "density_label": [K_total, 1],
            "labels":        [B, target_dim],
        }

    输出:
        output_dict = {
            # ED prediction
            "density_pred":   [K_used, 1],
            "raw_density":    [K_used, 1],
            "query_features": [K_used, query_dim],
            "query_pos":      [K_used, 3],
            "query_batch":    [K_used],

            # query sampling information
            "query_indices":  [K_used],
            "num_query_used": int,

            # field representation
            "field_pos":      [M_total, 3],
            "field_features": [M_total, field_dim],
            "field_batch":    [M_total],
            "field_type":     [M_total],

            # atom representation
            "atom_features":     [N_total, C_atom],
            "raw_atom_features": [N_total, C_equiformer],
            "atom_pos":          [N_total, 3],
            "atom_z":            [N_total],
            "atom_batch":        [N_total],

            # auxiliary structural information
            "bond_index": [2, E_total],
            "bond_batch": [E_total],
            "field_ptr":  [B + 1],
            "ptr":        [B + 1],
        }

    注意:
        如果 ContinuousEDDecoder 在 train() 模式下启用了 query sampling，
        那么 K_used < K_total。

        训练 loss 应该使用:
            density_label_used = density_label[output["query_indices"]]
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__()

        self.config = copy.deepcopy(config)

        # ============================================================
        # 1. Graph encoder:
        #    EquiformerV3 + AtomBondFieldAnchorBuilder
        # ============================================================
        graph_encoder_config = copy.deepcopy(config)

        self.graph_encoder = MolecularGraphToAtomFeatures(
            config=graph_encoder_config,
        )

        atom_dim = self.graph_encoder.output_dim

        # ============================================================
        # 2. ElectronFieldFeatureEncoder
        # ============================================================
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

        self.field_encoder = field_encoder_cls(
            **field_encoder_args,
        )

        field_dim = self.field_encoder.field_dim

        # ============================================================
        # 3. ContinuousEDDecoder
        # ============================================================
        ed_decoder_args = copy.deepcopy(
            config.get("continuous_ed_decoder_args", {})
        )

        ed_decoder_args.setdefault("field_dim", field_dim)
        ed_decoder_args.setdefault("query_dim", field_dim)
        ed_decoder_args.setdefault("interaction_radius", 5.0)
        ed_decoder_args.setdefault("num_heads", 8)
        ed_decoder_args.setdefault("dropout", 0.1)
        ed_decoder_args.setdefault("max_num_neighbors", 128)
        ed_decoder_args.setdefault("num_gaussians", 32)
        ed_decoder_args.setdefault("frame_radius", 5.0)
        ed_decoder_args.setdefault("frame_max_num_neighbors", 32)
        ed_decoder_args.setdefault("eps", 1.0e-8)

        # 训练阶段 query sampling 的默认配置
        # 如果 config 中已提供，则不会覆盖。
        ed_decoder_args.setdefault("query_sample_size", 256)
        ed_decoder_args.setdefault("sample_queries_in_training", True)

        self.ed_decoder = ContinuousEDDecoder(
            **ed_decoder_args,
        )

        self.atom_dim = atom_dim
        self.field_dim = field_dim
        self.query_dim = self.ed_decoder.query_dim

    def forward(
        self,
        input_data: Union[Dict[str, torch.Tensor], Batch],
    ) -> Dict[str, torch.Tensor]:
        """
        Forward.

        推荐输入:
            input_data = {
                "graph": graph_batch,
                "query_pos": query_pos,
                "query_batch": query_batch,

                # optional
                "labels": labels,
                "density_label": density_label,
            }

        注意:
            PULSEEDModel 当前必须输入 query_pos / query_batch，
            因为它默认执行 ED prediction。
        """

        if isinstance(input_data, dict):
            if "graph" not in input_data:
                raise KeyError("input_data must contain key 'graph'.")

            if "query_pos" not in input_data:
                raise KeyError("input_data must contain key 'query_pos'.")

            if "query_batch" not in input_data:
                raise KeyError("input_data must contain key 'query_batch'.")

            graph_batch = input_data["graph"]
            query_pos = input_data["query_pos"]
            query_batch = input_data["query_batch"]

        else:
            raise TypeError(
                "PULSEEDModel expects input_data to be a dict containing "
                "'graph', 'query_pos', and 'query_batch'."
            )

        # ============================================================
        # 1. Graph encoder:
        #    graph -> atom_features + field anchors
        # ============================================================
        graph_output = self.graph_encoder(
            {
                "graph": graph_batch,
                "labels": input_data.get("labels", None),
            }
        )

        # ============================================================
        # 2. Electron field feature encoding:
        #    atom_features + field anchors -> field_features
        # ============================================================
        field_output = self.field_encoder(
            atom_features=graph_output["atom_features"],
            atom_pos=graph_output["atom_pos"],
            atom_batch=graph_output["atom_batch"],
            field_pos=graph_output["field_pos"],
            field_type=graph_output["field_type"],
            field_batch=graph_output["field_batch"],
        )

        # ============================================================
        # 3. Continuous ED decoding:
        #    field_features + query_pos -> density_pred
        # ============================================================
        decoder_output = self.ed_decoder(
            field_output=field_output,
            query_pos=query_pos,
            query_batch=query_batch,
        )

        # ============================================================
        # 4. Merge outputs
        # ============================================================
        output_dict = {}

        # ============================================================
        # 4.1 Atom-level outputs
        # ============================================================
        output_dict.update(
            {
                "atom_features": graph_output["atom_features"],
                "raw_atom_features": graph_output["raw_atom_features"],
                "atom_pos": graph_output["atom_pos"],
                "atom_z": graph_output["atom_z"],
                "atom_batch": graph_output["atom_batch"],
                "ptr": graph_output["ptr"],
                "num_graphs": graph_output["num_graphs"],
            }
        )

        # ============================================================
        # 4.2 Structural field-anchor outputs from graph encoder
        # ============================================================
        output_dict.update(
            {
                "field_ptr": graph_output["field_ptr"],
                "bond_index": graph_output["bond_index"],
                "bond_batch": graph_output["bond_batch"],
                "num_atom_anchors_per_graph": graph_output[
                    "num_atom_anchors_per_graph"
                ],
                "num_bond_anchors_per_graph": graph_output[
                    "num_bond_anchors_per_graph"
                ],
                "num_field_anchors_per_graph": graph_output[
                    "num_field_anchors_per_graph"
                ],
            }
        )

        # ============================================================
        # 4.3 Field feature outputs
        # ============================================================
        output_dict.update(
            {
                "field_pos": field_output["field_pos"],
                "field_features": field_output["field_features"],
                "field_batch": field_output["field_batch"],
                "field_type": field_output["field_type"],
            }
        )

        # ============================================================
        # 4.4 Query / density outputs
        # ============================================================
        output_dict.update(
            {
                "query_pos": decoder_output["query_pos"],
                "query_batch": decoder_output["query_batch"],
                "query_features": decoder_output["query_features"],
                "density_pred": decoder_output["density_pred"],
                "raw_density": decoder_output["raw_density"],
            }
        )

        # Optional decoder diagnostics / physics quantities.
        # These are required by training losses such as charge conservation.
        for key in [
            "primitive_amplitude",
            "primitive_beta",
            "raw_primitive_amplitude",
            "raw_primitive_beta",
            "primitive_electron_count",
            "query_field_edge_index",
        ]:
            if key in decoder_output:
                output_dict[key] = decoder_output[key]

        # ============================================================
        # 4.5 Query sampling outputs
        # ============================================================
        if "query_indices" in decoder_output:
            output_dict["query_indices"] = decoder_output["query_indices"]

        else:
            # 兼容旧版 decoder：如果没有 query_indices，则默认使用全部 query points。
            output_dict["query_indices"] = torch.arange(
                query_pos.size(0),
                device=query_pos.device,
                dtype=torch.long,
            )

        if "num_query_used" in decoder_output:
            output_dict["num_query_used"] = decoder_output["num_query_used"]
        else:
            output_dict["num_query_used"] = output_dict["query_pos"].size(0)

        return output_dict

    def count_parameters(self, trainable_only: bool = True) -> int:
        """
        Count parameters.

        Args:
            trainable_only:
                True:  only count parameters with requires_grad=True
                False: count all parameters
        """

        if trainable_only:
            return sum(
                p.numel() for p in self.parameters() if p.requires_grad
            )

        return sum(p.numel() for p in self.parameters())
