import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_cluster import radius
from torch_scatter import scatter


class ContinuousEDDecoder(nn.Module):
    """
    Physics-guided Continuous Electron Density Decoder.

    当前版本:
        PrimitiveEDDecoder + Gaussian basis + atomic/bond field anchors

    输入:
        field_output:
            {
                "field_pos":      [M_field, 3],
                "field_features": [M_field, C_field],
                "field_batch":    [M_field],
                "field_type":     [M_field], optional
            }

        query_pos:   [K_query, 3]
        query_batch: [K_query]

    输出:
        output_dict:
            {
                "query_pos":       [K_used, 3],
                "query_batch":     [K_used],
                "query_features":  [K_used, query_dim], compatibility only,
                "density_pred":    [K_used, 1],
                "raw_density":     [K_used, 1],

                "query_indices":   [K_used],
                "num_query_used":  int,

                "primitive_amplitude": [M_field, P],
                "primitive_beta":      [M_field, P],
                "primitive_electron_count": [B],
            }

    物理形式:
        rho(r) = sum_m sum_p A_{m,p} * G(r; s_m, beta_{m,p})

        G(r; s, beta) = (beta / pi)^(3/2) * exp(-beta * ||r - s||^2)

    解释:
        s_m:
            field anchor 位置，包括原子中心和键中心。

        A_{m,p}:
            第 m 个 anchor 的第 p 个 Gaussian primitive 的积分强度。
            若使用 normalized Gaussian，则 A 可解释为该 primitive 贡献的电子数。

        beta_{m,p}:
            Gaussian 宽度参数。
            beta 越大，电子密度越局域；beta 越小，电子云越弥散。

    复杂度:
        不再对每个 query point 做 Q/K/V attention。
        只需要 query-anchor 距离和 Gaussian 解析求值。

        主要复杂度:
            O(E * P)

        E:
            query-field radius graph 中的边数。

        P:
            每个 field anchor 的 Gaussian primitive 数量。
    """

    def __init__(
        self,
        field_dim: int = 256,
        query_dim: int = 256,

        # ============================================================
        # Query-field evaluation radius
        # ============================================================
        interaction_radius: float = 5.0,
        max_num_neighbors: int = 128,

        # ============================================================
        # Kept for compatibility with old config.
        # 当前 primitive decoder 不使用 attention heads / RBF / frame.
        # ============================================================
        num_heads: int = 8,
        dropout: float = 0.1,
        num_gaussians: int = 32,
        frame_radius: float = 5.0,
        frame_max_num_neighbors: int = 32,

        eps: float = 1e-8,

        # ============================================================
        # Gaussian primitive parameters
        # ============================================================
        num_primitives: int = 3,
        hidden_dim: int = 256,

        beta_min: float = 0.05,
        beta_max: float = 128.0,
        beta_init: float = 1.0,

        amplitude_init: float = 0.05,

        normalize_gaussian: bool = True,
        density_floor: float = 0.0,

        # ============================================================
        # Training-time query point sampling
        # ============================================================
        query_sample_size: int = 256,
        sample_queries_in_training: bool = True,

        # ============================================================
        # Compatibility
        # ============================================================
        return_query_features: bool = True,
    ):
        super().__init__()

        if num_primitives <= 0:
            raise ValueError(
                f"num_primitives must be positive, got {num_primitives}."
            )

        if beta_min <= 0:
            raise ValueError(
                f"beta_min must be positive, got {beta_min}."
            )

        if beta_max <= beta_min:
            raise ValueError(
                f"beta_max must be larger than beta_min. "
                f"Got beta_min={beta_min}, beta_max={beta_max}."
            )

        if not (beta_min < beta_init < beta_max):
            raise ValueError(
                f"beta_init must satisfy beta_min < beta_init < beta_max. "
                f"Got beta_min={beta_min}, beta_init={beta_init}, beta_max={beta_max}."
            )

        self.field_dim = field_dim
        self.query_dim = query_dim

        self.interaction_radius = interaction_radius
        self.max_num_neighbors = max_num_neighbors

        # Compatibility attributes.
        self.num_heads = num_heads
        self.dropout = dropout
        self.num_gaussians = num_gaussians
        self.frame_radius = frame_radius
        self.frame_max_num_neighbors = frame_max_num_neighbors

        self.eps = eps

        self.num_primitives = num_primitives
        self.hidden_dim = hidden_dim

        self.beta_min = beta_min
        self.beta_max = beta_max
        self.beta_init = beta_init

        self.amplitude_init = amplitude_init

        self.normalize_gaussian = normalize_gaussian
        self.density_floor = density_floor

        self.query_sample_size = query_sample_size
        self.sample_queries_in_training = sample_queries_in_training

        self.return_query_features = return_query_features

        # ============================================================
        # Field feature -> Gaussian primitive parameters
        #
        # 输出:
        #   raw_amp:  [M, P]
        #   raw_beta: [M, P]
        #
        # amplitude = softplus(raw_amp)
        # beta      = beta_min + (beta_max - beta_min) * sigmoid(raw_beta)
        # ============================================================
        self.param_head = nn.Sequential(
            nn.LayerNorm(field_dim),
            nn.Linear(field_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2 * num_primitives),
        )

        self.reset_parameters()

    def reset_parameters(self):
        """
        初始化 primitive 参数头，使初始 density 不至于过大。

        amplitude 初始为 amplitude_init。
        beta 初始为 beta_init。
        """

        final_layer = self.param_head[-1]

        if isinstance(final_layer, nn.Linear):
            nn.init.zeros_(final_layer.weight)

            with torch.no_grad():
                bias = torch.zeros(2 * self.num_primitives)

                # softplus^{-1}(x) = log(exp(x) - 1)
                amp_init = max(float(self.amplitude_init), 1.0e-8)
                raw_amp_init = math.log(math.expm1(amp_init))

                # beta = beta_min + (beta_max - beta_min) * sigmoid(raw_beta)
                t = (self.beta_init - self.beta_min) / (
                    self.beta_max - self.beta_min
                )
                t = min(max(t, 1.0e-6), 1.0 - 1.0e-6)
                raw_beta_init = math.log(t / (1.0 - t))

                bias[: self.num_primitives] = raw_amp_init
                bias[self.num_primitives :] = raw_beta_init

                final_layer.bias.copy_(bias)

    def sample_query_points(
        self,
        query_pos: torch.Tensor,
        query_batch: torch.Tensor,
    ):
        """
        训练时每个分子随机采样固定数量 query points。

        Args:
            query_pos:   [K_total, 3]
            query_batch: [K_total]

        Returns:
            sampled_query_pos:   [K_used, 3]
            sampled_query_batch: [K_used]
            query_indices:       [K_used]

        说明:
            query_indices 是 sampled query points 在原始 query_pos / density_label 中的索引。
        """

        device = query_pos.device

        # eval 阶段默认不采样，使用全部 query points
        if (not self.training) or (not self.sample_queries_in_training):
            query_indices = torch.arange(
                query_pos.size(0),
                device=device,
                dtype=torch.long,
            )
            return query_pos, query_batch, query_indices

        # query_sample_size=None 或 <=0，也不采样
        if self.query_sample_size is None or self.query_sample_size <= 0:
            query_indices = torch.arange(
                query_pos.size(0),
                device=device,
                dtype=torch.long,
            )
            return query_pos, query_batch, query_indices

        sampled_indices_list = []

        graph_ids = torch.unique(query_batch, sorted=True)

        for graph_id in graph_ids:
            mask = query_batch == graph_id
            idx = mask.nonzero(as_tuple=False).view(-1)

            num_query_g = idx.numel()

            if num_query_g == 0:
                continue

            sample_size = min(self.query_sample_size, num_query_g)

            perm = torch.randperm(
                num_query_g,
                device=device,
            )[:sample_size]

            sampled_idx_g = idx[perm]
            sampled_indices_list.append(sampled_idx_g)

        if len(sampled_indices_list) == 0:
            raise ValueError("No query points sampled. Please check query_batch.")

        query_indices = torch.cat(sampled_indices_list, dim=0)

        sampled_query_pos = query_pos[query_indices]
        sampled_query_batch = query_batch[query_indices]

        return sampled_query_pos, sampled_query_batch, query_indices

    def predict_primitive_parameters(
        self,
        field_features: torch.Tensor,
    ):
        """
        根据 field_features 预测 Gaussian primitive 参数。

        Args:
            field_features: [M, field_dim]

        Returns:
            primitive_amplitude: [M, P]
            primitive_beta:      [M, P]
            raw_amplitude:       [M, P]
            raw_beta:            [M, P]
        """

        raw_params = self.param_head(field_features)  # [M, 2P]

        raw_amplitude = raw_params[:, : self.num_primitives]
        raw_beta = raw_params[:, self.num_primitives :]

        primitive_amplitude = F.softplus(raw_amplitude)

        primitive_beta = self.beta_min + (
            self.beta_max - self.beta_min
        ) * torch.sigmoid(raw_beta)

        return {
            "primitive_amplitude": primitive_amplitude,
            "primitive_beta": primitive_beta,
            "raw_primitive_amplitude": raw_amplitude,
            "raw_primitive_beta": raw_beta,
        }

    def evaluate_density(
        self,
        field_pos: torch.Tensor,
        field_batch: torch.Tensor,
        primitive_amplitude: torch.Tensor,
        primitive_beta: torch.Tensor,
        query_pos: torch.Tensor,
        query_batch: torch.Tensor,
    ):
        """
        在 query_pos 上解析评估 Gaussian primitive density。

        Args:
            field_pos:           [M, 3]
            field_batch:         [M]
            primitive_amplitude: [M, P]
            primitive_beta:      [M, P]
            query_pos:           [K, 3]
            query_batch:         [K]

        Returns:
            density_pred: [K, 1]
        """

        num_query = query_pos.size(0)
        device = query_pos.device
        dtype = query_pos.dtype

        edge_index = radius(
            x=field_pos,
            y=query_pos,
            r=self.interaction_radius,
            batch_x=field_batch,
            batch_y=query_batch,
            max_num_neighbors=self.max_num_neighbors,
        )

        idx_query = edge_index[0]
        idx_field = edge_index[1]

        if idx_query.numel() == 0:
            density_pred = torch.full(
                (num_query, 1),
                fill_value=float(self.density_floor),
                device=device,
                dtype=dtype,
            )
            return density_pred, edge_index

        rel_vec = query_pos[idx_query] - field_pos[idx_field]  # [E, 3]
        dist2 = (rel_vec ** 2).sum(dim=-1, keepdim=True)       # [E, 1]

        amp_e = primitive_amplitude[idx_field]                 # [E, P]
        beta_e = primitive_beta[idx_field]                     # [E, P]

        gaussian = torch.exp(-beta_e * dist2)                  # [E, P]

        if self.normalize_gaussian:
            norm = torch.pow(beta_e / math.pi, 1.5)            # [E, P]
            gaussian = gaussian * norm

        contrib = amp_e * gaussian                             # [E, P]
        contrib = contrib.sum(dim=-1)                          # [E]

        density = scatter(
            contrib,
            idx_query,
            dim=0,
            dim_size=num_query,
            reduce="sum",
        )                                                       # [K]

        if self.density_floor > 0:
            density = density + float(self.density_floor)

        density_pred = density.view(-1, 1)

        return density_pred, edge_index

    def forward(
        self,
        field_output: dict,
        query_pos: torch.Tensor,
        query_batch: torch.Tensor,
    ):
        """
        Args:
            field_output:
                {
                    "field_pos":      [M_field, 3],
                    "field_features": [M_field, C_field],
                    "field_batch":    [M_field],
                    "field_type":     [M_field], optional
                }

            query_pos:   [K_query, 3]
            query_batch: [K_query]

        Returns:
            output_dict:
                {
                    "query_pos":       [K_used, 3],
                    "query_batch":     [K_used],
                    "query_features":  [K_used, query_dim],
                    "density_pred":    [K_used, 1],
                    "raw_density":     [K_used, 1],

                    "query_indices":   [K_used],
                    "num_query_used":  int,

                    "primitive_amplitude": [M_field, P],
                    "primitive_beta":      [M_field, P],
                    "primitive_electron_count": [B],
                }
        """

        if not isinstance(field_output, dict):
            raise TypeError(
                f"Expected field_output to be a dict, got {type(field_output)}."
            )

        required_keys = [
            "field_pos",
            "field_features",
            "field_batch",
        ]

        for key in required_keys:
            if key not in field_output:
                raise KeyError(f"field_output is missing required key: {key}")

        field_pos = field_output["field_pos"]
        field_features = field_output["field_features"]
        field_batch = field_output["field_batch"]

        if field_features.ndim != 2:
            raise ValueError(
                f"Expected field_features shape [M, C], got {tuple(field_features.shape)}"
            )

        if field_pos.ndim != 2 or field_pos.size(-1) != 3:
            raise ValueError(
                f"Expected field_pos shape [M, 3], got {tuple(field_pos.shape)}"
            )

        if field_batch.ndim != 1:
            raise ValueError(
                f"Expected field_batch shape [M], got {tuple(field_batch.shape)}"
            )

        if query_pos.ndim != 2 or query_pos.size(-1) != 3:
            raise ValueError(
                f"Expected query_pos shape [K, 3], got {tuple(query_pos.shape)}"
            )

        if query_batch.ndim != 1:
            raise ValueError(
                f"Expected query_batch shape [K], got {tuple(query_batch.shape)}"
            )

        if field_pos.size(0) != field_features.size(0):
            raise ValueError(
                "field_pos and field_features must have same first dimension. "
                f"Got {field_pos.size(0)} and {field_features.size(0)}."
            )

        if field_pos.size(0) != field_batch.size(0):
            raise ValueError(
                "field_pos and field_batch must have same first dimension. "
                f"Got {field_pos.size(0)} and {field_batch.size(0)}."
            )

        if query_pos.size(0) != query_batch.size(0):
            raise ValueError(
                "query_pos and query_batch must have same first dimension. "
                f"Got {query_pos.size(0)} and {query_batch.size(0)}."
            )

        if field_features.size(-1) != self.field_dim:
            raise ValueError(
                f"Expected field_features dim={self.field_dim}, "
                f"but got {field_features.size(-1)}."
            )

        # ============================================================
        # 0. Training-time query sampling
        # ============================================================
        query_pos, query_batch, query_indices = self.sample_query_points(
            query_pos=query_pos,
            query_batch=query_batch,
        )

        num_query = query_pos.size(0)

        # ============================================================
        # 1. Predict Gaussian primitive parameters from field anchors
        # ============================================================
        primitive_output = self.predict_primitive_parameters(
            field_features=field_features,
        )

        primitive_amplitude = primitive_output["primitive_amplitude"]  # [M, P]
        primitive_beta = primitive_output["primitive_beta"]            # [M, P]

        # ============================================================
        # 2. Evaluate continuous density at query points
        # ============================================================
        density_pred, query_field_edge_index = self.evaluate_density(
            field_pos=field_pos,
            field_batch=field_batch,
            primitive_amplitude=primitive_amplitude,
            primitive_beta=primitive_beta,
            query_pos=query_pos,
            query_batch=query_batch,
        )

        # 这里 raw_density 保持兼容。
        # 当前 primitive decoder 已经天然输出非负 density，因此 raw_density 直接设为 density_pred。
        raw_density = density_pred

        # ============================================================
        # 3. Primitive electron count per graph
        #
        # 对 normalized Gaussian:
        #   integral G(r; s, beta) dr = 1
        # 所以:
        #   integral rho(r) dr = sum_m sum_p A_{m,p}
        #
        # primitive_electron_count 可用于 charge conservation loss:
        #   sum_m,p A_{m,p} ≈ sum_i Z_i
        # ============================================================
        primitive_charge_per_anchor = primitive_amplitude.sum(dim=-1)  # [M]

        num_graphs = int(field_batch.max().item()) + 1

        primitive_electron_count = scatter(
            primitive_charge_per_anchor,
            field_batch,
            dim=0,
            dim_size=num_graphs,
            reduce="sum",
        )  # [B]

        # ============================================================
        # 4. query_features compatibility
        #
        # 旧版 attention decoder 返回 [K, query_dim]。
        # 当前 primitive decoder 不需要 query hidden feature。
        # 为了兼容测试脚本 / PULSEEDModel，这里返回一个轻量兼容张量。
        # ============================================================
        if self.return_query_features:
            query_features = density_pred.expand(-1, self.query_dim)
        else:
            query_features = density_pred

        return {
            "query_pos": query_pos,
            "query_batch": query_batch,
            "query_features": query_features,
            "density_pred": density_pred,
            "raw_density": raw_density,

            "query_indices": query_indices,
            "num_query_used": num_query,

            "primitive_amplitude": primitive_amplitude,
            "primitive_beta": primitive_beta,
            "raw_primitive_amplitude": primitive_output["raw_primitive_amplitude"],
            "raw_primitive_beta": primitive_output["raw_primitive_beta"],
            "primitive_electron_count": primitive_electron_count,
            "query_field_edge_index": query_field_edge_index,
        }