import torch
import torch.nn as nn

from torch_cluster import radius
from torch_scatter import scatter
from torch_geometric.utils import softmax as pyg_softmax


class GaussianSmearing(nn.Module):
    """
    Gaussian radial basis expansion for inter-point distances.
    """

    def __init__(self, start=0.0, stop=5.0, num_gaussians=32):
        super().__init__()

        if num_gaussians < 2:
            raise ValueError("num_gaussians must be >= 2.")

        offset = torch.linspace(start, stop, num_gaussians)

        self.coeff = -0.5 / (offset[1] - offset[0]).item() ** 2
        self.register_buffer("offset", offset)

    def forward(self, dist):
        """
        Args:
            dist: [E]

        Returns:
            rbf: [E, num_gaussians]
        """
        dist = dist.view(-1, 1) - self.offset.view(1, -1)
        return torch.exp(self.coeff * torch.pow(dist, 2))


class FieldSelfAttentionBlock(nn.Module):
    """
    Geometry-aware self-attention over electron-field anchors.

    Each field anchor attends to neighboring field anchors in the same molecule.
    The attention score combines feature content, field-field geometry, and
    anchor type-pair bias.
    """

    def __init__(
        self,
        field_dim: int,
        num_field_types: int,
        field_interaction_radius: float = 5.0,
        num_heads: int = 8,
        dropout: float = 0.1,
        field_max_num_neighbors: int = 64,
        num_gaussians: int = 32,
        eps: float = 1.0e-8,
    ):
        super().__init__()

        if field_dim % num_heads != 0:
            raise ValueError(
                f"field_dim={field_dim} must be divisible by num_heads={num_heads}."
            )

        self.field_dim = field_dim
        self.num_field_types = num_field_types
        self.field_interaction_radius = field_interaction_radius
        self.field_max_num_neighbors = field_max_num_neighbors
        self.num_heads = num_heads
        self.head_dim = field_dim // num_heads
        self.eps = eps

        self.q_field = nn.Linear(field_dim, field_dim)
        self.k_field = nn.Linear(field_dim, field_dim)
        self.v_field = nn.Linear(field_dim, field_dim)

        self.rbf_expansion = GaussianSmearing(
            start=0.0,
            stop=field_interaction_radius,
            num_gaussians=num_gaussians,
        )

        geom_dim = num_gaussians + 6
        self.geom_mlp = nn.Sequential(
            nn.Linear(geom_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, num_heads),
        )

        self.type_pair_bias = nn.Embedding(
            num_embeddings=num_field_types * num_field_types,
            embedding_dim=num_heads,
        )

        self.out_proj = nn.Linear(field_dim, field_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)
        self.act = nn.SiLU()
        self.norm = nn.LayerNorm(field_dim)
        self.ffn = nn.Sequential(
            nn.LayerNorm(field_dim),
            nn.Linear(field_dim, field_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(field_dim * 2, field_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        field_features: torch.Tensor,
        field_pos: torch.Tensor,
        field_type: torch.Tensor,
        field_batch: torch.Tensor,
    ) -> torch.Tensor:
        num_field = field_features.size(0)
        if num_field == 0:
            return field_features

        edge_index = radius(
            x=field_pos,
            y=field_pos,
            r=self.field_interaction_radius,
            batch_x=field_batch,
            batch_y=field_batch,
            max_num_neighbors=self.field_max_num_neighbors,
        )

        idx_dst = edge_index[0]
        idx_src = edge_index[1]

        # Residual connections already preserve each anchor's own state.
        non_self = idx_dst != idx_src
        idx_dst = idx_dst[non_self]
        idx_src = idx_src[non_self]

        if idx_dst.numel() == 0:
            return field_features

        Q = self.q_field(field_features).view(
            num_field,
            self.num_heads,
            self.head_dim,
        )
        K = self.k_field(field_features).view(
            num_field,
            self.num_heads,
            self.head_dim,
        )
        V = self.v_field(field_features).view(
            num_field,
            self.num_heads,
            self.head_dim,
        )

        q_vec = Q[idx_dst]
        k_vec = K[idx_src]
        v_vec = V[idx_src]

        scores = (q_vec * k_vec).sum(dim=-1) / (self.head_dim ** 0.5)

        rel_vec = field_pos[idx_src] - field_pos[idx_dst]
        dist = rel_vec.norm(dim=-1) + self.eps
        unit_vec = rel_vec / dist.unsqueeze(-1)
        edge_rbf = self.rbf_expansion(dist)

        geom_feat = torch.cat(
            [
                edge_rbf,
                unit_vec,
                unit_vec ** 2,
            ],
            dim=-1,
        )
        scores = scores + self.geom_mlp(geom_feat)

        type_pair = (
            field_type[idx_dst] * self.num_field_types + field_type[idx_src]
        )
        scores = scores + self.type_pair_bias(type_pair)

        attn_weights = pyg_softmax(
            scores,
            idx_dst,
            num_nodes=num_field,
            dim=0,
        )
        attn_weights = self.attn_dropout(attn_weights)

        msg = v_vec * attn_weights.unsqueeze(-1)
        aggr_feat = scatter(
            msg,
            idx_dst,
            dim=0,
            dim_size=num_field,
            reduce="sum",
        )
        aggr_feat = aggr_feat.reshape(num_field, self.field_dim)

        update = self.out_proj(self.act(aggr_feat))
        update = self.out_dropout(update)

        field_features = self.norm(field_features + update)
        field_features = field_features + self.ffn(field_features)
        return field_features


class ElectronFieldFeatureEncoder(nn.Module):
    """
    Direction-aware Atom-to-Field Feature Encoder.

    输入:
        atom_features: [N_atom, C_atom]
        atom_pos:      [N_atom, 3]
        atom_batch:    [N_atom]

        field_pos:     [M_field, 3]
        field_type:    [M_field]
        field_batch:   [M_field]

    输出:
        output_dict = {
            "field_pos":      [M_field, 3],
            "field_features": [M_field, C_field],
            "field_batch":    [M_field],
            "field_type":     [M_field],
        }

    核心思想:
        对每个 field anchor s_m，在半径 interaction_radius 内寻找邻近原子 i，
        然后用 cross-attention 将 atom features 聚合到 field anchor 上。

        Query:
            field anchor type embedding

        Key / Value:
            atom features

        Geometry bias:
            RBF(||R_i - s_m||)
            global direction unit_vec = (R_i - s_m) / ||R_i - s_m||
            If use_local_frame=True, unit_vec is projected into a field-local
            frame. The faster default is use_local_frame=False.
    """

    def __init__(
        self,
        atom_dim: int,
        field_dim: int = 256,
        num_field_types: int = 6,
        interaction_radius: float = 5.0,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_num_neighbors: int = 128,
        num_gaussians: int = 32,
        num_field_interaction_layers: int = 0,
        field_interaction_radius: float = None,
        field_max_num_neighbors: int = 64,
        field_interaction_num_gaussians: int = None,
        frame_radius: float = 5.0,
        frame_max_num_neighbors: int = 32,
        use_local_frame: bool = False,
        use_typed_anchor_query: bool = True,
        use_distance_bias: bool = True,
        use_direction_bias: bool = True,
        aggregation_mode: str = "attention",
        eps: float = 1e-8,
    ):
        super().__init__()

        if field_dim % num_heads != 0:
            raise ValueError(
                f"field_dim={field_dim} must be divisible by num_heads={num_heads}."
            )

        self.atom_dim = atom_dim
        self.field_dim = field_dim
        self.num_field_types = num_field_types

        self.interaction_radius = interaction_radius
        self.max_num_neighbors = max_num_neighbors

        self.num_heads = num_heads
        self.head_dim = field_dim // num_heads

        self.num_gaussians = num_gaussians
        num_field_interaction_layers = int(num_field_interaction_layers or 0)
        if num_field_interaction_layers < 0:
            raise ValueError(
                "num_field_interaction_layers must be >= 0, "
                f"got {num_field_interaction_layers}."
            )
        self.num_field_interaction_layers = num_field_interaction_layers
        self.field_interaction_radius = (
            interaction_radius
            if field_interaction_radius is None
            else field_interaction_radius
        )
        self.field_max_num_neighbors = field_max_num_neighbors
        self.field_interaction_num_gaussians = (
            num_gaussians
            if field_interaction_num_gaussians is None
            else field_interaction_num_gaussians
        )
        self.frame_radius = frame_radius
        self.frame_max_num_neighbors = frame_max_num_neighbors
        self.use_local_frame = use_local_frame
        self.use_typed_anchor_query = bool(use_typed_anchor_query)
        self.use_distance_bias = bool(use_distance_bias)
        self.use_direction_bias = bool(use_direction_bias)
        self.aggregation_mode = str(aggregation_mode).lower()
        if self.aggregation_mode not in {"attention", "uniform_mean"}:
            raise ValueError(
                "aggregation_mode must be 'attention' or 'uniform_mean', "
                f"got {aggregation_mode!r}."
            )
        self.eps = eps

        # ============================================================
        # Field anchor base embedding
        # ============================================================
        self.field_type_embedding = nn.Embedding(
            num_embeddings=(num_field_types if self.use_typed_anchor_query else 1),
            embedding_dim=field_dim,
        )

        # ============================================================
        # Q/K/V projections
        # ============================================================
        if self.aggregation_mode == "attention":
            self.q_field = nn.Linear(field_dim, field_dim)
            self.k_atom = nn.Linear(atom_dim, field_dim)
        else:
            self.q_field = None
            self.k_atom = None
        self.v_atom = nn.Linear(atom_dim, field_dim)

        # ============================================================
        # Geometry encoding
        # ============================================================
        if self.use_distance_bias:
            self.rbf_expansion = GaussianSmearing(
                start=0.0,
                stop=interaction_radius,
                num_gaussians=num_gaussians,
            )
        else:
            self.rbf_expansion = None

        geom_dim = 0
        if self.use_distance_bias:
            geom_dim += num_gaussians
        if self.use_direction_bias:
            geom_dim += 6

        if geom_dim > 0 and self.aggregation_mode == "attention":
            self.geom_mlp = nn.Sequential(
                nn.Linear(geom_dim, 128),
                nn.SiLU(),
                nn.Linear(128, 64),
                nn.SiLU(),
                nn.Linear(64, num_heads),
            )
        else:
            self.geom_mlp = None

        # ============================================================
        # Output update
        # ============================================================
        self.out_proj = nn.Linear(field_dim, field_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)
        self.act = nn.SiLU()
        self.norm = nn.LayerNorm(field_dim)

        # Optional FFN after attention
        self.ffn = nn.Sequential(
            nn.LayerNorm(field_dim),
            nn.Linear(field_dim, field_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(field_dim * 2, field_dim),
            nn.Dropout(dropout),
        )

        self.field_interaction_blocks = nn.ModuleList(
            [
                FieldSelfAttentionBlock(
                    field_dim=field_dim,
                    num_field_types=num_field_types,
                    field_interaction_radius=self.field_interaction_radius,
                    num_heads=num_heads,
                    dropout=dropout,
                    field_max_num_neighbors=field_max_num_neighbors,
                    num_gaussians=self.field_interaction_num_gaussians,
                    eps=eps,
                )
                for _ in range(num_field_interaction_layers)
            ]
        )

    def build_field_local_frame(
        self,
        field_pos: torch.Tensor,
        field_batch: torch.Tensor,
        atom_pos: torch.Tensor,
        atom_batch: torch.Tensor,
    ) -> torch.Tensor:
        """
        为每个 field anchor 构造局部坐标系。

        对每个 field anchor:
            e1 = 指向最近邻原子的方向
            e2 = 指向第二近邻原子的方向，并对 e1 正交化
            e3 = cross(e1, e2)

        如果邻居不足，则使用稳定 fallback frame。

        Args:
            field_pos:   [M, 3]
            field_batch: [M]
            atom_pos:    [N, 3]
            atom_batch:  [N]

        Returns:
            frame: [M, 3, 3]
                   frame[:, 0, :] = e1
                   frame[:, 1, :] = e2
                   frame[:, 2, :] = e3
        """

        device = field_pos.device
        dtype = field_pos.dtype
        num_field = field_pos.size(0)

        # ------------------------------------------------------------
        # Default fallback global frame
        # ------------------------------------------------------------
        frame = torch.zeros(
            num_field,
            3,
            3,
            device=device,
            dtype=dtype,
        )
        frame[:, 0, 0] = 1.0
        frame[:, 1, 1] = 1.0
        frame[:, 2, 2] = 1.0

        # ------------------------------------------------------------
        # Find atom neighbors for each field anchor
        # radius(x=atom_pos, y=field_pos) returns:
        #     edge_index[0] = field index
        #     edge_index[1] = atom index
        # ------------------------------------------------------------
        edge_index = radius(
            x=atom_pos,
            y=field_pos,
            r=self.frame_radius,
            batch_x=atom_batch,
            batch_y=field_batch,
            max_num_neighbors=self.frame_max_num_neighbors,
        )

        idx_field = edge_index[0]
        idx_atom = edge_index[1]

        if idx_field.numel() == 0:
            return frame

        rel = atom_pos[idx_atom] - field_pos[idx_field]  # [E, 3]
        dist = rel.norm(dim=-1)                          # [E]

        # 对 atom-center field anchor，可能存在 rel=0 的 self atom。
        # 构造局部坐标系时排除零向量，但 attention 计算时不排除。
        valid = dist > 1e-6

        idx_field = idx_field[valid]
        rel = rel[valid]
        dist = dist[valid]

        if idx_field.numel() == 0:
            return frame

        # Sort by field index and distance
        sort_key = idx_field.to(torch.float64) * 1e8 + dist.to(torch.float64)
        perm = torch.argsort(sort_key)

        field_sorted = idx_field[perm]
        rel_sorted = rel[perm]

        first_vec = torch.zeros(num_field, 3, device=device, dtype=dtype)
        second_vec = torch.zeros(num_field, 3, device=device, dtype=dtype)
        count = torch.zeros(num_field, device=device, dtype=torch.long)

        # 收集每个 field anchor 的最近两个原子方向
        # 当前数据分子较小，这个循环可以接受。
        for k in range(field_sorted.numel()):
            m = int(field_sorted[k])
            if count[m] == 0:
                first_vec[m] = rel_sorted[k]
                count[m] += 1
            elif count[m] == 1:
                second_vec[m] = rel_sorted[k]
                count[m] += 1
            else:
                continue

        valid_first = count >= 1
        valid_second = count >= 2

        e1 = first_vec / (first_vec.norm(dim=-1, keepdim=True) + self.eps)

        # Orthogonalize second vector against e1
        v2 = second_vec - (second_vec * e1).sum(dim=-1, keepdim=True) * e1
        v2_norm = v2.norm(dim=-1, keepdim=True)

        # Stable fallback direction
        fallback = torch.zeros_like(v2)
        fallback[:, 0] = 1.0

        close_to_x = e1[:, 0].abs() > 0.9
        fallback[close_to_x] = torch.tensor(
            [0.0, 1.0, 0.0],
            device=device,
            dtype=dtype,
        )

        fallback = fallback - (fallback * e1).sum(dim=-1, keepdim=True) * e1
        fallback = fallback / (fallback.norm(dim=-1, keepdim=True) + self.eps)

        use_fallback = (~valid_second) | (v2_norm.squeeze(-1) < 1e-4)
        v2[use_fallback] = fallback[use_fallback]

        e2 = v2 / (v2.norm(dim=-1, keepdim=True) + self.eps)
        e3 = torch.cross(e1, e2, dim=-1)
        e3 = e3 / (e3.norm(dim=-1, keepdim=True) + self.eps)

        # Re-orthogonalize e2
        e2 = torch.cross(e3, e1, dim=-1)
        e2 = e2 / (e2.norm(dim=-1, keepdim=True) + self.eps)

        frame[valid_first, 0, :] = e1[valid_first]
        frame[valid_first, 1, :] = e2[valid_first]
        frame[valid_first, 2, :] = e3[valid_first]

        return frame

    def forward(
        self,
        atom_features: torch.Tensor,
        atom_pos: torch.Tensor,
        atom_batch: torch.Tensor,
        field_pos: torch.Tensor,
        field_type: torch.Tensor,
        field_batch: torch.Tensor,
    ):
        """
        Args:
            atom_features: [N_atom, atom_dim]
            atom_pos:      [N_atom, 3]
            atom_batch:    [N_atom]

            field_pos:     [M_field, 3]
            field_type:    [M_field]
            field_batch:   [M_field]

        Returns:
            output_dict:
                {
                    "field_pos":      [M_field, 3],
                    "field_features": [M_field, field_dim],
                    "field_batch":    [M_field],
                    "field_type":     [M_field],
                }
        """

        if atom_features.ndim != 2:
            raise ValueError(
                f"Expected atom_features shape [N, C], got {tuple(atom_features.shape)}"
            )

        if field_pos.ndim != 2 or field_pos.size(-1) != 3:
            raise ValueError(
                f"Expected field_pos shape [M, 3], got {tuple(field_pos.shape)}"
            )

        if field_type.ndim != 1:
            raise ValueError(
                f"Expected field_type shape [M], got {tuple(field_type.shape)}"
            )

        if field_batch.ndim != 1:
            raise ValueError(
                f"Expected field_batch shape [M], got {tuple(field_batch.shape)}"
            )

        if field_pos.size(0) != field_type.size(0):
            raise ValueError(
                "field_pos and field_type must have same first dimension. "
                f"Got {field_pos.size(0)} and {field_type.size(0)}."
            )

        if field_pos.size(0) != field_batch.size(0):
            raise ValueError(
                "field_pos and field_batch must have same first dimension. "
                f"Got {field_pos.size(0)} and {field_batch.size(0)}."
            )

        num_field = field_pos.size(0)

        field_type = field_type.long().clamp(
            min=0,
            max=self.num_field_types - 1,
        )

        # ============================================================
        # 1. Initial field anchor embedding
        # ============================================================
        query_type = (
            field_type
            if self.use_typed_anchor_query
            else torch.zeros_like(field_type)
        )
        x_field = self.field_type_embedding(query_type)  # [M, field_dim]

        # ============================================================
        # 2. Field-atom radius graph
        # radius(x=atom_pos, y=field_pos)
        # edge_index[0] = field anchor index
        # edge_index[1] = atom index
        # ============================================================
        edge_index = radius(
            x=atom_pos,
            y=field_pos,
            r=self.interaction_radius,
            batch_x=atom_batch,
            batch_y=field_batch,
            max_num_neighbors=self.max_num_neighbors,
        )

        idx_field = edge_index[0]
        idx_atom = edge_index[1]

        # 如果没有 field-atom 邻接边，仍然返回完整字典
        if idx_field.numel() == 0:
            x_field = self.norm(x_field)
            for block in self.field_interaction_blocks:
                x_field = block(
                    field_features=x_field,
                    field_pos=field_pos,
                    field_type=field_type,
                    field_batch=field_batch,
                )

            return {
                "field_pos": field_pos,
                "field_features": x_field,
                "field_batch": field_batch,
                "field_type": field_type,
            }

        # ============================================================
        # 3. Q/K/V
        # ============================================================
        V = self.v_atom(atom_features).view(
            atom_features.size(0),
            self.num_heads,
            self.head_dim,
        )
        v_vec = V[idx_atom]       # [E, H, D]

        if self.aggregation_mode == "uniform_mean":
            aggr_feat = scatter(
                v_vec,
                idx_field,
                dim=0,
                dim_size=num_field,
                reduce="mean",
            )                                                # [M, H, D]
        else:
            Q = self.q_field(x_field).view(
                num_field,
                self.num_heads,
                self.head_dim,
            )
            K = self.k_atom(atom_features).view(
                atom_features.size(0),
                self.num_heads,
                self.head_dim,
            )
            q_vec = Q[idx_field]                              # [E, H, D]
            k_vec = K[idx_atom]                               # [E, H, D]
            scores = (q_vec * k_vec).sum(dim=-1) / (
                self.head_dim ** 0.5
            )                                                # [E, H]

            if self.geom_mlp is not None:
                rel_vec = atom_pos[idx_atom] - field_pos[idx_field]
                dist = rel_vec.norm(dim=-1) + self.eps
                geom_parts = []

                if self.use_distance_bias:
                    geom_parts.append(self.rbf_expansion(dist))

                if self.use_direction_bias:
                    unit_vec = rel_vec / dist.unsqueeze(-1)
                    if self.use_local_frame:
                        local_frame = self.build_field_local_frame(
                            field_pos=field_pos,
                            field_batch=field_batch,
                            atom_pos=atom_pos,
                            atom_batch=atom_batch,
                        )
                        direction_feat = torch.einsum(
                            "ed,ekd->ek",
                            unit_vec,
                            local_frame[idx_field],
                        )
                    else:
                        direction_feat = unit_vec
                    geom_parts.extend(
                        [direction_feat, direction_feat ** 2]
                    )

                scores = scores + self.geom_mlp(
                    torch.cat(geom_parts, dim=-1)
                )

            attn_weights = pyg_softmax(
                scores,
                idx_field,
                num_nodes=num_field,
                dim=0,
            )
            attn_weights = self.attn_dropout(attn_weights)
            msg = v_vec * attn_weights.unsqueeze(-1)
            aggr_feat = scatter(
                msg,
                idx_field,
                dim=0,
                dim_size=num_field,
                reduce="sum",
            )                                                # [M, H, D]

        aggr_feat = aggr_feat.reshape(num_field, self.field_dim)

        update = self.out_proj(self.act(aggr_feat))
        update = self.out_dropout(update)

        x_field = self.norm(x_field + update)

        # Optional FFN refinement
        x_field = x_field + self.ffn(x_field)

        # ============================================================
        # 8. Field-field interaction
        # Let electron-field anchors exchange information after the
        # local atom-to-field aggregation.
        # ============================================================
        for block in self.field_interaction_blocks:
            x_field = block(
                field_features=x_field,
                field_pos=field_pos,
                field_type=field_type,
                field_batch=field_batch,
            )

        return {
            "field_pos": field_pos,
            "field_features": x_field,
            "field_batch": field_batch,
            "field_type": field_type,
        }
