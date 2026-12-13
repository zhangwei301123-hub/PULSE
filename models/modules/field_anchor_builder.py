import math
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn


class AtomBondFieldAnchorBuilder(nn.Module):
    """
    Build chemically meaningful electron-field anchors from atomic numbers and
    3D coordinates.

    Field type convention:
        0: atom-center anchor
        1: bond-center anchor
        2: polar-bond anchor, shifted toward the more electronegative atom
        3: lone-pair-like heteroatom anchor
        4: pi-like bond anchor
        5: aromatic-ring anchor

    The builder only assumes z, pos and batch are available. Bonds, polar
    bonds, pi-like bonds and aromatic rings are therefore approximate chemistry
    priors inferred from covalent radii, electronegativity and geometry.
    """

    FIELD_TYPE_ATOM = 0
    FIELD_TYPE_BOND = 1
    FIELD_TYPE_POLAR_BOND = 2
    FIELD_TYPE_LONE_PAIR = 3
    FIELD_TYPE_PI_BOND = 4
    FIELD_TYPE_AROMATIC_RING = 5
    NUM_FIELD_TYPES = 6

    def __init__(
        self,
        coord_unit: str = "bohr",
        bond_tolerance: float = 1.20,
        max_atomic_number: int = 100,
        add_atom_anchors: bool = True,
        add_bond_anchors: bool = True,
        bond_anchor_fractions: Sequence[float] = (0.5,),
        add_polar_bond_anchors: bool = True,
        polar_en_diff_threshold: float = 0.40,
        polar_anchor_fraction: float = 0.65,
        add_lone_pair_anchors: bool = True,
        lone_pair_offset: float = 0.35,
        add_pi_bond_anchors: bool = True,
        pi_bond_scale: float = 0.95,
        add_aromatic_ring_anchors: bool = True,
        aromatic_ring_sizes: Sequence[int] = (5, 6),
        aromatic_bond_scale: float = 0.98,
        aromatic_planarity_threshold: float = 0.15,
    ):
        super().__init__()

        if coord_unit not in ["bohr", "angstrom"]:
            raise ValueError(
                f"coord_unit must be 'bohr' or 'angstrom', but got {coord_unit}."
            )

        self.coord_unit = coord_unit
        self.bond_tolerance = float(bond_tolerance)
        self.add_atom_anchors = bool(add_atom_anchors)
        self.add_bond_anchors = bool(add_bond_anchors)
        self.add_polar_bond_anchors = bool(add_polar_bond_anchors)
        self.polar_en_diff_threshold = float(polar_en_diff_threshold)
        self.polar_anchor_fraction = float(polar_anchor_fraction)
        self.add_lone_pair_anchors = bool(add_lone_pair_anchors)
        self.add_pi_bond_anchors = bool(add_pi_bond_anchors)
        self.pi_bond_scale = float(pi_bond_scale)
        self.add_aromatic_ring_anchors = bool(add_aromatic_ring_anchors)
        self.aromatic_ring_sizes = tuple(int(v) for v in aromatic_ring_sizes)
        self.aromatic_bond_scale = float(aromatic_bond_scale)

        if not 0.0 < self.polar_anchor_fraction < 1.0:
            raise ValueError(
                "polar_anchor_fraction must be strictly between 0 and 1, "
                f"got {self.polar_anchor_fraction}."
            )

        if bond_anchor_fractions is None:
            bond_anchor_fractions = (0.5,)

        bond_anchor_fractions = torch.as_tensor(
            bond_anchor_fractions,
            dtype=torch.float32,
        )
        if bond_anchor_fractions.ndim != 1 or bond_anchor_fractions.numel() == 0:
            raise ValueError(
                "bond_anchor_fractions must be a non-empty 1D sequence, "
                f"got shape {tuple(bond_anchor_fractions.shape)}."
            )
        if torch.any(bond_anchor_fractions <= 0.0) or torch.any(
            bond_anchor_fractions >= 1.0
        ):
            raise ValueError(
                "bond_anchor_fractions values must be strictly between 0 and 1, "
                f"got {bond_anchor_fractions.tolist()}."
            )
        self.register_buffer("bond_anchor_fractions", bond_anchor_fractions)

        angstrom_to_bohr = 1.889726125

        covalent_radius_angstrom = {
            1: 0.31,
            5: 0.84,
            6: 0.76,
            7: 0.71,
            8: 0.66,
            9: 0.57,
            14: 1.11,
            15: 1.07,
            16: 1.05,
            17: 1.02,
            35: 1.20,
            53: 1.39,
        }
        electronegativity = {
            1: 2.20,
            5: 2.04,
            6: 2.55,
            7: 3.04,
            8: 3.44,
            9: 3.98,
            14: 1.90,
            15: 2.19,
            16: 2.58,
            17: 3.16,
            35: 2.96,
            53: 2.66,
        }

        radius_table = torch.full(
            (max_atomic_number + 1,),
            0.77,
            dtype=torch.float32,
        )
        en_table = torch.full(
            (max_atomic_number + 1,),
            2.50,
            dtype=torch.float32,
        )

        for atomic_number, radius in covalent_radius_angstrom.items():
            if atomic_number <= max_atomic_number:
                radius_table[atomic_number] = radius

        for atomic_number, value in electronegativity.items():
            if atomic_number <= max_atomic_number:
                en_table[atomic_number] = value

        lone_pair_elements = torch.zeros(max_atomic_number + 1, dtype=torch.bool)
        for atomic_number in [7, 8, 9, 15, 16, 17, 35, 53]:
            if atomic_number <= max_atomic_number:
                lone_pair_elements[atomic_number] = True

        pi_elements = torch.zeros(max_atomic_number + 1, dtype=torch.bool)
        for atomic_number in [6, 7, 8, 15, 16]:
            if atomic_number <= max_atomic_number:
                pi_elements[atomic_number] = True

        aromatic_elements = torch.zeros(max_atomic_number + 1, dtype=torch.bool)
        for atomic_number in [6, 7, 8, 16]:
            if atomic_number <= max_atomic_number:
                aromatic_elements[atomic_number] = True

        lone_pair_offset_table = torch.zeros(max_atomic_number + 1, dtype=torch.float32)
        # Angstrom offsets: approximate distance from nucleus toward lone-pair lobe.
        for atomic_number, offset in {
            7: lone_pair_offset,
            8: lone_pair_offset,
            9: lone_pair_offset,
            15: 0.45,
            16: 0.45,
            17: 0.45,
            35: 0.50,
            53: 0.55,
        }.items():
            if atomic_number <= max_atomic_number:
                lone_pair_offset_table[atomic_number] = offset

        planarity_threshold = float(aromatic_planarity_threshold)
        if coord_unit == "bohr":
            radius_table = radius_table * angstrom_to_bohr
            lone_pair_offset_table = lone_pair_offset_table * angstrom_to_bohr
            planarity_threshold = planarity_threshold * angstrom_to_bohr

        self.register_buffer("covalent_radius_table", radius_table)
        self.register_buffer("electronegativity_table", en_table)
        self.register_buffer("lone_pair_element_table", lone_pair_elements)
        self.register_buffer("pi_element_table", pi_elements)
        self.register_buffer("aromatic_element_table", aromatic_elements)
        self.register_buffer("lone_pair_offset_table", lone_pair_offset_table)
        self.aromatic_planarity_threshold = planarity_threshold

    def _safe_z(self, z: torch.Tensor) -> torch.Tensor:
        max_z = self.covalent_radius_table.numel() - 1
        return z.long().clamp(min=0, max=max_z)

    def _infer_bonds_single(self, z_g: torch.Tensor, pos_g: torch.Tensor):
        device = pos_g.device
        n = pos_g.size(0)

        if n <= 1:
            return torch.empty(2, 0, dtype=torch.long, device=device)

        z_safe = self._safe_z(z_g)
        radius = self.covalent_radius_table[z_safe]

        dist = torch.cdist(pos_g, pos_g, p=2)
        threshold = self.bond_tolerance * (radius[:, None] + radius[None, :])

        upper_mask = torch.triu(
            torch.ones(n, n, dtype=torch.bool, device=device),
            diagonal=1,
        )
        bond_mask = (dist < threshold) & upper_mask
        return bond_mask.nonzero(as_tuple=False).t().contiguous()

    def _bond_lengths_and_radius_sums(
        self,
        z_g: torch.Tensor,
        pos_g: torch.Tensor,
        bond_index_local: torch.Tensor,
    ):
        src = bond_index_local[0]
        dst = bond_index_local[1]
        z_safe = self._safe_z(z_g)
        radius = self.covalent_radius_table[z_safe]
        lengths = (pos_g[src] - pos_g[dst]).norm(dim=-1)
        radius_sums = radius[src] + radius[dst]
        return lengths, radius_sums

    def _build_polar_bond_anchors(
        self,
        z_g: torch.Tensor,
        pos_g: torch.Tensor,
        bond_index_local: torch.Tensor,
    ):
        device = pos_g.device
        dtype = pos_g.dtype

        if bond_index_local.numel() == 0:
            return torch.empty(0, 3, device=device, dtype=dtype)

        src = bond_index_local[0]
        dst = bond_index_local[1]
        z_safe = self._safe_z(z_g)
        en = self.electronegativity_table[z_safe]

        en_src = en[src]
        en_dst = en[dst]
        en_diff = en_dst - en_src
        polar_mask = en_diff.abs() >= self.polar_en_diff_threshold

        if not polar_mask.any():
            return torch.empty(0, 3, device=device, dtype=dtype)

        src = src[polar_mask]
        dst = dst[polar_mask]
        en_diff = en_diff[polar_mask]

        less_en_pos = torch.where(
            (en_diff > 0).view(-1, 1),
            pos_g[src],
            pos_g[dst],
        )
        more_en_pos = torch.where(
            (en_diff > 0).view(-1, 1),
            pos_g[dst],
            pos_g[src],
        )

        fraction = torch.as_tensor(
            self.polar_anchor_fraction,
            device=device,
            dtype=dtype,
        )
        return (1.0 - fraction) * less_en_pos + fraction * more_en_pos

    def _build_lone_pair_anchors(
        self,
        z_g: torch.Tensor,
        pos_g: torch.Tensor,
        bond_index_local: torch.Tensor,
    ):
        device = pos_g.device
        dtype = pos_g.dtype
        n = z_g.size(0)

        if n == 0:
            return torch.empty(0, 3, device=device, dtype=dtype)

        z_safe = self._safe_z(z_g)
        is_lone_pair = self.lone_pair_element_table[z_safe]
        atom_indices = is_lone_pair.nonzero(as_tuple=False).view(-1)

        if atom_indices.numel() == 0:
            return torch.empty(0, 3, device=device, dtype=dtype)

        neighbor_sums = torch.zeros_like(pos_g)
        neighbor_counts = torch.zeros(n, 1, device=device, dtype=dtype)

        if bond_index_local.numel() > 0:
            src = bond_index_local[0]
            dst = bond_index_local[1]
            neighbor_sums.index_add_(0, src, pos_g[dst])
            neighbor_sums.index_add_(0, dst, pos_g[src])
            ones = torch.ones(src.size(0), 1, device=device, dtype=dtype)
            neighbor_counts.index_add_(0, src, ones)
            neighbor_counts.index_add_(0, dst, ones)

        selected_pos = pos_g[atom_indices]
        selected_counts = neighbor_counts[atom_indices]
        centroid = neighbor_sums[atom_indices] / selected_counts.clamp_min(1.0)

        direction = selected_pos - centroid
        fallback = torch.zeros_like(direction)
        fallback[:, 0] = 1.0
        direction = torch.where(selected_counts > 0, direction, fallback)
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)

        offsets = self.lone_pair_offset_table[z_safe[atom_indices]].to(dtype=dtype)
        return selected_pos + offsets.view(-1, 1) * direction

    def _pi_bond_mask(
        self,
        z_g: torch.Tensor,
        pos_g: torch.Tensor,
        bond_index_local: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        device = pos_g.device
        if bond_index_local.numel() == 0:
            return torch.empty(0, dtype=torch.bool, device=device)

        src = bond_index_local[0]
        dst = bond_index_local[1]
        z_safe = self._safe_z(z_g)
        pi_allowed = self.pi_element_table[z_safe[src]] & self.pi_element_table[z_safe[dst]]
        lengths, radius_sums = self._bond_lengths_and_radius_sums(
            z_g=z_g,
            pos_g=pos_g,
            bond_index_local=bond_index_local,
        )
        return pi_allowed & (lengths <= scale * radius_sums)

    def _build_pi_bond_anchors(
        self,
        z_g: torch.Tensor,
        pos_g: torch.Tensor,
        bond_index_local: torch.Tensor,
    ):
        device = pos_g.device
        dtype = pos_g.dtype

        pi_mask = self._pi_bond_mask(
            z_g=z_g,
            pos_g=pos_g,
            bond_index_local=bond_index_local,
            scale=self.pi_bond_scale,
        )
        if pi_mask.numel() == 0 or not pi_mask.any():
            return torch.empty(0, 3, device=device, dtype=dtype), pi_mask

        src = bond_index_local[0][pi_mask]
        dst = bond_index_local[1][pi_mask]
        return 0.5 * (pos_g[src] + pos_g[dst]), pi_mask

    @staticmethod
    def _canonical_cycle(cycle: List[int]) -> Tuple[int, ...]:
        min_pos = min(range(len(cycle)), key=lambda idx: cycle[idx])
        rotated = cycle[min_pos:] + cycle[:min_pos]
        reversed_cycle = list(reversed(cycle))
        min_pos_rev = min(range(len(reversed_cycle)), key=lambda idx: reversed_cycle[idx])
        rotated_rev = reversed_cycle[min_pos_rev:] + reversed_cycle[:min_pos_rev]
        return tuple(rotated) if tuple(rotated) <= tuple(rotated_rev) else tuple(rotated_rev)

    def _find_cycles(
        self,
        adjacency: List[List[int]],
        sizes: Sequence[int],
    ) -> List[Tuple[int, ...]]:
        max_size = max(sizes) if len(sizes) > 0 else 0
        sizes = set(sizes)
        cycles = set()
        n = len(adjacency)

        def dfs(start: int, current: int, path: List[int]):
            if len(path) > max_size:
                return
            for nxt in adjacency[current]:
                if nxt == start and len(path) in sizes:
                    cycles.add(self._canonical_cycle(path))
                elif nxt > start and nxt not in path and len(path) < max_size:
                    dfs(start, nxt, path + [nxt])

        for start in range(n):
            dfs(start, start, [start])

        return sorted(cycles)

    def _is_planar_ring(self, ring_pos: torch.Tensor) -> bool:
        if ring_pos.size(0) < 4:
            return True
        centered = ring_pos - ring_pos.mean(dim=0, keepdim=True)
        try:
            _, _, vh = torch.linalg.svd(centered, full_matrices=False)
        except RuntimeError:
            return False
        normal = vh[-1]
        distances = (centered @ normal).abs()
        return bool((distances.max() <= self.aromatic_planarity_threshold).item())

    def _build_aromatic_ring_anchors(
        self,
        z_g: torch.Tensor,
        pos_g: torch.Tensor,
        bond_index_local: torch.Tensor,
    ):
        device = pos_g.device
        dtype = pos_g.dtype
        n = z_g.size(0)

        if n == 0 or bond_index_local.numel() == 0:
            return torch.empty(0, 3, device=device, dtype=dtype)

        z_safe = self._safe_z(z_g)
        aromatic_allowed = self.aromatic_element_table[z_safe]
        lengths, radius_sums = self._bond_lengths_and_radius_sums(
            z_g=z_g,
            pos_g=pos_g,
            bond_index_local=bond_index_local,
        )
        short_bond = lengths <= self.aromatic_bond_scale * radius_sums

        adjacency = [[] for _ in range(n)]
        edge_is_short: Dict[Tuple[int, int], bool] = {}
        src_all = bond_index_local[0].tolist()
        dst_all = bond_index_local[1].tolist()
        short_all = short_bond.tolist()

        for src, dst, is_short in zip(src_all, dst_all, short_all):
            adjacency[src].append(dst)
            adjacency[dst].append(src)
            key = (src, dst) if src < dst else (dst, src)
            edge_is_short[key] = bool(is_short)

        for neighbors in adjacency:
            neighbors.sort()

        anchors = []
        for cycle in self._find_cycles(adjacency, self.aromatic_ring_sizes):
            cycle_tensor = torch.tensor(cycle, dtype=torch.long, device=device)
            if not bool(aromatic_allowed[cycle_tensor].all().item()):
                continue

            cycle_edges_are_short = []
            for idx, src in enumerate(cycle):
                dst = cycle[(idx + 1) % len(cycle)]
                key = (src, dst) if src < dst else (dst, src)
                cycle_edges_are_short.append(edge_is_short.get(key, False))

            if not all(cycle_edges_are_short):
                continue

            ring_pos = pos_g[cycle_tensor]
            if not self._is_planar_ring(ring_pos):
                continue

            anchors.append(ring_pos.mean(dim=0, keepdim=True))

        if len(anchors) == 0:
            return torch.empty(0, 3, device=device, dtype=dtype)

        return torch.cat(anchors, dim=0)

    @staticmethod
    def _make_type(num_anchors: int, field_type: int, device) -> torch.Tensor:
        return torch.full(
            (num_anchors,),
            field_type,
            dtype=torch.long,
            device=device,
        )

    def forward(
        self,
        z: torch.Tensor,
        pos: torch.Tensor,
        batch: torch.Tensor,
    ):
        if z.ndim != 1:
            raise ValueError(f"Expected z shape [N_total], but got {tuple(z.shape)}.")

        if pos.ndim != 2 or pos.size(-1) != 3:
            raise ValueError(
                f"Expected pos shape [N_total, 3], but got {tuple(pos.shape)}."
            )

        if batch.ndim != 1:
            raise ValueError(
                f"Expected batch shape [N_total], but got {tuple(batch.shape)}."
            )

        if z.size(0) != pos.size(0) or z.size(0) != batch.size(0):
            raise ValueError(
                "z, pos, batch must have the same first dimension. "
                f"Got z={z.size(0)}, pos={pos.size(0)}, batch={batch.size(0)}."
            )

        if batch.numel() == 0:
            raise ValueError("Empty batch is not allowed.")

        z = z.long()
        batch = batch.long()

        device = pos.device
        dtype = pos.dtype
        num_graphs = int(batch.max().item()) + 1

        field_pos_list = []
        field_type_list = []
        field_batch_list = []

        bond_index_global_list = []
        bond_batch_list = []

        count_names = [
            "num_atom_anchors_per_graph",
            "num_bond_anchors_per_graph",
            "num_polar_bond_anchors_per_graph",
            "num_lone_pair_anchors_per_graph",
            "num_pi_bond_anchors_per_graph",
            "num_aromatic_ring_anchors_per_graph",
            "num_field_anchors_per_graph",
        ]
        counts = {name: [] for name in count_names}

        field_ptr = [0]

        for graph_id in range(num_graphs):
            atom_mask = batch == graph_id
            atom_global_idx = atom_mask.nonzero(as_tuple=False).view(-1)

            z_g = z[atom_global_idx]
            pos_g = pos[atom_global_idx]

            anchors_g = []
            types_g = []

            if self.add_atom_anchors:
                atom_anchor_pos = pos_g
                anchors_g.append(atom_anchor_pos)
                types_g.append(
                    self._make_type(
                        atom_anchor_pos.size(0),
                        self.FIELD_TYPE_ATOM,
                        device,
                    )
                )
                num_atom_anchors = atom_anchor_pos.size(0)
            else:
                num_atom_anchors = 0

            bond_index_local = self._infer_bonds_single(z_g=z_g, pos_g=pos_g)

            if bond_index_local.numel() > 0:
                bond_index_global = atom_global_idx[bond_index_local]
                bond_index_global_list.append(bond_index_global)
                bond_batch_list.append(
                    torch.full(
                        (bond_index_local.size(1),),
                        graph_id,
                        dtype=torch.long,
                        device=device,
                    )
                )

            if self.add_bond_anchors and bond_index_local.numel() > 0:
                src_local = bond_index_local[0]
                dst_local = bond_index_local[1]

                fractions = self.bond_anchor_fractions.to(device=device, dtype=dtype)
                src_pos = pos_g[src_local]
                dst_pos = pos_g[dst_local]

                bond_anchor_pos = (
                    (1.0 - fractions.view(1, -1, 1)) * src_pos[:, None, :]
                    + fractions.view(1, -1, 1) * dst_pos[:, None, :]
                ).reshape(-1, 3).contiguous()

                anchors_g.append(bond_anchor_pos)
                types_g.append(
                    self._make_type(
                        bond_anchor_pos.size(0),
                        self.FIELD_TYPE_BOND,
                        device,
                    )
                )
                num_bond_anchors = bond_anchor_pos.size(0)
            else:
                num_bond_anchors = 0

            if self.add_polar_bond_anchors:
                polar_anchor_pos = self._build_polar_bond_anchors(
                    z_g=z_g,
                    pos_g=pos_g,
                    bond_index_local=bond_index_local,
                )
                if polar_anchor_pos.size(0) > 0:
                    anchors_g.append(polar_anchor_pos)
                    types_g.append(
                        self._make_type(
                            polar_anchor_pos.size(0),
                            self.FIELD_TYPE_POLAR_BOND,
                            device,
                        )
                    )
                num_polar_bond_anchors = polar_anchor_pos.size(0)
            else:
                num_polar_bond_anchors = 0

            if self.add_lone_pair_anchors:
                lone_pair_anchor_pos = self._build_lone_pair_anchors(
                    z_g=z_g,
                    pos_g=pos_g,
                    bond_index_local=bond_index_local,
                )
                if lone_pair_anchor_pos.size(0) > 0:
                    anchors_g.append(lone_pair_anchor_pos)
                    types_g.append(
                        self._make_type(
                            lone_pair_anchor_pos.size(0),
                            self.FIELD_TYPE_LONE_PAIR,
                            device,
                        )
                    )
                num_lone_pair_anchors = lone_pair_anchor_pos.size(0)
            else:
                num_lone_pair_anchors = 0

            if self.add_pi_bond_anchors:
                pi_anchor_pos, _ = self._build_pi_bond_anchors(
                    z_g=z_g,
                    pos_g=pos_g,
                    bond_index_local=bond_index_local,
                )
                if pi_anchor_pos.size(0) > 0:
                    anchors_g.append(pi_anchor_pos)
                    types_g.append(
                        self._make_type(
                            pi_anchor_pos.size(0),
                            self.FIELD_TYPE_PI_BOND,
                            device,
                        )
                    )
                num_pi_bond_anchors = pi_anchor_pos.size(0)
            else:
                num_pi_bond_anchors = 0

            if self.add_aromatic_ring_anchors:
                aromatic_anchor_pos = self._build_aromatic_ring_anchors(
                    z_g=z_g,
                    pos_g=pos_g,
                    bond_index_local=bond_index_local,
                )
                if aromatic_anchor_pos.size(0) > 0:
                    anchors_g.append(aromatic_anchor_pos)
                    types_g.append(
                        self._make_type(
                            aromatic_anchor_pos.size(0),
                            self.FIELD_TYPE_AROMATIC_RING,
                            device,
                        )
                    )
                num_aromatic_ring_anchors = aromatic_anchor_pos.size(0)
            else:
                num_aromatic_ring_anchors = 0

            if len(anchors_g) == 0:
                raise ValueError(f"No field anchors generated for graph_id={graph_id}.")

            anchors_g = torch.cat(anchors_g, dim=0).to(dtype=dtype)
            types_g = torch.cat(types_g, dim=0)

            field_batch_g = torch.full(
                (anchors_g.size(0),),
                graph_id,
                dtype=torch.long,
                device=device,
            )

            field_pos_list.append(anchors_g)
            field_type_list.append(types_g)
            field_batch_list.append(field_batch_g)

            num_field_anchors = anchors_g.size(0)
            counts["num_atom_anchors_per_graph"].append(num_atom_anchors)
            counts["num_bond_anchors_per_graph"].append(num_bond_anchors)
            counts["num_polar_bond_anchors_per_graph"].append(num_polar_bond_anchors)
            counts["num_lone_pair_anchors_per_graph"].append(num_lone_pair_anchors)
            counts["num_pi_bond_anchors_per_graph"].append(num_pi_bond_anchors)
            counts["num_aromatic_ring_anchors_per_graph"].append(
                num_aromatic_ring_anchors
            )
            counts["num_field_anchors_per_graph"].append(num_field_anchors)
            field_ptr.append(field_ptr[-1] + num_field_anchors)

        field_pos = torch.cat(field_pos_list, dim=0)
        field_type = torch.cat(field_type_list, dim=0)
        field_batch = torch.cat(field_batch_list, dim=0)
        field_ptr = torch.tensor(field_ptr, dtype=torch.long, device=device)

        if len(bond_index_global_list) > 0:
            bond_index = torch.cat(bond_index_global_list, dim=1)
            bond_batch = torch.cat(bond_batch_list, dim=0)
        else:
            bond_index = torch.empty(2, 0, dtype=torch.long, device=device)
            bond_batch = torch.empty(0, dtype=torch.long, device=device)

        output = {
            "field_pos": field_pos,
            "field_type": field_type,
            "field_batch": field_batch,
            "field_ptr": field_ptr,
            "bond_index": bond_index,
            "bond_batch": bond_batch,
        }

        for name, values in counts.items():
            output[name] = torch.tensor(values, dtype=torch.long, device=device)

        return output
