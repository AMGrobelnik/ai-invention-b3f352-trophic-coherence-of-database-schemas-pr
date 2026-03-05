#!/usr/bin/env python3
"""GNN Learnability vs Trophic Coherence experiment.

Train 4 model types (single-table MLP, multi-table MLP, HeteroSAGE, TMP)
on synthetic relational databases with varying trophic incoherence q.
Measure test AUROC, correlations, and hypothesis tests.

Key design:
- HeteroSAGE: ManualHeteroGNN with per-edge-type SAGEConv via HeteroConv
- TMP (Trophic Message Passing): Shared-parameter GNN where all "aligned" edges
  share one SAGEConv and all "opposing" edges share another, providing a structural
  inductive bias based on trophic coherence.
"""

import copy
import gc
import json
import math
import os
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from scipy import stats
from sklearn.metrics import roc_auc_score
from torch.optim import Adam
from torch_geometric.data import HeteroData
from torch_geometric.nn import SAGEConv, HeteroConv

# ───────────────────── Logging ─────────────────────
logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
Path("logs").mkdir(exist_ok=True)
logger.add("logs/run.log", rotation="30 MB", level="DEBUG")

# ───────────────────── Hardware Detection ─────────────────────
def _detect_cpus() -> int:
    try:
        parts = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if parts[0] != "max":
            return math.ceil(int(parts[0]) / int(parts[1]))
    except (FileNotFoundError, ValueError):
        pass
    try:
        q = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        p = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        if q > 0:
            return math.ceil(q / p)
    except (FileNotFoundError, ValueError):
        pass
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        pass
    return os.cpu_count() or 1


def _container_ram_gb() -> float | None:
    for p in ["/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"]:
        try:
            v = Path(p).read_text().strip()
            if v != "max" and int(v) < 1_000_000_000_000:
                return int(v) / 1e9
        except (FileNotFoundError, ValueError):
            pass
    return None


NUM_CPUS = _detect_cpus()
HAS_GPU = torch.cuda.is_available()
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / 1e9 if HAS_GPU else 0
DEVICE = torch.device("cuda" if HAS_GPU else "cpu")
TOTAL_RAM_GB = _container_ram_gb() or 16.0

logger.info(f"Hardware: {NUM_CPUS} CPUs, {TOTAL_RAM_GB:.1f} GB RAM, GPU={HAS_GPU} ({VRAM_GB:.1f} GB VRAM)")
logger.info(f"Device: {DEVICE}")

# ───────────────────── Memory Limits ─────────────────────
RAM_BUDGET = int(TOTAL_RAM_GB * 0.7 * 1e9)
resource.setrlimit(resource.RLIMIT_AS, (RAM_BUDGET * 3, RAM_BUDGET * 3))

if HAS_GPU:
    _free, _total = torch.cuda.mem_get_info(0)
    torch.cuda.set_per_process_memory_fraction(0.85)

# ───────────────────── Constants ─────────────────────
MODEL_SEEDS = [42, 123, 456]
MAX_EPOCHS = 200
PATIENCE = 25
MLP_LR = 0.01
GNN_LR = 0.003  # Lower LR for GNN stability
HIDDEN_DIM = 64
NUM_GNN_LAYERS = 2  # 2 layers (avoid over-smoothing, target is 2-3 hops from sources)
DROPOUT = 0.3
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0  # Gradient clipping for GNN stability
TMP_THRESHOLD = 0.5
IN_DIM = 26  # All node features padded to 26


# ───────────────────── Seed Utilities ─────────────────────
def set_all_seeds(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if HAS_GPU:
        torch.cuda.manual_seed_all(seed)


# ───────────────────── Phase 0: Data Loading ─────────────────────
def load_databases(data_path: Path, max_examples: int | None = None) -> list[dict]:
    logger.info(f"Loading data from {data_path}")
    raw = json.loads(data_path.read_text())
    examples = raw["datasets"][0]["examples"]
    if max_examples is not None:
        examples = examples[:max_examples]
    logger.info(f"Loaded {len(examples)} examples")

    databases = []
    for example in examples:
        inp = json.loads(example["input"])
        out = json.loads(example["output"])
        databases.append({
            "schema": inp["schema"],
            "tables_data": inp["tables_data"],
            "target_table": inp["target_table"],
            "target_column": inp["target_column"],
            "signal_source_table": inp["signal_source_table"],
            "signal_join_path": inp["signal_join_path"],
            "computed_q": out["computed_q"],
            "target_q": out["target_q"],
            "baseline_single_acc": out["single_table_accuracy"],
            "baseline_cross_acc": out["cross_table_accuracy"],
            "accuracy_gap": out["accuracy_gap"],
            "q_bucket": example["metadata_q_bucket"],
            "seed": example["metadata_seed"],
        })
    return databases


# ───────────────────── Phase 1: Build HeteroData ─────────────────────
def _build_node_features(db: dict) -> tuple[dict, dict]:
    """Build node feature tensors and labels for all tables."""
    schema = db["schema"]
    tables_data = db["tables_data"]
    target_table = db["target_table"]
    num_tables = schema["num_tables"]

    x_dict = {}
    y_dict = {}

    for i in range(num_tables):
        table_name = f"table_{i}"
        records = tables_data[table_name]
        num_rows = len(records)

        # Numeric features: feat_0..feat_4
        numeric = np.array(
            [[r[f"feat_{j}"] for j in range(5)] for r in records], dtype=np.float32
        )

        # Categorical features: feat_5, feat_6 → one-hot (10 categories each)
        cat5 = np.zeros((num_rows, 10), dtype=np.float32)
        cat6 = np.zeros((num_rows, 10), dtype=np.float32)
        for row_idx, r in enumerate(records):
            c5 = int(r["feat_5"])
            c6 = int(r["feat_6"])
            if 0 <= c5 < 10:
                cat5[row_idx, c5] = 1.0
            if 0 <= c6 < 10:
                cat6[row_idx, c6] = 1.0

        x = np.concatenate([numeric, cat5, cat6], axis=1)  # [num_rows, 25]

        if table_name == target_table:
            confound = np.array(
                [[r["feat_confound"]] for r in records], dtype=np.float32
            )
            x = np.concatenate([x, confound], axis=1)  # [num_rows, 26]
            y_dict[table_name] = torch.tensor(
                [r["label"] for r in records], dtype=torch.long
            )

        # Pad to max_dim = 26
        if x.shape[1] < IN_DIM:
            pad = np.zeros((num_rows, IN_DIM - x.shape[1]), dtype=np.float32)
            x = np.concatenate([x, pad], axis=1)

        x_dict[table_name] = torch.tensor(x, dtype=torch.float32)

    return x_dict, y_dict


def build_hetero_data(db: dict, model_seed: int) -> HeteroData:
    """Convert one database to a PyG HeteroData object with train/val/test splits."""
    data = HeteroData()
    schema = db["schema"]
    tables_data = db["tables_data"]
    target_table = db["target_table"]

    x_dict, y_dict = _build_node_features(db)

    for name, x in x_dict.items():
        data[name].x = x
    for name, y in y_dict.items():
        data[name].y = y

    # Build edge indices from FK relationships
    for u, v in schema["edges"]:
        src_name = f"table_{u}"
        dst_name = f"table_{v}"
        records = tables_data[src_name]
        fk_col = f"fk_{v}"

        if fk_col not in records[0]:
            logger.warning(f"FK column {fk_col} missing in {src_name}")
            continue

        src_indices = []
        dst_indices = []
        max_dst = len(tables_data[dst_name])
        for idx, r in enumerate(records):
            fk_val = int(r[fk_col])
            if 0 <= fk_val < max_dst:
                src_indices.append(idx)
                dst_indices.append(fk_val)

        if not src_indices:
            continue

        # Forward edge: table_u -> table_v (FK direction)
        edge_type = (src_name, f"fk_{u}_to_{v}", dst_name)
        data[edge_type].edge_index = torch.tensor(
            [src_indices, dst_indices], dtype=torch.long
        )

        # Reverse edge for bidirectional message passing
        rev_edge_type = (dst_name, f"rev_fk_{u}_to_{v}", src_name)
        data[rev_edge_type].edge_index = torch.tensor(
            [dst_indices, src_indices], dtype=torch.long
        )

    # Create train/val/test masks (stratified by label)
    n = data[target_table].y.size(0)
    y_np = data[target_table].y.numpy()
    rng = np.random.RandomState(model_seed)

    # Stratified split
    idx_0 = np.where(y_np == 0)[0]
    idx_1 = np.where(y_np == 1)[0]
    rng.shuffle(idx_0)
    rng.shuffle(idx_1)

    def split_indices(indices):
        n_i = len(indices)
        t1 = int(0.7 * n_i)
        t2 = int(0.85 * n_i)
        return indices[:t1], indices[t1:t2], indices[t2:]

    train_0, val_0, test_0 = split_indices(idx_0)
    train_1, val_1, test_1 = split_indices(idx_1)

    train_idx = np.concatenate([train_0, train_1])
    val_idx = np.concatenate([val_0, val_1])
    test_idx = np.concatenate([test_0, test_1])

    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask = torch.zeros(n, dtype=torch.bool)
    test_mask = torch.zeros(n, dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    data[target_table].train_mask = train_mask
    data[target_table].val_mask = val_mask
    data[target_table].test_mask = test_mask

    return data


# ───────────────────── Phase 2: TMP Edge Classification ─────────────────────
def classify_edges_by_trophic(db: dict, edge_types: list[tuple]) -> dict:
    """Classify each edge type as 'aligned' or 'opposing' based on trophic levels.

    Returns dict: edge_type_tuple -> 'aligned' or 'opposing'
    """
    trophic_levels = db["schema"]["trophic_levels"]
    alignment = {}

    for edge_type in edge_types:
        src_type, rel, dst_type = edge_type
        src_level = trophic_levels.get(src_type, 1.0)
        dst_level = trophic_levels.get(dst_type, 1.0)
        trophic_diff = dst_level - src_level

        if "rev_" in rel:
            is_aligned = abs(trophic_diff + 1.0) < TMP_THRESHOLD
        else:
            is_aligned = abs(trophic_diff - 1.0) < TMP_THRESHOLD

        alignment[edge_type] = "aligned" if is_aligned else "opposing"

    return alignment


# ───────────────────── Phase 3: Model Definitions ─────────────────────
class SingleTableMLP(nn.Module):
    """MLP on target table features only."""
    def __init__(self, in_dim: int, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        return self.fc3(x).squeeze(-1)


class MultiTableMLP(nn.Module):
    """MLP on target table + aggregated neighbor features."""
    def __init__(self, in_dim: int, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        return self.fc3(x).squeeze(-1)


class ManualHeteroGNN(nn.Module):
    """Heterogeneous GNN using HeteroConv with per-edge-type SAGEConv.

    Each edge type gets its own SAGEConv parameters.
    Uses residual connections and LayerNorm for stability.
    """
    def __init__(
        self,
        metadata: tuple,
        in_channels: int = IN_DIM,
        hidden_channels: int = HIDDEN_DIM,
        num_layers: int = NUM_GNN_LAYERS,
    ):
        super().__init__()
        node_types, edge_types = metadata

        # Per-node-type input projection
        self.input_lins = nn.ModuleDict()
        for nt in node_types:
            self.input_lins[nt] = nn.Linear(in_channels, hidden_channels)

        # Heterogeneous convolution layers
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            conv_dict = {}
            for et in edge_types:
                conv_dict[et] = SAGEConv(
                    (hidden_channels, hidden_channels),
                    hidden_channels,
                )
            self.convs.append(HeteroConv(conv_dict, aggr='sum'))
            # Per-node-type layer norm
            norm_dict = nn.ModuleDict()
            for nt in node_types:
                norm_dict[nt] = nn.LayerNorm(hidden_channels)
            self.norms.append(norm_dict)

        self.dropout = nn.Dropout(DROPOUT)
        self.classifier = nn.Linear(hidden_channels, 1)
        self._node_types = node_types

    def forward(
        self,
        x_dict: dict[str, torch.Tensor],
        edge_index_dict: dict[tuple, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        # Project input features to hidden dimension
        h_dict = {}
        for nt, x in x_dict.items():
            h_dict[nt] = F.relu(self.input_lins[nt](x))

        # Message passing layers with residual connections
        for conv, norm_dict in zip(self.convs, self.norms):
            out_dict = conv(h_dict, edge_index_dict)
            new_h_dict = {}
            for nt in h_dict:
                if nt in out_dict:
                    h = h_dict[nt] + out_dict[nt]
                    h = norm_dict[nt](h)
                    h = F.relu(h)
                    h = self.dropout(h)
                else:
                    h = h_dict[nt]
                new_h_dict[nt] = h
            h_dict = new_h_dict

        out_dict = {nt: self.classifier(h) for nt, h in h_dict.items()}
        return out_dict, h_dict


class TMPHeteroGNN(nn.Module):
    """Trophic Message Passing GNN with shared parameters by alignment category.

    KEY DIFFERENCE from ManualHeteroGNN: Instead of separate parameters per edge type,
    TMP uses only 2 SAGEConv per layer:
    - aligned_conv: shared across ALL edges where trophic_diff ≈ 1 (or reverse ≈ -1)
    - opposing_conv: shared across ALL edges where trophic_diff deviates from ±1

    This provides an inductive bias: the model learns general "aligned" vs "opposing"
    message passing patterns, rather than per-edge-type patterns. This acts as a
    regularizer and encodes the trophic structure into the architecture.
    """
    def __init__(
        self,
        metadata: tuple,
        alignment_map: dict,
        in_channels: int = IN_DIM,
        hidden_channels: int = HIDDEN_DIM,
        num_layers: int = NUM_GNN_LAYERS,
    ):
        super().__init__()
        node_types, edge_types = metadata
        self._alignment_map = alignment_map
        self._node_types = list(node_types)
        self._edge_types = list(edge_types)

        # Per-node-type input projection
        self.input_lins = nn.ModuleDict()
        for nt in node_types:
            self.input_lins[nt] = nn.Linear(in_channels, hidden_channels)

        # Per-layer: 2 shared SAGEConv (aligned + opposing)
        self.aligned_convs = nn.ModuleList()
        self.opposing_convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.aligned_convs.append(
                SAGEConv((hidden_channels, hidden_channels), hidden_channels)
            )
            self.opposing_convs.append(
                SAGEConv((hidden_channels, hidden_channels), hidden_channels)
            )
            norm_dict = nn.ModuleDict()
            for nt in node_types:
                norm_dict[nt] = nn.LayerNorm(hidden_channels)
            self.norms.append(norm_dict)

        self.dropout = nn.Dropout(DROPOUT)
        self.classifier = nn.Linear(hidden_channels, 1)

    def forward(
        self,
        x_dict: dict[str, torch.Tensor],
        edge_index_dict: dict[tuple, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        # Project input features to hidden dimension
        h_dict = {}
        for nt, x in x_dict.items():
            h_dict[nt] = F.relu(self.input_lins[nt](x))

        # Message passing with shared aligned/opposing convolutions
        for layer_idx in range(len(self.aligned_convs)):
            aligned_conv = self.aligned_convs[layer_idx]
            opposing_conv = self.opposing_convs[layer_idx]
            norm_dict = self.norms[layer_idx]

            # Aggregate messages by destination node type
            agg_dict: dict[str, torch.Tensor] = {}
            for et, edge_index in edge_index_dict.items():
                src_type, rel, dst_type = et
                alignment = self._alignment_map.get(et, "aligned")

                if alignment == "opposing":
                    conv = opposing_conv
                else:
                    conv = aligned_conv

                out = conv((h_dict[src_type], h_dict[dst_type]), edge_index)

                if dst_type in agg_dict:
                    agg_dict[dst_type] = agg_dict[dst_type] + out
                else:
                    agg_dict[dst_type] = out

            # Update with residual + norm
            new_h_dict = {}
            for nt in h_dict:
                if nt in agg_dict:
                    h = h_dict[nt] + agg_dict[nt]
                    h = norm_dict[nt](h)
                    h = F.relu(h)
                    h = self.dropout(h)
                else:
                    h = h_dict[nt]
                new_h_dict[nt] = h
            h_dict = new_h_dict

        out_dict = {nt: self.classifier(h) for nt, h in h_dict.items()}
        return out_dict, h_dict


# ───────────────────── Phase 4: Training Loops ─────────────────────
def train_mlp_model(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
    lr: float = MLP_LR,
) -> dict:
    """Train an MLP with early stopping on validation AUROC."""
    device = DEVICE
    model = model.to(device)
    X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
    y_tensor = torch.tensor(y, dtype=torch.float32, device=device)
    train_m = torch.tensor(train_mask, dtype=torch.bool, device=device)
    val_m = torch.tensor(val_mask, dtype=torch.bool, device=device)
    test_m = torch.tensor(test_mask, dtype=torch.bool, device=device)

    optimizer = Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)

    best_val_auroc = 0.0
    best_epoch = 0
    best_state = None

    for epoch in range(max_epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(X_tensor)
        loss = F.binary_cross_entropy_with_logits(logits[train_m], y_tensor[train_m])

        if torch.isnan(loss):
            logger.warning(f"MLP NaN loss at epoch {epoch}")
            break

        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_tensor)
            val_probs = torch.sigmoid(val_logits[val_m]).cpu().numpy()
            val_y = y[val_mask]
            try:
                val_auroc = roc_auc_score(val_y, val_probs)
            except ValueError:
                val_auroc = 0.5

        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        if epoch - best_epoch > patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        test_logits = model(X_tensor)
        test_probs = torch.sigmoid(test_logits[test_m]).cpu().numpy()
        test_y = y[test_mask]
        try:
            test_auroc = roc_auc_score(test_y, test_probs)
        except ValueError:
            test_auroc = 0.5

        # Get embeddings for Fisher analysis
        h = F.relu(model.fc1(X_tensor))
        h = F.relu(model.fc2(h))
        embeddings = h[test_m].cpu().numpy()

    model.cpu()
    del X_tensor, y_tensor, train_m, val_m, test_m
    if HAS_GPU:
        torch.cuda.empty_cache()

    return {
        "test_auroc": float(test_auroc),
        "best_val_auroc": float(best_val_auroc),
        "best_epoch": int(best_epoch),
        "total_epochs": epoch + 1 if epoch > 0 else 0,
        "embeddings": embeddings,
        "test_y": test_y,
    }


def train_gnn_model(
    model: nn.Module,
    data: HeteroData,
    target_table: str,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
    lr: float = GNN_LR,
) -> dict:
    """Train a GNN (ManualHeteroGNN or TMPHeteroGNN) with early stopping."""
    device = DEVICE
    data = data.to(device)
    model = model.to(device)

    optimizer = Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)

    # Verify forward pass works
    model.eval()
    try:
        with torch.no_grad():
            out_dict, h_dict = model(data.x_dict, data.edge_index_dict)
            # Check output is valid
            if target_table not in out_dict:
                raise ValueError(f"Target table {target_table} not in output: {list(out_dict.keys())}")
            test_out = out_dict[target_table].squeeze(-1)
            if torch.isnan(test_out).any():
                raise ValueError("NaN in initial forward pass output")
    except Exception as e:
        logger.warning(f"GNN forward pass failed: {e}")
        data = data.cpu()
        model = model.cpu()
        if HAS_GPU:
            torch.cuda.empty_cache()
        return {
            "test_auroc": 0.5, "best_val_auroc": 0.5,
            "best_epoch": 0, "total_epochs": 0,
            "embeddings": np.zeros((1, HIDDEN_DIM)), "test_y": np.array([0]),
            "failed": True, "error": str(e),
        }

    y = data[target_table].y.float()
    train_mask = data[target_table].train_mask
    val_mask = data[target_table].val_mask
    test_mask = data[target_table].test_mask

    best_val_auroc = 0.0
    best_epoch = 0
    best_state = None
    nan_count = 0

    for epoch in range(max_epochs):
        model.train()
        optimizer.zero_grad()
        out_dict, _ = model(data.x_dict, data.edge_index_dict)
        logits = out_dict[target_table].squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits[train_mask], y[train_mask])

        if torch.isnan(loss):
            nan_count += 1
            if nan_count > 3:
                logger.warning(f"GNN: Too many NaN losses, stopping at epoch {epoch}")
                break
            continue

        loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            out_dict, _ = model(data.x_dict, data.edge_index_dict)
            val_logits = out_dict[target_table].squeeze(-1)
            val_probs = torch.sigmoid(val_logits[val_mask]).cpu().numpy()
            val_y = data[target_table].y[val_mask].cpu().numpy()
            try:
                val_auroc = roc_auc_score(val_y, val_probs)
            except ValueError:
                val_auroc = 0.5

        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        if epoch - best_epoch > patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        out_dict, h_dict = model(data.x_dict, data.edge_index_dict)
        test_logits = out_dict[target_table].squeeze(-1)
        test_probs = torch.sigmoid(test_logits[test_mask]).cpu().numpy()
        test_y = data[target_table].y[test_mask].cpu().numpy()
        try:
            test_auroc = roc_auc_score(test_y, test_probs)
        except ValueError:
            test_auroc = 0.5
        embeddings = h_dict[target_table][test_mask].cpu().numpy()

    data = data.cpu()
    model = model.cpu()
    if HAS_GPU:
        torch.cuda.empty_cache()

    return {
        "test_auroc": float(test_auroc),
        "best_val_auroc": float(best_val_auroc),
        "best_epoch": int(best_epoch),
        "total_epochs": epoch + 1,
        "embeddings": embeddings,
        "test_y": test_y,
        "failed": False,
    }


# ───────────────────── Phase 5: Multi-table Feature Engineering ─────────────────────
def compute_multitable_features(db: dict) -> tuple[np.ndarray, np.ndarray]:
    """Build feature matrix for multi-table MLP baseline.

    Aggregates 1-hop FK-joined features from both incoming and outgoing FK edges.
    """
    target_table = db["target_table"]
    target_records = db["tables_data"][target_table]
    target_t = int(target_table.split("_")[1])
    num_target_rows = len(target_records)

    # Base features for target table
    numeric = np.array(
        [[r[f"feat_{j}"] for j in range(5)] for r in target_records], dtype=np.float32
    )
    cat5 = np.zeros((num_target_rows, 10), dtype=np.float32)
    cat6 = np.zeros((num_target_rows, 10), dtype=np.float32)
    for idx, r in enumerate(target_records):
        c5 = int(r["feat_5"])
        c6 = int(r["feat_6"])
        if 0 <= c5 < 10:
            cat5[idx, c5] = 1.0
        if 0 <= c6 < 10:
            cat6[idx, c6] = 1.0
    confound = np.array(
        [[r["feat_confound"]] for r in target_records], dtype=np.float32
    )
    X_base = np.concatenate([numeric, cat5, cat6, confound], axis=1)

    agg_features = []
    edges = db["schema"]["edges"]

    # Incoming FK edges: tables with FK → target (table_u has fk_target)
    for u, v in edges:
        if v == target_t:
            source_records = db["tables_data"][f"table_{u}"]
            fk_col = f"fk_{v}"
            if fk_col not in source_records[0]:
                continue
            grouped = defaultdict(list)
            for r in source_records:
                fk_val = int(r[fk_col])
                grouped[fk_val].append([r[f"feat_{j}"] for j in range(5)])
            agg = np.zeros((num_target_rows, 5), dtype=np.float32)
            for i in range(num_target_rows):
                if i in grouped:
                    agg[i] = np.mean(grouped[i], axis=0)
            agg_features.append(agg)

    # Outgoing FK edges: target has FK → other table
    for u, v in edges:
        if u == target_t:
            fk_col = f"fk_{v}"
            if fk_col not in target_records[0]:
                continue
            dst_records = db["tables_data"][f"table_{v}"]
            max_dst = len(dst_records)
            fk_feats = np.zeros((num_target_rows, 5), dtype=np.float32)
            for i, r in enumerate(target_records):
                fk_val = int(r[fk_col])
                if 0 <= fk_val < max_dst:
                    dst_r = dst_records[fk_val]
                    fk_feats[i] = [dst_r[f"feat_{j}"] for j in range(5)]
            agg_features.append(fk_feats)

    if agg_features:
        X_multi = np.concatenate([X_base] + agg_features, axis=1)
    else:
        X_multi = X_base

    y = np.array([r["label"] for r in target_records], dtype=np.int64)
    return X_multi, y


# ───────────────────── Fisher Discriminant Ratio ─────────────────────
def compute_fisher_ratio(embeddings: np.ndarray, labels: np.ndarray) -> float:
    """Compute average Fisher discriminant ratio across embedding dimensions."""
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(-1, 1)
    mask0 = labels == 0
    mask1 = labels == 1
    if mask0.sum() < 2 or mask1.sum() < 2:
        return 0.0
    mu0 = embeddings[mask0].mean(axis=0)
    mu1 = embeddings[mask1].mean(axis=0)
    var0 = embeddings[mask0].var(axis=0) + 1e-8
    var1 = embeddings[mask1].var(axis=0) + 1e-8
    fisher = (mu0 - mu1) ** 2 / (var0 + var1)
    return float(np.mean(fisher))


# ───────────────────── Phase 6: Main Experiment Loop ─────────────────────
def run_one_db_seed(db: dict, model_seed: int, db_idx: int, total_dbs: int) -> dict:
    """Run all 4 models on one database with one model seed."""
    target_table = db["target_table"]
    logger.info(
        f"  DB {db_idx+1}/{total_dbs} q={db['computed_q']:.2f} bucket={db['q_bucket']} "
        f"seed={db['seed']} model_seed={model_seed}"
    )

    # ── Build data (uses model_seed for splits) ──
    set_all_seeds(model_seed)
    data_standard = build_hetero_data(db, model_seed)

    train_mask = data_standard[target_table].train_mask.numpy()
    val_mask = data_standard[target_table].val_mask.numpy()
    test_mask = data_standard[target_table].test_mask.numpy()

    # ── Single-table MLP ──
    X_single = data_standard[target_table].x.numpy()
    y_single = data_standard[target_table].y.numpy()
    set_all_seeds(model_seed)
    single_mlp = SingleTableMLP(in_dim=X_single.shape[1])
    res_single = train_mlp_model(single_mlp, X_single, y_single, train_mask, val_mask, test_mask)
    fisher_single = compute_fisher_ratio(res_single["embeddings"], res_single["test_y"])
    logger.debug(f"    Single MLP: AUROC={res_single['test_auroc']:.4f}")
    del single_mlp
    gc.collect()

    # ── Multi-table MLP ──
    X_multi, y_multi = compute_multitable_features(db)
    set_all_seeds(model_seed)
    multi_mlp = MultiTableMLP(in_dim=X_multi.shape[1])
    res_multi = train_mlp_model(multi_mlp, X_multi, y_multi, train_mask, val_mask, test_mask)
    fisher_multi = compute_fisher_ratio(res_multi["embeddings"], res_multi["test_y"])
    logger.debug(f"    Multi MLP: AUROC={res_multi['test_auroc']:.4f}")
    del multi_mlp
    gc.collect()

    # ── HeteroSAGE (standard per-edge-type GNN) ──
    set_all_seeds(model_seed)
    res_gnn = {"test_auroc": 0.5, "best_val_auroc": 0.5, "best_epoch": 0, "total_epochs": 0}
    fisher_gnn = 0.0
    try:
        gnn = ManualHeteroGNN(
            metadata=data_standard.metadata(),
            in_channels=IN_DIM,
            hidden_channels=HIDDEN_DIM,
            num_layers=NUM_GNN_LAYERS,
        )
        res_gnn = train_gnn_model(gnn, data_standard, target_table)
        fisher_gnn = compute_fisher_ratio(res_gnn["embeddings"], res_gnn["test_y"])
        logger.debug(f"    HeteroSAGE: AUROC={res_gnn['test_auroc']:.4f} (failed={res_gnn.get('failed', False)})")
        del gnn
    except Exception:
        logger.exception("    HeteroSAGE failed")
    gc.collect()
    if HAS_GPU:
        torch.cuda.empty_cache()

    # ── TMP (shared-parameter trophic message passing) ──
    set_all_seeds(model_seed)
    res_tmp = {"test_auroc": 0.5, "best_val_auroc": 0.5, "best_epoch": 0, "total_epochs": 0}
    fisher_tmp = 0.0
    n_aligned = 0
    n_opposing = 0
    try:
        alignment_map = classify_edges_by_trophic(db, list(data_standard.edge_types))
        n_aligned = sum(1 for v in alignment_map.values() if v == "aligned")
        n_opposing = sum(1 for v in alignment_map.values() if v == "opposing")
        logger.debug(f"    TMP edge classification: {n_aligned} aligned, {n_opposing} opposing")

        tmp_model = TMPHeteroGNN(
            metadata=data_standard.metadata(),
            alignment_map=alignment_map,
            in_channels=IN_DIM,
            hidden_channels=HIDDEN_DIM,
            num_layers=NUM_GNN_LAYERS,
        )
        # Use the SAME data as HeteroSAGE - difference is in the model architecture
        res_tmp = train_gnn_model(tmp_model, data_standard, target_table)
        fisher_tmp = compute_fisher_ratio(res_tmp["embeddings"], res_tmp["test_y"])
        logger.debug(f"    TMP: AUROC={res_tmp['test_auroc']:.4f} (failed={res_tmp.get('failed', False)})")
        del tmp_model
    except Exception:
        logger.exception("    TMP failed")
    gc.collect()
    if HAS_GPU:
        torch.cuda.empty_cache()

    return {
        "db_q": db["computed_q"],
        "db_target_q": db["target_q"],
        "q_bucket": db["q_bucket"],
        "db_seed": db["seed"],
        "model_seed": model_seed,
        "single_mlp_auroc": res_single["test_auroc"],
        "multi_mlp_auroc": res_multi["test_auroc"],
        "hetero_sage_auroc": res_gnn["test_auroc"],
        "tmp_auroc": res_tmp["test_auroc"],
        "gnn_vs_single_gap": res_gnn["test_auroc"] - res_single["test_auroc"],
        "gnn_vs_multi_gap": res_gnn["test_auroc"] - res_multi["test_auroc"],
        "tmp_vs_gnn_gap": res_tmp["test_auroc"] - res_gnn["test_auroc"],
        "gnn_convergence_epoch": res_gnn.get("best_epoch", 0),
        "tmp_convergence_epoch": res_tmp.get("best_epoch", 0),
        "single_mlp_val_auroc": res_single["best_val_auroc"],
        "multi_mlp_val_auroc": res_multi["best_val_auroc"],
        "hetero_sage_val_auroc": res_gnn["best_val_auroc"],
        "tmp_val_auroc": res_tmp["best_val_auroc"],
        "fisher_ratio_single": fisher_single,
        "fisher_ratio_multi": fisher_multi,
        "fisher_ratio_gnn": fisher_gnn,
        "fisher_ratio_tmp": fisher_tmp,
        "baseline_single_acc": db["baseline_single_acc"],
        "baseline_cross_acc": db["baseline_cross_acc"],
        "tmp_n_aligned": n_aligned,
        "tmp_n_opposing": n_opposing,
    }


# ───────────────────── Phase 7: Analysis ─────────────────────
def safe_pearsonr(x, y):
    if len(x) < 3 or np.std(x) < 1e-10 or np.std(y) < 1e-10:
        return 0.0, 1.0
    r, p = stats.pearsonr(x, y)
    return float(r), float(p)


def safe_spearmanr(x, y):
    if len(x) < 3 or np.std(x) < 1e-10 or np.std(y) < 1e-10:
        return 0.0, 1.0
    r, p = stats.spearmanr(x, y)
    return float(r), float(p)


def analyze_results(results: list[dict], databases: list[dict]) -> dict:
    """Compute correlations, regressions, and hypothesis tests."""
    df = pd.DataFrame(results)
    logger.info(f"Analyzing {len(df)} result rows")

    agg = df.groupby(["db_q", "q_bucket", "db_seed"]).agg(
        mean_single=("single_mlp_auroc", "mean"),
        std_single=("single_mlp_auroc", "std"),
        mean_multi=("multi_mlp_auroc", "mean"),
        std_multi=("multi_mlp_auroc", "std"),
        mean_gnn=("hetero_sage_auroc", "mean"),
        std_gnn=("hetero_sage_auroc", "std"),
        mean_tmp=("tmp_auroc", "mean"),
        std_tmp=("tmp_auroc", "std"),
        mean_gnn_gap=("gnn_vs_single_gap", "mean"),
        mean_multi_gap=("gnn_vs_multi_gap", "mean"),
        mean_tmp_gap=("tmp_vs_gnn_gap", "mean"),
        mean_gnn_epoch=("gnn_convergence_epoch", "mean"),
        mean_tmp_epoch=("tmp_convergence_epoch", "mean"),
        mean_fisher_single=("fisher_ratio_single", "mean"),
        mean_fisher_multi=("fisher_ratio_multi", "mean"),
        mean_fisher_gnn=("fisher_ratio_gnn", "mean"),
        mean_fisher_tmp=("fisher_ratio_tmp", "mean"),
    ).reset_index()

    q_vals = agg["db_q"].values
    gnn_vals = agg["mean_gnn"].values
    tmp_vals = agg["mean_tmp"].values
    gap_vals = agg["mean_gnn_gap"].values
    tmp_gap_vals = agg["mean_tmp_gap"].values
    epoch_vals = agg["mean_gnn_epoch"].values
    fisher_gnn_vals = agg["mean_fisher_gnn"].values

    # Correlations
    pearson_gnn_r, pearson_gnn_p = safe_pearsonr(q_vals, gnn_vals)
    spearman_gnn_r, spearman_gnn_p = safe_spearmanr(q_vals, gnn_vals)
    pearson_gap_r, pearson_gap_p = safe_pearsonr(q_vals, gap_vals)
    spearman_gap_r, spearman_gap_p = safe_spearmanr(q_vals, gap_vals)
    pearson_tmp_r, pearson_tmp_p = safe_pearsonr(q_vals, tmp_gap_vals)
    spearman_tmp_r, spearman_tmp_p = safe_spearmanr(q_vals, tmp_gap_vals)
    pearson_epoch_r, pearson_epoch_p = safe_pearsonr(q_vals, epoch_vals)
    pearson_fisher_r, pearson_fisher_p = safe_pearsonr(q_vals, fisher_gnn_vals)

    # Linear regressions
    if len(q_vals) >= 3 and np.std(q_vals) > 1e-10:
        slope, intercept, r_value, p_value, std_err = stats.linregress(q_vals, gnn_vals)
    else:
        slope, intercept, r_value, p_value, std_err = 0, 0, 0, 1, 0

    if len(q_vals) >= 3 and np.std(q_vals) > 1e-10:
        tmp_slope, tmp_intercept, tmp_r, tmp_p, tmp_se = stats.linregress(q_vals, tmp_vals)
    else:
        tmp_slope, tmp_intercept, tmp_r, tmp_p, tmp_se = 0, 0, 0, 1, 0

    # Hypothesis tests
    h1_supported = pearson_gnn_r < -0.3 and pearson_gnn_p < 0.1
    h2_high_q = agg[agg["db_q"] > 6.0]
    h2_supported = bool(h2_high_q["mean_tmp_gap"].mean() > 0.01) if len(h2_high_q) > 0 else False
    h3_supported = spearman_gnn_r < -0.3 and spearman_gnn_p < 0.1

    # Summary by q level
    q_level_agg = df.groupby("q_bucket").agg(
        q_value=("db_q", "mean"),
        single_mlp=("single_mlp_auroc", "mean"),
        multi_mlp=("multi_mlp_auroc", "mean"),
        hetero_sage=("hetero_sage_auroc", "mean"),
        tmp=("tmp_auroc", "mean"),
        gnn_gap=("gnn_vs_single_gap", "mean"),
        tmp_benefit=("tmp_vs_gnn_gap", "mean"),
    ).reset_index()

    summary_rows = []
    for _, row in q_level_agg.iterrows():
        summary_rows.append({
            "q_level": int(row["q_bucket"]),
            "q_value": round(float(row["q_value"]), 4),
            "single_mlp": round(float(row["single_mlp"]), 4),
            "multi_mlp": round(float(row["multi_mlp"]), 4),
            "hetero_sage": round(float(row["hetero_sage"]), 4),
            "tmp": round(float(row["tmp"]), 4),
            "gnn_gap": round(float(row["gnn_gap"]), 4),
            "tmp_benefit": round(float(row["tmp_benefit"]), 4),
        })

    return {
        "experiment": "gnn_learnability_vs_trophic_coherence",
        "num_databases": len(databases),
        "num_q_levels": len(q_level_agg),
        "q_values": sorted(df["db_q"].unique().tolist()),
        "model_seeds": MODEL_SEEDS,
        "total_runs": len(results),
        "per_run_results": [
            {k: v for k, v in r.items() if k not in ("embeddings", "test_y")}
            for r in results
        ],
        "aggregated_results": [
            {k: (round(float(v), 6) if isinstance(v, (float, np.floating)) else v)
             for k, v in row.items()}
            for row in agg.to_dict(orient="records")
        ],
        "correlations": {
            "gnn_auroc_vs_q": {
                "pearson_r": round(pearson_gnn_r, 4),
                "pearson_p": round(pearson_gnn_p, 6),
                "spearman_r": round(spearman_gnn_r, 4),
                "spearman_p": round(spearman_gnn_p, 6),
            },
            "gnn_gap_vs_q": {
                "pearson_r": round(pearson_gap_r, 4),
                "pearson_p": round(pearson_gap_p, 6),
                "spearman_r": round(spearman_gap_r, 4),
                "spearman_p": round(spearman_gap_p, 6),
            },
            "tmp_benefit_vs_q": {
                "pearson_r": round(pearson_tmp_r, 4),
                "pearson_p": round(pearson_tmp_p, 6),
                "spearman_r": round(spearman_tmp_r, 4),
                "spearman_p": round(spearman_tmp_p, 6),
            },
            "convergence_vs_q": {
                "pearson_r": round(pearson_epoch_r, 4),
                "pearson_p": round(pearson_epoch_p, 6),
            },
            "fisher_ratio_vs_q": {
                "pearson_r": round(pearson_fisher_r, 4),
                "pearson_p": round(pearson_fisher_p, 6),
            },
        },
        "linear_regression": {
            "gnn_auroc": {
                "slope": round(float(slope), 6),
                "intercept": round(float(intercept), 4),
                "r_squared": round(float(r_value ** 2), 4),
                "p_value": round(float(p_value), 6),
                "std_err": round(float(std_err), 6),
            },
            "tmp_auroc": {
                "slope": round(float(tmp_slope), 6),
                "intercept": round(float(tmp_intercept), 4),
                "r_squared": round(float(tmp_r ** 2), 4),
                "p_value": round(float(tmp_p), 6),
                "std_err": round(float(tmp_se), 6),
            },
        },
        "hypothesis_tests": {
            "h1_gnn_degrades_with_q": {
                "supported": bool(h1_supported),
                "evidence": (
                    f"Pearson r={pearson_gnn_r:.3f} (p={pearson_gnn_p:.4f}), "
                    f"Spearman r={spearman_gnn_r:.3f} (p={spearman_gnn_p:.4f}). "
                    f"Linear slope={slope:.4f}. "
                    f"{'Negative' if pearson_gnn_r < 0 else 'Non-negative'} correlation "
                    f"between q and GNN AUROC."
                ),
            },
            "h2_tmp_helps_high_q": {
                "supported": bool(h2_supported),
                "evidence": (
                    f"Mean TMP-GNN gap for high-q (q>6): "
                    f"{h2_high_q['mean_tmp_gap'].mean():.4f}. "
                    f"Correlation of TMP benefit with q: "
                    f"r={pearson_tmp_r:.3f} (p={pearson_tmp_p:.4f})."
                ) if len(h2_high_q) > 0 else "No high-q databases found.",
            },
            "h3_monotonic_degradation": {
                "supported": bool(h3_supported),
                "evidence": (
                    f"Spearman rank correlation: r={spearman_gnn_r:.3f} "
                    f"(p={spearman_gnn_p:.4f}). "
                    f"{'Monotonic' if abs(spearman_gnn_r) > 0.5 else 'Non-monotonic'} "
                    f"relationship."
                ),
            },
        },
        "summary_table": {
            "columns": [
                "q_level", "q_value", "single_mlp", "multi_mlp",
                "hetero_sage", "tmp", "gnn_gap", "tmp_benefit",
            ],
            "rows": summary_rows,
        },
    }


# ───────────────────── Build Output ─────────────────────
def build_output(analysis: dict, databases: list[dict], results: list[dict]) -> dict:
    """Build output in exp_gen_sol_out.json schema format."""
    examples = []
    for db in databases:
        db_results = [
            r for r in results
            if r["db_q"] == db["computed_q"] and r["db_seed"] == db["seed"]
        ]

        input_data = {
            "schema": db["schema"],
            "target_table": db["target_table"],
            "target_column": db["target_column"],
            "signal_source_table": db["signal_source_table"],
            "signal_join_path": db["signal_join_path"],
        }

        if db_results:
            avg_single = float(np.mean([r["single_mlp_auroc"] for r in db_results]))
            avg_multi = float(np.mean([r["multi_mlp_auroc"] for r in db_results]))
            avg_gnn = float(np.mean([r["hetero_sage_auroc"] for r in db_results]))
            avg_tmp = float(np.mean([r["tmp_auroc"] for r in db_results]))
            avg_gnn_gap = float(np.mean([r["gnn_vs_single_gap"] for r in db_results]))
            avg_tmp_gap = float(np.mean([r["tmp_vs_gnn_gap"] for r in db_results]))
        else:
            avg_single = avg_multi = avg_gnn = avg_tmp = 0.5
            avg_gnn_gap = avg_tmp_gap = 0.0

        output_data = {
            "computed_q": db["computed_q"],
            "target_q": db["target_q"],
            "single_mlp_auroc": round(avg_single, 4),
            "multi_mlp_auroc": round(avg_multi, 4),
            "hetero_sage_auroc": round(avg_gnn, 4),
            "tmp_auroc": round(avg_tmp, 4),
            "gnn_vs_single_gap": round(avg_gnn_gap, 4),
            "tmp_vs_gnn_gap": round(avg_tmp_gap, 4),
            "baseline_single_accuracy": db["baseline_single_acc"],
            "baseline_cross_accuracy": db["baseline_cross_acc"],
            "per_seed_results": [
                {k: v for k, v in r.items()
                 if k not in ("embeddings", "test_y")}
                for r in db_results
            ],
        }

        examples.append({
            "input": json.dumps(input_data),
            "output": json.dumps(output_data),
            "predict_single_mlp": f"{avg_single:.4f}",
            "predict_multi_mlp": f"{avg_multi:.4f}",
            "predict_hetero_sage": f"{avg_gnn:.4f}",
            "predict_tmp": f"{avg_tmp:.4f}",
            "metadata_target_q": db["target_q"],
            "metadata_seed": db["seed"],
            "metadata_q_bucket": db["q_bucket"],
            "metadata_computed_q": db["computed_q"],
        })

    return {
        "metadata": {
            "method_name": "GNN_Learnability_vs_Trophic_Coherence",
            "description": (
                "Experiment comparing 4 model types (SingleTableMLP, MultiTableMLP, "
                "HeteroSAGE, TrophicMessagePassing) across 18 synthetic relational "
                "databases with varying trophic incoherence q. "
                "HeteroSAGE uses per-edge-type SAGEConv (ManualHeteroGNN). "
                "TMP uses shared-parameter SAGEConv (aligned vs opposing) based on "
                "trophic alignment of edges."
            ),
            "models": ["SingleTableMLP", "MultiTableMLP", "HeteroSAGE", "TMP"],
            "hyperparameters": {
                "hidden_dim": HIDDEN_DIM,
                "num_gnn_layers": NUM_GNN_LAYERS,
                "dropout": DROPOUT,
                "mlp_learning_rate": MLP_LR,
                "gnn_learning_rate": GNN_LR,
                "weight_decay": WEIGHT_DECAY,
                "grad_clip": GRAD_CLIP,
                "max_epochs": MAX_EPOCHS,
                "patience": PATIENCE,
                "model_seeds": MODEL_SEEDS,
                "tmp_threshold": TMP_THRESHOLD,
            },
            "analysis": analysis,
        },
        "datasets": [
            {
                "dataset": "synthetic_relational_trophic_coherence",
                "examples": examples,
            }
        ],
    }


# ───────────────────── Main ─────────────────────
@logger.catch
def main():
    start_time = time.time()

    data_path = Path("full_data_out.json")
    if not data_path.exists():
        data_path = Path("mini_data_out.json")
        logger.warning(f"Full data not found, using {data_path}")

    databases = load_databases(data_path)
    logger.info(f"Loaded {len(databases)} databases")
    logger.info(f"Q values: {sorted(set(db['computed_q'] for db in databases))}")

    # ── Mini validation (2 databases, 1 seed) ──
    logger.info("=" * 60)
    logger.info("PHASE: Mini validation")
    logger.info("=" * 60)

    mini_val_dbs = []
    seen_buckets = set()
    for db in databases:
        if db["q_bucket"] in [0, 5] and db["q_bucket"] not in seen_buckets:
            mini_val_dbs.append(db)
            seen_buckets.add(db["q_bucket"])
        if len(mini_val_dbs) >= 2:
            break

    if len(mini_val_dbs) < 1:
        mini_val_dbs = databases[:1]

    for db in mini_val_dbs:
        result = run_one_db_seed(db, MODEL_SEEDS[0], 0, len(mini_val_dbs))
        logger.info(
            f"Mini val q={db['computed_q']:.2f}: "
            f"Single={result['single_mlp_auroc']:.4f}, "
            f"Multi={result['multi_mlp_auroc']:.4f}, "
            f"GNN={result['hetero_sage_auroc']:.4f}, "
            f"TMP={result['tmp_auroc']:.4f}"
        )

    mini_elapsed = time.time() - start_time
    logger.info(f"Mini validation took {mini_elapsed:.1f}s")

    # Estimate full run time and adjust seeds if needed
    est_per_db = mini_elapsed / max(len(mini_val_dbs), 1)
    total_runs = len(databases) * len(MODEL_SEEDS)
    est_total = est_per_db * len(databases) * len(MODEL_SEEDS) / len(MODEL_SEEDS)
    est_total *= len(MODEL_SEEDS)
    logger.info(f"Estimated full run: {est_total:.0f}s for {total_runs} runs")

    if est_total > 2700:  # 45 min
        MODEL_SEEDS_USE = MODEL_SEEDS[:2]
        logger.warning(f"Reducing to {len(MODEL_SEEDS_USE)} seeds due to time budget")
    else:
        MODEL_SEEDS_USE = MODEL_SEEDS

    # ── Full experiment ──
    logger.info("=" * 60)
    logger.info(f"PHASE: Full experiment ({len(databases)} DBs x {len(MODEL_SEEDS_USE)} seeds)")
    logger.info("=" * 60)

    all_results = []
    for db_idx, db in enumerate(databases):
        for seed in MODEL_SEEDS_USE:
            try:
                result = run_one_db_seed(db, seed, db_idx, len(databases))
                all_results.append(result)
            except Exception:
                logger.exception(f"Failed on db_idx={db_idx}, seed={seed}")
                continue

        elapsed = time.time() - start_time
        if db_idx > 0:
            per_db = elapsed / (db_idx + 1)
            remaining_dbs = len(databases) - db_idx - 1
            est_remaining = per_db * remaining_dbs
            logger.info(
                f"Progress: {db_idx+1}/{len(databases)} DBs, "
                f"{elapsed:.0f}s elapsed, ~{est_remaining:.0f}s remaining"
            )

            # Safety: abort if we're running too long
            if elapsed > 2700:  # 45 min
                logger.warning(f"Time budget exceeded ({elapsed:.0f}s), stopping early")
                break

    total_elapsed = time.time() - start_time
    logger.info(f"Full experiment completed in {total_elapsed:.1f}s ({total_elapsed/60:.1f}min)")
    logger.info(f"Total results: {len(all_results)}")

    if not all_results:
        logger.error("No results collected!")
        return

    # ── Analysis ──
    logger.info("=" * 60)
    logger.info("PHASE: Analysis")
    logger.info("=" * 60)

    analysis = analyze_results(all_results, databases)

    logger.info("Key correlations:")
    for name, corr in analysis["correlations"].items():
        logger.info(f"  {name}: Pearson r={corr['pearson_r']:.4f} (p={corr.get('pearson_p', 'N/A')})")

    logger.info("Hypothesis tests:")
    for name, test in analysis["hypothesis_tests"].items():
        logger.info(f"  {name}: {'SUPPORTED' if test['supported'] else 'NOT SUPPORTED'}")
        logger.info(f"    {test['evidence'][:200]}")

    logger.info("Summary table:")
    for row in analysis["summary_table"]["rows"]:
        logger.info(
            f"  q={row['q_value']:.2f}: Single={row['single_mlp']:.4f}, "
            f"Multi={row['multi_mlp']:.4f}, GNN={row['hetero_sage']:.4f}, "
            f"TMP={row['tmp']:.4f}, gap={row['gnn_gap']:.4f}, "
            f"tmp_benefit={row['tmp_benefit']:.4f}"
        )

    # ── Save output ──
    output = build_output(analysis, databases, all_results)
    output_path = Path("method_out.json")
    output_path.write_text(json.dumps(output, indent=2, default=str))
    logger.info(f"Saved output to {output_path}")

    file_size = output_path.stat().st_size
    logger.info(f"Output file size: {file_size / 1024:.1f} KB")
    logger.info(f"Total runtime: {time.time() - start_time:.1f}s")


if __name__ == "__main__":
    main()
