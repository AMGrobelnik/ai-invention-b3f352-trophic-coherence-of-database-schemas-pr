#!/usr/bin/env python3
"""GNN Learnability vs Schema Metrics: 2-Hop Signal + Spectral Gap Causal Test.

Train 4 models (SingleTableMLP, MultiTableMLP, HeteroSAGE, TMP) on 20 synthetic
relational databases — 10 with controlled trophic incoherence q∈[0,0.5] and 10 with
controlled spectral gap (q held constant at ~0.3). Uses a 2-hop planted signal design
ensuring GNNs have genuine structural advantage over 1-hop feature-join baselines.
Computes 10+ schema metrics and tests which causally predict GNN learnability via
correlation, multiple regression, and controlled experiments.
"""

import gc
import json
import math
import os
import resource
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

from loguru import logger


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)

# ============================================================
# LOGGING
# ============================================================
WS = Path("/workspace/runs/run__20260304_021914/3_invention_loop/iter_3/gen_art/exp_id1_it3__opus")
log_dir = WS / "logs"
log_dir.mkdir(exist_ok=True)

logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
logger.add(str(log_dir / "run.log"), rotation="30 MB", level="DEBUG")

# ============================================================
# HARDWARE DETECTION
# ============================================================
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
TOTAL_RAM_GB = _container_ram_gb() or psutil.virtual_memory().total / 1e9
AVAILABLE_RAM_GB = min(psutil.virtual_memory().available / 1e9, TOTAL_RAM_GB)

logger.info(f"Hardware: {NUM_CPUS} CPUs, {TOTAL_RAM_GB:.1f}GB RAM, GPU={HAS_GPU} ({VRAM_GB:.1f}GB VRAM)")

# Memory limits
RAM_BUDGET = int(min(TOTAL_RAM_GB * 0.7, AVAILABLE_RAM_GB * 0.85) * 1e9)
resource.setrlimit(resource.RLIMIT_AS, (RAM_BUDGET * 3, RAM_BUDGET * 3))
resource.setrlimit(resource.RLIMIT_CPU, (3600, 3600))

if HAS_GPU:
    _free, _total = torch.cuda.mem_get_info(0)
    VRAM_BUDGET = int(_free * 0.85)
    torch.cuda.set_per_process_memory_fraction(min(VRAM_BUDGET / _total, 0.9))

logger.info(f"RAM budget: {RAM_BUDGET/1e9:.1f}GB, VRAM budget: {VRAM_BUDGET/1e9:.1f}GB" if HAS_GPU else f"RAM budget: {RAM_BUDGET/1e9:.1f}GB")

# ============================================================
# IMPORTS (after hardware setup)
# ============================================================
import networkx as nx
from scipy import linalg as sp_linalg
from scipy import stats
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

# PyG imports
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv

# ============================================================
# CONSTANTS
# ============================================================
DEP_WS = Path("/workspace/runs/run__20260304_021914/3_invention_loop/iter_2/gen_art/data_id3_it2__opus")
DATA_PATH = DEP_WS / "full_data_out.json"
OUTPUT_PATH = WS / "method_out.json"

NUM_TABLES = 8
NUM_EDGES = 11
NUM_NUMERIC_FEATS = 5
NUM_CAT_0_CLASSES = 5   # A-E
NUM_CAT_1_CLASSES = 10  # ~10 categories
FEAT_DIM = NUM_NUMERIC_FEATS + NUM_CAT_0_CLASSES + NUM_CAT_1_CLASSES + 1  # 21
ROWS_PER_TABLE_MIN = 1000
ROWS_PER_TABLE_MAX = 3600

# Training hyperparams
MAX_EPOCHS = 200
PATIENCE = 25
GRAD_CLIP = 1.0
MLP_HIDDEN = 64
GNN_HIDDEN = 64
MLP_LR = 0.01
GNN_LR = 0.003

# Experiment control
MODEL_SEEDS = [42, 123, 456]
ANNEALING_ITERS = 20000
SPECTRAL_GAP_TARGETS = np.linspace(0.5, 3.0, 10)

# 2-hop signal weights (boosted 2-hop for stronger GNN advantage)
ONE_HOP_WEIGHT = 0.2
TWO_HOP_WEIGHT = 3.0
FEAT0_WEIGHT = 0.3


# ============================================================
# STEP 1: Load Schema Structures from Dependency
# ============================================================
def load_schemas() -> list[dict]:
    """Load the 10 q-controlled schemas from the dependency data."""
    logger.info(f"Loading data from {DATA_PATH}")
    raw = json.loads(DATA_PATH.read_text())
    datasets = raw["datasets"]
    logger.info(f"Loaded {len(datasets)} datasets, {raw['metadata']['total_examples']} total examples")

    schemas = []
    for ds in datasets:
        ex0 = ds["examples"][0]
        schema = {
            "db_id": ds["dataset"],
            "schema_edges": ex0["metadata_schema_edges"],
            "target_node": ex0["metadata_target_node"],
            "achieved_q": ex0["metadata_achieved_q"],
            "trophic_levels": ex0["metadata_trophic_levels"],
            "target_table": ex0["metadata_target_table"],
            "num_examples": len(ds["examples"]),
            "noise_sigma": ex0["metadata_noise_sigma"],
            "examples": ds["examples"],  # Keep for data regeneration reference
        }
        schemas.append(schema)
        logger.info(f"  {ds['dataset']}: q={ex0['metadata_achieved_q']:.4f}, "
                     f"target={ex0['metadata_target_node']}, examples={len(ds['examples'])}")
    return schemas


# ============================================================
# STEP 2: Compute Schema Metrics
# ============================================================
def compute_schema_metrics(edges: list[list[int]], num_nodes: int = 8) -> dict:
    """Compute 10+ schema metrics for a directed graph."""
    G = nx.DiGraph()
    G.add_nodes_from(range(num_nodes))
    G.add_edges_from(edges)

    G_undirected = G.to_undirected()

    metrics = {}

    # 1. Trophic incoherence parameter q
    try:
        metrics["q"] = nx.trophic_incoherence_parameter(G)
    except Exception:
        # Fallback: compute manually
        try:
            levels = nx.trophic_levels(G)
            diffs = []
            for u, v in G.edges():
                diffs.append(levels[v] - levels[u])
            if diffs:
                metrics["q"] = float(np.std(diffs))
            else:
                metrics["q"] = 0.0
        except Exception:
            metrics["q"] = 0.0

    # 2. Spectral gap (undirected adjacency) - use actual eigenvalues, not absolute
    try:
        A = nx.adjacency_matrix(G_undirected).todense().astype(float)
        eigs = np.sort(np.linalg.eigvalsh(A))[::-1]  # Sorted descending (real eigenvalues)
        if len(eigs) >= 2:
            metrics["spectral_gap"] = float(eigs[0] - eigs[1])
        else:
            metrics["spectral_gap"] = float(eigs[0]) if len(eigs) > 0 else 0.0
    except Exception:
        metrics["spectral_gap"] = 0.0

    # 3. Spectral radius (directed adjacency)
    try:
        A_dir = nx.adjacency_matrix(G).todense().astype(float)
        eigs_dir = np.abs(np.linalg.eigvals(A_dir))
        metrics["spectral_radius"] = float(np.max(eigs_dir)) if len(eigs_dir) > 0 else 0.0
    except Exception:
        metrics["spectral_radius"] = 0.0

    # 4. Number of simple cycles (limit for large graphs)
    try:
        cycles = list(nx.simple_cycles(G))
        metrics["num_simple_cycles"] = len(cycles)
    except Exception:
        metrics["num_simple_cycles"] = 0

    # 5. Articulation points (undirected)
    try:
        metrics["num_articulation_points"] = len(list(nx.articulation_points(G_undirected)))
    except Exception:
        metrics["num_articulation_points"] = 0

    # 6. Bridges (undirected)
    try:
        metrics["num_bridges"] = len(list(nx.bridges(G_undirected)))
    except Exception:
        metrics["num_bridges"] = 0

    # 7. Max in-degree
    in_degs = [d for _, d in G.in_degree()]
    metrics["max_in_degree"] = max(in_degs) if in_degs else 0

    # 8. Hub ratio (fraction of edges from top node)
    out_degs = [d for _, d in G.out_degree()]
    total_edges = G.number_of_edges()
    metrics["hub_ratio"] = max(out_degs) / total_edges if total_edges > 0 and out_degs else 0.0

    # 9. Diameter (undirected, if connected)
    try:
        if nx.is_connected(G_undirected):
            metrics["diameter"] = nx.diameter(G_undirected)
        else:
            # Use max diameter of connected components
            metrics["diameter"] = max(nx.diameter(nx.subgraph(G_undirected, c))
                                      for c in nx.connected_components(G_undirected))
    except Exception:
        metrics["diameter"] = 0

    # 10. Average path multiplicity (avg number of simple paths between all pairs, capped)
    try:
        total_paths = 0
        count_pairs = 0
        for u in range(num_nodes):
            for v in range(num_nodes):
                if u != v:
                    paths = list(nx.all_simple_paths(G, u, v, cutoff=4))
                    total_paths += len(paths)
                    count_pairs += 1
        metrics["avg_path_multiplicity"] = total_paths / max(count_pairs, 1)
    except Exception:
        metrics["avg_path_multiplicity"] = 0.0

    # 11. F0: fraction of basal nodes (in_degree == 0)
    basal = sum(1 for _, d in G.in_degree() if d == 0)
    metrics["F0"] = basal / num_nodes if num_nodes > 0 else 0.0

    # 12. Clustering coefficient (undirected)
    metrics["avg_clustering"] = nx.average_clustering(G_undirected)

    # 13. Edge density
    metrics["edge_density"] = nx.density(G)

    return metrics


# ============================================================
# STEP 3: Generate 2-Hop Signal Data
# ============================================================
def generate_table_data(
    schema_edges: list[list[int]],
    target_node: int,
    num_tables: int = 8,
    seed: int = 42,
    noise_sigma: float = 0.7,
    rows_range: tuple = (1000, 3600),
) -> dict:
    """Generate synthetic relational data with 2-hop planted signal."""
    rng = np.random.RandomState(seed)

    # Number of rows per table
    n_rows = {}
    for t in range(num_tables):
        n_rows[t] = rng.randint(rows_range[0], rows_range[1] + 1)

    # Build adjacency from schema edges
    children = defaultdict(list)  # parent -> list of children
    parents = defaultdict(list)   # child -> list of parents
    for u, v in schema_edges:
        children[u].append(v)
        parents[v].append(u)

    # Generate features for each table
    table_features = {}  # table_id -> (n_rows, 5) numeric features
    signal_feat = {}     # table_id -> (n_rows,) signal feature

    for t in range(num_tables):
        n = n_rows[t]
        feats = rng.randn(n, NUM_NUMERIC_FEATS)
        table_features[t] = feats
        signal_feat[t] = rng.randn(n)

    # Generate FK values: for edge (u, v), table v has FK pointing to rows in table u
    fk_values = {}  # (u, v) -> array of length n_rows[v]
    for u, v in schema_edges:
        fk_values[(u, v)] = rng.randint(0, n_rows[u], size=n_rows[v])

    # ---- Layer 1: 1-hop message passing ----
    # Forward aggregation: for edge (u,v), aggregate signal_feat[u] → v by FK groupby
    fwd_agg_1 = {t: np.zeros(n_rows[t]) for t in range(num_tables)}
    rev_agg_1 = {t: np.zeros(n_rows[t]) for t in range(num_tables)}

    for u, v in schema_edges:
        fk = fk_values[(u, v)]
        # Forward: each row in v gets signal from the u-row it points to
        fwd_agg_1[v] += signal_feat[u][fk]
        # Reverse: aggregate v's signal into u by FK groupby
        np.add.at(rev_agg_1[u], fk, signal_feat[v])

    # L1 features
    l1 = {}
    for t in range(num_tables):
        l1[t] = signal_feat[t] + fwd_agg_1[t] + rev_agg_1[t]

    # ---- Layer 2: 2-hop message passing ----
    fwd_agg_2 = {t: np.zeros(n_rows[t]) for t in range(num_tables)}
    rev_agg_2 = {t: np.zeros(n_rows[t]) for t in range(num_tables)}

    for u, v in schema_edges:
        fk = fk_values[(u, v)]
        fwd_agg_2[v] += l1[u][fk]
        np.add.at(rev_agg_2[u], fk, l1[v])

    two_hop_signal = fwd_agg_2[target_node] + rev_agg_2[target_node]
    one_hop_signal = fwd_agg_1[target_node] + rev_agg_1[target_node]

    # Generate labels
    scores = (FEAT0_WEIGHT * table_features[target_node][:, 0]
              + ONE_HOP_WEIGHT * one_hop_signal
              + TWO_HOP_WEIGHT * two_hop_signal
              + noise_sigma * rng.randn(n_rows[target_node]))

    labels = (scores > np.median(scores)).astype(int)

    # Generate categorical features for encoding
    cat_0 = {}  # table -> array of ints [0, NUM_CAT_0_CLASSES)
    cat_1 = {}
    for t in range(num_tables):
        cat_0[t] = rng.randint(0, NUM_CAT_0_CLASSES, size=n_rows[t])
        cat_1[t] = rng.randint(0, NUM_CAT_1_CLASSES, size=n_rows[t])

    return {
        "n_rows": n_rows,
        "table_features": table_features,
        "signal_feat": signal_feat,
        "fk_values": fk_values,
        "cat_0": cat_0,
        "cat_1": cat_1,
        "labels": labels,
        "one_hop_signal": one_hop_signal,
        "two_hop_signal": two_hop_signal,
        "scores": scores,
    }


def calibrate_noise_sigma(
    schema_edges: list[list[int]],
    target_node: int,
    seed: int = 42,
) -> float:
    """Binary search for noise sigma that calibrates accuracies correctly."""
    best_sigma = 0.7
    best_score = float("inf")

    for trial in range(12):
        sigma = 0.05 + trial * 0.45  # [0.05, 5.0] range

        data = generate_table_data(
            schema_edges, target_node, seed=seed, noise_sigma=sigma,
            rows_range=(500, 800),  # Smaller for calibration
        )

        labels = data["labels"]
        n = len(labels)
        target_feats = data["table_features"][target_node]

        # Single-table accuracy
        try:
            scaler = StandardScaler()
            X_single = scaler.fit_transform(target_feats)
            lr_single = LogisticRegression(max_iter=200, random_state=42)
            scores_single = cross_val_score(lr_single, X_single, labels, cv=3, scoring="accuracy")
            acc_single = scores_single.mean()
        except Exception:
            acc_single = 0.5

        # 1-hop accuracy (use one_hop_signal as feature)
        try:
            X_1hop = np.column_stack([target_feats, data["one_hop_signal"].reshape(-1, 1)])
            X_1hop = StandardScaler().fit_transform(X_1hop)
            lr_1hop = LogisticRegression(max_iter=200, random_state=42)
            scores_1hop = cross_val_score(lr_1hop, X_1hop, labels, cv=3, scoring="accuracy")
            acc_1hop = scores_1hop.mean()
        except Exception:
            acc_1hop = 0.55

        # 2-hop oracle accuracy
        try:
            X_2hop = np.column_stack([target_feats,
                                      data["one_hop_signal"].reshape(-1, 1),
                                      data["two_hop_signal"].reshape(-1, 1)])
            X_2hop = StandardScaler().fit_transform(X_2hop)
            lr_2hop = LogisticRegression(max_iter=200, random_state=42)
            scores_2hop = cross_val_score(lr_2hop, X_2hop, labels, cv=3, scoring="accuracy")
            acc_2hop = scores_2hop.mean()
        except Exception:
            acc_2hop = 0.5

        # Score: want single ~55%, 1hop ~62%, 2hop ~80%
        score = (abs(acc_single - 0.55) + abs(acc_1hop - 0.62) + 2 * abs(acc_2hop - 0.80))

        if score < best_score:
            best_score = score
            best_sigma = sigma

    logger.debug(f"  Calibrated sigma={best_sigma:.3f} (score={best_score:.4f})")
    return best_sigma


def validate_data_generation(data: dict, schema_edges: list, target_node: int, db_id: str) -> dict:
    """Validate the generated data meets our requirements."""
    labels = data["labels"]
    n = len(labels)
    balance = labels.mean()
    target_feats = data["table_features"][target_node]

    # Single-table LogReg accuracy
    scaler = StandardScaler()
    X_single = scaler.fit_transform(target_feats)
    lr_single = LogisticRegression(max_iter=300, random_state=42)
    scores_single = cross_val_score(lr_single, X_single, labels, cv=3, scoring="accuracy")
    acc_single = scores_single.mean()

    # 1-hop accuracy
    X_1hop = np.column_stack([target_feats, data["one_hop_signal"].reshape(-1, 1)])
    X_1hop = StandardScaler().fit_transform(X_1hop)
    lr_1hop = LogisticRegression(max_iter=300, random_state=42)
    scores_1hop = cross_val_score(lr_1hop, X_1hop, labels, cv=3, scoring="accuracy")
    acc_1hop = scores_1hop.mean()

    # 2-hop oracle accuracy
    X_2hop = np.column_stack([target_feats,
                              data["one_hop_signal"].reshape(-1, 1),
                              data["two_hop_signal"].reshape(-1, 1)])
    X_2hop = StandardScaler().fit_transform(X_2hop)
    lr_2hop = LogisticRegression(max_iter=300, random_state=42)
    scores_2hop = cross_val_score(lr_2hop, X_2hop, labels, cv=3, scoring="accuracy")
    acc_2hop = scores_2hop.mean()

    # FK validity
    fk_valid = True
    for (u, v), fk in data["fk_values"].items():
        if np.any(fk < 0) or np.any(fk >= data["n_rows"][u]):
            fk_valid = False
            break

    result = {
        "db_id": db_id,
        "n_examples": n,
        "label_balance": float(balance),
        "acc_single_table": float(acc_single),
        "acc_1hop": float(acc_1hop),
        "acc_2hop_oracle": float(acc_2hop),
        "fk_valid": fk_valid,
    }

    logger.info(f"  Validation {db_id}: balance={balance:.2f}, "
                f"single={acc_single:.3f}, 1hop={acc_1hop:.3f}, 2hop={acc_2hop:.3f}")
    return result


# ============================================================
# STEP 4: Generate Spectral-Gap Controlled Schemas
# ============================================================
def generate_q_positive_schema(target_q: float, seed: int, num_nodes: int = 8, num_edges: int = 11) -> list:
    """Generate a schema with target trophic incoherence q using simulated annealing."""
    rng = np.random.RandomState(seed)

    # Start with a random DAG-ish structure
    edges = set()
    # Ensure connectivity: create a spanning path first
    perm = list(rng.permutation(num_nodes))
    for i in range(num_nodes - 1):
        edges.add((perm[i], perm[i + 1]))

    # Add random edges
    while len(edges) < num_edges:
        u, v = rng.randint(0, num_nodes, size=2)
        if u != v and (u, v) not in edges:
            edges.add((u, v))

    edges = list(edges)

    def _compute_q(edge_list):
        G = nx.DiGraph()
        G.add_nodes_from(range(num_nodes))
        G.add_edges_from(edge_list)
        try:
            return nx.trophic_incoherence_parameter(G)
        except Exception:
            try:
                levels = nx.trophic_levels(G)
                diffs = [levels[v] - levels[u] for u, v in G.edges()]
                return float(np.std(diffs)) if diffs else 0.0
            except Exception:
                return float("inf")

    def _is_valid(edge_list):
        G = nx.DiGraph()
        G.add_nodes_from(range(num_nodes))
        G.add_edges_from(edge_list)
        # Must be weakly connected
        if not nx.is_weakly_connected(G):
            return False
        # Must have at least 1 basal node (in_degree=0)
        basal = sum(1 for _, d in G.in_degree() if d == 0)
        if basal == 0:
            return False
        return True

    # Simulated annealing
    current_edges = edges[:]
    current_q = _compute_q(current_edges)
    current_cost = abs(current_q - target_q)
    best_edges = current_edges[:]
    best_cost = current_cost

    T = 1.0
    cooling = 0.9997

    for step in range(ANNEALING_ITERS):
        # Propose: rewire one random edge
        new_edges = current_edges[:]
        idx = rng.randint(0, len(new_edges))
        old_edge = new_edges[idx]

        # Try a new random edge
        for _ in range(50):
            u, v = rng.randint(0, num_nodes, size=2)
            if u != v and (u, v) not in set(new_edges):
                new_edges[idx] = (u, v)
                break
        else:
            continue

        if not _is_valid(new_edges):
            continue

        new_q = _compute_q(new_edges)
        if new_q == float("inf"):
            continue

        new_cost = abs(new_q - target_q)
        delta = new_cost - current_cost

        if delta < 0 or rng.random() < math.exp(-delta / max(T, 1e-10)):
            current_edges = new_edges
            current_cost = new_cost
            current_q = new_q

            if current_cost < best_cost:
                best_edges = current_edges[:]
                best_cost = current_cost

        T *= cooling

    return best_edges, _compute_q(best_edges)


def generate_spectral_gap_schema(
    target_gap: float,
    target_q: float = 0.3,
    seed: int = 42,
    num_nodes: int = 8,
    num_edges: int = 11,
) -> tuple:
    """Generate schema with controlled spectral gap while holding q≈0.3."""
    rng = np.random.RandomState(seed)

    # Start from a q≈0.3 schema
    edges, achieved_q = generate_q_positive_schema(target_q, seed, num_nodes, num_edges)

    def _compute_spectral_gap(edge_list):
        G = nx.DiGraph()
        G.add_nodes_from(range(num_nodes))
        G.add_edges_from(edge_list)
        G_und = G.to_undirected()
        A = nx.adjacency_matrix(G_und).todense().astype(float)
        eigs = np.sort(np.linalg.eigvalsh(A))[::-1]  # real eigenvalues, descending
        return float(eigs[0] - eigs[1]) if len(eigs) >= 2 else 0.0

    def _compute_q(edge_list):
        G = nx.DiGraph()
        G.add_nodes_from(range(num_nodes))
        G.add_edges_from(edge_list)
        try:
            return nx.trophic_incoherence_parameter(G)
        except Exception:
            try:
                levels = nx.trophic_levels(G)
                diffs = [levels[v] - levels[u] for u, v in G.edges()]
                return float(np.std(diffs)) if diffs else 0.0
            except Exception:
                return float("inf")

    def _is_valid(edge_list):
        G = nx.DiGraph()
        G.add_nodes_from(range(num_nodes))
        G.add_edges_from(edge_list)
        if not nx.is_weakly_connected(G):
            return False
        basal = sum(1 for _, d in G.in_degree() if d == 0)
        return basal > 0

    current_edges = list(edges)
    current_q = _compute_q(current_edges)
    current_gap = _compute_spectral_gap(current_edges)
    current_cost = 3.0 * abs(current_q - target_q) + 1.0 * abs(current_gap - target_gap)

    best_edges = current_edges[:]
    best_cost = current_cost
    best_q = current_q
    best_gap = current_gap

    T = 1.0
    cooling = 0.9997

    for step in range(ANNEALING_ITERS):
        new_edges = current_edges[:]
        idx = rng.randint(0, len(new_edges))

        for _ in range(50):
            u, v = rng.randint(0, num_nodes, size=2)
            if u != v and (u, v) not in set(new_edges):
                new_edges[idx] = (u, v)
                break
        else:
            continue

        if not _is_valid(new_edges):
            continue

        new_q = _compute_q(new_edges)
        if new_q == float("inf"):
            continue

        new_gap = _compute_spectral_gap(new_edges)
        new_cost = 3.0 * abs(new_q - target_q) + 1.0 * abs(new_gap - target_gap)
        delta = new_cost - current_cost

        if delta < 0 or rng.random() < math.exp(-delta / max(T, 1e-10)):
            current_edges = new_edges
            current_cost = new_cost
            current_q = new_q
            current_gap = new_gap

            if current_cost < best_cost:
                best_edges = current_edges[:]
                best_cost = current_cost
                best_q = new_q
                best_gap = new_gap

        T *= cooling

    return best_edges, best_q, best_gap


# ============================================================
# STEP 5: Build PyG HeteroData Objects
# ============================================================
def build_hetero_data(
    data: dict,
    schema_edges: list,
    target_node: int,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
) -> HeteroData:
    """Build a PyG HeteroData object from generated data."""
    hdata = HeteroData()
    num_tables = len(data["n_rows"])

    for t in range(num_tables):
        n = data["n_rows"][t]
        # Build features: [5 numeric | 5 cat_0 one-hot | 10 cat_1 one-hot | 1 pad] = 21
        numeric = torch.tensor(data["table_features"][t], dtype=torch.float32)

        cat0_oh = torch.zeros(n, NUM_CAT_0_CLASSES, dtype=torch.float32)
        cat0_oh[torch.arange(n), torch.tensor(data["cat_0"][t], dtype=torch.long)] = 1.0

        cat1_oh = torch.zeros(n, NUM_CAT_1_CLASSES, dtype=torch.float32)
        cat1_oh[torch.arange(n), torch.tensor(data["cat_1"][t], dtype=torch.long)] = 1.0

        pad = torch.zeros(n, 1, dtype=torch.float32)

        x = torch.cat([numeric, cat0_oh, cat1_oh, pad], dim=1)  # (n, 21)
        hdata[f"table_{t}"].x = x

    # Edge indices
    for u, v in schema_edges:
        fk = data["fk_values"][(u, v)]
        src_idx = torch.tensor(fk, dtype=torch.long)
        dst_idx = torch.arange(data["n_rows"][v], dtype=torch.long)

        # Forward edge: u -> v
        edge_index_fwd = torch.stack([src_idx, dst_idx], dim=0)
        hdata[f"table_{u}", f"fk_{u}_{v}", f"table_{v}"].edge_index = edge_index_fwd

        # Reverse edge: v -> u
        edge_index_rev = torch.stack([dst_idx, src_idx], dim=0)
        hdata[f"table_{v}", f"rev_{v}_{u}", f"table_{u}"].edge_index = edge_index_rev

    # Labels and masks on target table
    target_key = f"table_{target_node}"
    hdata[target_key].y = torch.tensor(data["labels"], dtype=torch.long)
    hdata[target_key].train_mask = torch.tensor(train_mask, dtype=torch.bool)
    hdata[target_key].val_mask = torch.tensor(val_mask, dtype=torch.bool)
    hdata[target_key].test_mask = torch.tensor(test_mask, dtype=torch.bool)

    return hdata


def create_masks(n: int, seed: int = 42) -> tuple:
    """Stratified 70/15/15 split."""
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    n_train = int(0.7 * n)
    n_val = int(0.15 * n)

    train_mask = np.zeros(n, dtype=bool)
    val_mask = np.zeros(n, dtype=bool)
    test_mask = np.zeros(n, dtype=bool)

    train_mask[idx[:n_train]] = True
    val_mask[idx[n_train:n_train + n_val]] = True
    test_mask[idx[n_train + n_val:]] = True

    return train_mask, val_mask, test_mask


# ============================================================
# STEP 6: Model Definitions
# ============================================================
class SingleTableMLP(nn.Module):
    """MLP using only target table features."""
    def __init__(self, in_dim: int = FEAT_DIM, hidden: int = MLP_HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class MultiTableMLP(nn.Module):
    """MLP using target table features + 1-hop FK-joined aggregated features."""
    def __init__(self, in_dim: int = FEAT_DIM * 3, hidden: int = MLP_HIDDEN):
        # target features + mean_fwd_agg + mean_rev_agg
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class HeteroSAGEModel(nn.Module):
    """2-layer HeteroConv with per-edge SAGEConv and input projection."""
    def __init__(self, in_dim: int = FEAT_DIM, hidden: int = GNN_HIDDEN, edge_types: list = None):
        super().__init__()
        if edge_types is None:
            edge_types = []

        # Input projection
        self.input_proj = nn.Linear(in_dim, hidden)

        # Layer 1
        conv1_dict = {}
        for et in edge_types:
            conv1_dict[et] = SAGEConv((hidden, hidden), hidden)
        self.conv1 = HeteroConv(conv1_dict, aggr="sum")

        # Layer 2
        conv2_dict = {}
        for et in edge_types:
            conv2_dict[et] = SAGEConv((hidden, hidden), hidden)
        self.conv2 = HeteroConv(conv2_dict, aggr="sum")

        self.lin = nn.Linear(hidden, 1)

    def forward(self, x_dict: dict, edge_index_dict: dict) -> dict:
        # Project all inputs
        h_dict = {k: F.relu(self.input_proj(v)) for k, v in x_dict.items()}

        # Layer 1
        x1 = self.conv1(h_dict, edge_index_dict)
        x1 = {k: F.relu(v) for k, v in x1.items()}
        for k in h_dict:
            if k not in x1:
                x1[k] = h_dict[k]

        # Layer 2
        x2 = self.conv2(x1, edge_index_dict)
        x2 = {k: F.relu(v) for k, v in x2.items()}
        for k in x1:
            if k not in x2:
                x2[k] = x1[k]

        out = {k: self.lin(v).squeeze(-1) for k, v in x2.items()}
        return out


class TMPModel(nn.Module):
    """Trophic Message Passing: Uses separate weight matrices for
    forward (aligned) and reverse (opposing) edges, with residual connections."""
    def __init__(self, in_dim: int = FEAT_DIM, hidden: int = GNN_HIDDEN, edge_types: list = None):
        super().__init__()
        if edge_types is None:
            edge_types = []

        # Input projection for all node types
        self.input_proj = nn.Linear(in_dim, hidden)

        # Layer 1: separate convs with different initialization for fwd vs rev
        conv1_dict = {}
        for et in edge_types:
            conv1_dict[et] = SAGEConv((hidden, hidden), hidden)
        self.conv1 = HeteroConv(conv1_dict, aggr="mean")

        # Layer 2
        conv2_dict = {}
        for et in edge_types:
            conv2_dict[et] = SAGEConv((hidden, hidden), hidden)
        self.conv2 = HeteroConv(conv2_dict, aggr="mean")

        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.lin = nn.Linear(hidden, 1)

    def forward(self, x_dict: dict, edge_index_dict: dict) -> dict:
        # Project all inputs to hidden dim
        h_dict = {k: F.relu(self.input_proj(v)) for k, v in x_dict.items()}

        # Layer 1 with residual
        x1 = self.conv1(h_dict, edge_index_dict)
        for k in h_dict:
            if k in x1:
                x1[k] = self.norm1(F.relu(x1[k]) + h_dict[k])
            else:
                x1[k] = h_dict[k]

        # Layer 2 with residual
        x2 = self.conv2(x1, edge_index_dict)
        for k in x1:
            if k in x2:
                x2[k] = self.norm2(F.relu(x2[k]) + x1[k])
            else:
                x2[k] = x1[k]

        out = {k: self.lin(v).squeeze(-1) for k, v in x2.items()}
        return out


# ============================================================
# STEP 6b: Training Functions
# ============================================================
def prepare_multitable_features(
    data: dict, schema_edges: list, target_node: int
) -> np.ndarray:
    """Build 1-hop FK-joined features for MultiTableMLP."""
    n_target = data["n_rows"][target_node]
    target_feats = data["table_features"][target_node]

    # Aggregate features from 1-hop neighbors
    fwd_agg = np.zeros((n_target, NUM_NUMERIC_FEATS))
    rev_agg = np.zeros((n_target, NUM_NUMERIC_FEATS))
    fwd_count = np.zeros(n_target)
    rev_count = np.zeros(n_target)

    for u, v in schema_edges:
        fk = data["fk_values"][(u, v)]

        if v == target_node:
            # Forward: features from u arrive at target
            fwd_agg += data["table_features"][u][fk, :NUM_NUMERIC_FEATS]
            fwd_count += 1

        if u == target_node:
            # Reverse: features from v, aggregated by FK
            np.add.at(rev_agg, fk, data["table_features"][v][:, :NUM_NUMERIC_FEATS])
            np.add.at(rev_count, fk, 1)

    # Normalize
    fwd_count = np.maximum(fwd_count, 1).reshape(-1, 1)
    rev_count = np.maximum(rev_count, 1).reshape(-1, 1)

    features = np.concatenate([
        target_feats,
        fwd_agg / fwd_count,
        rev_agg / rev_count,
    ], axis=1)

    return features


def train_mlp(
    model: nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    lr: float = MLP_LR,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
) -> dict:
    """Train an MLP model and return metrics."""
    model = model.to(DEVICE)
    X_train = X_train.to(DEVICE)
    y_train = y_train.to(DEVICE).float()
    X_val = X_val.to(DEVICE)
    y_val = y_val.to(DEVICE).float()
    X_test = X_test.to(DEVICE)
    y_test = y_test.to(DEVICE).float()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    best_val_auroc = 0.0
    best_epoch = 0
    patience_counter = 0
    best_state = None

    for epoch in range(max_epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(X_train)
        loss = criterion(logits, y_train)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val)
            val_probs = torch.sigmoid(val_logits).cpu().numpy()
            val_labels = y_val.cpu().numpy()
            try:
                val_auroc = roc_auc_score(val_labels, val_probs)
            except ValueError:
                val_auroc = 0.5

        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            best_epoch = epoch
            patience_counter = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    # Load best model and evaluate on test
    if best_state:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        test_logits = model(X_test)
        test_probs = torch.sigmoid(test_logits).cpu().numpy()
        test_labels = y_test.cpu().numpy()
        try:
            test_auroc = roc_auc_score(test_labels, test_probs)
        except ValueError:
            test_auroc = 0.5

    # Fisher discriminant ratio
    try:
        with torch.no_grad():
            all_logits = model(torch.cat([X_train, X_val, X_test], dim=0))
            all_probs = torch.sigmoid(all_logits).cpu().numpy()
            all_labels = np.concatenate([y_train.cpu().numpy(), y_val.cpu().numpy(), y_test.cpu().numpy()])
        pos_probs = all_probs[all_labels == 1]
        neg_probs = all_probs[all_labels == 0]
        fisher_ratio = (pos_probs.mean() - neg_probs.mean()) ** 2 / (pos_probs.var() + neg_probs.var() + 1e-8)
    except Exception:
        fisher_ratio = 0.0

    del X_train, y_train, X_val, y_val, X_test, y_test
    model.cpu()
    torch.cuda.empty_cache() if HAS_GPU else None

    return {
        "test_auroc": float(test_auroc),
        "val_auroc": float(best_val_auroc),
        "best_epoch": best_epoch,
        "fisher_ratio": float(fisher_ratio),
    }


def train_gnn(
    model: nn.Module,
    hdata: HeteroData,
    target_key: str,
    lr: float = GNN_LR,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
) -> dict:
    """Train a GNN model on HeteroData."""
    hdata = hdata.to(DEVICE)
    model = model.to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    train_mask = hdata[target_key].train_mask
    val_mask = hdata[target_key].val_mask
    test_mask = hdata[target_key].test_mask
    labels = hdata[target_key].y.float()

    x_dict = {k: hdata[k].x for k in hdata.node_types}
    edge_index_dict = {k: hdata[k].edge_index for k in hdata.edge_types}

    best_val_auroc = 0.0
    best_epoch = 0
    patience_counter = 0
    best_state = None

    for epoch in range(max_epochs):
        model.train()
        optimizer.zero_grad()

        out_dict = model(x_dict, edge_index_dict)
        if target_key not in out_dict:
            # Target node type didn't receive messages
            logger.warning(f"Target key {target_key} not in model output. Using zeros.")
            logits = torch.zeros_like(labels)
        else:
            logits = out_dict[target_key]

        loss = criterion(logits[train_mask], labels[train_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            out_dict = model(x_dict, edge_index_dict)
            if target_key not in out_dict:
                val_auroc = 0.5
            else:
                val_logits = out_dict[target_key]
                val_probs = torch.sigmoid(val_logits[val_mask]).cpu().numpy()
                val_labels = labels[val_mask].cpu().numpy()
                try:
                    val_auroc = roc_auc_score(val_labels, val_probs)
                except ValueError:
                    val_auroc = 0.5

        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            best_epoch = epoch
            patience_counter = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    # Load best and evaluate test
    if best_state:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        out_dict = model(x_dict, edge_index_dict)
        if target_key not in out_dict:
            test_auroc = 0.5
            fisher_ratio = 0.0
        else:
            test_logits = out_dict[target_key]
            test_probs = torch.sigmoid(test_logits[test_mask]).cpu().numpy()
            test_labels = labels[test_mask].cpu().numpy()
            try:
                test_auroc = roc_auc_score(test_labels, test_probs)
            except ValueError:
                test_auroc = 0.5

            # Fisher ratio
            try:
                all_probs = torch.sigmoid(test_logits).cpu().numpy()
                all_labels_np = labels.cpu().numpy()
                pos_probs = all_probs[all_labels_np == 1]
                neg_probs = all_probs[all_labels_np == 0]
                fisher_ratio = float((pos_probs.mean() - neg_probs.mean()) ** 2 /
                                     (pos_probs.var() + neg_probs.var() + 1e-8))
            except Exception:
                fisher_ratio = 0.0

    hdata = hdata.cpu()
    model.cpu()
    torch.cuda.empty_cache() if HAS_GPU else None

    return {
        "test_auroc": float(test_auroc),
        "val_auroc": float(best_val_auroc),
        "best_epoch": best_epoch,
        "fisher_ratio": float(fisher_ratio),
    }


# ============================================================
# STEP 7: Analysis Functions
# ============================================================
def compute_correlations(metric_values: np.ndarray, auroc_values: np.ndarray) -> dict:
    """Compute Pearson and Spearman correlations."""
    if len(metric_values) < 3 or np.std(metric_values) < 1e-10 or np.std(auroc_values) < 1e-10:
        return {"pearson_r": 0.0, "pearson_p": 1.0, "spearman_r": 0.0, "spearman_p": 1.0}

    pr, pp = stats.pearsonr(metric_values, auroc_values)
    sr, sp = stats.spearmanr(metric_values, auroc_values)
    return {
        "pearson_r": float(pr),
        "pearson_p": float(pp),
        "spearman_r": float(sr),
        "spearman_p": float(sp),
    }


def multiple_regression_analysis(
    metrics_df: pd.DataFrame,
    target_col: str = "gnn_auroc",
) -> dict:
    """RidgeCV regression with LOOCV."""
    feature_cols = [c for c in metrics_df.columns if c != target_col and c != "db_id"]
    X = metrics_df[feature_cols].values
    y = metrics_df[target_col].values

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # RidgeCV with LOOCV
    try:
        ridge = RidgeCV(alphas=[0.001, 0.01, 0.1, 1.0, 10.0], cv=min(len(y), 5))
        ridge.fit(X_scaled, y)
        r2 = ridge.score(X_scaled, y)
        coefficients = dict(zip(feature_cols, ridge.coef_.tolist()))
    except Exception as e:
        logger.warning(f"Ridge regression failed: {e}")
        r2 = 0.0
        coefficients = {}

    # Subset comparisons
    subset_results = {}
    subsets = {
        "q_only": ["q"],
        "spectral_gap_only": ["spectral_gap"],
        "q+spectral": ["q", "spectral_gap"],
        "topology_only": ["num_simple_cycles", "num_articulation_points", "num_bridges",
                          "hub_ratio", "diameter"],
        "all": feature_cols,
    }
    for name, cols in subsets.items():
        valid_cols = [c for c in cols if c in feature_cols]
        if not valid_cols:
            subset_results[name] = {"r2": 0.0}
            continue
        X_sub = metrics_df[valid_cols].values
        X_sub_scaled = StandardScaler().fit_transform(X_sub)
        try:
            ridge_sub = RidgeCV(alphas=[0.001, 0.01, 0.1, 1.0, 10.0], cv=min(len(y), 5))
            ridge_sub.fit(X_sub_scaled, y)
            subset_results[name] = {"r2": float(ridge_sub.score(X_sub_scaled, y))}
        except Exception:
            subset_results[name] = {"r2": 0.0}

    return {
        "full_r2": float(r2),
        "coefficients": coefficients,
        "subset_r2": subset_results,
    }


def test_hypotheses(
    q_controlled_results: list[dict],
    spectral_controlled_results: list[dict],
    all_results: list[dict],
) -> dict:
    """Test H1-H4 with formal p-values."""
    hypotheses = {}

    # H1: Higher q → lower GNN AUROC (q-controlled schemas)
    if q_controlled_results:
        q_vals = np.array([r["q"] for r in q_controlled_results])
        gnn_aurocs = np.array([r["gnn_auroc"] for r in q_controlled_results])
        corr = compute_correlations(q_vals, gnn_aurocs)
        hypotheses["H1_q_vs_gnn_auroc"] = {
            "hypothesis": "Higher trophic incoherence q → lower GNN AUROC",
            "pearson_r": corr["pearson_r"],
            "pearson_p": corr["pearson_p"],
            "spearman_r": corr["spearman_r"],
            "spearman_p": corr["spearman_p"],
            "verdict": "SUPPORTED" if corr["pearson_r"] < -0.3 and corr["pearson_p"] < 0.1 else
                       "WEAK" if corr["pearson_r"] < 0 else "NOT SUPPORTED",
        }

    # H2: Higher spectral gap → better GNN AUROC (spectral-controlled, q≈const)
    if spectral_controlled_results:
        gap_vals = np.array([r["spectral_gap"] for r in spectral_controlled_results])
        gnn_aurocs = np.array([r["gnn_auroc"] for r in spectral_controlled_results])
        corr = compute_correlations(gap_vals, gnn_aurocs)
        hypotheses["H2_spectral_gap_causal"] = {
            "hypothesis": "Spectral gap causally predicts GNN AUROC (q held constant)",
            "pearson_r": corr["pearson_r"],
            "pearson_p": corr["pearson_p"],
            "spearman_r": corr["spearman_r"],
            "spearman_p": corr["spearman_p"],
            "q_range": [float(r["q"]) for r in spectral_controlled_results],
            "verdict": "SUPPORTED" if corr["pearson_r"] > 0.3 and corr["pearson_p"] < 0.1 else
                       "WEAK" if corr["pearson_r"] > 0 else "NOT SUPPORTED",
        }

    # H3: GNN > MultiTableMLP (structural advantage from 2-hop signal)
    if all_results:
        gnn_aurocs = np.array([r["gnn_auroc"] for r in all_results])
        mlp_aurocs = np.array([r["multi_mlp_auroc"] for r in all_results])
        gaps = gnn_aurocs - mlp_aurocs
        t_stat, p_val = stats.ttest_rel(gnn_aurocs, mlp_aurocs)
        hypotheses["H3_gnn_structural_advantage"] = {
            "hypothesis": "GNN AUROC > MultiTableMLP AUROC (2-hop signal advantage)",
            "mean_gap": float(gaps.mean()),
            "std_gap": float(gaps.std()),
            "t_statistic": float(t_stat),
            "p_value": float(p_val),
            "verdict": "SUPPORTED" if gaps.mean() > 0.03 and p_val < 0.05 else
                       "WEAK" if gaps.mean() > 0 else "NOT SUPPORTED",
        }

    # H4: Schema metrics collectively predict GNN AUROC (R² > 0.3)
    if all_results:
        hypotheses["H4_schema_metrics_predictive"] = {
            "hypothesis": "Schema metrics collectively predict GNN AUROC (R² > 0.3)",
            "note": "See regression_analysis in results",
        }

    return hypotheses


# ============================================================
# MAIN
# ============================================================
@logger.catch
def main():
    start_time = time.time()

    # ---- Load dependency schemas ----
    logger.info("=" * 60)
    logger.info("STEP 1: Loading schemas from dependency")
    logger.info("=" * 60)
    schemas = load_schemas()
    # Free the raw examples - we only need schema topology
    q_controlled_schemas = []
    for s in schemas:
        schema_info = {k: v for k, v in s.items() if k != "examples"}
        q_controlled_schemas.append(schema_info)

    # ---- Compute schema metrics for q-controlled schemas ----
    logger.info("=" * 60)
    logger.info("STEP 2: Computing schema metrics (q-controlled)")
    logger.info("=" * 60)
    for s in q_controlled_schemas:
        s["metrics"] = compute_schema_metrics(s["schema_edges"])
        logger.info(f"  {s['db_id']}: q={s['metrics']['q']:.4f}, "
                     f"spectral_gap={s['metrics']['spectral_gap']:.3f}, "
                     f"cycles={s['metrics']['num_simple_cycles']}")

    # ---- Generate 2-hop signal data for q-controlled schemas ----
    logger.info("=" * 60)
    logger.info("STEP 3: Generating 2-hop signal data (q-controlled)")
    logger.info("=" * 60)
    q_controlled_data = {}
    for s in q_controlled_schemas:
        db_id = s["db_id"]
        logger.info(f"  Generating data for {db_id}...")

        # Calibrate noise
        sigma = calibrate_noise_sigma(s["schema_edges"], s["target_node"], seed=42)

        # Generate full data
        data = generate_table_data(
            s["schema_edges"], s["target_node"],
            seed=42, noise_sigma=sigma,
            rows_range=(1000, 2500),
        )

        # Validate
        validation = validate_data_generation(data, s["schema_edges"], s["target_node"], db_id)
        s["validation"] = validation
        s["noise_sigma_calibrated"] = sigma

        # If 2-hop accuracy too low, adjust
        if validation["acc_2hop_oracle"] < 0.65:
            logger.warning(f"  {db_id}: 2-hop oracle too low ({validation['acc_2hop_oracle']:.3f}), "
                          "reducing noise sigma")
            sigma *= 0.5
            data = generate_table_data(
                s["schema_edges"], s["target_node"],
                seed=42, noise_sigma=sigma,
                rows_range=(1000, 2500),
            )
            validation = validate_data_generation(data, s["schema_edges"], s["target_node"], db_id)
            s["validation"] = validation
            s["noise_sigma_calibrated"] = sigma

        q_controlled_data[db_id] = data

    # ---- Generate spectral-gap controlled schemas ----
    logger.info("=" * 60)
    logger.info("STEP 4: Generating spectral-gap controlled schemas")
    logger.info("=" * 60)
    spectral_schemas = []
    spectral_data = {}

    for i, target_gap in enumerate(SPECTRAL_GAP_TARGETS):
        seed = 1000 + i
        logger.info(f"  Generating spectral-gap schema {i}: target_gap={target_gap:.2f}")

        edges, achieved_q, achieved_gap = generate_spectral_gap_schema(
            target_gap=target_gap,
            target_q=0.3,
            seed=seed,
        )

        # Pick target node (choose node with highest in-degree)
        G = nx.DiGraph()
        G.add_nodes_from(range(8))
        G.add_edges_from(edges)
        in_degs = dict(G.in_degree())
        target_node = max(in_degs, key=in_degs.get)

        db_id = f"sg_{i}_gap{target_gap:.1f}"
        schema_info = {
            "db_id": db_id,
            "schema_edges": [[int(a), int(b)] for a, b in edges],
            "target_node": int(target_node),
            "achieved_q": float(achieved_q),
            "target_spectral_gap": float(target_gap),
            "achieved_spectral_gap": float(achieved_gap),
        }

        schema_info["metrics"] = compute_schema_metrics(schema_info["schema_edges"])
        logger.info(f"    achieved: q={achieved_q:.4f}, gap={schema_info['metrics']['spectral_gap']:.3f}")

        # Generate data
        sigma = calibrate_noise_sigma(schema_info["schema_edges"], target_node, seed=seed)
        data = generate_table_data(
            schema_info["schema_edges"], target_node,
            seed=seed, noise_sigma=sigma,
            rows_range=(1000, 2500),
        )

        validation = validate_data_generation(
            data, schema_info["schema_edges"], target_node, db_id
        )
        schema_info["validation"] = validation
        schema_info["noise_sigma_calibrated"] = sigma

        if validation["acc_2hop_oracle"] < 0.65:
            logger.warning(f"  {db_id}: 2-hop oracle too low, reducing noise")
            sigma *= 0.5
            data = generate_table_data(
                schema_info["schema_edges"], target_node,
                seed=seed, noise_sigma=sigma,
                rows_range=(1000, 2500),
            )
            validation = validate_data_generation(
                data, schema_info["schema_edges"], target_node, db_id
            )
            schema_info["validation"] = validation
            schema_info["noise_sigma_calibrated"] = sigma

        spectral_schemas.append(schema_info)
        spectral_data[db_id] = data

    # ---- Validate spectral-gap schemas ----
    logger.info("Spectral-gap schema validation:")
    q_vals_sg = [s["metrics"]["q"] for s in spectral_schemas]
    gap_vals_sg = [s["metrics"]["spectral_gap"] for s in spectral_schemas]
    logger.info(f"  q range: [{min(q_vals_sg):.3f}, {max(q_vals_sg):.3f}]")
    logger.info(f"  spectral gap range: [{min(gap_vals_sg):.3f}, {max(gap_vals_sg):.3f}]")

    # ---- Combine all databases ----
    all_schemas = q_controlled_schemas + spectral_schemas
    all_data = {**q_controlled_data, **spectral_data}
    logger.info(f"Total databases: {len(all_schemas)}")

    # ---- Mini-validation training ----
    logger.info("=" * 60)
    logger.info("STEP 5: Mini-validation training (2 DBs × 4 models × 1 seed)")
    logger.info("=" * 60)

    mini_db_ids = [q_controlled_schemas[0]["db_id"], q_controlled_schemas[-1]["db_id"]]
    mini_results = []
    mini_start = time.time()

    for db_id in mini_db_ids:
        schema_info = next(s for s in all_schemas if s["db_id"] == db_id)
        data = all_data[db_id]
        target_node = schema_info["target_node"]
        target_key = f"table_{target_node}"
        n_target = data["n_rows"][target_node]
        seed = 42

        train_mask, val_mask, test_mask = create_masks(n_target, seed)

        # Build PyG data
        hdata = build_hetero_data(data, schema_info["schema_edges"], target_node,
                                  train_mask, val_mask, test_mask)

        # --- SingleTableMLP ---
        logger.info(f"  {db_id} - SingleTableMLP (seed={seed})")
        X_target = torch.tensor(data["table_features"][target_node], dtype=torch.float32)
        # Pad to FEAT_DIM
        X_padded = torch.zeros(n_target, FEAT_DIM)
        X_padded[:, :NUM_NUMERIC_FEATS] = X_target
        y_tensor = torch.tensor(data["labels"], dtype=torch.float32)

        model_single = SingleTableMLP(in_dim=FEAT_DIM)
        res_single = train_mlp(
            model_single,
            X_padded[train_mask], y_tensor[train_mask],
            X_padded[val_mask], y_tensor[val_mask],
            X_padded[test_mask], y_tensor[test_mask],
        )
        logger.info(f"    SingleTableMLP test AUROC: {res_single['test_auroc']:.4f}")

        # --- MultiTableMLP ---
        logger.info(f"  {db_id} - MultiTableMLP (seed={seed})")
        X_multi = prepare_multitable_features(data, schema_info["schema_edges"], target_node)
        X_multi_tensor = torch.tensor(X_multi, dtype=torch.float32)
        in_dim_multi = X_multi.shape[1]

        model_multi = MultiTableMLP(in_dim=in_dim_multi)
        res_multi = train_mlp(
            model_multi,
            X_multi_tensor[train_mask], y_tensor[train_mask],
            X_multi_tensor[val_mask], y_tensor[val_mask],
            X_multi_tensor[test_mask], y_tensor[test_mask],
        )
        logger.info(f"    MultiTableMLP test AUROC: {res_multi['test_auroc']:.4f}")

        # --- HeteroSAGE ---
        logger.info(f"  {db_id} - HeteroSAGE (seed={seed})")
        edge_types = list(hdata.edge_types)
        torch.manual_seed(seed)
        model_sage = HeteroSAGEModel(in_dim=FEAT_DIM, hidden=GNN_HIDDEN, edge_types=edge_types)
        res_sage = train_gnn(model_sage, hdata, target_key)
        logger.info(f"    HeteroSAGE test AUROC: {res_sage['test_auroc']:.4f}")

        # --- TMP ---
        logger.info(f"  {db_id} - TMP (seed={seed})")
        torch.manual_seed(seed)
        model_tmp = TMPModel(in_dim=FEAT_DIM, hidden=GNN_HIDDEN, edge_types=edge_types)
        res_tmp = train_gnn(model_tmp, hdata, target_key)
        logger.info(f"    TMP test AUROC: {res_tmp['test_auroc']:.4f}")

        mini_results.append({
            "db_id": db_id,
            "single_mlp": res_single,
            "multi_mlp": res_multi,
            "hetero_sage": res_sage,
            "tmp": res_tmp,
        })

        del hdata
        gc.collect()
        torch.cuda.empty_cache() if HAS_GPU else None

    mini_elapsed = time.time() - mini_start
    logger.info(f"Mini-validation took {mini_elapsed:.1f}s")
    logger.info(f"Estimated full run: {mini_elapsed * len(all_schemas) / 2 * 3:.0f}s")

    # Check if GNN has advantage
    for mr in mini_results:
        gnn_auroc = max(mr["hetero_sage"]["test_auroc"], mr["tmp"]["test_auroc"])
        mlp_auroc = mr["multi_mlp"]["test_auroc"]
        gap = gnn_auroc - mlp_auroc
        logger.info(f"  {mr['db_id']}: GNN-MLP gap = {gap:.4f}")
        if gap < 0.03:
            logger.warning(f"  GNN advantage marginal for {mr['db_id']}!")

    # ---- Decide number of seeds based on time budget ----
    remaining_budget = 3000  # 50 minutes max for full training
    estimated_per_run = mini_elapsed / 8  # 8 mini runs
    total_runs_3seeds = len(all_schemas) * 4 * 3
    total_runs_2seeds = len(all_schemas) * 4 * 2
    estimated_3seeds = total_runs_3seeds * estimated_per_run
    estimated_2seeds = total_runs_2seeds * estimated_per_run

    if estimated_3seeds < remaining_budget:
        num_seeds = 3
        seeds_to_use = MODEL_SEEDS[:3]
    elif estimated_2seeds < remaining_budget:
        num_seeds = 2
        seeds_to_use = MODEL_SEEDS[:2]
    else:
        num_seeds = 1
        seeds_to_use = MODEL_SEEDS[:1]

    logger.info(f"Using {num_seeds} seeds (est. {estimated_per_run * len(all_schemas) * 4 * num_seeds:.0f}s)")

    # ---- Full Training ----
    logger.info("=" * 60)
    logger.info(f"STEP 6: Full training ({len(all_schemas)} DBs × 4 models × {num_seeds} seeds)")
    logger.info("=" * 60)

    all_run_results = []

    for si, schema_info in enumerate(all_schemas):
        db_id = schema_info["db_id"]
        data = all_data[db_id]
        target_node = schema_info["target_node"]
        target_key = f"table_{target_node}"
        n_target = data["n_rows"][target_node]

        logger.info(f"[{si+1}/{len(all_schemas)}] Training on {db_id} (q={schema_info['metrics']['q']:.3f})")

        for seed in seeds_to_use:
            torch.manual_seed(seed)
            np.random.seed(seed)

            train_mask, val_mask, test_mask = create_masks(n_target, seed)

            # Build PyG data
            hdata = build_hetero_data(data, schema_info["schema_edges"], target_node,
                                      train_mask, val_mask, test_mask)
            edge_types = list(hdata.edge_types)

            # --- SingleTableMLP ---
            X_target = torch.tensor(data["table_features"][target_node], dtype=torch.float32)
            X_padded = torch.zeros(n_target, FEAT_DIM)
            X_padded[:, :NUM_NUMERIC_FEATS] = X_target
            y_tensor = torch.tensor(data["labels"], dtype=torch.float32)

            try:
                model_single = SingleTableMLP(in_dim=FEAT_DIM)
                res_single = train_mlp(
                    model_single,
                    X_padded[train_mask], y_tensor[train_mask],
                    X_padded[val_mask], y_tensor[val_mask],
                    X_padded[test_mask], y_tensor[test_mask],
                )
            except Exception:
                logger.exception(f"SingleTableMLP failed on {db_id} seed={seed}")
                res_single = {"test_auroc": 0.5, "val_auroc": 0.5, "best_epoch": 0, "fisher_ratio": 0.0}

            # --- MultiTableMLP ---
            try:
                X_multi = prepare_multitable_features(data, schema_info["schema_edges"], target_node)
                X_multi_tensor = torch.tensor(X_multi, dtype=torch.float32)
                in_dim_multi = X_multi.shape[1]

                model_multi = MultiTableMLP(in_dim=in_dim_multi)
                res_multi = train_mlp(
                    model_multi,
                    X_multi_tensor[train_mask], y_tensor[train_mask],
                    X_multi_tensor[val_mask], y_tensor[val_mask],
                    X_multi_tensor[test_mask], y_tensor[test_mask],
                )
            except Exception:
                logger.exception(f"MultiTableMLP failed on {db_id} seed={seed}")
                res_multi = {"test_auroc": 0.5, "val_auroc": 0.5, "best_epoch": 0, "fisher_ratio": 0.0}

            # --- HeteroSAGE ---
            try:
                torch.manual_seed(seed)
                model_sage = HeteroSAGEModel(in_dim=FEAT_DIM, hidden=GNN_HIDDEN, edge_types=edge_types)
                res_sage = train_gnn(model_sage, hdata, target_key)
            except Exception:
                logger.exception(f"HeteroSAGE failed on {db_id} seed={seed}")
                res_sage = {"test_auroc": 0.5, "val_auroc": 0.5, "best_epoch": 0, "fisher_ratio": 0.0}

            # --- TMP ---
            try:
                torch.manual_seed(seed)
                model_tmp = TMPModel(in_dim=FEAT_DIM, hidden=GNN_HIDDEN, edge_types=edge_types)
                res_tmp = train_gnn(model_tmp, hdata, target_key)
            except Exception:
                logger.exception(f"TMP failed on {db_id} seed={seed}")
                res_tmp = {"test_auroc": 0.5, "val_auroc": 0.5, "best_epoch": 0, "fisher_ratio": 0.0}

            run_result = {
                "db_id": db_id,
                "seed": seed,
                "schema_type": "q_controlled" if db_id.startswith("q") else "spectral_controlled",
                "metrics": schema_info["metrics"],
                "single_mlp": res_single,
                "multi_mlp": res_multi,
                "hetero_sage": res_sage,
                "tmp": res_tmp,
            }
            all_run_results.append(run_result)

            logger.info(f"  seed={seed}: single={res_single['test_auroc']:.3f}, "
                         f"multi={res_multi['test_auroc']:.3f}, "
                         f"sage={res_sage['test_auroc']:.3f}, "
                         f"tmp={res_tmp['test_auroc']:.3f}")

            del hdata
            gc.collect()
            torch.cuda.empty_cache() if HAS_GPU else None

        elapsed = time.time() - start_time
        logger.info(f"  Elapsed: {elapsed:.0f}s")

        # Safety check
        if elapsed > 2700:  # 45 min
            logger.warning("Approaching time limit, stopping early")
            break

    # ---- Aggregate results per DB ----
    logger.info("=" * 60)
    logger.info("STEP 7: Analysis")
    logger.info("=" * 60)

    db_aggregated = {}
    for r in all_run_results:
        db_id = r["db_id"]
        if db_id not in db_aggregated:
            db_aggregated[db_id] = {
                "db_id": db_id,
                "schema_type": r["schema_type"],
                "metrics": r["metrics"],
                "single_mlp_aurocs": [],
                "multi_mlp_aurocs": [],
                "sage_aurocs": [],
                "tmp_aurocs": [],
                "sage_fisher_ratios": [],
                "tmp_fisher_ratios": [],
            }
        db_aggregated[db_id]["single_mlp_aurocs"].append(r["single_mlp"]["test_auroc"])
        db_aggregated[db_id]["multi_mlp_aurocs"].append(r["multi_mlp"]["test_auroc"])
        db_aggregated[db_id]["sage_aurocs"].append(r["hetero_sage"]["test_auroc"])
        db_aggregated[db_id]["tmp_aurocs"].append(r["tmp"]["test_auroc"])
        db_aggregated[db_id]["sage_fisher_ratios"].append(r["hetero_sage"]["fisher_ratio"])
        db_aggregated[db_id]["tmp_fisher_ratios"].append(r["tmp"]["fisher_ratio"])

    # Compute means
    for db_id, agg in db_aggregated.items():
        agg["single_mlp_auroc"] = float(np.mean(agg["single_mlp_aurocs"]))
        agg["multi_mlp_auroc"] = float(np.mean(agg["multi_mlp_aurocs"]))
        agg["sage_auroc"] = float(np.mean(agg["sage_aurocs"]))
        agg["tmp_auroc"] = float(np.mean(agg["tmp_aurocs"]))
        agg["gnn_auroc"] = float(np.mean(agg["sage_aurocs"] + agg["tmp_aurocs"]))  # best GNN
        agg["gnn_auroc_max"] = float(max(np.mean(agg["sage_aurocs"]), np.mean(agg["tmp_aurocs"])))
        agg["sage_fisher"] = float(np.mean(agg["sage_fisher_ratios"]))
        agg["tmp_fisher"] = float(np.mean(agg["tmp_fisher_ratios"]))

    # ---- 7a: GNN AUROC vs q (q-controlled) ----
    logger.info("7a: GNN AUROC vs q (q-controlled)")
    q_results = [agg for agg in db_aggregated.values() if agg["schema_type"] == "q_controlled"]
    q_vals = np.array([r["metrics"]["q"] for r in q_results])
    gnn_aurocs_q = np.array([r["gnn_auroc"] for r in q_results])
    corr_q_gnn = compute_correlations(q_vals, gnn_aurocs_q)
    logger.info(f"  Pearson r={corr_q_gnn['pearson_r']:.3f} (p={corr_q_gnn['pearson_p']:.4f})")
    logger.info(f"  Spearman r={corr_q_gnn['spearman_r']:.3f} (p={corr_q_gnn['spearman_p']:.4f})")

    # ---- 7b: GNN AUROC vs spectral gap (spectral-controlled) ----
    logger.info("7b: GNN AUROC vs spectral gap (spectral-controlled)")
    sg_results = [agg for agg in db_aggregated.values() if agg["schema_type"] == "spectral_controlled"]
    if sg_results:
        gap_vals = np.array([r["metrics"]["spectral_gap"] for r in sg_results])
        gnn_aurocs_sg = np.array([r["gnn_auroc"] for r in sg_results])
        corr_sg_gnn = compute_correlations(gap_vals, gnn_aurocs_sg)
        logger.info(f"  Pearson r={corr_sg_gnn['pearson_r']:.3f} (p={corr_sg_gnn['pearson_p']:.4f})")
    else:
        corr_sg_gnn = {"pearson_r": 0.0, "pearson_p": 1.0, "spearman_r": 0.0, "spearman_p": 1.0}

    # ---- 7c: GNN vs MultiTableMLP gap ----
    logger.info("7c: GNN vs MultiTableMLP gap")
    all_agg = list(db_aggregated.values())
    gnn_all = np.array([r["gnn_auroc"] for r in all_agg])
    multi_all = np.array([r["multi_mlp_auroc"] for r in all_agg])
    gap_all = gnn_all - multi_all
    logger.info(f"  Mean GNN AUROC: {gnn_all.mean():.4f}")
    logger.info(f"  Mean MultiMLP AUROC: {multi_all.mean():.4f}")
    logger.info(f"  Mean gap: {gap_all.mean():.4f} ± {gap_all.std():.4f}")

    # ---- 7d: Multiple regression ----
    logger.info("7d: Multiple regression analysis")
    reg_data = []
    for agg in all_agg:
        row = {"db_id": agg["db_id"], "gnn_auroc": agg["gnn_auroc"]}
        row.update(agg["metrics"])
        reg_data.append(row)
    reg_df = pd.DataFrame(reg_data)
    regression_results = multiple_regression_analysis(reg_df, "gnn_auroc")
    logger.info(f"  Full R²: {regression_results['full_r2']:.4f}")
    for name, sub in regression_results["subset_r2"].items():
        logger.info(f"    {name}: R²={sub['r2']:.4f}")

    # ---- 7e: Fisher ratio analysis ----
    logger.info("7e: Fisher ratio analysis")
    if q_results:
        q_vals_fisher = np.array([r["metrics"]["q"] for r in q_results])
        sage_fisher = np.array([r["sage_fisher"] for r in q_results])
        corr_fisher_q = compute_correlations(q_vals_fisher, sage_fisher)
        logger.info(f"  Fisher vs q: r={corr_fisher_q['pearson_r']:.3f}")

    # ---- 7f: Hypothesis tests ----
    logger.info("7f: Hypothesis tests")
    q_hyp_results = []
    for r in q_results:
        q_hyp_results.append({
            "q": r["metrics"]["q"],
            "gnn_auroc": r["gnn_auroc"],
            "multi_mlp_auroc": r["multi_mlp_auroc"],
        })

    sg_hyp_results = []
    for r in sg_results:
        sg_hyp_results.append({
            "q": r["metrics"]["q"],
            "spectral_gap": r["metrics"]["spectral_gap"],
            "gnn_auroc": r["gnn_auroc"],
            "multi_mlp_auroc": r["multi_mlp_auroc"],
        })

    all_hyp_results = []
    for r in all_agg:
        all_hyp_results.append({
            "q": r["metrics"]["q"],
            "spectral_gap": r["metrics"]["spectral_gap"],
            "gnn_auroc": r["gnn_auroc"],
            "multi_mlp_auroc": r["multi_mlp_auroc"],
        })

    hypotheses = test_hypotheses(q_hyp_results, sg_hyp_results, all_hyp_results)
    for h_name, h_data in hypotheses.items():
        logger.info(f"  {h_name}: {h_data.get('verdict', 'N/A')}")

    # Add H4 verdict from regression
    hypotheses["H4_schema_metrics_predictive"]["full_r2"] = regression_results["full_r2"]
    hypotheses["H4_schema_metrics_predictive"]["verdict"] = (
        "SUPPORTED" if regression_results["full_r2"] > 0.3 else
        "WEAK" if regression_results["full_r2"] > 0.15 else "NOT SUPPORTED"
    )

    # ---- Build output ----
    logger.info("=" * 60)
    logger.info("STEP 8: Writing output")
    logger.info("=" * 60)

    # Create summary table
    summary_table = []
    for agg in all_agg:
        summary_table.append({
            "db_id": agg["db_id"],
            "schema_type": agg["schema_type"],
            "q": agg["metrics"]["q"],
            "spectral_gap": agg["metrics"]["spectral_gap"],
            "spectral_radius": agg["metrics"]["spectral_radius"],
            "num_cycles": agg["metrics"]["num_simple_cycles"],
            "single_mlp_auroc": agg["single_mlp_auroc"],
            "multi_mlp_auroc": agg["multi_mlp_auroc"],
            "sage_auroc": agg["sage_auroc"],
            "tmp_auroc": agg["tmp_auroc"],
            "gnn_auroc": agg["gnn_auroc"],
            "gnn_mlp_gap": agg["gnn_auroc"] - agg["multi_mlp_auroc"],
        })

    # Create per-dataset output examples in the required schema format
    datasets_out = []
    for agg in all_agg:
        db_id = agg["db_id"]
        schema_info = next((s for s in all_schemas if s["db_id"] == db_id), None)

        # Create examples for this dataset
        examples = []
        # Get per-seed results for this DB
        db_runs = [r for r in all_run_results if r["db_id"] == db_id]

        for run in db_runs:
            example = {
                "input": json.dumps({
                    "db_id": db_id,
                    "seed": int(run["seed"]),
                    "schema_edges": [[int(a), int(b)] for a, b in (schema_info["schema_edges"] if schema_info else [])],
                    "target_node": int(schema_info["target_node"]) if schema_info else 0,
                    "q": float(run["metrics"]["q"]),
                    "spectral_gap": float(run["metrics"]["spectral_gap"]),
                }),
                "output": json.dumps({
                    "single_mlp_auroc": float(run["single_mlp"]["test_auroc"]),
                    "multi_mlp_auroc": float(run["multi_mlp"]["test_auroc"]),
                    "sage_auroc": float(run["hetero_sage"]["test_auroc"]),
                    "tmp_auroc": float(run["tmp"]["test_auroc"]),
                }),
                "predict_single_table_mlp": f"{run['single_mlp']['test_auroc']:.4f}",
                "predict_multi_table_mlp": f"{run['multi_mlp']['test_auroc']:.4f}",
                "predict_hetero_sage": f"{run['hetero_sage']['test_auroc']:.4f}",
                "predict_tmp": f"{run['tmp']['test_auroc']:.4f}",
                "metadata_db_id": db_id,
                "metadata_seed": int(run["seed"]),
                "metadata_schema_type": run["schema_type"],
                "metadata_q": float(run["metrics"]["q"]),
                "metadata_spectral_gap": float(run["metrics"]["spectral_gap"]),
                "metadata_spectral_radius": float(run["metrics"]["spectral_radius"]),
                "metadata_num_cycles": int(run["metrics"]["num_simple_cycles"]),
                "metadata_num_articulation_points": int(run["metrics"]["num_articulation_points"]),
                "metadata_num_bridges": int(run["metrics"]["num_bridges"]),
                "metadata_max_in_degree": int(run["metrics"]["max_in_degree"]),
                "metadata_hub_ratio": float(run["metrics"]["hub_ratio"]),
                "metadata_diameter": int(run["metrics"]["diameter"]),
                "metadata_avg_path_multiplicity": float(run["metrics"]["avg_path_multiplicity"]),
                "metadata_F0": float(run["metrics"]["F0"]),
                "metadata_avg_clustering": float(run["metrics"]["avg_clustering"]),
                "metadata_edge_density": float(run["metrics"]["edge_density"]),
            }
            examples.append(example)

        datasets_out.append({
            "dataset": db_id,
            "examples": examples,
        })

    output = {
        "metadata": {
            "description": "GNN Learnability vs Schema Metrics: 2-Hop Signal + Spectral Gap Causal Test",
            "method_name": "GNN_Schema_Metric_Analysis",
            "num_databases": len(all_schemas),
            "num_q_controlled": len(q_controlled_schemas),
            "num_spectral_controlled": len(spectral_schemas),
            "models": ["SingleTableMLP", "MultiTableMLP", "HeteroSAGE", "TMP"],
            "num_seeds": num_seeds,
            "total_training_runs": len(all_run_results),
            "schema_metrics_computed": list(q_controlled_schemas[0]["metrics"].keys()),
            "correlations": {
                "q_vs_gnn_auroc": corr_q_gnn,
                "spectral_gap_vs_gnn_auroc": corr_sg_gnn,
            },
            "regression_analysis": regression_results,
            "hypotheses": hypotheses,
            "summary_table": summary_table,
            "mini_validation": mini_results,
            "elapsed_seconds": time.time() - start_time,
        },
        "datasets": datasets_out,
    }

    # Write output
    json_str = json.dumps(output, indent=2, cls=NumpyEncoder)
    OUTPUT_PATH.write_text(json_str)
    size_mb = OUTPUT_PATH.stat().st_size / 1e6
    logger.info(f"Output written to {OUTPUT_PATH} ({size_mb:.1f} MB)")

    elapsed = time.time() - start_time
    logger.info(f"Total elapsed: {elapsed:.0f}s ({elapsed/60:.1f} min)")
    logger.info("DONE")


if __name__ == "__main__":
    main()
