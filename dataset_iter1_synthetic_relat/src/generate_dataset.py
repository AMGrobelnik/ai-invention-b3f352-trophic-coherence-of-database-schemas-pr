#!/usr/bin/env python3
"""Generate synthetic relational databases with controlled trophic coherence.

Produces 18 multi-table relational databases (6 trophic incoherence levels × 3 seeds)
with 8 tables and 11 FK edges each. Uses simulated annealing to control the trophic
incoherence parameter q of the schema graph topology.
"""

import json
import math
import os
import resource
import sys
import gc
import time
from collections import defaultdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from loguru import logger

# ── Logging ──────────────────────────────────────────────────────────────────
logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
logger.add("logs/run.log", rotation="30 MB", level="DEBUG")

# ── Hardware detection ───────────────────────────────────────────────────────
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
TOTAL_RAM_GB = _container_ram_gb() or 16.0
logger.info(f"Hardware: {NUM_CPUS} CPUs, {TOTAL_RAM_GB:.1f} GB RAM")

# Memory limit: use up to 70% of RAM
RAM_BUDGET = int(TOTAL_RAM_GB * 0.7 * 1e9)
resource.setrlimit(resource.RLIMIT_AS, (RAM_BUDGET * 3, RAM_BUDGET * 3))
resource.setrlimit(resource.RLIMIT_CPU, (3600, 3600))  # 1 hour CPU time

# ── Constants ────────────────────────────────────────────────────────────────
N_NODES = 8
N_EDGES = 11
N_BACKBONE = N_NODES - 1  # 7 edges in spanning chain
N_EXTRA = N_EDGES - N_BACKBONE  # 4 extra edges
SEEDS_PER_Q = 3
N_Q_LEVELS = 6
CALIBRATION_SAMPLES = 50000
SA_MAX_ITER = 100000
SA_TOLERANCE = 0.03
OUTPUT_DIR = Path(".")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1: Graph validity and trophic computation utilities
# ═══════════════════════════════════════════════════════════════════════════════

def is_valid_graph(G: nx.DiGraph) -> bool:
    """Check if graph satisfies all constraints for trophic analysis."""
    if len(G.nodes()) != N_NODES or len(G.edges()) != N_EDGES:
        return False
    if any(u == v for u, v in G.edges()):
        return False
    basal_nodes = [n for n in G.nodes() if G.in_degree(n) == 0]
    if not basal_nodes:
        return False
    # Every non-basal node must be reachable from at least one basal node
    reachable = set()
    for bn in basal_nodes:
        reachable.update(nx.descendants(G, bn))
    reachable.update(basal_nodes)
    if reachable != set(G.nodes()):
        return False
    return True


def compute_q(G: nx.DiGraph) -> float | None:
    """Compute trophic incoherence parameter. Returns None on failure."""
    try:
        return nx.trophic_incoherence_parameter(G)
    except Exception:
        return None


def compute_trophic_levels(G: nx.DiGraph) -> dict | None:
    """Compute trophic levels. Returns None on failure."""
    try:
        return nx.trophic_levels(G)
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2: Calibration — determine achievable q range
# ═══════════════════════════════════════════════════════════════════════════════

def generate_random_valid_graph(rng: np.random.Generator) -> nx.DiGraph | None:
    """Generate a random valid directed graph with 8 nodes and 11 edges."""
    G = nx.DiGraph()
    G.add_nodes_from(range(N_NODES))

    # Backbone: chain 0→1→2→...→7
    backbone_edges = [(i, i + 1) for i in range(N_NODES - 1)]
    G.add_edges_from(backbone_edges)

    # All possible non-self-loop, non-existing edges
    all_possible = [(i, j) for i in range(N_NODES) for j in range(N_NODES)
                    if i != j and not G.has_edge(i, j)]

    for _ in range(100):  # Try up to 100 times to find valid extra edges
        chosen_indices = rng.choice(len(all_possible), size=N_EXTRA, replace=False)
        extra_edges = [all_possible[idx] for idx in chosen_indices]

        G_test = G.copy()
        G_test.add_edges_from(extra_edges)

        if is_valid_graph(G_test):
            return G_test

    return None


def calibrate_q_range(n_samples: int = CALIBRATION_SAMPLES) -> tuple[list[float], float, float]:
    """Generate many random graphs and determine the achievable q range."""
    logger.info(f"Calibrating q range with {n_samples} random graphs...")
    q_values = []
    rng = np.random.default_rng(42)

    failed = 0
    for i in range(n_samples):
        G = generate_random_valid_graph(rng)
        if G is None:
            failed += 1
            continue
        q = compute_q(G)
        if q is not None:
            q_values.append(q)
        else:
            failed += 1

        if (i + 1) % 10000 == 0:
            logger.info(f"  Calibration progress: {i+1}/{n_samples}, valid q values: {len(q_values)}")

    q_arr = np.array(q_values)
    q_min = float(np.min(q_arr))
    q_max = float(np.max(q_arr))
    q_median = float(np.median(q_arr))
    q_mean = float(np.mean(q_arr))

    logger.info(f"Calibration complete: {len(q_values)} valid graphs out of {n_samples}")
    logger.info(f"  q range: [{q_min:.4f}, {q_max:.4f}]")
    logger.info(f"  q median: {q_median:.4f}, mean: {q_mean:.4f}")
    logger.info(f"  q percentiles: 5%={np.percentile(q_arr, 5):.4f}, "
                f"25%={np.percentile(q_arr, 25):.4f}, "
                f"75%={np.percentile(q_arr, 75):.4f}, "
                f"95%={np.percentile(q_arr, 95):.4f}")

    # Set 6 target q values spanning the achievable range
    # Use 0.0 as the minimum (perfectly coherent) and observed max
    # Space them evenly across the achievable range
    target_q_min = 0.0
    target_q_max = min(q_max, np.percentile(q_arr, 98))  # Use 98th percentile as practical max
    target_qs = [target_q_min + i * (target_q_max - target_q_min) / (N_Q_LEVELS - 1)
                 for i in range(N_Q_LEVELS)]

    logger.info(f"Target q values: {[f'{q:.4f}' for q in target_qs]}")

    return target_qs, q_min, q_max


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3: Generate schema graphs with controlled q via simulated annealing
# ═══════════════════════════════════════════════════════════════════════════════

def generate_layered_dag(seed: int) -> tuple[nx.DiGraph, float, dict]:
    """Generate a layered DAG with q=0 (perfectly coherent).

    Layer structure: [2, 3, 2, 1] → nodes {0,1}, {2,3,4}, {5,6}, {7}
    Edges only between consecutive layers, giving q=0.
    """
    rng = np.random.default_rng(seed)
    layers = [[0, 1], [2, 3, 4], [5, 6], [7]]

    # All possible inter-layer edges
    possible_edges = []
    for l_idx in range(len(layers) - 1):
        for src in layers[l_idx]:
            for dst in layers[l_idx + 1]:
                possible_edges.append((src, dst))

    # We need exactly 11 edges. Total possible: 2*3 + 3*2 + 2*1 = 14
    if len(possible_edges) < N_EDGES:
        raise ValueError(f"Not enough possible edges ({len(possible_edges)}) for {N_EDGES} edges")

    # Randomly select 11 edges, ensuring every non-layer-0 node has at least one incoming edge
    # This guarantees q=0 (all edges span exactly one trophic level)
    for _ in range(10000):
        chosen = rng.choice(len(possible_edges), size=N_EDGES, replace=False)
        edges = [possible_edges[idx] for idx in chosen]

        # Check that every node in layers 1+ has at least one incoming edge
        has_incoming = set()
        for u, v in edges:
            has_incoming.add(v)

        non_basal_nodes = set()
        for l_idx in range(1, len(layers)):
            for n in layers[l_idx]:
                non_basal_nodes.add(n)

        if not non_basal_nodes.issubset(has_incoming):
            continue

        G = nx.DiGraph()
        G.add_nodes_from(range(N_NODES))
        G.add_edges_from(edges)

        if is_valid_graph(G):
            q = compute_q(G)
            levels = compute_trophic_levels(G)
            if q is not None and levels is not None and q < 0.001:
                logger.info(f"  Layered DAG (seed={seed}): q={q:.6f}, edges={len(G.edges())}")
                return G, q, levels

    raise RuntimeError(f"Failed to generate valid layered DAG with seed={seed}")


def simulated_annealing_graph(target_q: float, seed: int,
                               tolerance: float = SA_TOLERANCE,
                               max_iter: int = SA_MAX_ITER) -> tuple[nx.DiGraph, float, dict]:
    """Generate a graph with trophic incoherence parameter close to target_q."""
    rng = np.random.default_rng(seed)

    # Special case: q ≈ 0 → use layered DAG
    if target_q < 0.01:
        return generate_layered_dag(seed)

    # Initialize with backbone chain
    G = nx.DiGraph()
    G.add_nodes_from(range(N_NODES))
    backbone = [(i, i + 1) for i in range(N_NODES - 1)]
    G.add_edges_from(backbone)
    backbone_set = set(backbone)

    # Add random extra edges
    all_possible = [(i, j) for i in range(N_NODES) for j in range(N_NODES)
                    if i != j and (i, j) not in backbone_set]

    # Find valid initial extra edges
    for _ in range(1000):
        chosen = rng.choice(len(all_possible), size=N_EXTRA, replace=False)
        extra_edges = [all_possible[idx] for idx in chosen]
        G_init = G.copy()
        G_init.add_edges_from(extra_edges)
        if is_valid_graph(G_init):
            G = G_init
            break
    else:
        raise RuntimeError("Failed to initialize valid graph")

    current_q = compute_q(G)
    if current_q is None:
        raise RuntimeError("Failed to compute initial q")

    best_G = G.copy()
    best_q = current_q
    best_error = abs(current_q - target_q)

    # Track which edges are non-backbone (mutable)
    extra_edge_list = [e for e in G.edges() if e not in backbone_set]

    # Simulated annealing
    T0 = 1.0
    T_min = 0.001

    for iteration in range(max_iter):
        if abs(current_q - target_q) < tolerance:
            logger.debug(f"  SA converged at iter {iteration}: q={current_q:.4f} (target={target_q:.4f})")
            break

        # Temperature decay
        T = T0 * (T_min / T0) ** (iteration / max_iter)

        # Propose move: swap one non-backbone edge
        extra_edge_list = [e for e in G.edges() if e not in backbone_set]
        if not extra_edge_list:
            continue

        edge_to_remove = extra_edge_list[rng.integers(len(extra_edge_list))]

        # Find a new valid edge
        current_edges = set(G.edges())
        candidates = [(i, j) for i in range(N_NODES) for j in range(N_NODES)
                      if i != j and (i, j) not in current_edges]

        if not candidates:
            continue

        rng.shuffle(candidates)

        moved = False
        for new_edge in candidates[:20]:  # Try up to 20 candidates
            G_new = G.copy()
            G_new.remove_edge(*edge_to_remove)
            G_new.add_edge(*new_edge)

            if not is_valid_graph(G_new):
                continue

            new_q = compute_q(G_new)
            if new_q is None:
                continue

            new_error = abs(new_q - target_q)
            old_error = abs(current_q - target_q)
            delta = new_error - old_error

            # Accept if better, or with Boltzmann probability if worse
            if delta < 0 or rng.random() < math.exp(-delta / max(T, 1e-10)):
                G = G_new
                current_q = new_q

                if new_error < best_error:
                    best_G = G.copy()
                    best_q = new_q
                    best_error = new_error

                moved = True
                break

        if not moved and iteration % 10000 == 0:
            logger.debug(f"  SA iter {iteration}: no valid move, q={current_q:.4f} (target={target_q:.4f})")

    # Use best found
    levels = compute_trophic_levels(best_G)
    if levels is None:
        raise RuntimeError(f"Failed to compute trophic levels for best graph (q={best_q:.4f})")

    logger.info(f"  SA result (target_q={target_q:.4f}, seed={seed}): achieved q={best_q:.4f}, "
                f"error={best_error:.4f}")

    return best_G, best_q, levels


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4: Generate table data
# ═══════════════════════════════════════════════════════════════════════════════

def generate_table_data(G: nx.DiGraph, db_seed: int) -> dict:
    """Generate table data for all 8 tables in a database instance."""
    rng = np.random.default_rng(db_seed)

    tables_data = {}
    num_rows = {}

    for t in range(N_NODES):
        # Row count: lower trophic level tables get MORE rows (realistic many-to-one)
        # This ensures FK joins produce enough matches for signal planting
        nr = 3500 - t * 300 + rng.integers(0, 301)
        num_rows[t] = nr

    for t in range(N_NODES):
        nr = num_rows[t]
        table_name = f"table_{t}"

        # Generate features
        feat_0 = rng.standard_normal(nr)
        feat_1 = rng.standard_normal(nr)
        feat_2 = rng.standard_normal(nr)
        feat_3 = rng.standard_normal(nr)
        feat_4 = rng.standard_normal(nr)
        feat_5 = rng.integers(0, 10, size=nr)
        feat_6 = rng.integers(0, 10, size=nr)

        # Build records
        records = []
        for i in range(nr):
            row = {
                "id": int(i),
                "feat_0": round(float(feat_0[i]), 6),
                "feat_1": round(float(feat_1[i]), 6),
                "feat_2": round(float(feat_2[i]), 6),
                "feat_3": round(float(feat_3[i]), 6),
                "feat_4": round(float(feat_4[i]), 6),
                "feat_5": int(feat_5[i]),
                "feat_6": int(feat_6[i]),
            }
            records.append(row)

        # Add FK columns for outgoing edges
        out_edges = [(u, v) for u, v in G.edges() if u == t]
        for _, target_t in out_edges:
            fk_vals = rng.integers(0, num_rows[target_t], size=nr)
            for i in range(nr):
                records[i][f"fk_{target_t}"] = int(fk_vals[i])

        tables_data[table_name] = records

    return tables_data, num_rows


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5: Plant cross-table predictive signals
# ═══════════════════════════════════════════════════════════════════════════════

def find_join_path(G: nx.DiGraph, trophic_lvls: dict, num_rows: dict) -> tuple[int, int, list[int]]:
    """Find target table (highest trophic level) and a source table
    connected via 1-hop or 2-hop FK path.

    Prefers 1-hop paths with high source-to-target row ratio for strong signals.
    Returns: (target_table_id, source_table_id, join_path_as_table_ids)
    """
    # Target table: highest trophic level
    sorted_nodes = sorted(trophic_lvls.items(), key=lambda x: x[1], reverse=True)
    target_t = sorted_nodes[0][0]

    # In-neighbors of target (tables that have edges pointing to target)
    in_neighbors_t = list(G.predecessors(target_t))

    # Prefer 1-hop with best source/target ratio (more source rows = stronger signal)
    best_1hop = None
    best_ratio = 0.0
    for source in in_neighbors_t:
        if source != target_t:
            ratio = num_rows.get(source, 1000) / max(num_rows.get(target_t, 1000), 1)
            if ratio > best_ratio:
                best_ratio = ratio
                best_1hop = source

    if best_1hop is not None and best_ratio >= 1.0:
        return target_t, best_1hop, [best_1hop, target_t]

    # 2-hop: find S with an edge to some intermediate that edges into target
    for intermediate in in_neighbors_t:
        in_neighbors_inter = list(G.predecessors(intermediate))
        for source in in_neighbors_inter:
            if source != target_t and source != intermediate:
                return target_t, source, [source, intermediate, target_t]

    # 1-hop fallback
    if best_1hop is not None:
        return target_t, best_1hop, [best_1hop, target_t]

    # Last resort: any node not equal to target
    for n in range(N_NODES):
        if n != target_t:
            return target_t, n, [n, target_t]

    raise RuntimeError("Cannot find any join path")


def plant_signal(tables_data: dict, num_rows: dict, G: nx.DiGraph,
                 trophic_lvls: dict, db_seed: int,
                 signal_strength: float = 2.5) -> dict:
    """Plant a cross-table predictive signal.

    Strategy: modify source table's feat_0 to create a bimodal distribution
    that correlates with target table labels via FK joins. The signal is
    planted by:
    1. Computing the FK join mapping (source → target)
    2. Assigning preliminary labels to target rows
    3. Shifting source feat_0 values based on their target's label
    4. Re-computing labels from the shifted aggregates

    Returns metadata about the planted signal.
    """
    rng = np.random.default_rng(db_seed + 1000)

    target_t, source_t, join_path = find_join_path(G, trophic_lvls, num_rows)
    target_name = f"table_{target_t}"
    source_name = f"table_{source_t}"

    logger.info(f"  Signal: source={source_name} → target={target_name}, "
                f"path={[f'table_{x}' for x in join_path]}")

    target_records = tables_data[target_name]
    source_records = tables_data[source_name]
    n_target = len(target_records)
    n_source = len(source_records)

    # ── Build FK join mapping: target_id → list of source row indices ──
    target_to_source_indices = defaultdict(list)

    if len(join_path) == 2:
        # 1-hop: source has fk_<target>
        fk_col = f"fk_{target_t}"
        if fk_col in source_records[0]:
            for idx, src_rec in enumerate(source_records):
                t_id = src_rec[fk_col]
                target_to_source_indices[t_id].append(idx)
        else:
            # Reverse: target has fk_<source>
            fk_col_rev = f"fk_{source_t}"
            if fk_col_rev in target_records[0]:
                for t_rec in target_records:
                    s_id = t_rec[fk_col_rev]
                    if s_id < n_source:
                        target_to_source_indices[t_rec["id"]].append(s_id)

    elif len(join_path) == 3:
        # 2-hop: source → intermediate → target
        intermediate_t = join_path[1]
        intermediate_name = f"table_{intermediate_t}"
        intermediate_records = tables_data[intermediate_name]

        fk_col_inter = f"fk_{target_t}"
        fk_col_source = f"fk_{intermediate_t}"

        # Build intermediate → target mapping
        inter_to_target = {}
        if fk_col_inter in intermediate_records[0]:
            for rec in intermediate_records:
                inter_to_target[rec["id"]] = rec[fk_col_inter]

        # Build source → target mapping (via intermediate)
        if fk_col_source in source_records[0]:
            for idx, src_rec in enumerate(source_records):
                inter_id = src_rec[fk_col_source]
                if inter_id in inter_to_target:
                    t_id = inter_to_target[inter_id]
                    target_to_source_indices[t_id].append(idx)

    # Check coverage: how many target rows have at least one source row
    coverage = sum(1 for i in range(n_target) if i in target_to_source_indices)
    logger.info(f"  FK coverage: {coverage}/{n_target} target rows have source rows, "
                f"avg={np.mean([len(v) for v in target_to_source_indices.values()]):.1f} source/target")

    # ── Plant the signal by modifying source feat_0 ──
    # First, assign preliminary labels to target rows (random balanced)
    prelim_labels = rng.integers(0, 2, size=n_target)

    # Shift source feat_0 based on which target they map to
    source_feat0 = np.array([r["feat_0"] for r in source_records])

    # For source rows mapping to label=1 targets, shift feat_0 up by signal_strength
    # For source rows mapping to label=0 targets, shift feat_0 down
    for t_id in range(n_target):
        if t_id in target_to_source_indices:
            src_indices = target_to_source_indices[t_id]
            shift = signal_strength if prelim_labels[t_id] == 1 else -signal_strength
            for si in src_indices:
                source_feat0[si] += shift

    # Update source records with modified feat_0
    for idx in range(n_source):
        source_records[idx]["feat_0"] = round(float(source_feat0[idx]), 6)

    # ── Re-compute aggregated signal from modified source data ──
    agg_signals = np.zeros(n_target)
    for i in range(n_target):
        if i in target_to_source_indices:
            src_idx = target_to_source_indices[i]
            agg_signals[i] = np.mean(source_feat0[src_idx])
        else:
            agg_signals[i] = rng.standard_normal() * 0.1  # Small random for uncovered

    # Set threshold and compute labels
    threshold = np.median(agg_signals)
    labels = (agg_signals > threshold).astype(int)

    # Add 10% label noise
    noise_mask = rng.random(n_target) < 0.10
    labels[noise_mask] = 1 - labels[noise_mask]

    # Add confounding feature (weakly correlated with label)
    # Strength 0.35 gives ~58-63% single-table accuracy with ~1500 rows
    feat_confound = labels * 0.35 + rng.standard_normal(n_target)

    # Add label and confounding feature to target records
    for i in range(n_target):
        target_records[i]["label"] = int(labels[i])
        target_records[i]["feat_confound"] = round(float(feat_confound[i]), 6)

    # Verify signal quality with logistic regression
    signal_info = verify_signal_quality(
        tables_data, target_name, source_name, join_path, n_target
    )

    return {
        "target_table": target_name,
        "target_column": "label",
        "signal_source_table": source_name,
        "signal_join_path": [f"table_{x}" for x in join_path],
        "signal_description": (
            f"label = 1 iff mean({source_name}.feat_0) over FK-joined rows > median, "
            f"with 10% noise"
        ),
        **signal_info
    }


def verify_signal_quality(tables_data: dict, target_name: str,
                          source_name: str, join_path: list[int],
                          n_target: int) -> dict:
    """Verify single-table vs cross-table prediction accuracy."""
    target_records = tables_data[target_name]

    # Single-table features
    X_single = np.array([
        [r["feat_0"], r["feat_1"], r["feat_2"], r["feat_3"], r["feat_4"],
         r["feat_5"], r["feat_6"], r.get("feat_confound", 0.0)]
        for r in target_records
    ])
    y = np.array([r["label"] for r in target_records])

    # Single-table accuracy
    try:
        clf_single = LogisticRegression(max_iter=1000, random_state=42)
        single_scores = cross_val_score(clf_single, X_single, y, cv=5, scoring="accuracy")
        single_acc = float(np.mean(single_scores))
    except Exception:
        single_acc = 0.5

    # Cross-table features: add aggregated source features
    source_records = tables_data[source_name]

    # Build FK join to get source features for each target row
    target_t = int(target_name.split("_")[1])
    source_t = int(source_name.split("_")[1])

    cross_features = np.zeros((n_target, 5))  # 5 source features aggregated

    if len(join_path) == 3:
        intermediate_t = join_path[1]
        intermediate_name = f"table_{intermediate_t}"
        intermediate_records = tables_data[intermediate_name]

        fk_col_inter = f"fk_{target_t}"
        inter_to_target = {}
        for rec in intermediate_records:
            if fk_col_inter in rec:
                inter_to_target[rec["id"]] = rec[fk_col_inter]

        fk_col_source = f"fk_{intermediate_t}"
        target_to_source = defaultdict(list)
        for src_rec in source_records:
            if fk_col_source in src_rec:
                inter_id = src_rec[fk_col_source]
                if inter_id in inter_to_target:
                    t_id = inter_to_target[inter_id]
                    target_to_source[t_id].append(src_rec)
    elif len(join_path) == 2:
        fk_col = f"fk_{target_t}"
        target_to_source = defaultdict(list)
        for src_rec in source_records:
            if fk_col in src_rec:
                t_id = src_rec[fk_col]
                target_to_source[t_id].append(src_rec)

        if not target_to_source:
            fk_col_rev = f"fk_{source_t}"
            for t_rec in target_records:
                if fk_col_rev in t_rec:
                    s_id = t_rec[fk_col_rev]
                    if s_id < len(source_records):
                        target_to_source[t_rec["id"]].append(source_records[s_id])
    else:
        target_to_source = defaultdict(list)

    for i in range(n_target):
        matching = target_to_source.get(i, [])
        if matching:
            for f_idx in range(5):
                feat_key = f"feat_{f_idx}"
                vals = [r[feat_key] for r in matching if feat_key in r]
                if vals:
                    cross_features[i, f_idx] = np.mean(vals)

    X_cross = np.hstack([X_single, cross_features])

    try:
        clf_cross = LogisticRegression(max_iter=1000, random_state=42)
        cross_scores = cross_val_score(clf_cross, X_cross, y, cv=5, scoring="accuracy")
        cross_acc = float(np.mean(cross_scores))
    except Exception:
        cross_acc = single_acc

    logger.info(f"  Accuracy: single-table={single_acc:.3f}, cross-table={cross_acc:.3f}, "
                f"gap={cross_acc - single_acc:.3f}")

    return {
        "single_table_accuracy": round(single_acc, 4),
        "cross_table_accuracy": round(cross_acc, 4),
        "accuracy_gap": round(cross_acc - single_acc, 4),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 6: Generate a single database instance (for parallel execution)
# ═══════════════════════════════════════════════════════════════════════════════

def generate_one_database(target_q: float, seed: int, q_bucket: int) -> dict:
    """Generate a complete database instance."""
    logger.info(f"Generating database: target_q={target_q:.4f}, seed={seed}, bucket={q_bucket}")

    try:
        # Generate schema graph
        G, actual_q, trophic_lvls = simulated_annealing_graph(target_q, seed)

        # Generate table data
        tables_data, num_rows = generate_table_data(G, seed)

        # Plant signal
        signal_info = plant_signal(tables_data, num_rows, G, trophic_lvls, seed)

        # Build schema metadata
        edges_list = [[int(u), int(v)] for u, v in G.edges()]
        tl_dict = {f"table_{k}": round(float(v), 4) for k, v in trophic_lvls.items()}

        tables_schema = {}
        for t in range(N_NODES):
            tname = f"table_{t}"
            cols = list(tables_data[tname][0].keys())
            tables_schema[tname] = {
                "num_rows": int(num_rows[t]),
                "columns": cols,
            }

        example = {
            "input": {
                "schema": {
                    "num_tables": N_NODES,
                    "num_edges": len(edges_list),
                    "tables": tables_schema,
                    "edges": edges_list,
                    "trophic_levels": tl_dict,
                    "computed_q": round(float(actual_q), 4),
                },
                "target_table": signal_info["target_table"],
                "target_column": signal_info["target_column"],
                "signal_source_table": signal_info["signal_source_table"],
                "signal_join_path": signal_info["signal_join_path"],
                "signal_description": signal_info["signal_description"],
                "tables_data": tables_data,
            },
            "output": {
                "computed_q": round(float(actual_q), 4),
                "target_q": round(float(target_q), 4),
                "q_error": round(float(abs(actual_q - target_q)), 4),
                "single_table_accuracy": signal_info["single_table_accuracy"],
                "cross_table_accuracy": signal_info["cross_table_accuracy"],
                "accuracy_gap": signal_info["accuracy_gap"],
            },
            "metadata_fold": f"q_{target_q:.2f}_seed_{seed}",
            "metadata_target_q": round(target_q, 4),
            "metadata_seed": seed,
            "metadata_q_bucket": q_bucket,
        }

        logger.info(f"Database complete: q={actual_q:.4f} (target={target_q:.4f}), "
                     f"single_acc={signal_info['single_table_accuracy']:.3f}, "
                     f"cross_acc={signal_info['cross_table_accuracy']:.3f}")

        return example

    except Exception as e:
        logger.exception(f"Failed to generate database (target_q={target_q:.4f}, seed={seed})")
        raise


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 7: Assemble output files
# ═══════════════════════════════════════════════════════════════════════════════

def truncate_tables(example: dict, max_rows: int) -> dict:
    """Create a copy of an example with tables truncated to max_rows."""
    import copy
    ex = copy.deepcopy(example)
    for tname in ex["input"]["tables_data"]:
        ex["input"]["tables_data"][tname] = ex["input"]["tables_data"][tname][:max_rows]
        ex["input"]["schema"]["tables"][tname]["num_rows"] = min(
            ex["input"]["schema"]["tables"][tname]["num_rows"], max_rows
        )
    return ex


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def save_json(data: list, filepath: Path, description: str) -> None:
    """Save data as JSON, wrapping in the expected schema format."""
    output = {
        "datasets": [{
            "dataset": "synthetic_relational_trophic_coherence",
            "examples": []
        }]
    }

    for ex in data:
        # Convert input/output to JSON strings for schema compliance
        example_record = {
            "input": json.dumps(ex["input"], cls=NumpyEncoder),
            "output": json.dumps(ex["output"], cls=NumpyEncoder),
        }
        # Add metadata fields
        for key in ex:
            if key.startswith("metadata_"):
                val = ex[key]
                if isinstance(val, (np.integer,)):
                    val = int(val)
                elif isinstance(val, (np.floating,)):
                    val = float(val)
                example_record[key] = val
        output["datasets"][0]["examples"].append(example_record)

    filepath.write_text(json.dumps(output, indent=None, separators=(",", ":"), cls=NumpyEncoder))
    size_mb = filepath.stat().st_size / (1024 * 1024)
    logger.info(f"Saved {description}: {filepath} ({size_mb:.1f} MB, {len(data)} examples)")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

@logger.catch
def main():
    start_time = time.time()

    # Step 1: Calibrate q range
    target_qs, q_min, q_max = calibrate_q_range()

    calibration_time = time.time() - start_time
    logger.info(f"Calibration took {calibration_time:.1f}s")

    # Step 2-5: Generate all 18 database instances
    all_examples = []
    tasks = []
    for q_idx, target_q in enumerate(target_qs):
        for seed_idx in range(SEEDS_PER_Q):
            seed = q_idx * 100 + seed_idx + 1
            tasks.append((target_q, seed, q_idx))

    logger.info(f"Generating {len(tasks)} database instances...")

    # Generate sequentially to manage memory (each DB uses significant RAM)
    for target_q, seed, q_bucket in tasks:
        example = generate_one_database(target_q, seed, q_bucket)
        all_examples.append(example)
        gc.collect()

    gen_time = time.time() - start_time - calibration_time
    logger.info(f"Generation took {gen_time:.1f}s total")

    # Step 6: Assemble output files
    logger.info("Assembling output files...")

    # Full output
    save_json(all_examples, OUTPUT_DIR / "data_out.json", "full dataset")

    # Mini: 1 seed per q level (6 databases), tables truncated to 200 rows
    mini_examples = []
    for q_idx in range(N_Q_LEVELS):
        # Take first seed for each q level
        for ex in all_examples:
            if ex["metadata_q_bucket"] == q_idx and ex["metadata_seed"] == q_idx * 100 + 1:
                mini_examples.append(truncate_tables(ex, 200))
                break
    save_json(mini_examples, OUTPUT_DIR / "data_out_mini.json", "mini dataset")

    # Preview: 2 databases (lowest and highest q), tables truncated to 50 rows
    preview_examples = []
    # Lowest q (bucket 0, first seed)
    for ex in all_examples:
        if ex["metadata_q_bucket"] == 0 and ex["metadata_seed"] == 1:
            preview_examples.append(truncate_tables(ex, 50))
            break
    # Highest q (bucket 5, first seed)
    for ex in all_examples:
        if ex["metadata_q_bucket"] == N_Q_LEVELS - 1:
            seed_val = (N_Q_LEVELS - 1) * 100 + 1
            if ex["metadata_seed"] == seed_val:
                preview_examples.append(truncate_tables(ex, 50))
                break
    save_json(preview_examples, OUTPUT_DIR / "data_out_preview.json", "preview dataset")

    total_time = time.time() - start_time
    logger.info(f"Total time: {total_time:.1f}s")

    # Summary statistics
    logger.info("=== SUMMARY ===")
    for ex in all_examples:
        logger.info(
            f"  q_bucket={ex['metadata_q_bucket']}, "
            f"seed={ex['metadata_seed']}, "
            f"target_q={ex['metadata_target_q']:.4f}, "
            f"actual_q={ex['output']['computed_q']:.4f}, "
            f"error={ex['output']['q_error']:.4f}, "
            f"single={ex['output']['single_table_accuracy']:.3f}, "
            f"cross={ex['output']['cross_table_accuracy']:.3f}, "
            f"gap={ex['output']['accuracy_gap']:.3f}"
        )


if __name__ == "__main__":
    main()
