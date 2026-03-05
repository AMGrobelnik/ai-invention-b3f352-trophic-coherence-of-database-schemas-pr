#!/usr/bin/env python3
"""Generate 30 synthetic relational databases with controlled trophic incoherence.

6 target q-levels x 5 seeds each.
Each database: 8 tables, 11 directed FK edges, planted binary classification signal.

NOTE: With 8 nodes and 11 edges, there is a physical gap in achievable q values:
the minimum nonzero q is ~0.21. Levels adapted to: 0.0, 0.2, 0.25, 0.3, 0.4, 0.5.
"""

import json
import math
import os
import resource
import sys
import gc
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import networkx as nx
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from loguru import logger

# ── Logging ──────────────────────────────────────────────────────────────────
logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")

WS = Path("/workspace/runs/run__20260304_021914/3_invention_loop/iter_2/gen_art/data_id3_it2__opus")
log_dir = WS / "logs"
log_dir.mkdir(exist_ok=True)
logger.add(str(log_dir / "run.log"), rotation="30 MB", level="DEBUG")

# ── Hardware detection ───────────────────────────────────────────────────────
def _detect_cpus() -> int:
    try:
        parts = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if parts[0] != "max":
            return math.ceil(int(parts[0]) / int(parts[1]))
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
TOTAL_RAM_GB = _container_ram_gb() or 29.0
RAM_BUDGET = int(TOTAL_RAM_GB * 0.7 * 1e9)
resource.setrlimit(resource.RLIMIT_AS, (RAM_BUDGET * 3, RAM_BUDGET * 3))
resource.setrlimit(resource.RLIMIT_CPU, (3600, 3600))

logger.info(f"Hardware: {NUM_CPUS} CPUs, {TOTAL_RAM_GB:.1f} GB RAM, budget={RAM_BUDGET/1e9:.1f} GB")

# ── Constants ────────────────────────────────────────────────────────────────
NUM_NODES = 8
NUM_EDGES = 11
# Adapted from [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]: min nonzero q ≈ 0.21 with 8 nodes/11 edges
TARGET_Q_LEVELS = [0.0, 0.2, 0.25, 0.3, 0.4, 0.5]
SEEDS_PER_LEVEL = 5
Q_TIGHT_TOL = 0.02
Q_LOOSE_TOL = 0.05
CAT_0_VALS = ["A", "B", "C", "D", "E"]
CAT_1_VALS = ["X", "Y", "Z", "W", "V", "U", "T", "S", "R", "Q"]


# ── Schema Graph Generation ─────────────────────────────────────────────────

def _graph_is_valid(G: nx.DiGraph, check_edges: bool = True) -> bool:
    """Check graph has correct size, a basal node, and all nodes reachable."""
    if G.number_of_nodes() != NUM_NODES:
        return False
    if check_edges and G.number_of_edges() != NUM_EDGES:
        return False
    basal = [n for n in G.nodes() if G.in_degree(n) == 0]
    if not basal:
        return False
    reachable = set()
    for b in basal:
        reachable |= nx.descendants(G, b) | {b}
    return reachable == set(G.nodes())


def _compute_q(G: nx.DiGraph) -> float | None:
    """Compute trophic incoherence parameter; return None on failure."""
    try:
        return nx.trophic_incoherence_parameter(G, weight=None, cannibalism=False)
    except Exception:
        return None


def _build_q0_graph(level_partition: list[list[int]]) -> nx.DiGraph | None:
    """Build a q=0 graph from a level partition, selecting 11 edges randomly.

    level_partition: list of lists, where level_partition[k] = nodes at level k.
    All edges go from level k to level k+1.
    """
    n_levels = len(level_partition)
    all_nodes = set()
    for lev_nodes in level_partition:
        all_nodes |= set(lev_nodes)
    if len(all_nodes) != NUM_NODES:
        return None

    # Enumerate all valid edges (level k -> level k+1)
    possible_edges = []
    for k in range(n_levels - 1):
        for u in level_partition[k]:
            for v in level_partition[k + 1]:
                possible_edges.append((u, v))

    if len(possible_edges) < NUM_EDGES:
        return None

    return possible_edges, level_partition


def generate_q0_schema(seed: int) -> tuple[nx.DiGraph, float, int]:
    """Generate a q=0 schema: all edges span exactly 1 trophic level."""
    rng = np.random.RandomState(seed * 1000 + 42)

    # Predefined level partitions that allow >= 11 edges
    partitions = [
        [[0], [1, 2], [3, 4], [5, 6, 7]],       # 2*2 + 2*2 + 2*3 = 14 possible
        [[0], [1, 2, 3], [4, 5], [6, 7]],        # 3 + 3*2 + 2*2 = 13
        [[0, 1], [2, 3], [4, 5], [6, 7]],        # 2*2 + 2*2 + 2*2 = 12
        [[0], [1, 2], [3, 4, 5], [6, 7]],        # 2 + 2*3 + 3*2 = 14
        [[0], [1, 2, 3], [4, 5, 6], [7]],        # 3 + 3*3 + 3 = 15
    ]

    # Select partition for this seed (cycle through if needed)
    partition = partitions[seed % len(partitions)]

    # Shuffle nodes within levels for variety (except keep a consistent basal)
    # For different seeds, permute the non-basal nodes
    non_basal = list(range(1, NUM_NODES))
    rng.shuffle(non_basal)

    # Rebuild partition with shuffled nodes
    new_partition = []
    idx = 0
    for lev_nodes in partition:
        new_lev = []
        for _ in lev_nodes:
            if idx == 0 and lev_nodes == partition[0] and 0 in lev_nodes:
                # Keep node 0 in its level
                new_lev.append(0 if len(new_lev) == 0 else non_basal[idx - 1])
            else:
                new_lev.append(non_basal[idx - 1] if idx > 0 else 0)
            idx += 1
        new_partition.append(new_lev)

    # Simpler approach: just use the base partition and randomize edge selection
    partition_to_use = partitions[seed % len(partitions)]

    # Enumerate possible edges
    possible_edges = []
    n_levels = len(partition_to_use)
    for k in range(n_levels - 1):
        for u in partition_to_use[k]:
            for v in partition_to_use[k + 1]:
                possible_edges.append((u, v))

    for attempt in range(200):
        rng.shuffle(possible_edges)
        G = nx.DiGraph()
        G.add_nodes_from(range(NUM_NODES))

        # First ensure each node at level k+1 has at least 1 incoming edge from level k
        required_edges = []
        for k in range(1, n_levels):
            for node in partition_to_use[k]:
                candidates = [(u, node) for u in partition_to_use[k - 1]]
                chosen = candidates[rng.randint(len(candidates))]
                if chosen not in required_edges:
                    required_edges.append(chosen)

        if len(required_edges) > NUM_EDGES:
            continue

        G.add_edges_from(required_edges)

        # Fill remaining edges
        remaining = [e for e in possible_edges if e not in set(required_edges)]
        rng.shuffle(remaining)
        for e in remaining:
            if G.number_of_edges() >= NUM_EDGES:
                break
            if not G.has_edge(*e):
                G.add_edge(*e)

        if G.number_of_edges() != NUM_EDGES:
            continue

        if _graph_is_valid(G):
            q = _compute_q(G)
            if q is not None and q < 0.001:
                return G, q, attempt

    raise RuntimeError(f"Failed to generate q=0 schema with seed={seed}")


def generate_q_positive_schema(target_q: float, seed: int) -> tuple[nx.DiGraph, float, int]:
    """Generate schema with target q > 0 via annealing from a q=0 base graph."""
    rng = np.random.RandomState(seed * 1000 + int(target_q * 1000))

    best_G = None
    best_q_error = float("inf")
    best_steps = 0

    # Fixed base level partition
    base_partitions = [
        [[0], [1, 2], [3, 4], [5, 6, 7]],
        [[0], [1, 2, 3], [4, 5], [6, 7]],
        [[0, 1], [2, 3], [4, 5], [6, 7]],
        [[0], [1, 2], [3, 4, 5], [6, 7]],
        [[0], [1, 2, 3], [4, 5, 6], [7]],
    ]

    for retry in range(15):
        # Start from a q=0 base graph
        partition = base_partitions[retry % len(base_partitions)]
        n_levels = len(partition)

        # Build possible edges for q=0
        possible_edges_q0 = []
        for k in range(n_levels - 1):
            for u in partition[k]:
                for v in partition[k + 1]:
                    possible_edges_q0.append((u, v))

        if len(possible_edges_q0) < NUM_EDGES:
            continue

        # Build a valid q=0 graph
        rng_local = np.random.RandomState(seed * 10000 + retry * 100 + int(target_q * 1000))
        G = nx.DiGraph()
        G.add_nodes_from(range(NUM_NODES))

        # Ensure connectivity: each non-basal node needs at least 1 incoming edge
        required = []
        for k in range(1, n_levels):
            for node in partition[k]:
                candidates = [(u, node) for u in partition[k - 1]]
                chosen = candidates[rng_local.randint(len(candidates))]
                if chosen not in required:
                    required.append(chosen)

        if len(required) > NUM_EDGES:
            continue

        G.add_edges_from(required)
        rem = [e for e in possible_edges_q0 if e not in set(required)]
        rng_local.shuffle(rem)
        for e in rem:
            if G.number_of_edges() >= NUM_EDGES:
                break
            if not G.has_edge(*e):
                G.add_edge(*e)

        if G.number_of_edges() != NUM_EDGES or not _graph_is_valid(G):
            continue

        current_q = _compute_q(G)
        if current_q is None:
            continue

        # Simulated annealing: rewire edges to approach target_q
        temperature = 2.0
        cooling = 0.9997
        max_iter = 20000

        for step in range(max_iter):
            edges_list = list(G.edges())
            edge_idx = rng_local.randint(len(edges_list))
            old_edge = edges_list[edge_idx]

            G.remove_edge(*old_edge)

            # Generate candidate new edge
            for _ in range(10):
                new_u = rng_local.randint(0, NUM_NODES)
                new_v = rng_local.randint(0, NUM_NODES)
                if new_u != new_v and not G.has_edge(new_u, new_v):
                    break
            else:
                G.add_edge(*old_edge)
                temperature *= cooling
                continue

            G.add_edge(new_u, new_v)

            if not _graph_is_valid(G):
                G.remove_edge(new_u, new_v)
                G.add_edge(*old_edge)
                temperature *= cooling
                continue

            new_q = _compute_q(G)
            if new_q is None or new_q > 2.0:  # reject extreme q
                G.remove_edge(new_u, new_v)
                G.add_edge(*old_edge)
                temperature *= cooling
                continue

            delta = abs(new_q - target_q) - abs(current_q - target_q)

            if delta < 0 or rng_local.random() < math.exp(-delta / max(temperature, 1e-10)):
                current_q = new_q
                # Track best
                if abs(current_q - target_q) < best_q_error:
                    best_G = G.copy()
                    best_q_error = abs(current_q - target_q)
                    best_steps = step
            else:
                G.remove_edge(new_u, new_v)
                G.add_edge(*old_edge)

            temperature *= cooling

            if best_q_error < 0.005:
                break

        # End of this retry
        q_err = abs(current_q - target_q)
        if q_err < best_q_error:
            best_G = G.copy()
            best_q_error = q_err
            best_steps = step

        if best_q_error < Q_TIGHT_TOL:
            break

    if best_G is None:
        raise RuntimeError(f"Failed to generate schema: target_q={target_q}, seed={seed}")

    final_q = _compute_q(best_G)
    logger.debug(
        f"q_positive: target={target_q}, achieved={final_q:.4f}, "
        f"error={best_q_error:.4f}, retries_used={retry+1}"
    )

    if final_q is None or abs(final_q - target_q) > Q_LOOSE_TOL:
        raise RuntimeError(
            f"q convergence failed: target={target_q}, achieved={final_q}, "
            f"error={abs(final_q - target_q) if final_q else 'None'}"
        )

    return best_G, final_q, best_steps


def generate_schema(target_q: float, seed: int) -> tuple[nx.DiGraph, float, int]:
    """Generate schema graph with controlled trophic incoherence."""
    if target_q == 0.0:
        return generate_q0_schema(seed)
    else:
        return generate_q_positive_schema(target_q, seed)


# ── Table Data Generation ───────────────────────────────────────────────────

def compute_row_counts(G: nx.DiGraph) -> dict[int, int]:
    """Compute row count per table based on trophic levels."""
    levels = nx.trophic_levels(G, weight=None)
    row_counts = {}
    for node, level in levels.items():
        rows = min(3600, 1000 + int(600 * (level - 1)))
        row_counts[node] = max(rows, 1000)
    return row_counts


def find_target_node(G: nx.DiGraph) -> int:
    """Find the node with highest in-degree (root entity table)."""
    in_degrees = dict(G.in_degree())
    target = max(in_degrees, key=lambda n: (in_degrees[n], -n))
    if in_degrees[target] < 2:
        candidates = [n for n, d in in_degrees.items() if d >= 2]
        if candidates:
            target = max(candidates, key=lambda n: (in_degrees[n], -n))
    return target


def _aggregate_feat_vectorized(fk_vals: np.ndarray, feat_vals: np.ndarray, n_target: int):
    """Vectorized FK aggregation: mean of feat_vals grouped by fk_vals."""
    agg = np.zeros(n_target)
    counts = np.zeros(n_target)
    # Use np.add.at for fast aggregation
    np.add.at(agg, fk_vals, feat_vals)
    np.add.at(counts, fk_vals, 1)
    mask = counts > 0
    agg[mask] /= counts[mask]
    return agg, counts


def generate_table_data(
    G: nx.DiGraph,
    row_counts: dict[int, int],
    target_node: int,
    rng: np.random.RandomState,
) -> tuple[dict[int, dict], float, float, float, float]:
    """Generate table data with planted cross-table signal."""
    tables = {}

    # Generate base features for all tables
    for node in range(NUM_NODES):
        n_rows = row_counts[node]
        data = {
            f"pk_{node}": list(range(n_rows)),
            "feat_0": rng.normal(0, 1, n_rows).tolist(),
            "feat_1": rng.normal(0, 1, n_rows).tolist(),
            "feat_2": rng.normal(0, 1, n_rows).tolist(),
            "feat_3": rng.normal(0, 1, n_rows).tolist(),
            "feat_4": rng.normal(0, 1, n_rows).tolist(),
            "cat_0": rng.choice(CAT_0_VALS, n_rows).tolist(),
            "cat_1": rng.choice(CAT_1_VALS, n_rows).tolist(),
        }

        # Add FK columns
        for u, v in G.edges():
            if u == node:
                data[f"fk_t{v}"] = rng.randint(0, row_counts[v], n_rows).tolist()

        tables[node] = data

    # Referencing tables (tables that have FK to target)
    referencing_tables = [u for u, v in G.edges() if v == target_node]

    if len(referencing_tables) == 0:
        logger.warning(f"Target node {target_node} has no referencing tables!")
        n_target = row_counts[target_node]
        scores = np.array(tables[target_node]["feat_0"]) * 0.5
        scores += rng.normal(0, 0.5, n_target)
        median_score = np.median(scores)
        labels = (scores > median_score).astype(int).tolist()
        tables[target_node]["label"] = labels
        balance = sum(labels) / len(labels)
        return tables, 0.55, 0.55, 0.5, balance

    # Binary search on sigma for calibration
    n_target = row_counts[target_node]
    sigma_low, sigma_high = 0.05, 5.0
    best_sigma = 0.5
    best_cross_acc = 0.5
    best_single_acc = 0.5
    best_labels = None
    best_balance = 0.5

    # Pre-compute cross-table aggregations (these don't change with sigma)
    cross_signals = np.zeros(n_target)
    cross_counts = np.zeros(n_target)

    for ref_table in referencing_tables:
        fk_col = f"fk_t{target_node}"
        fk_vals = np.array(tables[ref_table][fk_col])
        feat_vals = np.array(tables[ref_table]["feat_0"])
        agg, cnt = _aggregate_feat_vectorized(fk_vals, feat_vals, n_target)
        cross_signals += agg * (cnt > 0)
        cross_counts += (cnt > 0).astype(float)

    valid_mask = cross_counts > 0
    cross_signals[valid_mask] /= cross_counts[valid_mask]

    # Single-table features matrix
    X_single = np.column_stack([
        tables[target_node]["feat_0"],
        tables[target_node]["feat_1"],
        tables[target_node]["feat_2"],
        tables[target_node]["feat_3"],
        tables[target_node]["feat_4"],
    ])

    # Cross-table features matrix
    X_cross = X_single.copy()
    for ref_table in referencing_tables:
        fk_col = f"fk_t{target_node}"
        fk_vals = np.array(tables[ref_table][fk_col])
        feat_vals = np.array(tables[ref_table]["feat_0"])
        agg, cnt = _aggregate_feat_vectorized(fk_vals, feat_vals, n_target)
        X_cross = np.column_stack([X_cross, agg, cnt])

    single_signal = 0.3 * np.array(tables[target_node]["feat_0"])

    for cal_round in range(10):
        sigma = (sigma_low + sigma_high) / 2.0

        scores = single_signal + 1.5 * cross_signals + rng.normal(0, sigma, n_target)
        median_score = np.median(scores)
        labels = (scores > median_score).astype(int)
        balance = labels.mean()

        try:
            clf_single = LogisticRegression(max_iter=500, random_state=42)
            single_acc = cross_val_score(clf_single, X_single, labels, cv=3, scoring="accuracy").mean()
        except Exception:
            single_acc = 0.50

        try:
            clf_cross = LogisticRegression(max_iter=500, random_state=42)
            cross_acc = cross_val_score(clf_cross, X_cross, labels, cv=3, scoring="accuracy").mean()
        except Exception:
            cross_acc = 0.50

        logger.debug(
            f"  Cal {cal_round}: sigma={sigma:.3f}, single={single_acc:.3f}, "
            f"cross={cross_acc:.3f}, bal={balance:.3f}"
        )

        if 0.78 <= cross_acc <= 0.82:
            best_sigma = sigma
            best_cross_acc = cross_acc
            best_single_acc = single_acc
            best_labels = labels
            best_balance = balance
            break
        elif cross_acc > 0.82:
            sigma_low = sigma
        else:
            sigma_high = sigma

        if abs(cross_acc - 0.80) < abs(best_cross_acc - 0.80) or best_labels is None:
            best_sigma = sigma
            best_cross_acc = cross_acc
            best_single_acc = single_acc
            best_labels = labels
            best_balance = balance

    tables[target_node]["label"] = best_labels.tolist()
    return tables, best_single_acc, best_cross_acc, best_sigma, best_balance


# ── Single Database Generation ───────────────────────────────────────────────

def generate_single_db(target_q: float, seed: int) -> dict:
    """Generate a single synthetic relational database."""
    # Format q with enough precision: 0.0, 0.2, 0.25, 0.3, 0.4, 0.5
    q_str = f"{target_q:.2f}".rstrip("0").rstrip(".")
    db_id = f"q{q_str}_seed{seed}"
    logger.info(f"Generating {db_id}...")

    # Step 1: Generate schema graph
    G, achieved_q, conv_steps = generate_schema(target_q, seed)
    q_error = abs(achieved_q - target_q)
    logger.info(f"  {db_id}: achieved_q={achieved_q:.4f}, error={q_error:.4f}, steps={conv_steps}")

    # Step 2: Compute trophic levels and row counts
    trophic_levels = nx.trophic_levels(G, weight=None)
    row_counts = compute_row_counts(G)
    target_node = find_target_node(G)
    target_in_degree = G.in_degree(target_node)

    logger.info(
        f"  {db_id}: target_node={target_node}, in_deg={target_in_degree}, "
        f"trophic_levels={[round(trophic_levels[i], 2) for i in range(NUM_NODES)]}"
    )

    # Step 3: Generate table data with planted signal
    rng = np.random.RandomState(seed * 10000 + int(target_q * 100))
    tables_raw, single_acc, cross_acc, sigma, balance = generate_table_data(
        G, row_counts, target_node, rng
    )

    logger.info(
        f"  {db_id}: single_acc={single_acc:.3f}, cross_acc={cross_acc:.3f}, "
        f"sigma={sigma:.3f}, balance={balance:.3f}"
    )

    # Step 4: Convert to output format
    edges = [[int(u), int(v)] for u, v in G.edges()]
    edge_labels = [f"t{u}_fk_t{v}" for u, v in G.edges()]

    # Build table data as list of dicts (rows), rounding floats to 3 decimals
    tables_output = {}
    for node in range(NUM_NODES):
        data = tables_raw[node]
        n_rows = row_counts[node]
        rows = []
        col_names = list(data.keys())
        for i in range(n_rows):
            row = {}
            for col in col_names:
                val = data[col][i]
                if isinstance(val, (float, np.floating)):
                    row[col] = round(float(val), 3)
                elif isinstance(val, (np.integer,)):
                    row[col] = int(val)
                else:
                    row[col] = val
            rows.append(row)
        tables_output[f"table_{node}"] = rows

    # Build FK definitions
    fkey_defs = {}
    for node in range(NUM_NODES):
        node_fks = {}
        for u, v in G.edges():
            if u == node:
                node_fks[f"fk_t{v}"] = f"table_{v}"
        if node_fks:
            fkey_defs[f"table_{node}"] = node_fks

    result = {
        "input": {
            "schema": {
                "num_tables": NUM_NODES,
                "edges": edges,
                "edge_labels": edge_labels,
                "table_names": [f"table_{i}" for i in range(NUM_NODES)],
                "pkey_cols": {f"table_{i}": f"pk_{i}" for i in range(NUM_NODES)},
                "fkey_definitions": fkey_defs,
                "trophic_levels": {f"table_{i}": round(float(trophic_levels[i]), 4) for i in range(NUM_NODES)},
            },
            "tables": tables_output,
        },
        "output": {
            "target_table": f"table_{target_node}",
            "label_column": "label",
            "task_type": "binary_classification",
        },
        "metadata_fold": "full",
        "metadata": {
            "target_q": target_q,
            "achieved_q": round(float(achieved_q), 4),
            "seed": seed,
            "db_id": db_id,
            "num_tables": NUM_NODES,
            "num_edges": NUM_EDGES,
            "num_basal_nodes": sum(1 for n in G.nodes() if G.in_degree(n) == 0),
            "target_node": target_node,
            "target_node_in_degree": target_in_degree,
            "trophic_levels": [round(float(trophic_levels[i]), 4) for i in range(NUM_NODES)],
            "oracle_single_table_accuracy": round(float(single_acc), 4),
            "oracle_cross_table_accuracy": round(float(cross_acc), 4),
            "noise_sigma": round(float(sigma), 4),
            "label_balance": round(float(balance), 4),
            "generation_method": "simulated_annealing" if target_q > 0 else "constructive",
            "convergence_steps": int(conv_steps),
            "q_error": round(float(q_error), 4),
            "rows_per_table": {f"table_{i}": row_counts[i] for i in range(NUM_NODES)},
        },
    }

    return result


# ── Validation ───────────────────────────────────────────────────────────────

def validate_database(db: dict) -> list[str]:
    """Validate a single database entry."""
    issues = []
    meta = db["metadata"]
    schema = db["input"]["schema"]
    tables = db["input"]["tables"]

    if schema["num_tables"] != NUM_NODES:
        issues.append(f"Wrong num_tables: {schema['num_tables']}")
    if len(schema["edges"]) != NUM_EDGES:
        issues.append(f"Wrong num_edges: {len(schema['edges'])}")

    G = nx.DiGraph()
    G.add_nodes_from(range(NUM_NODES))
    for u, v in schema["edges"]:
        G.add_edge(u, v)

    if not _graph_is_valid(G):
        issues.append("Invalid graph structure")

    q = _compute_q(G)
    if q is None:
        issues.append("Cannot compute trophic incoherence")
    elif abs(q - meta["target_q"]) > Q_LOOSE_TOL:
        issues.append(f"q error too large: {abs(q - meta['target_q']):.4f}")

    target_table = db["output"]["target_table"]
    if target_table not in tables:
        issues.append(f"Target table {target_table} not found")
        return issues

    labels = [row.get("label", -1) for row in tables[target_table]]
    if -1 in labels:
        issues.append("Missing labels")
    else:
        balance = sum(labels) / len(labels)
        if balance < 0.35 or balance > 0.65:
            issues.append(f"Label balance out of range: {balance:.3f}")

    # FK validity (spot-check first 10 rows per table)
    for tname, rows in tables.items():
        if not rows:
            continue
        for col in rows[0]:
            if col.startswith("fk_t"):
                ref_idx = int(col.replace("fk_t", ""))
                ref_name = f"table_{ref_idx}"
                ref_n = len(tables[ref_name])
                for row in rows[:10]:
                    if row[col] < 0 or row[col] >= ref_n:
                        issues.append(f"Invalid FK in {tname}.{col}: {row[col]}")
                        break

    return issues


# ── Main ─────────────────────────────────────────────────────────────────────

@logger.catch
def main():
    out_path = WS / "data_out.json"

    configs = []
    for target_q in TARGET_Q_LEVELS:
        for seed in range(SEEDS_PER_LEVEL):
            configs.append((target_q, seed))

    logger.info(f"Generating {len(configs)} databases with {NUM_CPUS} CPUs...")

    all_results = [None] * len(configs)
    n_workers = max(1, NUM_CPUS - 1)

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        future_to_idx = {}
        for idx, (tq, s) in enumerate(configs):
            future = executor.submit(generate_single_db, tq, s)
            future_to_idx[future] = idx

        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                result = future.result()
                all_results[idx] = result
                meta = result["metadata"]
                done = sum(1 for r in all_results if r is not None)
                logger.info(
                    f"[{done}/{len(configs)}] {meta['db_id']}: "
                    f"q_err={meta['q_error']:.4f}, cross_acc={meta['oracle_cross_table_accuracy']:.3f}"
                )
            except Exception as e:
                tq, s = configs[idx]
                logger.exception(f"FAILED: target_q={tq}, seed={s}: {e}")

    # Retry failures sequentially
    failed = [i for i, r in enumerate(all_results) if r is None]
    if failed:
        logger.warning(f"{len(failed)} databases failed, retrying sequentially...")
        for idx in failed:
            tq, s = configs[idx]
            try:
                all_results[idx] = generate_single_db(tq, s)
                logger.info(f"Retry succeeded: target_q={tq}, seed={s}")
            except Exception:
                logger.exception(f"RETRY FAILED: target_q={tq}, seed={s}")

    results = [r for r in all_results if r is not None]
    logger.info(f"Successfully generated {len(results)}/{len(configs)} databases")

    # ── Validation ──
    logger.info("=== VALIDATION ===")

    logger.info("\n--- q Convergence ---")
    logger.info(f"{'target_q':>10} {'seed':>6} {'achieved_q':>12} {'error':>8} {'status':>10}")
    tight_count = 0
    for db in results:
        m = db["metadata"]
        err = m["q_error"]
        status = "OK" if err < Q_TIGHT_TOL else ("LOOSE" if err < Q_LOOSE_TOL else "FAIL")
        if err < Q_TIGHT_TOL:
            tight_count += 1
        logger.info(f"{m['target_q']:>10.1f} {m['seed']:>6} {m['achieved_q']:>12.4f} {err:>8.4f} {status:>10}")
    logger.info(f"Tight convergence (<{Q_TIGHT_TOL}): {tight_count}/{len(results)}")

    logger.info("\n--- Schema Validity ---")
    total_issues = 0
    for db in results:
        issues = validate_database(db)
        if issues:
            logger.warning(f"{db['metadata']['db_id']}: {issues}")
            total_issues += len(issues)
    logger.info(f"Total validation issues: {total_issues}")

    logger.info("\n--- Signal Consistency ---")
    acc_by_q = defaultdict(list)
    for db in results:
        m = db["metadata"]
        acc_by_q[m["target_q"]].append(m["oracle_cross_table_accuracy"])

    logger.info(f"{'q_level':>10} {'mean_cross':>12} {'std':>8} {'min':>8} {'max':>8}")
    all_means = []
    for q_level in sorted(acc_by_q.keys()):
        accs = acc_by_q[q_level]
        all_means.append(np.mean(accs))
        logger.info(
            f"{q_level:>10.1f} {np.mean(accs):>12.4f} {np.std(accs):>8.4f} "
            f"{min(accs):>8.4f} {max(accs):>8.4f}"
        )
    logger.info(f"Std of means across q levels: {np.std(all_means):.4f} (target < 0.03)")

    logger.info("\n--- Label Balance ---")
    for db in results:
        m = db["metadata"]
        if m["label_balance"] < 0.40 or m["label_balance"] > 0.60:
            logger.warning(f"{m['db_id']}: balance={m['label_balance']:.3f}")

    # ── Write output ──
    logger.info(f"\nWriting {len(results)} databases to {out_path}...")
    json_str = json.dumps(results, separators=(",", ":"))
    out_path.write_text(json_str)
    size_mb = out_path.stat().st_size / 1e6
    logger.info(f"Output size: {size_mb:.1f} MB")

    if size_mb > 500:
        logger.warning("File exceeds 500MB limit!")

    logger.info("=== DONE ===")
    return results


if __name__ == "__main__":
    main()
