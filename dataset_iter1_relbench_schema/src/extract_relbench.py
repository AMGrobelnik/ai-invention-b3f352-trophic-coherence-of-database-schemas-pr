#!/usr/bin/env python3
"""Extract schema graphs, trophic metrics, and structural metrics from RelBench databases.

Loads each RelBench database via its Python API, extracts the schema graph
(directed edges from FK-holding table to PK-referenced table), computes
trophic coherence metrics using NetworkX, and assembles results into a
structured JSON dataset.
"""

import gc
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from loguru import logger

# ── Logging ──────────────────────────────────────────────────────────────
logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
logger.add("logs/run.log", rotation="30 MB", level="DEBUG")

# ── Hardware detection ───────────────────────────────────────────────────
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
TOTAL_RAM_GB = _container_ram_gb() or 29.0
logger.info(f"Hardware: {NUM_CPUS} CPUs, {TOTAL_RAM_GB:.1f} GB RAM")

# Set memory limit (use 60% of container RAM — ~17 GB)
RAM_BUDGET = int(TOTAL_RAM_GB * 0.6 * 1e9)
resource.setrlimit(resource.RLIMIT_AS, (RAM_BUDGET * 3, RAM_BUDGET * 3))
resource.setrlimit(resource.RLIMIT_CPU, (3600, 3600))
logger.info(f"RAM budget: {RAM_BUDGET / 1e9:.1f} GB")

# ── Cache dir ────────────────────────────────────────────────────────────
os.environ["RELBENCH_CACHE_DIR"] = "/tmp/relbench_cache"

# ── Database IDs ─────────────────────────────────────────────────────────
DB_IDS = [
    # v1 databases (7 — should all be accessible)
    "rel-f1",        # smallest, good for testing
    "rel-amazon",
    "rel-hm",
    "rel-stack",
    "rel-trial",
    "rel-event",
    "rel-avito",
    # v2 databases (try these, skip on failure)
    "rel-salt",
    "rel-arxiv",
    "rel-ratebeer",
    # rel-mimic requires PhysioNet credentials — skip
]

DB_DOMAINS = {
    "rel-amazon": "e-commerce",
    "rel-hm": "e-commerce",
    "rel-f1": "sports",
    "rel-stack": "social-qa",
    "rel-trial": "clinical",
    "rel-event": "social-events",
    "rel-avito": "advertising",
    "rel-salt": "enterprise-erp",
    "rel-arxiv": "academic",
    "rel-ratebeer": "consumer-reviews",
    "rel-mimic": "clinical",
}

# ── Performance data (extracted from RelBench v1+v2 papers) ──────────────
# Sources:
#   RelBench v1: arxiv 2407.20060 (NeurIPS 2024)
#   RelBench v2: arxiv 2602.12606
#   RelGNN: arxiv 2502.06784 (ICML 2025)
# All scores are TEST set scores unless noted.
# AUROC in %, MAE/R² as reported, MAP in %

PERFORMANCE_DATA = {
    "rel-amazon": {
        "tasks": {
            # Entity classification (AUROC %)
            "user-churn": {"metric": "AUROC", "task_type": "entity_classification",
                           "lgbm": 52.22, "gnn": 70.42},
            "item-churn": {"metric": "AUROC", "task_type": "entity_classification",
                           "lgbm": 62.54, "gnn": 82.81},
            # Entity regression (R² from v2 paper)
            "user-ltv": {"metric": "R2", "task_type": "entity_regression",
                         "lgbm": -0.092, "gnn": 0.172},
            "item-ltv": {"metric": "R2", "task_type": "entity_regression",
                         "lgbm": 0.001, "gnn": 0.032},
            # Autocomplete regression (R² from v2)
            "review-rating": {"metric": "R2", "task_type": "autocomplete_regression",
                              "lgbm": -0.341, "gnn": -0.331},
        }
    },
    "rel-hm": {
        "tasks": {
            # Entity regression (R² from v2)
            "item-sales": {"metric": "R2", "task_type": "entity_regression",
                           "lgbm": -0.017, "gnn": 0.215},
            # Autocomplete regression (R² from v2)
            "transactions-price": {"metric": "R2", "task_type": "autocomplete_regression",
                                   "lgbm": -0.160, "gnn": 0.736},
        }
    },
    "rel-f1": {
        "tasks": {
            "driver-dnf": {"metric": "AUROC", "task_type": "entity_classification",
                           "lgbm": 68.56, "gnn": 72.62},
            "driver-top3": {"metric": "AUROC", "task_type": "entity_classification",
                            "lgbm": 73.92, "gnn": 75.54},
            "driver-position": {"metric": "R2", "task_type": "entity_regression",
                                "lgbm": 0.068, "gnn": 0.039},
            # Autocomplete regression (R² from v2)
            "qualifying-position": {"metric": "R2", "task_type": "autocomplete_regression",
                                    "lgbm": -0.953, "gnn": 0.015},
            "results-position": {"metric": "R2", "task_type": "autocomplete_regression",
                                 "lgbm": -2.437, "gnn": 0.394},
            # Recommendation (MAP %)
            "driver-circuit-compete": {"metric": "MAP", "task_type": "recommendation",
                                       "lgbm": 57.77, "gnn": 76.18},
        }
    },
    "rel-stack": {
        "tasks": {
            "user-engagement": {"metric": "AUROC", "task_type": "entity_classification",
                                "lgbm": 63.39, "gnn": 90.59},
            "user-badge": {"metric": "AUROC", "task_type": "entity_classification",
                           "lgbm": 63.43, "gnn": 88.86},
            "post-votes": {"metric": "R2", "task_type": "entity_regression",
                           "lgbm": -0.034, "gnn": 0.122},
            # Autocomplete multiclass (Accuracy from v2)
            "badges-class": {"metric": "Accuracy", "task_type": "autocomplete_multiclass",
                             "lgbm": 2.51, "gnn": 82.83},
        }
    },
    "rel-trial": {
        "tasks": {
            "study-outcome": {"metric": "AUROC", "task_type": "entity_classification",
                              "lgbm": 70.09, "gnn": 68.60},
            "study-adverse": {"metric": "R2", "task_type": "entity_regression",
                              "lgbm": 0.307, "gnn": 0.177},
            "site-success": {"metric": "R2", "task_type": "entity_regression",
                             "lgbm": -0.336, "gnn": -0.483},
            # Autocomplete (from v2)
            "eligibilities-adult": {"metric": "AUROC", "task_type": "autocomplete_binary",
                                   "lgbm": 50.00, "gnn": 93.73},
            "eligibilities-child": {"metric": "AUROC", "task_type": "autocomplete_binary",
                                   "lgbm": 50.00, "gnn": 87.25},
            "studies-has_dmc": {"metric": "AUROC", "task_type": "autocomplete_binary",
                               "lgbm": 50.00, "gnn": 75.72},
            "studies-enrollment": {"metric": "R2", "task_type": "autocomplete_regression",
                                  "lgbm": 0.0, "gnn": 0.0},
        }
    },
    "rel-event": {
        "tasks": {
            "user-repeat": {"metric": "AUROC", "task_type": "entity_classification",
                            "lgbm": 68.04, "gnn": 76.89},
            "user-ignore": {"metric": "AUROC", "task_type": "entity_classification",
                            "lgbm": 79.93, "gnn": 81.62},
            "user-attendance": {"metric": "R2", "task_type": "entity_regression",
                                "lgbm": -0.168, "gnn": 0.003},
            # Autocomplete (from v2)
            "event_interest-interested": {"metric": "AUROC", "task_type": "autocomplete_binary",
                                          "lgbm": 49.57, "gnn": 47.64},
            "event_interest-not_interested": {"metric": "AUROC", "task_type": "autocomplete_binary",
                                              "lgbm": 52.88, "gnn": 60.40},
            "users-birthyear": {"metric": "R2", "task_type": "autocomplete_regression",
                                "lgbm": -0.192, "gnn": -0.030},
        }
    },
    "rel-avito": {
        "tasks": {
            "ad-ctr": {"metric": "R2", "task_type": "entity_regression",
                       "lgbm": -0.039, "gnn": -0.001},
            "user-clicks": {"metric": "AUROC", "task_type": "entity_classification",
                            "lgbm": None, "gnn": None},
            "user-visits": {"metric": "AUROC", "task_type": "entity_classification",
                            "lgbm": None, "gnn": None},
            # Autocomplete (from v2)
            "searchinfo-isuserloggedon": {"metric": "AUROC", "task_type": "autocomplete_binary",
                                          "lgbm": 50.00, "gnn": 73.00},
            "searchstream-click": {"metric": "AUROC", "task_type": "autocomplete_binary",
                                   "lgbm": 49.92, "gnn": 55.92},
        }
    },
    "rel-salt": {
        "tasks": {
            # Autocomplete multiclass (Accuracy from v2)
            "item-incoterms": {"metric": "Accuracy", "task_type": "autocomplete_multiclass",
                               "lgbm": 58.05, "gnn": 69.36},
            "item-plant": {"metric": "Accuracy", "task_type": "autocomplete_multiclass",
                           "lgbm": 59.69, "gnn": 99.46},
            "item-shippoint": {"metric": "Accuracy", "task_type": "autocomplete_multiclass",
                               "lgbm": 5.67, "gnn": 98.39},
            "sales-group": {"metric": "Accuracy", "task_type": "autocomplete_multiclass",
                            "lgbm": 0.94, "gnn": 15.76},
            "sales-incoterms": {"metric": "Accuracy", "task_type": "autocomplete_multiclass",
                                "lgbm": 56.63, "gnn": 62.23},
            "sales-office": {"metric": "Accuracy", "task_type": "autocomplete_multiclass",
                             "lgbm": 59.93, "gnn": 99.88},
            "sales-payterms": {"metric": "Accuracy", "task_type": "autocomplete_multiclass",
                               "lgbm": 5.64, "gnn": 37.47},
            "sales-shipcond": {"metric": "Accuracy", "task_type": "autocomplete_multiclass",
                               "lgbm": 4.91, "gnn": 56.85},
        }
    },
    "rel-arxiv": {
        "tasks": {
            "paper-citation": {"metric": "AUROC", "task_type": "entity_classification",
                               "lgbm": 71.21, "gnn": 82.50},
            "author-category": {"metric": "Accuracy", "task_type": "entity_multiclass",
                                "lgbm": 2.01, "gnn": 50.74},
            "author-publication": {"metric": "R2", "task_type": "entity_regression",
                                   "lgbm": -0.210, "gnn": 0.249},
            # Recommendation (MAP %)
            "paper-paper-cocitation": {"metric": "MAP", "task_type": "recommendation",
                                       "lgbm": 11.01, "gnn": 35.39},
        }
    },
    "rel-ratebeer": {
        "tasks": {
            "beer-churn": {"metric": "AUROC", "task_type": "entity_classification",
                           "lgbm": 76.21, "gnn": 78.67},
            "brewer-dormant": {"metric": "AUROC", "task_type": "entity_classification",
                               "lgbm": 75.79, "gnn": 80.51},
            "user-churn": {"metric": "AUROC", "task_type": "entity_classification",
                           "lgbm": 83.92, "gnn": 94.27},
            "user-count": {"metric": "R2", "task_type": "entity_regression",
                           "lgbm": -0.170, "gnn": 0.625},
            # Autocomplete regression (R² from v2)
            "beer_ratings-total_score": {"metric": "R2", "task_type": "autocomplete_regression",
                                         "lgbm": -0.014, "gnn": 0.394},
            # Recommendation (MAP %)
            "user-beer-favorite": {"metric": "MAP", "task_type": "recommendation",
                                   "lgbm": 0.67, "gnn": 1.89},
            "user-beer-liked": {"metric": "MAP", "task_type": "recommendation",
                                "lgbm": 0.29, "gnn": 1.46},
            "user-place-liked": {"metric": "MAP", "task_type": "recommendation",
                                 "lgbm": 0.08, "gnn": 1.85},
        }
    },
}


# ── Trophic metrics ──────────────────────────────────────────────────────
def compute_trophic_metrics(G: nx.DiGraph) -> tuple:
    """Compute trophic incoherence parameter q, levels, and differences.

    Returns: (q, levels_dict, differences_list, method_used)
    """
    from networkx.algorithms.centrality import (
        trophic_differences,
        trophic_incoherence_parameter,
        trophic_levels,
    )

    basal_nodes = [n for n in G.nodes() if G.in_degree(n) == 0]

    # Attempt 1: Direct NetworkX computation
    if basal_nodes:
        try:
            levels = trophic_levels(G)
            q = trophic_incoherence_parameter(G)
            diffs = trophic_differences(G)
            diff_list = [
                {"source": u, "target": v, "diff": round(float(d), 6)}
                for (u, v), d in diffs.items()
            ]
            levels = {k: round(float(v), 6) for k, v in levels.items()}
            return q, levels, diff_list, "networkx_direct"
        except Exception as e:
            logger.warning(f"Direct trophic computation failed: {e}")

    # Attempt 2: Virtual root workaround
    G_aug = G.copy()
    G_aug.add_node("__virtual_root__")
    targets = basal_nodes if basal_nodes else list(G.nodes())
    for t in targets:
        if t != "__virtual_root__":
            G_aug.add_edge("__virtual_root__", t)

    try:
        levels = trophic_levels(G_aug)
        q = trophic_incoherence_parameter(G_aug)
        diffs = trophic_differences(G_aug)

        # Remove virtual root from results
        if "__virtual_root__" in levels:
            del levels["__virtual_root__"]
        diff_list = [
            {"source": u, "target": v, "diff": round(float(d), 6)}
            for (u, v), d in diffs.items()
            if "__virtual_root__" not in (u, v)
        ]
        levels = {k: round(float(v), 6) for k, v in levels.items()}
        return q, levels, diff_list, "networkx_virtual_root"
    except Exception as e:
        logger.warning(f"Virtual root trophic computation failed: {e}")

    # Attempt 3: Manual computation with linear system
    try:
        logger.info("Attempting manual trophic level computation...")
        node_list = sorted(G.nodes())
        n = len(node_list)
        node_idx = {node: i for i, node in enumerate(node_list)}

        # Build the linear system: s_j = 1 + (1/k_j^in) * sum_{i->j} s_i
        # Rearranged: s_j - (1/k_j^in) * sum_{i->j} s_i = 1
        A = np.eye(n)
        b = np.ones(n)

        for j, node in enumerate(node_list):
            in_deg = G.in_degree(node)
            if in_deg == 0:
                # Basal node: s_j = 1 (already set by identity and b=1)
                continue
            for pred in G.predecessors(node):
                i = node_idx[pred]
                A[j, i] -= 1.0 / in_deg

        s = np.linalg.solve(A, b)
        levels = {node_list[i]: round(float(s[i]), 6) for i in range(n)}

        # Compute trophic differences
        diff_list = []
        diff_values = []
        for u, v in G.edges():
            d = levels[v] - levels[u]
            diff_list.append({"source": u, "target": v, "diff": round(d, 6)})
            diff_values.append(d)

        if diff_values:
            q = float(np.std(diff_values))
        else:
            q = 0.0

        return q, levels, diff_list, "manual_linear_system"
    except Exception as e:
        logger.warning(f"Manual trophic computation failed: {e}")

    return float("nan"), {}, [], "failed"


# ── Structural metrics ───────────────────────────────────────────────────
def compute_structural_metrics(G: nx.DiGraph, edges_raw: list) -> dict:
    """Compute baseline structural metrics for a schema graph."""
    in_degrees = [d for _, d in G.in_degree()]
    out_degrees = [d for _, d in G.out_degree()]

    metrics = {
        "num_tables": G.number_of_nodes(),
        "num_fk_edges": G.number_of_edges(),
        "num_fk_relationships": len(edges_raw),
        "density": round(nx.density(G), 6),
        "has_cycles": not nx.is_directed_acyclic_graph(G),
        "num_self_loops": nx.number_of_selfloops(G),
        "num_weakly_connected_components": nx.number_weakly_connected_components(G),
        "num_strongly_connected_components": nx.number_strongly_connected_components(G),
        "is_weakly_connected": nx.is_weakly_connected(G),
        "max_in_degree": max(in_degrees) if in_degrees else 0,
        "min_in_degree": min(in_degrees) if in_degrees else 0,
        "mean_in_degree": round(sum(in_degrees) / len(in_degrees), 4) if in_degrees else 0,
        "max_out_degree": max(out_degrees) if out_degrees else 0,
        "min_out_degree": min(out_degrees) if out_degrees else 0,
        "mean_out_degree": round(sum(out_degrees) / len(out_degrees), 4) if out_degrees else 0,
    }

    # Count cycles (cap at 1000 to avoid explosion)
    try:
        cycles = []
        for i, cycle in enumerate(nx.simple_cycles(G)):
            cycles.append(cycle)
            if i >= 999:
                break
        metrics["num_cycles"] = len(cycles)
        metrics["cycles_capped"] = len(cycles) >= 1000
    except Exception:
        metrics["num_cycles"] = None
        metrics["cycles_capped"] = None

    # Max join depth
    try:
        if nx.is_directed_acyclic_graph(G):
            metrics["max_join_depth"] = nx.dag_longest_path_length(G)
        else:
            G_undir = G.to_undirected()
            if nx.is_connected(G_undir):
                metrics["max_join_depth"] = nx.diameter(G_undir)
            else:
                largest_cc = max(nx.connected_components(G_undir), key=len)
                metrics["max_join_depth"] = nx.diameter(G_undir.subgraph(largest_cc))
    except Exception:
        metrics["max_join_depth"] = None

    return metrics


# ── Schema extraction ────────────────────────────────────────────────────
def extract_schema(db_id: str) -> dict | None:
    """Extract schema graph from a RelBench database.

    Returns dict with schema info or None on failure.
    """
    from relbench.datasets import get_dataset

    logger.info(f"Loading {db_id}...")
    t0 = time.time()

    try:
        dataset = get_dataset(db_id, download=True)
        db = dataset.get_db()
    except Exception as e:
        logger.exception(f"Failed to load {db_id}")
        return None

    elapsed = time.time() - t0
    logger.info(f"Loaded {db_id} in {elapsed:.1f}s")

    # Extract table names
    tables = list(db.table_dict.keys())

    # Extract FK edges
    edges_raw = []
    for table_name, table_obj in db.table_dict.items():
        for fk_col, pkey_table in table_obj.fkey_col_to_pkey_table.items():
            edges_raw.append({
                "source": table_name,
                "target": pkey_table,
                "fk_column": fk_col,
            })

    # Table details
    table_details = {}
    for table_name, table_obj in db.table_dict.items():
        table_details[table_name] = {
            "num_rows": len(table_obj.df),
            "num_cols": len(table_obj.df.columns),
            "columns": list(table_obj.df.columns),
            "pkey_col": table_obj.pkey_col,
            "time_col": table_obj.time_col,
            "fkeys": dict(table_obj.fkey_col_to_pkey_table),
        }

    # Build NetworkX DiGraph
    G = nx.DiGraph()
    G.add_nodes_from(tables)
    for edge in edges_raw:
        G.add_edge(edge["source"], edge["target"])

    # Count multi-edges (FK relationships that collapse to same DiGraph edge)
    edge_pairs = [(e["source"], e["target"]) for e in edges_raw]
    from collections import Counter
    multi_edge_count = sum(1 for c in Counter(edge_pairs).values() if c > 1)

    # Compute trophic metrics
    logger.info(f"Computing trophic metrics for {db_id}...")
    q, levels, diffs, method = compute_trophic_metrics(G)
    logger.info(f"  Trophic q={q:.4f}, method={method}")

    # Compute structural metrics
    logger.info(f"Computing structural metrics for {db_id}...")
    struct_metrics = compute_structural_metrics(G, edges_raw)

    # Get performance data
    perf = PERFORMANCE_DATA.get(db_id, {}).get("tasks", {})
    perf_formatted = {}
    for task_name, task_data in perf.items():
        entry = {
            "metric": task_data["metric"],
            "task_type": task_data["task_type"],
        }
        if task_data.get("lgbm") is not None:
            entry["lgbm"] = task_data["lgbm"]
        if task_data.get("gnn") is not None:
            entry["gnn"] = task_data["gnn"]
        # Compute gap
        if task_data.get("lgbm") is not None and task_data.get("gnn") is not None:
            entry["gnn_minus_lgbm"] = round(task_data["gnn"] - task_data["lgbm"], 4)
        perf_formatted[task_name] = entry

    # Total rows
    total_rows = sum(td["num_rows"] for td in table_details.values())
    total_cols = sum(td["num_cols"] for td in table_details.values())

    result = {
        "input": db_id,
        "output": {
            "trophic_incoherence_q": round(float(q), 6) if not np.isnan(q) else None,
            "trophic_computation_method": method,
            "trophic_levels": levels,
            "trophic_differences": diffs,
        },
        "metadata_fold": "full",
        "db_id": db_id,
        "domain": DB_DOMAINS.get(db_id, "unknown"),
        "num_tables": struct_metrics["num_tables"],
        "num_fk_edges": struct_metrics["num_fk_edges"],
        "num_fk_relationships": struct_metrics["num_fk_relationships"],
        "multi_edge_count": multi_edge_count,
        "total_rows": total_rows,
        "total_columns": total_cols,
        "density": struct_metrics["density"],
        "has_cycles": struct_metrics["has_cycles"],
        "num_cycles": struct_metrics["num_cycles"],
        "cycles_capped": struct_metrics.get("cycles_capped"),
        "num_self_loops": struct_metrics["num_self_loops"],
        "max_join_depth": struct_metrics["max_join_depth"],
        "num_weakly_connected_components": struct_metrics["num_weakly_connected_components"],
        "num_strongly_connected_components": struct_metrics["num_strongly_connected_components"],
        "is_weakly_connected": struct_metrics["is_weakly_connected"],
        "max_in_degree": struct_metrics["max_in_degree"],
        "min_in_degree": struct_metrics["min_in_degree"],
        "mean_in_degree": struct_metrics["mean_in_degree"],
        "max_out_degree": struct_metrics["max_out_degree"],
        "min_out_degree": struct_metrics["min_out_degree"],
        "mean_out_degree": struct_metrics["mean_out_degree"],
        "schema_edges": edges_raw,
        "table_names": tables,
        "table_details": table_details,
        "performance_data": perf_formatted,
    }

    # Clean up memory
    del dataset, db
    gc.collect()

    return result


# ── Main ─────────────────────────────────────────────────────────────────
@logger.catch
def main():
    output_path = Path("data_out.json")
    results = []
    failed = []

    for db_id in DB_IDS:
        logger.info(f"{'='*60}")
        logger.info(f"Processing {db_id}...")
        logger.info(f"{'='*60}")

        try:
            result = extract_schema(db_id)
            if result is not None:
                results.append(result)
                logger.info(
                    f"SUCCESS: {db_id} — {result['num_tables']} tables, "
                    f"{result['num_fk_edges']} FK edges, "
                    f"q={result['output']['trophic_incoherence_q']}"
                )
            else:
                failed.append(db_id)
                logger.warning(f"FAILED: {db_id} — returned None")
        except MemoryError:
            logger.error(f"MEMORY ERROR on {db_id} — skipping")
            failed.append(db_id)
            gc.collect()
        except Exception:
            logger.exception(f"UNEXPECTED ERROR on {db_id}")
            failed.append(db_id)
            gc.collect()

    # Sort by number of tables for consistent ordering
    results.sort(key=lambda x: x["num_tables"])

    # Save
    logger.info(f"Saving {len(results)} databases to {output_path}")
    output_path.write_text(json.dumps(results, indent=2, default=str))
    logger.info(f"Saved to {output_path}")

    # Summary
    logger.info(f"\n{'='*60}")
    logger.info(f"SUMMARY: {len(results)} succeeded, {len(failed)} failed")
    if failed:
        logger.info(f"Failed databases: {failed}")

    for r in results:
        q = r["output"]["trophic_incoherence_q"]
        logger.info(
            f"  {r['db_id']:15s} | {r['num_tables']:2d} tables | "
            f"{r['num_fk_edges']:2d} FK edges | q={q if q else 'N/A':>8s} | "
            f"method={r['output']['trophic_computation_method']}"
        )

    return results


if __name__ == "__main__":
    main()
