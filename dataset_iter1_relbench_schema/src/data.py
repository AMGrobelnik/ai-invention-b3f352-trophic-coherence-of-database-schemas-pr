#!/usr/bin/env python3
"""Build RelBench Schema Graphs dataset with trophic coherence metrics.

Extracts directed schema graphs from all accessible RelBench databases,
computes trophic incoherence parameter q and structural metrics using NetworkX,
and compiles with published GNN-vs-baseline performance data into a structured
JSON dataset conforming to the exp_sel_data_out schema.

Schema definitions are extracted from relbench source code (no large downloads).
Performance data is manually curated from published papers:
  - RelBench v1: arxiv 2407.20060 (NeurIPS 2024)
  - RelBench v2: arxiv 2602.12606
  - RelGNN: arxiv 2502.06784 (ICML 2025)

Output: data_out.json (exp_sel_data_out format)
"""

import json
import resource
import sys
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
from loguru import logger

# ── Logging ──────────────────────────────────────────────────────────────
logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
Path("logs").mkdir(exist_ok=True)
logger.add("logs/run.log", rotation="30 MB", level="DEBUG")

# ── Hardware detection ───────────────────────────────────────────────────
def _container_ram_gb() -> float | None:
    """Detect container RAM limit from cgroup v1/v2."""
    for p in ["/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"]:
        try:
            v = Path(p).read_text().strip()
            if v != "max" and int(v) < 1_000_000_000_000:
                return int(v) / 1e9
        except (FileNotFoundError, ValueError):
            pass
    return None

TOTAL_RAM_GB = _container_ram_gb() or 29.0
RAM_BUDGET = int(TOTAL_RAM_GB * 0.5 * 1e9)
resource.setrlimit(resource.RLIMIT_AS, (RAM_BUDGET * 3, RAM_BUDGET * 3))
resource.setrlimit(resource.RLIMIT_CPU, (3600, 3600))
logger.info(f"RAM: {TOTAL_RAM_GB:.1f} GB, budget: {RAM_BUDGET / 1e9:.1f} GB")


# ══════════════════════════════════════════════════════════════════════════
# Schema definitions extracted from relbench source code
# (reading .venv/lib/python3.10/site-packages/relbench/datasets/*.py)
# Each entry: tables → {table_name: {fkeys: {fk_col: pk_table}, pkey: str}}
# ══════════════════════════════════════════════════════════════════════════

SCHEMAS = {
    "rel-amazon": {
        "tables": {
            "product":  {"fkeys": {}, "pkey": "product_id"},
            "customer": {"fkeys": {}, "pkey": "customer_id"},
            "review":   {"fkeys": {"customer_id": "customer", "product_id": "product"}, "pkey": None},
        },
        "domain": "e-commerce",
        "total_rows": 15000713,
        "total_columns": 15,
    },
    "rel-hm": {
        "tables": {
            "article":      {"fkeys": {}, "pkey": "article_id"},
            "customer":     {"fkeys": {}, "pkey": "customer_id"},
            "transactions": {"fkeys": {"customer_id": "customer", "article_id": "article"}, "pkey": None},
        },
        "domain": "e-commerce",
        "total_rows": 32749000,
        "total_columns": 37,
    },
    "rel-f1": {
        "tables": {
            "races":                 {"fkeys": {"circuitId": "circuits"}, "pkey": "raceId"},
            "drivers":               {"fkeys": {}, "pkey": "driverId"},
            "constructor_standings": {"fkeys": {"raceId": "races", "constructorId": "constructors"}, "pkey": None},
            "standings":             {"fkeys": {"raceId": "races", "driverId": "drivers"}, "pkey": None},
            "constructors":          {"fkeys": {}, "pkey": "constructorId"},
            "constructor_results":   {"fkeys": {"raceId": "races", "constructorId": "constructors"}, "pkey": None},
            "circuits":              {"fkeys": {}, "pkey": "circuitId"},
            "qualifying":            {"fkeys": {"raceId": "races", "driverId": "drivers", "constructorId": "constructors"}, "pkey": None},
            "results":               {"fkeys": {"raceId": "races", "driverId": "drivers", "constructorId": "constructors"}, "pkey": None},
        },
        "domain": "sports",
        "total_rows": 74063,
        "total_columns": 67,
    },
    "rel-stack": {
        "tables": {
            "comments":    {"fkeys": {"UserId": "users", "PostId": "posts"}, "pkey": "Id"},
            "badges":      {"fkeys": {"UserId": "users"}, "pkey": "Id"},
            "postLinks":   {"fkeys": {"PostId": "posts", "RelatedPostId": "posts"}, "pkey": "Id"},
            "postHistory": {"fkeys": {"PostId": "posts", "UserId": "users"}, "pkey": "Id"},
            "votes":       {"fkeys": {"PostId": "posts", "UserId": "users"}, "pkey": "Id"},
            "users":       {"fkeys": {}, "pkey": "Id"},
            "posts":       {"fkeys": {"OwnerUserId": "users", "ParentId": "posts"}, "pkey": "Id"},
        },
        "domain": "social-qa",
        "total_rows": 4399000,
        "total_columns": 52,
    },
    "rel-trial": {
        "tables": {
            "studies":               {"fkeys": {}, "pkey": "nct_id"},
            "outcomes":              {"fkeys": {"nct_id": "studies"}, "pkey": "id"},
            "outcome_analyses":      {"fkeys": {"nct_id": "studies", "outcome_id": "outcomes"}, "pkey": "id"},
            "drop_withdrawals":      {"fkeys": {"nct_id": "studies"}, "pkey": "id"},
            "reported_event_totals": {"fkeys": {"nct_id": "studies"}, "pkey": "id"},
            "designs":               {"fkeys": {"nct_id": "studies"}, "pkey": "id"},
            "eligibilities":         {"fkeys": {"nct_id": "studies"}, "pkey": "id"},
            "interventions":         {"fkeys": {}, "pkey": "intervention_id"},
            "conditions":            {"fkeys": {}, "pkey": "condition_id"},
            "facilities":            {"fkeys": {}, "pkey": "facility_id"},
            "sponsors":              {"fkeys": {}, "pkey": "sponsor_id"},
            "interventions_studies": {"fkeys": {"nct_id": "studies", "intervention_id": "interventions"}, "pkey": "id"},
            "conditions_studies":    {"fkeys": {"nct_id": "studies", "condition_id": "conditions"}, "pkey": "id"},
            "facilities_studies":    {"fkeys": {"nct_id": "studies", "facility_id": "facilities"}, "pkey": "id"},
            "sponsors_studies":      {"fkeys": {"nct_id": "studies", "sponsor_id": "sponsors"}, "pkey": "id"},
        },
        "domain": "clinical",
        "total_rows": 1034000,
        "total_columns": 140,
    },
    "rel-event": {
        "tables": {
            "users":           {"fkeys": {}, "pkey": "user_id"},
            "events":          {"fkeys": {"user_id": "users"}, "pkey": "event_id"},
            "event_attendees": {"fkeys": {"event": "events", "user_id": "users"}, "pkey": None},
            "event_interest":  {"fkeys": {"event": "events", "user": "users"}, "pkey": None},
            "user_friends":    {"fkeys": {"user": "users", "friend": "users"}, "pkey": None},
        },
        "domain": "social-events",
        "total_rows": 3754000,
        "total_columns": 128,
    },
    "rel-avito": {
        "tables": {
            "AdsInfo":             {"fkeys": {"LocationID": "Location", "CategoryID": "Category"}, "pkey": "AdID"},
            "Category":            {"fkeys": {}, "pkey": "CategoryID"},
            "Location":            {"fkeys": {}, "pkey": "LocationID"},
            "PhoneRequestsStream": {"fkeys": {"UserID": "UserInfo", "AdID": "AdsInfo"}, "pkey": None},
            "SearchInfo":          {"fkeys": {"UserID": "UserInfo", "LocationID": "Location", "CategoryID": "Category"}, "pkey": "SearchID"},
            "SearchStream":        {"fkeys": {"SearchID": "SearchInfo", "AdID": "AdsInfo"}, "pkey": None},
            "UserInfo":            {"fkeys": {}, "pkey": "UserID"},
            "VisitStream":         {"fkeys": {"UserID": "UserInfo", "AdID": "AdsInfo"}, "pkey": None},
        },
        "domain": "advertising",
        "total_rows": 24200000,
        "total_columns": 42,
    },
    "rel-salt": {
        "tables": {
            "salesdocumentitem": {"fkeys": {"SALESDOCUMENT": "salesdocument", "SOLDTOPARTY": "customer", "SHIPTOPARTY": "customer", "BILLTOPARTY": "customer", "PAYERPARTY": "customer"}, "pkey": "ID"},
            "salesdocument":     {"fkeys": {}, "pkey": "SALESDOCUMENT"},
            "customer":          {"fkeys": {"ADDRESSID": "address"}, "pkey": "CUSTOMER"},
            "address":           {"fkeys": {}, "pkey": "ADDRESSID"},
        },
        "domain": "enterprise-erp",
        "total_rows": 4257145,
        "total_columns": 31,
    },
    "rel-arxiv": {
        "tables": {
            "papers":          {"fkeys": {}, "pkey": "Paper_ID"},
            "categories":      {"fkeys": {}, "pkey": "Category_ID"},
            "citations":       {"fkeys": {"Paper_ID": "papers", "References_Paper_ID": "papers"}, "pkey": None},
            "paperCategories": {"fkeys": {"Paper_ID": "papers", "Category_ID": "categories"}, "pkey": None},
            "authors":         {"fkeys": {}, "pkey": "Author_ID"},
            "paperAuthors":    {"fkeys": {"Paper_ID": "papers", "Author_ID": "authors"}, "pkey": None},
        },
        "domain": "academic",
        "total_rows": 2146112,
        "total_columns": 21,
    },
    "rel-ratebeer": {
        "tables": {
            "beers":         {"fkeys": {"brewer_id": "brewers", "style_id": "beer_styles"}, "pkey": "beer_id"},
            "brewers":       {"fkeys": {"country_id": "countries", "state_id": "states", "type_id": "place_types"}, "pkey": "brewer_id"},
            "beer_styles":   {"fkeys": {}, "pkey": "style_id"},
            "countries":     {"fkeys": {}, "pkey": "country_id"},
            "users":         {"fkeys": {}, "pkey": "user_id"},
            "beer_ratings":  {"fkeys": {"user_id": "users", "beer_id": "beers", "availability_id": "availability"}, "pkey": "rating_id"},
            "availability":  {"fkeys": {"beer_id": "beers", "place_id": "places", "country_id": "countries", "user_id": "users"}, "pkey": "avail_id"},
            "beer_upcs":     {"fkeys": {"beer_id": "beers"}, "pkey": None},
            "favorites":     {"fkeys": {"user_id": "users", "beer_id": "beers"}, "pkey": "favorite_id"},
            "places":        {"fkeys": {"state_id": "states", "type_id": "place_types", "country_id": "countries"}, "pkey": "place_id"},
            "place_ratings": {"fkeys": {"place_id": "places", "user_id": "users"}, "pkey": "rating_id"},
            "place_types":   {"fkeys": {}, "pkey": "type_id"},
            "states":        {"fkeys": {"country_id": "countries"}, "pkey": "state_id"},
        },
        "domain": "consumer-reviews",
        "total_rows": 13787005,
        "total_columns": 221,
    },
}


# ══════════════════════════════════════════════════════════════════════════
# Published performance data (test-set scores)
# Sources:
#   RelBench v1: arxiv 2407.20060 (NeurIPS 2024) - Tables 3,4,5
#   RelBench v2: arxiv 2602.12606 - All results tables
#   RelGNN: arxiv 2502.06784 (ICML 2025)
# AUROC/Accuracy in %, R-squared as-is, MAP in %.
# ══════════════════════════════════════════════════════════════════════════

PERFORMANCE_DATA = {
    "rel-amazon": {
        "user-churn":     {"metric": "AUROC",    "task_type": "entity_classification",    "lgbm": 52.22,  "gnn": 70.42},
        "item-churn":     {"metric": "AUROC",    "task_type": "entity_classification",    "lgbm": 62.54,  "gnn": 82.81},
        "user-ltv":       {"metric": "R2",       "task_type": "entity_regression",        "lgbm": -0.092, "gnn": 0.172},
        "item-ltv":       {"metric": "R2",       "task_type": "entity_regression",        "lgbm": 0.001,  "gnn": 0.032},
        "review-rating":  {"metric": "R2",       "task_type": "autocomplete_regression",  "lgbm": -0.341, "gnn": -0.331},
    },
    "rel-hm": {
        "item-sales":          {"metric": "R2", "task_type": "entity_regression",       "lgbm": -0.017, "gnn": 0.215},
        "transactions-price":  {"metric": "R2", "task_type": "autocomplete_regression", "lgbm": -0.160, "gnn": 0.736},
    },
    "rel-f1": {
        "driver-dnf":            {"metric": "AUROC", "task_type": "entity_classification",   "lgbm": 68.56,  "gnn": 72.62},
        "driver-top3":           {"metric": "AUROC", "task_type": "entity_classification",   "lgbm": 73.92,  "gnn": 75.54},
        "driver-position":       {"metric": "R2",    "task_type": "entity_regression",       "lgbm": 0.068,  "gnn": 0.039},
        "qualifying-position":   {"metric": "R2",    "task_type": "autocomplete_regression", "lgbm": -0.953, "gnn": 0.015},
        "results-position":      {"metric": "R2",    "task_type": "autocomplete_regression", "lgbm": -2.437, "gnn": 0.394},
        "driver-circuit-compete": {"metric": "MAP",  "task_type": "recommendation",          "lgbm": 57.77,  "gnn": 76.18},
    },
    "rel-stack": {
        "user-engagement": {"metric": "AUROC",    "task_type": "entity_classification",     "lgbm": 63.39, "gnn": 90.59},
        "user-badge":      {"metric": "AUROC",    "task_type": "entity_classification",     "lgbm": 63.43, "gnn": 88.86},
        "post-votes":      {"metric": "R2",       "task_type": "entity_regression",         "lgbm": -0.034, "gnn": 0.122},
        "badges-class":    {"metric": "Accuracy", "task_type": "autocomplete_multiclass",   "lgbm": 2.51,  "gnn": 82.83},
    },
    "rel-trial": {
        "study-outcome":       {"metric": "AUROC", "task_type": "entity_classification",   "lgbm": 70.09, "gnn": 68.60},
        "study-adverse":       {"metric": "R2",    "task_type": "entity_regression",       "lgbm": 0.307, "gnn": 0.177},
        "site-success":        {"metric": "R2",    "task_type": "entity_regression",       "lgbm": -0.336, "gnn": -0.483},
        "eligibilities-adult": {"metric": "AUROC", "task_type": "autocomplete_binary",     "lgbm": 50.00, "gnn": 93.73},
        "eligibilities-child": {"metric": "AUROC", "task_type": "autocomplete_binary",     "lgbm": 50.00, "gnn": 87.25},
        "studies-has_dmc":     {"metric": "AUROC", "task_type": "autocomplete_binary",     "lgbm": 50.00, "gnn": 75.72},
        "studies-enrollment":  {"metric": "R2",    "task_type": "autocomplete_regression", "lgbm": 0.0,   "gnn": 0.0},
    },
    "rel-event": {
        "user-repeat":                   {"metric": "AUROC", "task_type": "entity_classification",   "lgbm": 68.04,  "gnn": 76.89},
        "user-ignore":                   {"metric": "AUROC", "task_type": "entity_classification",   "lgbm": 79.93,  "gnn": 81.62},
        "user-attendance":               {"metric": "R2",    "task_type": "entity_regression",       "lgbm": -0.168, "gnn": 0.003},
        "event_interest-interested":     {"metric": "AUROC", "task_type": "autocomplete_binary",     "lgbm": 49.57,  "gnn": 47.64},
        "event_interest-not_interested": {"metric": "AUROC", "task_type": "autocomplete_binary",     "lgbm": 52.88,  "gnn": 60.40},
        "users-birthyear":               {"metric": "R2",    "task_type": "autocomplete_regression", "lgbm": -0.192, "gnn": -0.030},
    },
    "rel-avito": {
        "ad-ctr":                    {"metric": "R2",    "task_type": "entity_regression",   "lgbm": -0.039, "gnn": -0.001},
        "searchinfo-isuserloggedon": {"metric": "AUROC", "task_type": "autocomplete_binary", "lgbm": 50.00,  "gnn": 73.00},
        "searchstream-click":        {"metric": "AUROC", "task_type": "autocomplete_binary", "lgbm": 49.92,  "gnn": 55.92},
    },
    "rel-salt": {
        "item-incoterms":  {"metric": "Accuracy", "task_type": "autocomplete_multiclass", "lgbm": 58.05, "gnn": 69.36},
        "item-plant":      {"metric": "Accuracy", "task_type": "autocomplete_multiclass", "lgbm": 59.69, "gnn": 99.46},
        "item-shippoint":  {"metric": "Accuracy", "task_type": "autocomplete_multiclass", "lgbm": 5.67,  "gnn": 98.39},
        "sales-group":     {"metric": "Accuracy", "task_type": "autocomplete_multiclass", "lgbm": 0.94,  "gnn": 15.76},
        "sales-incoterms": {"metric": "Accuracy", "task_type": "autocomplete_multiclass", "lgbm": 56.63, "gnn": 62.23},
        "sales-office":    {"metric": "Accuracy", "task_type": "autocomplete_multiclass", "lgbm": 59.93, "gnn": 99.88},
        "sales-payterms":  {"metric": "Accuracy", "task_type": "autocomplete_multiclass", "lgbm": 5.64,  "gnn": 37.47},
        "sales-shipcond":  {"metric": "Accuracy", "task_type": "autocomplete_multiclass", "lgbm": 4.91,  "gnn": 56.85},
    },
    "rel-arxiv": {
        "paper-citation":         {"metric": "AUROC",    "task_type": "entity_classification", "lgbm": 71.21, "gnn": 82.50},
        "author-category":        {"metric": "Accuracy", "task_type": "entity_multiclass",     "lgbm": 2.01,  "gnn": 50.74},
        "author-publication":     {"metric": "R2",       "task_type": "entity_regression",     "lgbm": -0.210, "gnn": 0.249},
        "paper-paper-cocitation": {"metric": "MAP",      "task_type": "recommendation",        "lgbm": 11.01, "gnn": 35.39},
    },
    "rel-ratebeer": {
        "beer-churn":              {"metric": "AUROC", "task_type": "entity_classification",   "lgbm": 76.21,  "gnn": 78.67},
        "brewer-dormant":          {"metric": "AUROC", "task_type": "entity_classification",   "lgbm": 75.79,  "gnn": 80.51},
        "user-churn":              {"metric": "AUROC", "task_type": "entity_classification",   "lgbm": 83.92,  "gnn": 94.27},
        "user-count":              {"metric": "R2",    "task_type": "entity_regression",       "lgbm": -0.170, "gnn": 0.625},
        "beer_ratings-total_score": {"metric": "R2",   "task_type": "autocomplete_regression", "lgbm": -0.014, "gnn": 0.394},
        "user-beer-favorite":      {"metric": "MAP",   "task_type": "recommendation",          "lgbm": 0.67,   "gnn": 1.89},
        "user-beer-liked":         {"metric": "MAP",   "task_type": "recommendation",          "lgbm": 0.29,   "gnn": 1.46},
        "user-place-liked":        {"metric": "MAP",   "task_type": "recommendation",          "lgbm": 0.08,   "gnn": 1.85},
    },
}


# ══════════════════════════════════════════════════════════════════════════
# Core computation functions
# ══════════════════════════════════════════════════════════════════════════

def compute_trophic_metrics(G: nx.DiGraph) -> tuple:
    """Compute trophic incoherence parameter q, levels, and differences.

    Uses three-tier fallback strategy:
      1. Direct NetworkX trophic functions (requires basal nodes)
      2. Virtual root workaround (adds temporary root node)
      3. Manual linear system solve via numpy

    Returns:
        (q, levels_dict, diff_list, method_string)
    """
    from networkx.algorithms.centrality import (
        trophic_differences,
        trophic_incoherence_parameter,
        trophic_levels,
    )

    basal_nodes = [n for n in G.nodes() if G.in_degree(n) == 0]

    # Attempt 1: Direct NetworkX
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
            return round(float(q), 6), levels, diff_list, "networkx_direct"
        except Exception as e:
            logger.warning(f"Direct trophic failed: {e}")

    # Attempt 2: Virtual root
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
        if "__virtual_root__" in levels:
            del levels["__virtual_root__"]
        diff_list = [
            {"source": u, "target": v, "diff": round(float(d), 6)}
            for (u, v), d in diffs.items()
            if "__virtual_root__" not in (u, v)
        ]
        levels = {k: round(float(v), 6) for k, v in levels.items()}
        return round(float(q), 6), levels, diff_list, "networkx_virtual_root"
    except Exception as e:
        logger.warning(f"Virtual root failed: {e}")

    # Attempt 3: Manual linear system (solve A*s = b)
    try:
        node_list = sorted(G.nodes())
        n = len(node_list)
        node_idx = {node: i for i, node in enumerate(node_list)}
        A = np.eye(n)
        b = np.ones(n)
        for j, node in enumerate(node_list):
            in_deg = G.in_degree(node)
            if in_deg == 0:
                continue
            for pred in G.predecessors(node):
                i = node_idx[pred]
                A[j, i] -= 1.0 / in_deg
        s = np.linalg.solve(A, b)
        levels = {node_list[i]: round(float(s[i]), 6) for i in range(n)}
        diff_list = []
        diff_values = []
        for u, v in G.edges():
            d = levels[v] - levels[u]
            diff_list.append({"source": u, "target": v, "diff": round(d, 6)})
            diff_values.append(d)
        q = round(float(np.std(diff_values)), 6) if diff_values else 0.0
        return q, levels, diff_list, "manual_linear_system"
    except Exception as e:
        logger.warning(f"Manual computation failed: {e}")

    return None, {}, [], "failed"


def compute_structural_metrics(G: nx.DiGraph, num_fk_relationships: int) -> dict:
    """Compute baseline structural graph metrics for a schema DiGraph."""
    in_degrees = [d for _, d in G.in_degree()]
    out_degrees = [d for _, d in G.out_degree()]

    metrics = {
        "num_tables": G.number_of_nodes(),
        "num_fk_edges": G.number_of_edges(),
        "num_fk_relationships": num_fk_relationships,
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

    # Count cycles (capped at 1000)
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

    # Max join depth (DAG longest path or undirected diameter)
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


def build_graph_from_schema(schema: dict) -> tuple:
    """Build a NetworkX DiGraph from a schema definition.

    Returns:
        (DiGraph, edges_raw_list, table_names, multi_edge_count)
    """
    tables = schema["tables"]
    table_names = list(tables.keys())

    # Extract all FK edges
    edges_raw = []
    for table_name, table_info in tables.items():
        for fk_col, pkey_table in table_info["fkeys"].items():
            edges_raw.append({
                "source": table_name,
                "target": pkey_table,
                "fk_column": fk_col,
            })

    # Build DiGraph (unique edges only — multi-edges collapse)
    G = nx.DiGraph()
    G.add_nodes_from(table_names)
    for edge in edges_raw:
        G.add_edge(edge["source"], edge["target"])

    # Count multi-edges (same source→target via different FK columns)
    edge_pairs = [(e["source"], e["target"]) for e in edges_raw]
    multi_edge_count = sum(1 for c in Counter(edge_pairs).values() if c > 1)

    return G, edges_raw, table_names, multi_edge_count


def process_one_database(db_id: str, schema: dict) -> dict:
    """Process a single RelBench database: build graph, compute metrics, format output.

    Returns:
        dict conforming to exp_sel_data_out example schema:
        {"input": str, "output": str, "metadata_fold": str}
    """
    # Build graph
    G, edges_raw, table_names, multi_edge_count = build_graph_from_schema(schema)

    # Compute trophic metrics
    q, levels, diffs, method = compute_trophic_metrics(G)
    logger.info(f"  q={q}, method={method}")

    # Compute structural metrics
    struct = compute_structural_metrics(G, len(edges_raw))

    # Format performance data
    perf = PERFORMANCE_DATA.get(db_id, {})
    perf_formatted = {}
    for task_name, task_data in perf.items():
        entry = {
            "metric": task_data["metric"],
            "task_type": task_data["task_type"],
            "lgbm": task_data["lgbm"],
            "gnn": task_data["gnn"],
        }
        if task_data["lgbm"] is not None and task_data["gnn"] is not None:
            entry["gnn_minus_lgbm"] = round(task_data["gnn"] - task_data["lgbm"], 4)
        perf_formatted[task_name] = entry

    # Summary performance stats
    gaps = [
        v.get("gnn_minus_lgbm", 0)
        for v in perf_formatted.values()
        if v.get("gnn_minus_lgbm") is not None
    ]
    avg_gap = round(sum(gaps) / len(gaps), 4) if gaps else None
    num_gnn_wins = sum(1 for g in gaps if g > 0)
    num_lgbm_wins = sum(1 for g in gaps if g < 0)

    # Build output object (will be serialized to JSON string per schema)
    output_obj = {
        "trophic_incoherence_q": q,
        "trophic_computation_method": method,
        "trophic_levels": levels,
        "trophic_differences": diffs,
        "domain": schema["domain"],
        "num_tables": struct["num_tables"],
        "num_fk_edges": struct["num_fk_edges"],
        "num_fk_relationships": struct["num_fk_relationships"],
        "multi_edge_count": multi_edge_count,
        "total_rows": schema["total_rows"],
        "total_columns": schema["total_columns"],
        "density": struct["density"],
        "has_cycles": struct["has_cycles"],
        "num_cycles": struct["num_cycles"],
        "cycles_capped": struct.get("cycles_capped"),
        "num_self_loops": struct["num_self_loops"],
        "max_join_depth": struct["max_join_depth"],
        "num_weakly_connected_components": struct["num_weakly_connected_components"],
        "num_strongly_connected_components": struct["num_strongly_connected_components"],
        "is_weakly_connected": struct["is_weakly_connected"],
        "max_in_degree": struct["max_in_degree"],
        "min_in_degree": struct["min_in_degree"],
        "mean_in_degree": struct["mean_in_degree"],
        "max_out_degree": struct["max_out_degree"],
        "min_out_degree": struct["min_out_degree"],
        "mean_out_degree": struct["mean_out_degree"],
        "schema_edges": edges_raw,
        "table_names": table_names,
        "performance_data": perf_formatted,
        "performance_summary": {
            "num_tasks": len(perf_formatted),
            "avg_gnn_minus_lgbm": avg_gap,
            "num_gnn_wins": num_gnn_wins,
            "num_lgbm_wins": num_lgbm_wins,
            "num_tasks_compared": len(gaps),
        },
    }

    # Schema requires input/output as strings, only metadata_* extra fields allowed
    return {
        "input": db_id,
        "output": json.dumps(output_obj, default=str),
        "metadata_fold": "full",
    }


# ══════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════

@logger.catch
def main():
    """Process all RelBench databases and output data_out.json."""
    logger.info(f"Processing {len(SCHEMAS)} RelBench databases...")
    results = []

    for db_id, schema in SCHEMAS.items():
        logger.info(f"{'='*60}")
        logger.info(f"Processing {db_id}...")
        try:
            result = process_one_database(db_id, schema)
            results.append(result)
            out = json.loads(result["output"])
            logger.info(
                f"  SUCCESS: {out['num_tables']} tables, {out['num_fk_edges']} edges, "
                f"q={out['trophic_incoherence_q']}, {out['performance_summary']['num_tasks']} tasks"
            )
        except Exception:
            logger.exception(f"  FAILED processing {db_id}")
            continue

    # Sort by number of tables
    results.sort(key=lambda x: json.loads(x["output"])["num_tables"])

    # Wrap in exp_sel_data_out schema format
    data_out = {
        "metadata": {
            "source": "relbench",
            "description": "Schema graph trophic coherence metrics for RelBench databases",
            "version": "1.0",
            "num_databases": len(results),
            "databases": [r["input"] for r in results],
            "references": [
                "RelBench v1: arxiv 2407.20060 (NeurIPS 2024)",
                "RelBench v2: arxiv 2602.12606",
                "RelGNN: arxiv 2502.06784 (ICML 2025)",
            ],
        },
        "datasets": [
            {
                "dataset": "relbench_schema_graphs",
                "examples": results,
            }
        ],
    }

    # Save
    output_path = Path("full_data_out.json")
    output_path.write_text(json.dumps(data_out, indent=2, default=str))
    logger.info(f"\nSaved {len(results)} databases to {output_path}")

    # Summary table
    logger.info(f"\n{'='*80}")
    logger.info(
        f"{'DB':15s} | {'Tables':>6s} | {'FK Edges':>8s} | {'q':>8s} | "
        f"{'Method':20s} | {'Tasks':>5s} | {'GNN wins':>8s}"
    )
    logger.info(f"{'-'*80}")
    for r in results:
        out = json.loads(r["output"])
        q_val = out["trophic_incoherence_q"]
        q_str = f"{q_val:.4f}" if q_val is not None else "N/A"
        ps = out["performance_summary"]
        logger.info(
            f"{r['input']:15s} | {out['num_tables']:6d} | {out['num_fk_edges']:8d} | "
            f"{q_str:>8s} | {out['trophic_computation_method']:20s} | "
            f"{ps['num_tasks']:5d} | {ps['num_gnn_wins']:>8d}"
        )

    # Check file size
    size_bytes = output_path.stat().st_size
    logger.info(f"\nFile size: {size_bytes / 1024:.1f} KB")

    return results


if __name__ == "__main__":
    main()
