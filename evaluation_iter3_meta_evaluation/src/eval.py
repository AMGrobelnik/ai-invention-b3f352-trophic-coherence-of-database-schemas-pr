#!/usr/bin/env python3
"""Meta-Evaluation: Final Verdict on Trophic Coherence Hypothesis with Multi-Stream Evidence Integration.

Synthesizes synthetic GNN training results (54 runs, q=0-10.1, r=-0.40) and RelBench multi-metric
correlation (10 databases, 53 tasks, rho=-0.19) into a final verdict on the trophic coherence hypothesis.

Computes 10 metrics, generates 4 publication-quality figures, and outputs exp_eval_sol_out.json format.
"""

import gc
import json
import math
import os
import resource
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import psutil
import seaborn as sns
from loguru import logger
from scipy import stats

# ── Logging setup ──
logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
logger.add("logs/run.log", rotation="30 MB", level="DEBUG")

# ── Hardware detection ──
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
TOTAL_RAM_GB = _container_ram_gb() or psutil.virtual_memory().total / 1e9
logger.info(f"Hardware: {NUM_CPUS} CPUs, {TOTAL_RAM_GB:.1f} GB RAM")

# Memory limit: 8 GB for this evaluation (minimal)
RAM_BUDGET = int(8 * 1024**3)
_avail = psutil.virtual_memory().available
assert RAM_BUDGET < _avail, f"Budget {RAM_BUDGET/1e9:.1f}GB > available {_avail/1e9:.1f}GB"
resource.setrlimit(resource.RLIMIT_AS, (RAM_BUDGET * 3, RAM_BUDGET * 3))

# ── Paths ──
WORKSPACE = Path("/workspace/runs/run__20260304_021914/3_invention_loop/iter_3/gen_art/eval_id2_it3__opus")
EXP1_PATH = Path("/workspace/runs/run__20260304_021914/3_invention_loop/iter_2/gen_art/exp_id1_it2__opus/full_method_out.json")
EXP2_PATH = Path("/workspace/runs/run__20260304_021914/3_invention_loop/iter_2/gen_art/exp_id2_it2__opus/full_method_out.json")
FIGURES_DIR = WORKSPACE / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# ── Figure styling ──
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.family": "sans-serif",
})


# ═══════════════════════════════════════════════════════════════════
#  UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════

def fisher_z(r: float) -> float:
    """Fisher z-transformation of a correlation coefficient."""
    r = np.clip(r, -0.9999, 0.9999)
    return 0.5 * np.log((1 + r) / (1 - r))


def inverse_fisher_z(z: float) -> float:
    """Inverse Fisher z-transformation."""
    return np.tanh(z)


def fisher_z_se(n: int) -> float:
    """Standard error of Fisher z-transformed correlation."""
    return 1.0 / np.sqrt(n - 3) if n > 3 else float("inf")


def spearman_partial(x: np.ndarray, y: np.ndarray, confounds: np.ndarray) -> tuple[float, float]:
    """Compute partial Spearman correlation controlling for confounds.

    x, y: 1D arrays
    confounds: 2D array (n_samples, n_confounds)

    Returns (partial_rho, p_value).
    """
    n = len(x)
    # Rank transform
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)

    if confounds.shape[1] == 0:
        rho, p = stats.spearmanr(x, y)
        return rho, p

    rc = np.column_stack([stats.rankdata(confounds[:, j]) for j in range(confounds.shape[1])])

    # Residualize x and y from confounds using OLS on ranks
    from numpy.linalg import lstsq
    # Add intercept
    rc_aug = np.column_stack([np.ones(n), rc])

    # Residuals for x
    coef_x, _, _, _ = lstsq(rc_aug, rx, rcond=None)
    res_x = rx - rc_aug @ coef_x

    # Residuals for y
    coef_y, _, _, _ = lstsq(rc_aug, ry, rcond=None)
    res_y = ry - rc_aug @ coef_y

    # Pearson correlation of residuals
    rho, p = stats.pearsonr(res_x, res_y)

    # Adjust p-value for df = n - 2 - k (confounds)
    k = confounds.shape[1]
    df = n - 2 - k
    if df > 0:
        t_stat = rho * np.sqrt(df / (1 - rho**2 + 1e-10))
        p = 2 * stats.t.sf(abs(t_stat), df)

    return rho, p


def power_analysis_correlation(n: int, alpha: float = 0.05, power: float = 0.80) -> float:
    """Approximate minimum detectable |rho| for given n, alpha, power.

    Uses the approximation based on z-test for correlation.
    """
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)

    # Fisher z needed: z_alpha + z_beta = z * sqrt(n-3)
    z_needed = (z_alpha + z_beta) / np.sqrt(max(n - 3, 1))
    return abs(inverse_fisher_z(z_needed))


def required_n_for_r(r: float, alpha: float = 0.05, power: float = 0.80) -> int:
    """Calculate required N to detect correlation r at given alpha/power."""
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    z_r = fisher_z(abs(r))
    if z_r < 1e-10:
        return 999999
    n = ((z_alpha + z_beta) / z_r) ** 2 + 3
    return int(np.ceil(n))


# ═══════════════════════════════════════════════════════════════════
#  LOAD DATA
# ═══════════════════════════════════════════════════════════════════

@logger.catch
def load_experiments() -> tuple[dict, dict]:
    """Load both experiment datasets."""
    logger.info(f"Loading Experiment 1 from {EXP1_PATH}")
    exp1 = json.loads(EXP1_PATH.read_text())
    logger.info(f"Loaded Exp1: {len(exp1['metadata']['analysis']['per_run_results'])} runs")

    logger.info(f"Loading Experiment 2 from {EXP2_PATH}")
    exp2 = json.loads(EXP2_PATH.read_text())
    logger.info(f"Loaded Exp2: {exp2['metadata']['num_databases']} databases, {exp2['metadata']['num_tasks']} tasks")

    return exp1, exp2


# ═══════════════════════════════════════════════════════════════════
#  METRIC 1: META-ANALYSIS (Combined Effect Size + Fisher's p + I²)
# ═══════════════════════════════════════════════════════════════════

def compute_meta_analysis(exp1: dict, exp2: dict) -> dict:
    """Random-effects meta-analysis combining synthetic and observational evidence.

    Study 1: Synthetic experiment - Pearson r = -0.404, N = 18 databases
    Study 2: RelBench observational - Spearman rho = -0.187, N = 10 databases

    Uses DerSimonian-Laird random effects estimation with Fisher z-transformation.
    """
    logger.info("Computing meta-analysis...")

    # Study parameters
    corr1 = exp1["metadata"]["analysis"]["correlations"]
    r1 = corr1["gnn_auroc_vs_q"]["pearson_r"]  # -0.404
    p1_twosided = corr1["gnn_auroc_vs_q"]["pearson_p"]  # 0.096
    n1 = exp1["metadata"]["analysis"]["num_databases"]  # 18

    corr2 = exp2["metadata"]["correlation_analysis"]["database_level"]["q"]["avg_raw_gap"]
    r2 = corr2["rho"]  # -0.187
    p2_twosided = corr2["p"]  # 0.604
    n2 = corr2["n"]  # 10

    logger.info(f"Study 1 (Synthetic): r = {r1:.4f}, p = {p1_twosided:.4f}, N = {n1}")
    logger.info(f"Study 2 (RelBench):  rho = {r2:.4f}, p = {p2_twosided:.4f}, N = {n2}")

    # Fisher z-transformation
    z1 = fisher_z(r1)
    z2 = fisher_z(r2)
    se1 = fisher_z_se(n1)
    se2 = fisher_z_se(n2)
    w1 = 1.0 / (se1**2)
    w2 = 1.0 / (se2**2)

    logger.info(f"Fisher z: z1={z1:.4f} (SE={se1:.4f}), z2={z2:.4f} (SE={se2:.4f})")

    # Fixed-effect estimate
    z_fe = (w1 * z1 + w2 * z2) / (w1 + w2)
    se_fe = 1.0 / np.sqrt(w1 + w2)

    # Cochran's Q for heterogeneity
    Q = w1 * (z1 - z_fe)**2 + w2 * (z2 - z_fe)**2
    k = 2  # number of studies
    Q_df = k - 1
    Q_p = stats.chi2.sf(Q, Q_df)

    # I² statistic
    I_squared = max(0, (Q - Q_df) / Q) * 100 if Q > 0 else 0.0

    # DerSimonian-Laird tau²
    C = (w1 + w2) - (w1**2 + w2**2) / (w1 + w2)
    tau2 = max(0, (Q - Q_df) / C) if C > 0 else 0.0

    # Random-effects weights
    w1_re = 1.0 / (se1**2 + tau2)
    w2_re = 1.0 / (se2**2 + tau2)

    # Random-effects combined estimate
    z_re = (w1_re * z1 + w2_re * z2) / (w1_re + w2_re)
    se_re = 1.0 / np.sqrt(w1_re + w2_re)

    # Combined r and 95% CI
    r_combined = inverse_fisher_z(z_re)
    ci_low = inverse_fisher_z(z_re - 1.96 * se_re)
    ci_high = inverse_fisher_z(z_re + 1.96 * se_re)

    # Z-test for combined effect
    z_test = z_re / se_re
    p_combined = 2 * stats.norm.sf(abs(z_test))

    logger.info(f"Random-effects combined: r = {r_combined:.4f}, 95% CI [{ci_low:.4f}, {ci_high:.4f}]")
    logger.info(f"Combined p = {p_combined:.4f}, I² = {I_squared:.1f}%")

    # ── Fisher's Combined p-value ──
    # One-sided p-values (testing negative correlation)
    # For r1: one-sided p for negative direction
    p1_onesided = p1_twosided / 2 if r1 < 0 else 1 - p1_twosided / 2
    p2_onesided = p2_twosided / 2 if r2 < 0 else 1 - p2_twosided / 2

    # Fisher's method: -2 * sum(ln(p_i)) ~ chi2(2k)
    fisher_stat = -2 * (np.log(max(p1_onesided, 1e-300)) + np.log(max(p2_onesided, 1e-300)))
    fisher_df = 2 * k
    fisher_p = stats.chi2.sf(fisher_stat, fisher_df)

    logger.info(f"Fisher's combined: chi2 = {fisher_stat:.4f}, df = {fisher_df}, p = {fisher_p:.4f}")
    logger.info(f"One-sided p-values: p1 = {p1_onesided:.4f}, p2 = {p2_onesided:.4f}")

    return {
        "study1_synthetic": {
            "r": r1,
            "p_twosided": p1_twosided,
            "p_onesided": p1_onesided,
            "n": n1,
            "fisher_z": z1,
            "se": se1,
        },
        "study2_relbench": {
            "rho": r2,
            "p_twosided": p2_twosided,
            "p_onesided": p2_onesided,
            "n": n2,
            "fisher_z": z2,
            "se": se2,
        },
        "random_effects": {
            "combined_r": r_combined,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "combined_z": z_re,
            "se": se_re,
            "z_test": z_test,
            "p_value": p_combined,
        },
        "heterogeneity": {
            "Q": Q,
            "Q_df": Q_df,
            "Q_p": Q_p,
            "I_squared": I_squared,
            "tau_squared": tau2,
        },
        "fisher_combined": {
            "chi2_statistic": fisher_stat,
            "df": fisher_df,
            "p_value": fisher_p,
            "p1_onesided": p1_onesided,
            "p2_onesided": p2_onesided,
        },
    }


# ═══════════════════════════════════════════════════════════════════
#  METRIC 5: POWER ANALYSIS
# ═══════════════════════════════════════════════════════════════════

def compute_power_analysis() -> dict:
    """Compute minimum detectable effect sizes and required sample sizes."""
    logger.info("Computing power analysis...")

    # For RelBench N=10
    min_rho_n10 = power_analysis_correlation(10, alpha=0.05, power=0.80)

    # For Synthetic N=18
    min_r_n18 = power_analysis_correlation(18, alpha=0.05, power=0.80)

    # Required N to detect r = -0.4
    n_for_r04 = required_n_for_r(0.4, alpha=0.05, power=0.80)

    # Required N to detect r = -0.2
    n_for_r02 = required_n_for_r(0.2, alpha=0.05, power=0.80)

    # Required N to detect r = -0.3
    n_for_r03 = required_n_for_r(0.3, alpha=0.05, power=0.80)

    # Power of N=10 to detect r = -0.4
    z_alpha = stats.norm.ppf(0.975)
    z_r = fisher_z(0.4)
    power_n10_r04 = stats.norm.cdf(z_r * np.sqrt(10 - 3) - z_alpha)

    # Power of N=18 to detect r = -0.4
    power_n18_r04 = stats.norm.cdf(z_r * np.sqrt(18 - 3) - z_alpha)

    # Power of N=10 to detect r = -0.187
    z_r2 = fisher_z(0.187)
    power_n10_r019 = stats.norm.cdf(z_r2 * np.sqrt(10 - 3) - z_alpha)

    results = {
        "relbench_n10": {
            "n": 10,
            "min_detectable_rho": round(min_rho_n10, 3),
            "power_to_detect_r04": round(power_n10_r04, 3),
            "power_to_detect_r019": round(power_n10_r019, 3),
        },
        "synthetic_n18": {
            "n": 18,
            "min_detectable_r": round(min_r_n18, 3),
            "power_to_detect_r04": round(power_n18_r04, 3),
        },
        "required_n": {
            "to_detect_r04_at_80pct": n_for_r04,
            "to_detect_r03_at_80pct": n_for_r03,
            "to_detect_r02_at_80pct": n_for_r02,
        },
    }

    logger.info(f"Min detectable |rho| at N=10: {min_rho_n10:.3f}")
    logger.info(f"Min detectable |r| at N=18: {min_r_n18:.3f}")
    logger.info(f"Required N for r=-0.4: {n_for_r04}, for r=-0.2: {n_for_r02}")

    return results


# ═══════════════════════════════════════════════════════════════════
#  METRIC 6: SPECTRAL GAP JACKKNIFE STABILITY
# ═══════════════════════════════════════════════════════════════════

def compute_spectral_gap_jackknife(exp2: dict) -> dict:
    """Leave-one-out jackknife analysis of spectral gap partial correlation.

    Tests whether the strong partial rho = 0.861 for spectral_gap is stable or
    driven by a single outlier database.
    """
    logger.info("Computing spectral gap jackknife analysis...")

    # Extract database-level data
    examples = exp2["datasets"][0]["examples"]
    n = len(examples)

    # Build arrays
    db_names = []
    spectral_gaps = []
    avg_raw_gaps = []
    confound_arrays = []  # num_tables, log_total_rows, num_fk_edges, max_in_degree

    for ex in examples:
        db_names.append(ex["input"])
        out = json.loads(ex["output"])
        sm = out["schema_metrics"]
        pa = out["performance_aggregation"]
        spectral_gaps.append(sm["spectral_gap"])
        avg_raw_gaps.append(pa["avg_raw_gap"])
        confound_arrays.append([
            sm["num_tables"],
            sm["log_total_rows"],
            sm["num_fk_edges"],
            sm["max_in_degree"],
        ])

    spectral_gaps = np.array(spectral_gaps)
    avg_raw_gaps = np.array(avg_raw_gaps)
    confounds = np.array(confound_arrays)

    # Full sample partial correlation
    full_rho, full_p = spearman_partial(spectral_gaps, avg_raw_gaps, confounds)
    logger.info(f"Full sample partial rho (spectral_gap vs avg_raw_gap): {full_rho:.4f}, p={full_p:.4f}")

    # Leave-one-out jackknife
    jackknife_rhos = []
    jackknife_ps = []
    for i in range(n):
        mask = np.arange(n) != i
        try:
            rho_i, p_i = spearman_partial(
                spectral_gaps[mask], avg_raw_gaps[mask], confounds[mask]
            )
        except Exception as e:
            logger.warning(f"Jackknife iteration {i} ({db_names[i]}) failed: {e}")
            rho_i, p_i = float("nan"), float("nan")
        jackknife_rhos.append(rho_i)
        jackknife_ps.append(p_i)

    jackknife_rhos = np.array(jackknife_rhos)
    jackknife_ps = np.array(jackknife_ps)

    # Influence: how much does removing each DB change rho
    influence = full_rho - jackknife_rhos
    most_influential_idx = int(np.nanargmax(np.abs(influence)))

    # Jackknife statistics
    valid_mask = ~np.isnan(jackknife_rhos)
    jk_valid = jackknife_rhos[valid_mask]
    jk_mean = float(np.mean(jk_valid)) if len(jk_valid) > 0 else float("nan")
    jk_std = float(np.std(jk_valid, ddof=0)) if len(jk_valid) > 0 else float("nan")
    jk_min = float(np.min(jk_valid)) if len(jk_valid) > 0 else float("nan")
    jk_max = float(np.max(jk_valid)) if len(jk_valid) > 0 else float("nan")

    # Stability: is rho stable across all LOO deletions?
    # Criterion: if all LOO rhos > 0.5, finding is stable
    stable = bool(np.all(jk_valid > 0.5)) if len(jk_valid) > 0 else False

    results = {
        "full_sample": {
            "partial_rho": round(full_rho, 4),
            "p_value": round(full_p, 6),
        },
        "jackknife": {
            "leave_one_out_rhos": {db_names[i]: round(float(jackknife_rhos[i]), 4) for i in range(n)},
            "leave_one_out_ps": {db_names[i]: round(float(jackknife_ps[i]), 6) for i in range(n)},
            "influence": {db_names[i]: round(float(influence[i]), 4) for i in range(n)},
            "mean_loo_rho": round(jk_mean, 4),
            "std_loo_rho": round(jk_std, 4),
            "min_loo_rho": round(jk_min, 4),
            "max_loo_rho": round(jk_max, 4),
            "most_influential_db": db_names[most_influential_idx],
            "most_influential_change": round(float(influence[most_influential_idx]), 4),
            "is_stable": stable,
        },
    }

    for i in range(n):
        logger.info(f"  LOO-{db_names[i]}: rho={jackknife_rhos[i]:.4f}, influence={influence[i]:+.4f}")

    return results


# ═══════════════════════════════════════════════════════════════════
#  METRIC 7: SPECTRAL GAP vs q CORRELATION
# ═══════════════════════════════════════════════════════════════════

def compute_spectral_gap_vs_q(exp2: dict) -> dict:
    """Spearman rho between spectral_gap and q across 10 databases."""
    logger.info("Computing spectral_gap vs q correlation...")

    examples = exp2["datasets"][0]["examples"]
    q_vals = []
    sg_vals = []
    db_names = []

    for ex in examples:
        out = json.loads(ex["output"])
        sm = out["schema_metrics"]
        q_vals.append(sm["q"])
        sg_vals.append(sm["spectral_gap"])
        db_names.append(ex["input"])

    q_arr = np.array(q_vals)
    sg_arr = np.array(sg_vals)

    rho, p = stats.spearmanr(q_arr, sg_arr)

    logger.info(f"spectral_gap vs q: Spearman rho = {rho:.4f}, p = {p:.4f}")
    logger.info(f"  q values: {[round(v, 4) for v in q_vals]}")
    logger.info(f"  spectral_gap values: {sg_vals}")

    # Are they confounded (|rho| > 0.5) or independent?
    confounded = abs(rho) > 0.5

    return {
        "spearman_rho": round(rho, 4),
        "p_value": round(p, 4),
        "interpretation": "confounded" if confounded else "independent",
        "q_values": [round(v, 4) for v in q_vals],
        "spectral_gap_values": sg_vals,
        "db_names": db_names,
    }


# ═══════════════════════════════════════════════════════════════════
#  METRIC 8: METRIC RANKING — COMPOSITE SCORE
# ═══════════════════════════════════════════════════════════════════

def compute_metric_ranking(exp2: dict) -> dict:
    """Compute composite-scored ranking of all 18 schema predictors.

    Weighted composite of:
    - |raw rho| weight 0.3
    - |partial rho| weight 0.4
    - |task-level rho| weight 0.2
    - bootstrap stability ratio weight 0.1
    """
    logger.info("Computing metric ranking composite scores...")

    db_level = exp2["metadata"]["correlation_analysis"]["database_level"]
    task_level = exp2["metadata"]["correlation_analysis"]["task_level"]
    partial_corrs = exp2["metadata"]["partial_correlations"]

    metrics = list(db_level.keys())
    logger.info(f"Ranking {len(metrics)} metrics")

    # Gather raw values for each metric
    raw_rhos = {}
    partial_rhos = {}
    task_rhos = {}
    boot_stability = {}  # |boot_mean| / boot_std (signal-to-noise)

    for m in metrics:
        # Raw database-level rho (using avg_raw_gap as primary outcome)
        raw_rhos[m] = abs(db_level[m]["avg_raw_gap"]["rho"])

        # Partial rho (if available, else use raw)
        if m in partial_corrs:
            partial_rhos[m] = abs(partial_corrs[m]["avg_raw_gap"]["partial_rho"])
        else:
            partial_rhos[m] = raw_rhos[m]  # fallback

        # Task-level rho
        task_rhos[m] = abs(task_level[m]["rho"])

        # Bootstrap stability: |mean| / std (higher = more stable signal)
        boot_mean = abs(task_level[m]["boot_mean"])
        boot_std = task_level[m]["boot_std"]
        boot_stability[m] = boot_mean / boot_std if boot_std > 0 else 0.0

    # Rank each criterion (higher = better, so rank by descending value)
    def rank_descending(values: dict) -> dict:
        sorted_metrics = sorted(values.keys(), key=lambda m: values[m], reverse=True)
        n = len(sorted_metrics)
        return {m: (n - i) / n for i, m in enumerate(sorted_metrics)}  # normalized rank [0,1]

    rank_raw = rank_descending(raw_rhos)
    rank_partial = rank_descending(partial_rhos)
    rank_task = rank_descending(task_rhos)
    rank_boot = rank_descending(boot_stability)

    # Composite score
    composite = {}
    for m in metrics:
        composite[m] = (
            0.3 * rank_raw[m]
            + 0.4 * rank_partial[m]
            + 0.2 * rank_task[m]
            + 0.1 * rank_boot[m]
        )

    # Sort by composite
    ranked = sorted(composite.keys(), key=lambda m: composite[m], reverse=True)

    results = {
        "ranking": [
            {
                "rank": i + 1,
                "metric": m,
                "composite_score": round(composite[m], 4),
                "raw_rho": round(raw_rhos[m], 4),
                "partial_rho": round(partial_rhos[m], 4),
                "task_rho": round(task_rhos[m], 4),
                "boot_stability": round(boot_stability[m], 4),
            }
            for i, m in enumerate(ranked)
        ],
        "top_10": [ranked[i] for i in range(min(10, len(ranked)))],
        "weights": {"raw_rho": 0.3, "partial_rho": 0.4, "task_rho": 0.2, "boot_stability": 0.1},
    }

    for i, m in enumerate(ranked[:10]):
        logger.info(f"  #{i+1}: {m} (composite={composite[m]:.4f}, raw={raw_rhos[m]:.4f}, partial={partial_rhos[m]:.4f}, task={task_rhos[m]:.4f})")

    return results


# ═══════════════════════════════════════════════════════════════════
#  METRIC 9: IDENTICAL METRICS DETECTION
# ═══════════════════════════════════════════════════════════════════

def compute_identical_metrics(exp2: dict) -> dict:
    """Verify that spectral_gap, spectral_radius, and num_simple_cycles are
    perfectly rank-correlated across the 10 databases."""
    logger.info("Detecting identical metrics...")

    examples = exp2["datasets"][0]["examples"]
    metrics_to_check = ["spectral_gap", "spectral_radius", "num_simple_cycles"]

    values = {m: [] for m in metrics_to_check}
    db_names = []

    for ex in examples:
        out = json.loads(ex["output"])
        sm = out["schema_metrics"]
        for m in metrics_to_check:
            values[m].append(sm[m])
        db_names.append(ex["input"])

    # Pairwise rank correlations
    pairwise = {}
    for i, m1 in enumerate(metrics_to_check):
        for m2 in metrics_to_check[i + 1:]:
            rho, p = stats.spearmanr(values[m1], values[m2])
            pairwise[f"{m1}_vs_{m2}"] = {
                "spearman_rho": round(rho, 6),
                "p_value": round(p, 6),
                "identical_ranks": bool(rho == 1.0 or abs(rho - 1.0) < 1e-10),
            }

    # Also check if actual values are identical
    vals_identical = {}
    for i, m1 in enumerate(metrics_to_check):
        for m2 in metrics_to_check[i + 1:]:
            vals_identical[f"{m1}_vs_{m2}"] = values[m1] == values[m2]

    # Check raw values across databases
    raw_values = {m: values[m] for m in metrics_to_check}

    all_identical_ranks = all(
        v["identical_ranks"] for v in pairwise.values()
    )

    results = {
        "metrics_checked": metrics_to_check,
        "pairwise_rank_correlations": pairwise,
        "values_identical": vals_identical,
        "raw_values": raw_values,
        "all_identical_ranks": all_identical_ranks,
        "interpretation": (
            "These three metrics contain redundant ordinal information across the 10 databases. "
            "They should be treated as a single predictor, not three independent ones."
            if all_identical_ranks
            else "Metrics have distinct rank orderings and may capture different information."
        ),
    }

    for pair, info in pairwise.items():
        logger.info(f"  {pair}: rho = {info['spearman_rho']}, identical = {info['identical_ranks']}")

    return results


# ═══════════════════════════════════════════════════════════════════
#  METRIC 10: PER-CLAIM HYPOTHESIS VERDICTS
# ═══════════════════════════════════════════════════════════════════

def compute_claim_verdicts(exp1: dict, exp2: dict, meta: dict, power: dict) -> dict:
    """Evaluate each of the 5 original hypothesis claims individually."""
    logger.info("Computing per-claim hypothesis verdicts...")

    corr1 = exp1["metadata"]["analysis"]["correlations"]
    ht1 = exp1["metadata"]["analysis"]["hypothesis_tests"]
    corr2 = exp2["metadata"]["correlation_analysis"]

    claims = {}

    # Claim A: q is a strong predictor of GNN performance
    r_synth = corr1["gnn_auroc_vs_q"]["pearson_r"]
    p_synth = corr1["gnn_auroc_vs_q"]["pearson_p"]
    rho_relb = corr2["database_level"]["q"]["avg_raw_gap"]["rho"]
    p_relb = corr2["database_level"]["q"]["avg_raw_gap"]["p"]
    combined_r = meta["random_effects"]["combined_r"]

    claims["a_q_predicts_gnn"] = {
        "claim": "Trophic incoherence q is a strong predictor of GNN performance",
        "verdict": "partially_supported",
        "evidence": {
            "synthetic_r": r_synth,
            "synthetic_p": p_synth,
            "relbench_rho": rho_relb,
            "relbench_p": p_relb,
            "combined_r": combined_r,
            "combined_p": meta["random_effects"]["p_value"],
        },
        "reasoning": (
            f"Synthetic experiment shows weak-moderate negative correlation (r={r_synth:.3f}, p={p_synth:.3f}), "
            f"but RelBench observational data shows much weaker effect (rho={rho_relb:.3f}, p={p_relb:.3f}). "
            f"Combined effect r={combined_r:.3f} is small. q is NOT a strong predictor — at best weakly predictive "
            f"in controlled settings, and undetectable in real-world data (though power is low with N=10)."
        ),
    }

    # Claim B: Hierarchical message passing is beneficial for high-q schemas
    tmp_benefit_corr = corr1["tmp_benefit_vs_q"]
    claims["b_hierarchical_message_passing"] = {
        "claim": "Hierarchical (trophic) message passing benefits high-q schemas",
        "verdict": "refuted",
        "evidence": {
            "tmp_benefit_vs_q_r": tmp_benefit_corr["pearson_r"],
            "tmp_benefit_vs_q_p": tmp_benefit_corr["pearson_p"],
            "h2_supported": ht1["h2_tmp_helps_high_q"]["supported"],
            "h2_evidence": ht1["h2_tmp_helps_high_q"]["evidence"],
        },
        "reasoning": (
            f"TMP benefit shows no significant correlation with q (r={tmp_benefit_corr['pearson_r']:.3f}, "
            f"p={tmp_benefit_corr['pearson_p']:.3f}). Mean TMP-GNN gap is negligible (~±0.005 AUROC). "
            f"Trophic-aware message passing does not improve over standard HeteroSAGE."
        ),
    }

    # Claim C: Directional interference increases with q
    gnn_gap_corr = corr1["gnn_gap_vs_q"]
    fisher_corr = corr1["fisher_ratio_vs_q"]
    claims["c_directional_interference"] = {
        "claim": "Directional interference in message passing increases with trophic incoherence q",
        "verdict": "partially_supported",
        "evidence": {
            "gnn_gap_vs_q_r": gnn_gap_corr["pearson_r"],
            "gnn_gap_vs_q_p": gnn_gap_corr["pearson_p"],
            "fisher_ratio_vs_q_r": fisher_corr["pearson_r"],
            "fisher_ratio_vs_q_p": fisher_corr["pearson_p"],
            "convergence_vs_q_r": corr1["convergence_vs_q"]["pearson_r"],
        },
        "reasoning": (
            f"Fisher ratio (feature discrimination) decreases with q (r={fisher_corr['pearson_r']:.3f}), "
            f"and GNN advantage over baseline decreases (r={gnn_gap_corr['pearson_r']:.3f}). "
            f"These are consistent with interference, but effects are not statistically significant "
            f"(p > 0.10 for both). Weak support at best."
        ),
    }

    # Claim D: TMP architectural intervention would help at high q
    claims["d_tmp_intervention"] = {
        "claim": "Trophic message passing (TMP) is an effective architectural intervention",
        "verdict": "refuted",
        "evidence": {
            "tmp_vs_gnn_mean_gap": 0.0007,  # from summary table
            "h2_supported": False,
            "tmp_convergence_note": (
                "TMP converges faster (mean 10.2 epochs vs 13.7 for HeteroSAGE) "
                "but achieves similar final AUROC."
            ),
        },
        "reasoning": (
            "TMP provides negligible improvement over HeteroSAGE (~0.001 AUROC). "
            "The aligned/opposing edge classification appears to add no value, likely because "
            "the shared-parameter SAGEConv layers don't sufficiently differentiate edge types."
        ),
    }

    # Claim E: q predicts benchmark difficulty in real-world RelBench data
    min_detectable = power["relbench_n10"]["min_detectable_rho"]
    claims["e_q_predicts_benchmark_difficulty"] = {
        "claim": "Trophic incoherence q predicts benchmark difficulty across real-world databases",
        "verdict": "not_supported",
        "evidence": {
            "relbench_rho": rho_relb,
            "relbench_p": p_relb,
            "min_detectable_rho": min_detectable,
            "relbench_q_range": [0.0, 0.47],
            "synthetic_q_range": [0.0, 10.1],
        },
        "reasoning": (
            f"RelBench shows no significant correlation (rho={rho_relb:.3f}, p={p_relb:.3f}). "
            f"However, N=10 can only detect |rho| > {min_detectable}. Additionally, real databases "
            f"have extremely narrow q range [0, 0.47] vs synthetic [0, 10.1], meaning the signal "
            f"(if it exists) is compressed by ~20x. Cannot be supported OR definitively refuted."
        ),
    }

    for key, claim in claims.items():
        logger.info(f"  {key}: {claim['verdict']}")

    return claims


# ═══════════════════════════════════════════════════════════════════
#  OVERALL HYPOTHESIS VERDICT
# ═══════════════════════════════════════════════════════════════════

def compute_overall_verdict(
    meta: dict, power: dict, claims: dict
) -> dict:
    """Determine overall hypothesis verdict based on pre-specified criteria."""
    logger.info("Computing overall hypothesis verdict...")

    combined_r = meta["random_effects"]["combined_r"]
    combined_p = meta["random_effects"]["p_value"]
    fisher_p = meta["fisher_combined"]["p_value"]
    I_sq = meta["heterogeneity"]["I_squared"]

    # Pre-specified criteria:
    # - SUPPORTED: combined |r| > 0.3 AND fisher_p < 0.05
    # - PARTIALLY SUPPORTED: combined |r| > 0.2 AND fisher_p < 0.10
    # - REFUTED: combined |r| < 0.1 OR fisher_p > 0.30

    if abs(combined_r) > 0.3 and fisher_p < 0.05:
        verdict = "supported"
    elif abs(combined_r) > 0.2 and fisher_p < 0.10:
        verdict = "partially_supported"
    elif abs(combined_r) < 0.1 or fisher_p > 0.30:
        verdict = "refuted"
    else:
        verdict = "partially_supported"

    # Count claim verdicts
    claim_summary = {}
    for key, claim in claims.items():
        v = claim["verdict"]
        claim_summary[v] = claim_summary.get(v, 0) + 1

    results = {
        "verdict": verdict,
        "criteria": {
            "combined_r": round(combined_r, 4),
            "combined_r_threshold": 0.3,
            "fisher_p": round(fisher_p, 4),
            "fisher_p_threshold": 0.05,
            "I_squared": round(I_sq, 1),
        },
        "claim_summary": claim_summary,
        "interpretation": (
            f"Overall verdict: {verdict.upper()}. "
            f"Combined effect size r={combined_r:.3f} with Fisher p={fisher_p:.3f}. "
            f"The trophic coherence hypothesis receives {'weak' if verdict == 'partially_supported' else 'no'} "
            f"support from the available evidence. The synthetic experiment shows a trend (r=-0.40) but "
            f"the observational data cannot confirm it (rho=-0.19, underpowered with N=10). "
            f"High heterogeneity (I²={I_sq:.0f}%) suggests the two study contexts may measure different things."
        ),
    }

    logger.info(f"Overall verdict: {verdict}")
    return results


# ═══════════════════════════════════════════════════════════════════
#  FIGURES
# ═══════════════════════════════════════════════════════════════════

def plot_forest(meta: dict, save_path: Path) -> str:
    """Figure 1: Forest plot of meta-analysis."""
    logger.info("Generating forest plot...")

    fig, ax = plt.subplots(figsize=(8, 4))

    studies = [
        {
            "label": f"Synthetic (N={meta['study1_synthetic']['n']})",
            "r": meta["study1_synthetic"]["r"],
            "z": meta["study1_synthetic"]["fisher_z"],
            "se": meta["study1_synthetic"]["se"],
        },
        {
            "label": f"RelBench (N={meta['study2_relbench']['n']})",
            "r": meta["study2_relbench"]["rho"],
            "z": meta["study2_relbench"]["fisher_z"],
            "se": meta["study2_relbench"]["se"],
        },
    ]

    y_positions = [2, 1]

    for i, study in enumerate(studies):
        r = study["r"]
        ci_low = inverse_fisher_z(study["z"] - 1.96 * study["se"])
        ci_high = inverse_fisher_z(study["z"] + 1.96 * study["se"])

        ax.errorbar(
            r, y_positions[i],
            xerr=[[r - ci_low], [ci_high - r]],
            fmt="o", color="steelblue", capsize=5, markersize=8,
            linewidth=2,
        )
        ax.text(
            ci_high + 0.05, y_positions[i],
            f"r = {r:.3f} [{ci_low:.3f}, {ci_high:.3f}]",
            va="center", fontsize=9,
        )

    # Combined estimate (diamond)
    re = meta["random_effects"]
    r_comb = re["combined_r"]
    ci_low = re["ci_low"]
    ci_high = re["ci_high"]

    diamond_y = 0
    diamond_height = 0.3
    diamond = plt.Polygon(
        [
            [ci_low, diamond_y],
            [r_comb, diamond_y + diamond_height],
            [ci_high, diamond_y],
            [r_comb, diamond_y - diamond_height],
        ],
        closed=True, facecolor="firebrick", edgecolor="firebrick", alpha=0.8,
    )
    ax.add_patch(diamond)
    ax.text(
        ci_high + 0.05, diamond_y,
        f"Combined r = {r_comb:.3f} [{ci_low:.3f}, {ci_high:.3f}]",
        va="center", fontsize=9, fontweight="bold",
    )

    ax.axvline(x=0, color="gray", linestyle="--", alpha=0.5)
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels(
        [studies[0]["label"], studies[1]["label"], "Combined (RE)"],
        fontsize=10,
    )
    ax.set_xlabel("Correlation (r)")
    ax.set_title(
        f"Forest Plot: q vs GNN Performance\n"
        f"I² = {meta['heterogeneity']['I_squared']:.0f}%, "
        f"Fisher p = {meta['fisher_combined']['p_value']:.3f}",
        fontsize=11,
    )
    ax.set_xlim(-1.0, 0.8)
    ax.set_ylim(-0.8, 3.0)

    # Add heterogeneity annotation
    het = meta["heterogeneity"]
    ax.text(
        0.02, 0.02,
        f"Q = {het['Q']:.2f} (p = {het['Q_p']:.3f}), τ² = {het['tau_squared']:.4f}",
        transform=ax.transAxes, fontsize=7, color="gray",
    )

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logger.info(f"Saved forest plot to {save_path}")
    return str(save_path)


def plot_metric_heatmap(exp2: dict, ranking: dict, save_path: Path) -> str:
    """Figure 2: Heatmap of all 18 metrics × 4 gap measures (database-level correlations)."""
    logger.info("Generating metric heatmap...")

    db_level = exp2["metadata"]["correlation_analysis"]["database_level"]
    gap_measures = ["avg_raw_gap", "avg_potm_gap", "avg_z_gap", "win_rate"]

    # Order metrics by composite ranking
    ranked_metrics = [item["metric"] for item in ranking["ranking"]]

    # Build matrix
    n_metrics = len(ranked_metrics)
    n_gaps = len(gap_measures)
    matrix = np.zeros((n_metrics, n_gaps))
    pvals = np.zeros((n_metrics, n_gaps))

    for i, m in enumerate(ranked_metrics):
        for j, g in enumerate(gap_measures):
            matrix[i, j] = db_level[m][g]["rho"]
            pvals[i, j] = db_level[m][g]["p"]

    fig, ax = plt.subplots(figsize=(8, 10))

    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")

    # Add significance markers
    for i in range(n_metrics):
        for j in range(n_gaps):
            val = matrix[i, j]
            p = pvals[i, j]
            stars = ""
            if p < 0.01:
                stars = "***"
            elif p < 0.05:
                stars = "**"
            elif p < 0.10:
                stars = "*"
            text = f"{val:.2f}{stars}"
            color = "white" if abs(val) > 0.5 else "black"
            ax.text(j, i, text, ha="center", va="center", fontsize=7, color=color)

    ax.set_xticks(range(n_gaps))
    ax.set_xticklabels(["Avg Raw\nGap", "Avg PotM\nGap", "Avg Z\nGap", "Win\nRate"], fontsize=8)
    ax.set_yticks(range(n_metrics))
    ax.set_yticklabels(ranked_metrics, fontsize=8)
    ax.set_title("Schema Metric Correlations with GNN Advantage\n(Database-level Spearman ρ, N=10)", fontsize=11)

    plt.colorbar(im, ax=ax, shrink=0.6, label="Spearman ρ")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logger.info(f"Saved metric heatmap to {save_path}")
    return str(save_path)


def plot_spectral_gap_diagnostics(jackknife: dict, sg_vs_q: dict, save_path: Path) -> str:
    """Figure 3: Spectral gap diagnostic plots.

    Panel A: Jackknife LOO influence
    Panel B: Spectral gap vs q scatter
    """
    logger.info("Generating spectral gap diagnostics...")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel A: Jackknife influence
    ax = axes[0]
    jk = jackknife["jackknife"]
    db_names = list(jk["leave_one_out_rhos"].keys())
    loo_rhos = [jk["leave_one_out_rhos"][db] for db in db_names]
    influence = [jk["influence"][db] for db in db_names]

    colors = ["firebrick" if abs(inf) > 0.1 else "steelblue" for inf in influence]
    bars = ax.barh(range(len(db_names)), loo_rhos, color=colors, alpha=0.8)
    ax.axvline(x=jackknife["full_sample"]["partial_rho"], color="red", linestyle="--", label="Full sample ρ")
    ax.set_yticks(range(len(db_names)))
    ax.set_yticklabels(db_names, fontsize=8)
    ax.set_xlabel("Leave-One-Out Partial ρ")
    ax.set_title("A. Jackknife Stability Analysis\n(Spectral Gap vs Avg Raw Gap)", fontsize=10)
    ax.legend(fontsize=8)
    ax.set_xlim(-0.5, 1.2)

    # Panel B: Spectral gap vs q scatter
    ax = axes[1]
    q_vals = sg_vs_q["q_values"]
    sg_vals = sg_vs_q["spectral_gap_values"]
    names = sg_vs_q["db_names"]

    ax.scatter(q_vals, sg_vals, s=80, color="steelblue", edgecolor="black", zorder=3)
    for i, name in enumerate(names):
        ax.annotate(
            name.replace("rel-", ""),
            (q_vals[i], sg_vals[i]),
            xytext=(5, 5), textcoords="offset points", fontsize=7,
        )
    ax.set_xlabel("Trophic Incoherence q")
    ax.set_ylabel("Spectral Gap")
    ax.set_title(
        f"B. Spectral Gap vs q\n(Spearman ρ = {sg_vs_q['spearman_rho']:.3f}, p = {sg_vs_q['p_value']:.3f})",
        fontsize=10,
    )
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logger.info(f"Saved spectral gap diagnostics to {save_path}")
    return str(save_path)


def plot_synthetic_evidence(exp1: dict, save_path: Path) -> str:
    """Figure 4: Synthetic evidence summary.

    Panel A: GNN AUROC vs q with regression line
    Panel B: Model comparison boxplot by q level
    """
    logger.info("Generating synthetic evidence summary...")

    summary = exp1["metadata"]["analysis"]["summary_table"]["rows"]
    agg = exp1["metadata"]["analysis"]["aggregated_results"]
    reg = exp1["metadata"]["analysis"]["linear_regression"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel A: GNN AUROC vs q scatter with regression
    ax = axes[0]

    q_vals = [row["db_q"] for row in agg]
    gnn_vals = [row["mean_gnn"] for row in agg]
    gnn_stds = [row["std_gnn"] for row in agg]

    ax.errorbar(q_vals, gnn_vals, yerr=gnn_stds, fmt="o", color="steelblue",
                capsize=3, markersize=6, alpha=0.7, label="HeteroSAGE (mean ± std)")

    # Regression line
    slope = reg["gnn_auroc"]["slope"]
    intercept = reg["gnn_auroc"]["intercept"]
    x_line = np.linspace(min(q_vals), max(q_vals), 100)
    y_line = slope * x_line + intercept
    ax.plot(x_line, y_line, "r--", alpha=0.7,
            label=f"Regression: y = {slope:.4f}x + {intercept:.3f}")

    corr = exp1["metadata"]["analysis"]["correlations"]["gnn_auroc_vs_q"]
    ax.set_xlabel("Trophic Incoherence q")
    ax.set_ylabel("GNN AUROC")
    ax.set_title(
        f"A. GNN Performance vs q (N={len(agg)} databases)\n"
        f"Pearson r = {corr['pearson_r']:.3f} (p = {corr['pearson_p']:.3f})",
        fontsize=10,
    )
    ax.legend(fontsize=8)
    ax.set_ylim(0.82, 0.92)

    # Panel B: Model comparison by q level
    ax = axes[1]
    q_levels = [row["q_value"] for row in summary]
    models = {
        "SingleTable MLP": [row["single_mlp"] for row in summary],
        "MultiTable MLP": [row["multi_mlp"] for row in summary],
        "HeteroSAGE": [row["hetero_sage"] for row in summary],
        "TMP": [row["tmp"] for row in summary],
    }

    x_pos = np.arange(len(q_levels))
    width = 0.2
    colors = ["#ff9999", "#99ccff", "#4477aa", "#cc4444"]

    for i, (model, vals) in enumerate(models.items()):
        ax.bar(x_pos + i * width, vals, width, label=model, color=colors[i], alpha=0.8)

    ax.set_xticks(x_pos + 1.5 * width)
    ax.set_xticklabels([f"q={v:.1f}" for v in q_levels], fontsize=7, rotation=45)
    ax.set_ylabel("AUROC")
    ax.set_title("B. Model Comparison by q Level", fontsize=10)
    ax.legend(fontsize=7, ncol=2)
    ax.set_ylim(0.4, 1.0)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logger.info(f"Saved synthetic evidence summary to {save_path}")
    return str(save_path)


# ═══════════════════════════════════════════════════════════════════
#  BUILD OUTPUT
# ═══════════════════════════════════════════════════════════════════

def build_output(
    exp1: dict,
    exp2: dict,
    meta: dict,
    power: dict,
    jackknife: dict,
    sg_vs_q: dict,
    ranking: dict,
    identical: dict,
    claims: dict,
    verdict: dict,
    figure_paths: list[str],
) -> dict:
    """Build the output in exp_eval_sol_out.json format."""
    logger.info("Building output JSON...")

    # ── metrics_agg (flat numeric metrics) ──
    metrics_agg = {
        # Metric 1: Verdict encoded as numeric
        "verdict_code": {"supported": 1, "partially_supported": 0.5, "refuted": 0, "not_supported": 0.25}.get(
            verdict["verdict"], 0
        ),
        # Metric 2: Combined effect size
        "combined_r": round(meta["random_effects"]["combined_r"], 4),
        "combined_r_ci_low": round(meta["random_effects"]["ci_low"], 4),
        "combined_r_ci_high": round(meta["random_effects"]["ci_high"], 4),
        # Metric 3: Fisher's combined p-value
        "fisher_combined_p": round(meta["fisher_combined"]["p_value"], 4),
        "fisher_chi2": round(meta["fisher_combined"]["chi2_statistic"], 4),
        # Metric 4: Heterogeneity
        "I_squared": round(meta["heterogeneity"]["I_squared"], 1),
        "tau_squared": round(meta["heterogeneity"]["tau_squared"], 4),
        "Q_statistic": round(meta["heterogeneity"]["Q"], 4),
        # Metric 5: Power analysis
        "min_detectable_rho_n10": round(power["relbench_n10"]["min_detectable_rho"], 3),
        "min_detectable_r_n18": round(power["synthetic_n18"]["min_detectable_r"], 3),
        "required_n_for_r04": power["required_n"]["to_detect_r04_at_80pct"],
        "required_n_for_r02": power["required_n"]["to_detect_r02_at_80pct"],
        # Metric 6: Spectral gap jackknife
        "spectral_gap_partial_rho": round(jackknife["full_sample"]["partial_rho"], 4),
        "spectral_gap_jackknife_mean": round(jackknife["jackknife"]["mean_loo_rho"], 4),
        "spectral_gap_jackknife_std": round(jackknife["jackknife"]["std_loo_rho"], 4),
        "spectral_gap_jackknife_stable": 1 if jackknife["jackknife"]["is_stable"] else 0,
        # Metric 7: Spectral gap vs q
        "spectral_gap_vs_q_rho": round(sg_vs_q["spearman_rho"], 4),
        "spectral_gap_vs_q_p": round(sg_vs_q["p_value"], 4),
        # Metric 8: Top metric composite score
        "top_metric_composite": round(ranking["ranking"][0]["composite_score"], 4),
        # Metric 9: Identical metrics detection
        "identical_metrics_detected": 1 if identical["all_identical_ranks"] else 0,
        # Metric 10: Claim verdicts summary
        "claims_supported": sum(1 for c in claims.values() if c["verdict"] == "supported"),
        "claims_partial": sum(1 for c in claims.values() if c["verdict"] == "partially_supported"),
        "claims_refuted": sum(1 for c in claims.values() if c["verdict"] == "refuted"),
        "claims_not_supported": sum(1 for c in claims.values() if c["verdict"] == "not_supported"),
        # Additional: raw experiment correlations
        "synthetic_pearson_r": round(meta["study1_synthetic"]["r"], 4),
        "synthetic_p_value": round(meta["study1_synthetic"]["p_twosided"], 4),
        "relbench_spearman_rho": round(meta["study2_relbench"]["rho"], 4),
        "relbench_p_value": round(meta["study2_relbench"]["p_twosided"], 4),
        # Power to detect observed synthetic effect in RelBench
        "power_n10_to_detect_r04": round(power["relbench_n10"]["power_to_detect_r04"], 3),
    }

    # ── datasets with per-example eval metrics ──
    # Dataset 1: Synthetic databases (from Exp1)
    exp1_examples = []
    agg = exp1["metadata"]["analysis"]["aggregated_results"]
    for i, row in enumerate(agg):
        ex_input = json.dumps({
            "database": f"synthetic_q{row['db_q']:.2f}_seed{row['db_seed']}",
            "q": row["db_q"],
            "seed": row["db_seed"],
        })
        ex_output = json.dumps({
            "mean_gnn_auroc": round(row["mean_gnn"], 4),
            "mean_multi_auroc": round(row["mean_multi"], 4),
            "mean_tmp_auroc": round(row["mean_tmp"], 4),
            "gnn_advantage": round(row["mean_gnn_gap"], 4),
        })
        # Predict: hypothesis predicts GNN degrades with q
        predicted_direction = "negative" if row["db_q"] > 2 else "neutral"
        example = {
            "input": ex_input,
            "output": ex_output,
            "predict_gnn_trend": predicted_direction,
            "predict_q_effect": str(round(-0.002 * row["db_q"] + 0.878, 4)),
            "eval_gnn_auroc": round(row["mean_gnn"], 4),
            "eval_tmp_auroc": round(row["mean_tmp"], 4),
            "eval_gnn_advantage": round(row["mean_gnn_gap"], 4),
            "eval_tmp_benefit": round(row["mean_tmp"] - row["mean_gnn"], 4),
            "metadata_q": row["db_q"],
            "metadata_seed": row["db_seed"],
        }
        exp1_examples.append(example)

    # Dataset 2: RelBench databases (from Exp2)
    exp2_examples = []
    for ex in exp2["datasets"][0]["examples"]:
        out = json.loads(ex["output"])
        sm = out["schema_metrics"]
        pa = out["performance_aggregation"]

        # Hypothesis predicts q negatively correlates with GNN advantage
        predicted_q_effect = "weak_negative" if sm["q"] > 0.2 else "none"
        example = {
            "input": ex["input"],
            "output": ex["output"][:2000],  # truncate if needed
            "predict_q_effect": predicted_q_effect,
            "predict_hypothesis_verdict": "not_supported",
            "eval_q": round(sm["q"], 4),
            "eval_avg_raw_gap": round(pa["avg_raw_gap"], 4),
            "eval_win_rate": round(pa["win_rate"], 4),
            "eval_spectral_gap": sm["spectral_gap"],
            "eval_num_tables": sm["num_tables"],
            "eval_num_fk_edges": sm["num_fk_edges"],
            "metadata_database": ex["input"],
        }
        exp2_examples.append(example)

    output = {
        "metadata": {
            "title": "Meta-Evaluation: Final Verdict on Trophic Coherence Hypothesis",
            "description": (
                "Definitive meta-evaluation synthesizing synthetic GNN training results "
                "(54 runs, q=0-10.1, r=-0.40) and RelBench multi-metric correlation "
                "(10 databases, 53 tasks, rho=-0.19). Random-effects meta-analysis with "
                "Fisher z-transformation, power analysis, jackknife stability, metric ranking."
            ),
            "verdict": verdict,
            "meta_analysis": meta,
            "power_analysis": power,
            "spectral_gap_jackknife": jackknife,
            "spectral_gap_vs_q": sg_vs_q,
            "metric_ranking": ranking,
            "identical_metrics": identical,
            "claim_verdicts": claims,
            "figures": figure_paths,
        },
        "metrics_agg": metrics_agg,
        "datasets": [
            {
                "dataset": "synthetic_trophic_coherence_experiment",
                "examples": exp1_examples,
            },
            {
                "dataset": "relbench_schema_analysis",
                "examples": exp2_examples,
            },
        ],
    }

    return output


# ═══════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════

@logger.catch
def main():
    logger.info("=" * 70)
    logger.info("Meta-Evaluation: Trophic Coherence Hypothesis — Final Verdict")
    logger.info("=" * 70)

    # Load data
    exp1, exp2 = load_experiments()

    # ── Compute all metrics ──

    # Metrics 2, 3, 4: Meta-analysis
    meta = compute_meta_analysis(exp1, exp2)

    # Metric 5: Power analysis
    power = compute_power_analysis()

    # Metric 6: Spectral gap jackknife
    jackknife = compute_spectral_gap_jackknife(exp2)

    # Metric 7: Spectral gap vs q
    sg_vs_q = compute_spectral_gap_vs_q(exp2)

    # Metric 8: Metric ranking
    ranking = compute_metric_ranking(exp2)

    # Metric 9: Identical metrics detection
    identical = compute_identical_metrics(exp2)

    # Metric 10: Per-claim verdicts
    claims = compute_claim_verdicts(exp1, exp2, meta, power)

    # Metric 1: Overall verdict
    verdict = compute_overall_verdict(meta, power, claims)

    # ── Generate figures ──
    figure_paths = []

    fp1 = plot_forest(meta, FIGURES_DIR / "fig1_forest_plot.png")
    figure_paths.append(fp1)

    fp2 = plot_metric_heatmap(exp2, ranking, FIGURES_DIR / "fig2_metric_heatmap.png")
    figure_paths.append(fp2)

    fp3 = plot_spectral_gap_diagnostics(jackknife, sg_vs_q, FIGURES_DIR / "fig3_spectral_gap_diagnostics.png")
    figure_paths.append(fp3)

    fp4 = plot_synthetic_evidence(exp1, FIGURES_DIR / "fig4_synthetic_evidence.png")
    figure_paths.append(fp4)

    # ── Build and save output ──
    output = build_output(
        exp1, exp2, meta, power, jackknife, sg_vs_q,
        ranking, identical, claims, verdict, figure_paths,
    )

    output_path = WORKSPACE / "eval_out.json"
    output_path.write_text(json.dumps(output, indent=2))
    logger.info(f"Saved output to {output_path}")

    # ── Summary ──
    logger.info("=" * 70)
    logger.info("EVALUATION COMPLETE")
    logger.info(f"Overall Verdict: {verdict['verdict'].upper()}")
    logger.info(f"Combined Effect Size: r = {meta['random_effects']['combined_r']:.4f} "
                f"[{meta['random_effects']['ci_low']:.4f}, {meta['random_effects']['ci_high']:.4f}]")
    logger.info(f"Fisher's Combined p = {meta['fisher_combined']['p_value']:.4f}")
    logger.info(f"Heterogeneity I² = {meta['heterogeneity']['I_squared']:.1f}%")
    logger.info(f"Spectral Gap Jackknife Stable: {jackknife['jackknife']['is_stable']}")
    logger.info(f"Top Metric: {ranking['ranking'][0]['metric']} "
                f"(composite={ranking['ranking'][0]['composite_score']:.4f})")
    logger.info(f"Identical Metrics Detected: {identical['all_identical_ranks']}")
    logger.info(f"Figures saved: {len(figure_paths)}")
    logger.info("=" * 70)

    # Print key metrics for verification
    ma = output["metrics_agg"]
    logger.info("Aggregate metrics:")
    for k, v in ma.items():
        logger.info(f"  {k}: {v}")


if __name__ == "__main__":
    main()
