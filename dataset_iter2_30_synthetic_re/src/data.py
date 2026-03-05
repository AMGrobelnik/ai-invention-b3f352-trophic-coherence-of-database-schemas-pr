#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["loguru"]
# ///
"""Convert selected synthetic relational databases to exp_sel_data_out schema.

Selects the best 10 of 30 databases (covering all 6 q-levels) and converts each
target-table row into one example with input (JSON feature string) and output (label).
"""

import json
import sys
from pathlib import Path

from loguru import logger

logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")

WS = Path("/workspace/runs/run__20260304_021914/3_invention_loop/iter_2/gen_art/data_id3_it2__opus")
log_dir = WS / "logs"
log_dir.mkdir(exist_ok=True)
logger.add(str(log_dir / "data.log"), rotation="30 MB", level="DEBUG")

# Best 10 databases selected for:
# - Full coverage of 6 q-levels (0.0, 0.2, 0.25, 0.3, 0.4, 0.5)
# - Lowest q_error (convergence quality)
# - Cross-table accuracy closest to 0.80 target
# - Diversity of in-degree and target node positions
SELECTED_DB_IDS = [
    "q0_seed1",      # q=0.0,  q_err=0.0000, x_acc=0.7914, in_deg=2
    "q0_seed3",      # q=0.0,  q_err=0.0000, x_acc=0.8082, in_deg=2
    "q0.2_seed3",    # q=0.2,  q_err=0.0132, x_acc=0.8018, in_deg=3
    "q0.25_seed0",   # q=0.25, q_err=0.0038, x_acc=0.7889, in_deg=3
    "q0.3_seed1",    # q=0.3,  q_err=0.0015, x_acc=0.7942, in_deg=2
    "q0.3_seed4",    # q=0.3,  q_err=0.0015, x_acc=0.8005, in_deg=4
    "q0.4_seed3",    # q=0.4,  q_err=0.0011, x_acc=0.8006, in_deg=4
    "q0.4_seed0",    # q=0.4,  q_err=0.0020, x_acc=0.7993, in_deg=3
    "q0.5_seed2",    # q=0.5,  q_err=0.0000, x_acc=0.8017, in_deg=4
    "q0.5_seed3",    # q=0.5,  q_err=0.0000, x_acc=0.7838, in_deg=4
]


@logger.catch
def main() -> None:
    data_in_path = WS / "raw_data_out.json"
    data_out_path = WS / "full_data_out.json"

    logger.info(f"Loading {data_in_path}...")
    raw_data = json.loads(data_in_path.read_text())
    logger.info(f"Loaded {len(raw_data)} databases, selecting {len(SELECTED_DB_IDS)}")

    # Index by db_id
    db_by_id = {db["metadata"]["db_id"]: db for db in raw_data}

    datasets = []

    for db_id in SELECTED_DB_IDS:
        if db_id not in db_by_id:
            logger.error(f"Database {db_id} not found!")
            continue

        db = db_by_id[db_id]
        meta = db["metadata"]
        target_table_name = db["output"]["target_table"]
        label_col = db["output"]["label_column"]
        target_rows = db["input"]["tables"][target_table_name]
        schema = db["input"]["schema"]

        # Determine feature columns (exclude pk and label)
        all_cols = list(target_rows[0].keys())
        pk_col = schema["pkey_cols"][target_table_name]
        feature_cols = [c for c in all_cols if c != pk_col and c != label_col]

        examples = []

        for i, row in enumerate(target_rows):
            fold = i % 5

            # Build input: JSON string of feature values (without pk and label)
            input_dict = {col: row[col] for col in feature_cols}
            input_str = json.dumps(input_dict, separators=(",", ":"))

            # Output: label as string
            output_str = str(row[label_col])

            example = {
                "input": input_str,
                "output": output_str,
                "metadata_fold": fold,
                "metadata_row_index": row[pk_col],
                "metadata_db_id": db_id,
                "metadata_target_q": meta["target_q"],
                "metadata_achieved_q": meta["achieved_q"],
                "metadata_task_type": "classification",
                "metadata_n_classes": 2,
                "metadata_feature_names": feature_cols,
                "metadata_target_table": target_table_name,
                "metadata_target_node": meta["target_node"],
                "metadata_target_node_in_degree": meta["target_node_in_degree"],
                "metadata_oracle_single_table_accuracy": meta["oracle_single_table_accuracy"],
                "metadata_oracle_cross_table_accuracy": meta["oracle_cross_table_accuracy"],
                "metadata_noise_sigma": meta["noise_sigma"],
                "metadata_num_tables": meta["num_tables"],
                "metadata_num_edges": meta["num_edges"],
                "metadata_schema_edges": schema["edges"],
                "metadata_trophic_levels": meta["trophic_levels"],
            }
            examples.append(example)

        datasets.append({
            "dataset": db_id,
            "examples": examples,
        })

        logger.info(
            f"  {db_id}: {len(examples)} examples, "
            f"target_q={meta['target_q']:.2f}, achieved_q={meta['achieved_q']:.4f}, "
            f"cross_acc={meta['oracle_cross_table_accuracy']:.3f}"
        )

    output = {
        "metadata": {
            "description": "10 selected synthetic relational databases with controlled trophic incoherence (q in [0, 0.5])",
            "target_q_levels": sorted(set(db_by_id[i]["metadata"]["target_q"] for i in SELECTED_DB_IDS)),
            "selected_from": 30,
            "selected_count": len(datasets),
            "total_examples": sum(len(ds["examples"]) for ds in datasets),
            "generation_method": "simulated_annealing + constructive",
            "schema_params": {"num_tables": 8, "num_edges": 11},
            "selection_criteria": "lowest q_error, cross_acc closest to 0.80, all 6 q-levels covered, diverse in-degree",
            "note": "q=0.1 infeasible with 8 nodes/11 edges (min nonzero q ~ 0.21); adapted levels used",
        },
        "datasets": datasets,
    }

    total_examples = sum(len(ds["examples"]) for ds in datasets)
    logger.info(f"\nTotal: {len(datasets)} datasets, {total_examples} examples")

    # Write with compact JSON to manage file size
    logger.info(f"Writing {data_out_path}...")
    json_str = json.dumps(output, separators=(",", ":"))
    data_out_path.write_text(json_str)
    size_mb = data_out_path.stat().st_size / 1e6
    logger.info(f"Output size: {size_mb:.1f} MB")

    if size_mb > 500:
        logger.warning("File exceeds 500MB! Consider reducing row counts.")

    logger.info("DONE")


if __name__ == "__main__":
    main()
