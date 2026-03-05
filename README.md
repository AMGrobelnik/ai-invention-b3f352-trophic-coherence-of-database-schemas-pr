# AI Invention Research Repository

This repository contains artifacts from an AI-generated research project.

## Research Paper

[![Download PDF](https://img.shields.io/badge/Download-PDF-red)](https://github.com/AMGrobelnik/ai-invention-b3f352-trophic-coherence-of-database-schemas-pr/blob/main/paper.pdf) [![LaTeX Source](https://img.shields.io/badge/LaTeX-Source-orange)](https://github.com/AMGrobelnik/ai-invention-b3f352-trophic-coherence-of-database-schemas-pr/tree/main/paper_latex)

## Quick Start - Interactive Demos

Click the badges below to open notebooks directly in Google Colab:

### Jupyter Notebooks

| Folder | Description | Open in Colab |
|--------|-------------|---------------|
| `dataset_iter1_synthetic_relat` | Synthetic Relational Databases with Controlled Tro... | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AMGrobelnik/ai-invention-b3f352-trophic-coherence-of-database-schemas-pr/blob/main/dataset_iter1_synthetic_relat/demo/data_code_demo.ipynb) |
| `dataset_iter1_relbench_schema` | RelBench Schema Graphs: Trophic Coherence & Struct... | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AMGrobelnik/ai-invention-b3f352-trophic-coherence-of-database-schemas-pr/blob/main/dataset_iter1_relbench_schema/demo/data_code_demo.ipynb) |
| `experiment_iter2_trophic_incoher` | Trophic Incoherence q vs. GNN Advantage: Multi-Met... | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AMGrobelnik/ai-invention-b3f352-trophic-coherence-of-database-schemas-pr/blob/main/experiment_iter2_trophic_incoher/demo/method_code_demo.ipynb) |
| `dataset_iter2_30_synthetic_re` | 30 Synthetic Relational Databases with Controlled ... | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AMGrobelnik/ai-invention-b3f352-trophic-coherence-of-database-schemas-pr/blob/main/dataset_iter2_30_synthetic_re/demo/data_code_demo.ipynb) |
| `experiment_iter2_gnn_learnabilit` | GNN Learnability vs Trophic Coherence: HeteroSAGE,... | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AMGrobelnik/ai-invention-b3f352-trophic-coherence-of-database-schemas-pr/blob/main/experiment_iter2_gnn_learnabilit/demo/method_code_demo.ipynb) |
| `evaluation_iter3_meta_evaluation` | Meta-Evaluation: Final Verdict on Trophic Coherenc... | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AMGrobelnik/ai-invention-b3f352-trophic-coherence-of-database-schemas-pr/blob/main/evaluation_iter3_meta_evaluation/demo/eval_code_demo.ipynb) |
| `experiment_iter3_gnn_learnabilit` | GNN Learnability vs Schema Metrics: 2-Hop Signal +... | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AMGrobelnik/ai-invention-b3f352-trophic-coherence-of-database-schemas-pr/blob/main/experiment_iter3_gnn_learnabilit/demo/method_code_demo.ipynb) |

### Research & Documentation

| Folder | Description | View Research |
|--------|-------------|---------------|
| `research_iter1_relbench_trophi` | RelBench+Trophic... | [![View Research](https://img.shields.io/badge/View-Research-green)](https://github.com/AMGrobelnik/ai-invention-b3f352-trophic-coherence-of-database-schemas-pr/blob/main/research_iter1_relbench_trophi/demo/research_demo.md) |
| `research_iter3_spectral_gap` | Spectral Gap... | [![View Research](https://img.shields.io/badge/View-Research-green)](https://github.com/AMGrobelnik/ai-invention-b3f352-trophic-coherence-of-database-schemas-pr/blob/main/research_iter3_spectral_gap/demo/research_demo.md) |

## Repository Structure

Each artifact has its own folder with source code and demos:

```
.
├── <artifact_id>/
│   ├── src/                     # Full workspace from execution
│   │   ├── method.py            # Main implementation
│   │   ├── method_out.json      # Full output data
│   │   ├── mini_method_out.json # Mini version (3 examples)
│   │   └── ...                  # All execution artifacts
│   └── demo/                    # Self-contained demos
│       └── method_code_demo.ipynb # Colab-ready notebook (code + data inlined)
├── <another_artifact>/
│   ├── src/
│   └── demo/
├── paper/                       # LaTeX paper and PDF
├── figures/                     # Visualizations
└── README.md
```

## Running Notebooks

### Option 1: Google Colab (Recommended)

Click the "Open in Colab" badges above to run notebooks directly in your browser.
No installation required!

### Option 2: Local Jupyter

```bash
# Clone the repo
git clone https://github.com/AMGrobelnik/ai-invention-b3f352-trophic-coherence-of-database-schemas-pr.git
cd ai-invention-b3f352-trophic-coherence-of-database-schemas-pr

# Install dependencies
pip install jupyter

# Run any artifact's demo notebook
jupyter notebook exp_001/demo/
```

## Source Code

The original source files are in each artifact's `src/` folder.
These files may have external dependencies - use the demo notebooks for a self-contained experience.

---
*Generated by AI Inventor Pipeline - Automated Research Generation*
