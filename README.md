# Graph-Based Botnet Detection Using GNNs on CTU-13

A machine learning pipeline for detecting botnet-infected hosts in network traffic using graph-based data mining. This project compares classical ML classifiers against a custom GraphSAGE model that leverages network communication topology for detection.

**Course:** CPTS 434 — Neural Network Design and Application, Washington State University  
**Author:** Puumaaya Tahiru

---

## Overview

Traditional intrusion detection systems analyze traffic at the individual flow level and miss the relational structure of botnet behavior. This project models network traffic as a directed graph (IP addresses as nodes, flows as edges) and uses a Graph Neural Network to detect botnet-infected hosts based on their structural position in the communication graph.

**Key finding:** GraphSAGE achieves perfect within-scenario detection (AUC = 1.0), while Random Forest provides the best cross-scenario generalization (PR-AUC = 0.854). Cross-scenario GNN generalization remains an open challenge due to domain shift between network captures.

---

## Results

| Model | ROC-AUC | PR-AUC | Precision | Recall |
|---|---|---|---|---|
| Logistic Regression | 0.982 | 0.290 | 0.125 | 0.994 |
| Random Forest | 0.969 | 0.854 | 0.431 | 0.941 |
| GraphSAGE (within-scenario) | 1.000 | 1.000 | 1.000 | 1.000 |

![ROC and PR Curves](results/combined_roc_pr.png)

---

## Dataset

This project uses the [CTU-13 dataset](https://mcfp.felk.cvut.cz/publicDatasets/CTU-13-Dataset/) — labeled bidirectional NetFlow records from real botnet captures. Four scenarios featuring the **Neris IRC botnet** are used:

| Scenario | Flows | Botnet Flows | Bot% | Split |
|---|---|---|---|---|
| Scenario 1 | 2,824,636 | 40,961 | 1.45% | Train / GNN |
| Scenario 6 | 558,919 | 4,630 | 0.83% | Train |
| Scenario 2 | 1,808,122 | 20,941 | 1.16% | Test |
| Scenario 7 | 114,077 | 63 | 0.06% | Test |

> **Note:** The `.binetflow` data files are not included in this repository due to size (~693 MB total). Download them from the [CTU-13 dataset page](https://mcfp.felk.cvut.cz/publicDatasets/CTU-13-Dataset/) and place them in the `data/` folder.

---

## Project Structure

```
botnet_project/
├── data/                        # CTU-13 .binetflow files (not tracked)
│   ├── scenario1.binetflow
│   ├── scenario2.binetflow
│   ├── scenario6.binetflow
│   └── scenario7.binetflow
├── src/
│   ├── parse_data.py            # Data loading and feature extraction
│   ├── baseline_models.py       # Logistic Regression and Random Forest
│   ├── gnn_model.py             # Custom GraphSAGE implementation
│   ├── run_pipeline.py          # Full end-to-end pipeline
│   └── generate_report.py       # PDF report generation (reportlab)
├── results/                     # Output figures and CSVs
│   ├── combined_roc_pr.png
│   ├── model_comparison.csv
│   ├── rf_feature_importance.png
│   ├── dataset_stats.png
│   └── ...
├── report/
│   ├── midterm_report.tex       # IEEE LaTeX source
│   └── FinalReport.pdf          # Compiled final report
└── README.md
```

---

## Methodology

### Graph Construction
Each scenario is parsed into a directed graph G = (V, E) where V = unique IP addresses and E = NetFlow records. Node features are aggregated from all flows involving each IP: in/out-degree, total bytes sent/received, total packets, unique destination/source count, and total flow duration.

### Models

**Logistic Regression & Random Forest (Baselines)**
- 12 per-flow features: duration, bytes, packets, byte ratio, protocol, ports, packet rate, byte rate
- Stratified sampling to 150,000 flows due to class imbalance (~1.4% botnet)
- Trained on Scenarios 1+6, tested on Scenarios 2+7

**GraphSAGE**
- 2-layer GraphSAGE encoder (hidden dim 64, dropout 0.3) + MLP classifier
- Per-flow prediction by concatenating source and destination node embeddings
- Trained with weighted cross-entropy loss (Adam, lr=0.003, 80 epochs)
- Evaluated within Scenario 1 (70/30 split) due to cross-scenario domain shift
- Implemented using native PyTorch sparse matrix operations (torch_scatter/torch_sparse incompatible with PyTorch 2.10.0)

### Evaluation
All models evaluated with ROC-AUC, PR-AUC, Precision, Recall, and Confusion Matrix. Decision thresholds selected via Youden's J statistic.

---

## Setup

### Requirements
```
python >= 3.10
torch >= 2.0
scikit-learn
pandas
numpy
networkx
matplotlib
seaborn
reportlab
Pillow
```

### Install dependencies
```bash
pip install torch scikit-learn pandas numpy networkx matplotlib seaborn reportlab Pillow
```

### Run the full pipeline
```bash
python src/run_pipeline.py
```

This will train all models, evaluate them, and save figures and CSVs to `results/`.

### Generate the PDF report
```bash
python src/generate_report.py
```

---

## Key Findings

- **GraphSAGE achieves perfect detection within a scenario** — the single infected host's structural position (40,961 outflows to 4,190 unique destinations) produces a highly distinctive node embedding.
- **Cross-scenario GNN generalization fails** — node feature distributions shift between scenarios due to different capture windows and network conditions, causing learned embeddings not to transfer.
- **Random Forest is the most practical model** — PR-AUC of 0.854, recall of 0.941, generalizes across scenarios without retraining, and offers interpretable feature importances.
- **Top discriminative features:** `byte_rate`, `pkt_rate`, `TotBytes` — consistent with Neris botnet's high-volume DNS spam and HTTP C&C traffic.

---

## References

1. T. N. Kipf and M. Welling, "Semi-Supervised Classification with Graph Convolutional Networks," ICLR, 2017.
2. S. García et al., "An Empirical Comparison of Botnet Detection Methods," *Computers & Security*, vol. 45, 2014.
3. W. L. Lo et al., "E-GraphSAGE: A Graph Neural Network Based Intrusion Detection System for IoT," IEEE NOMS, 2022.
4. W. Hamilton, Z. Ying, and J. Leskovec, "Inductive Representation Learning on Large Graphs," NeurIPS, 2017.
5. C. Zhou et al., "Graph-Based Intrusion Detection Using Network Traffic: A Survey," *IEEE Access*, vol. 10, 2022.
