# Higher-order Persistence Diagrams

This repository contains the experimental implementation for the paper **Higher-order Persistence Diagrams**.

Higher-order persistence diagrams recursively aggregate persistence-diagram intervals into higher-order intervals whose endpoints are themselves persistence diagrams. The code implements:
- persistence and virtual persistence diagram computations,
- recursive higher-order aggregation,
- harmonic character evaluation of aggregates,
- higher-order Wasserstein computations,
- random-graph runtime experiments,
- graph neural network experiments on training dynamics.

The experiments compare explicit aggregation against harmonic evaluation, which computes aggregate character observables without materializing higher-order diagrams.

---

# Repository layout

```text
.
├── README.md
├── LICENSE.txt
├── .gitignore
├── data/
│   └── MUTAG/
├── results/
│   ├── figures/
│   └── raw/
└── src/
    ├── run_all.ps1
    ├── cpp/
    │   ├── aggregation_scaling/
    │   │   ├── data/
    │   │   ├── tests/
    │   │   ├── utils/
    │   │   ├── CMakeLists.txt
    │   │   └── main_runtime_figure.cpp
    │   ├── aggregation_speedup/
    │   │   ├── data/
    │   │   ├── tests/
    │   │   ├── utils/
    │   │   ├── CMakeLists.txt
    │   │   └── main_random_graphs.cpp
    │   └── GCN_diagram/
    │       ├── data/
    │       ├── tests/
    │       ├── utils/
    │       ├── CMakeLists.txt
    │       └── main_GCN_diagram.cpp
    └── python/
        ├── data/
        ├── models/
        ├── __init__.py
        └── train_gcn_mutag.py
```

---

# Requirements

- Windows PowerShell
- Python 3.9 or newer
- NumPy
- pandas
- PyTorch
- CMake 3.16 or newer
- C++17 compiler

Install the PyTorch build that matches the local CUDA configuration.

---

# Dataset

The GCN experiment uses the MUTAG dataset from TUDatasets:

https://chrsmrrs.github.io/datasets/docs/datasets/

Place the dataset in:

```text
data/MUTAG/
```

---

# Reproducing the experiments

Run the full pipeline from the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File .\src\run_all.ps1
```

The script builds the C++ components, runs the random-graph experiments, trains the MUTAG GCN models, computes persistence diagrams and higher-order aggregates, generates figures, and writes outputs to:

```text
results/raw/
results/figures/
```

---

# Experiments

## Random-graph aggregation experiments

The random-graph experiments generate graphs from multiple graph models, compute clique-filtration \(H_1\) persistence diagrams, and aggregate paired diagram differences into second-order persistence diagrams.

The experiments compare:
- explicit aggregation, which directly builds higher-order aggregates;
- harmonic evaluation, which computes character evaluations through preorder zeta transforms.

The reported speedups measure only the aggregation step. They exclude persistence computation, Wasserstein matching, and graph generation.

Relevant code:

```text
src/cpp/aggregation_scaling/
src/cpp/aggregation_speedup/
```

### Figure 1. Virtual persistence diagrams

![Figure 1](results/figures/figure_1.png)

Virtual persistence diagram obtained by subtracting one persistence diagram from another, producing signed interval multiplicities.

---

### Figure 2. Higher-order aggregation

![Figure 2](results/figures/figure_2.png)

Recursive aggregation builds higher-order persistence intervals whose endpoints are persistence diagrams from lower levels.

---

### Figure 3. Aggregation runtime scaling

![Figure 3](results/figures/figure_3.png)

Runtime comparison between explicit aggregation and harmonic evaluation across random-graph models.

---

## GCN training-drift experiment

The GCN experiment trains graph convolutional networks on MUTAG and tracks model-parameter evolution during training. The pipeline turns parameter trajectories into weighted graphs, computes persistence diagrams across epochs, and builds higher-order aggregates from the diagram sequence.

Relevant code:

```text
src/python/train_gcn_mutag.py
src/cpp/GCN_diagram/
```

### Figure 4. GCN training dynamics

![Figure 4](results/figures/figure_4.png)

Higher-order persistence diagrams computed from GCN parameter trajectories during training.

---

# Main components

| Component | Purpose |
|---|---|
| `src/run_all.ps1` | Builds and runs the full experiment pipeline |
| `src/cpp/aggregation_scaling/` | Measures runtime scaling for aggregation and Wasserstein computations |
| `src/cpp/aggregation_speedup/` | Compares explicit aggregation against harmonic character evaluation |
| `src/cpp/GCN_diagram/` | Computes higher-order persistence diagrams from GCN parameter trajectories |
| `src/python/train_gcn_mutag.py` | Trains MUTAG GCN models and exports parameter-trajectory graphs |