# Higher-order Persistence Diagrams

This repository contains the experimental implementation for the paper **Higher-order Persistence Diagrams**.

Higher-order persistence diagrams recursively aggregate persistence-diagram intervals into higher-order intervals whose endpoints are themselves persistence diagrams. The repository implements:
- persistence and virtual persistence diagram computations,
- recursive higher-order aggregation,
- harmonic character evaluation of aggregates,
- higher-order Wasserstein computations,
- random-graph runtime experiments,
- graph neural network experiments on training dynamics.

The experiments compare explicit aggregation against harmonic evaluation, which computes character observables of aggregates without explicitly materializing higher-order diagrams.

---

# Repository layout

```text
src/
├── run_all.ps1
├── python/
│   ├── train_gcn_mutag.py
│   └── ...
├── cpp/
│   ├── aggregation_scaling/
│   ├── aggregation_speedup/
│   ├── GCN_diagram/
│   └── ...
data/
├── MUTAG/
results/
├── figures/
├── raw/
└── ...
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

PyTorch installation depends on the target CPU or CUDA configuration.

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

The script:
1. builds the C++ components,
2. runs the random-graph experiments,
3. trains the MUTAG GCN models,
4. computes persistence diagrams and higher-order aggregates,
5. generates the figures,
6. writes outputs to `results/raw/` and `results/figures/`.

---

# Experiments

## Random-graph aggregation experiments

The random-graph experiments generate graphs from multiple graph models, compute clique-filtration \(H_1\) persistence diagrams, and aggregate paired diagram differences into second-order persistence diagrams.

The experiments compare:
- explicit aggregation, which directly constructs higher-order aggregates,
- harmonic evaluation, which computes character evaluations through preorder zeta transforms.

The reported speedups measure only the aggregation step. They exclude:
- persistence computation,
- Wasserstein matching,
- graph generation.

The implementation for these experiments appears in:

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

The GCN experiment trains graph convolutional networks on MUTAG and tracks the evolution of model parameters during training. The pipeline converts parameter trajectories into weighted graphs, computes persistence diagrams across epochs, and builds higher-order aggregates from the resulting diagram sequence.

The implementation appears in:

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
| `aggregation_scaling` | Measures runtime scaling for higher-order aggregation and Wasserstein computations |
| `aggregation_speedup` | Compares explicit aggregation against harmonic character evaluation |
| `GCN_diagram` | Computes higher-order persistence diagrams from GCN parameter trajectories |
| `train_gcn_mutag.py` | Trains MUTAG GCN models and exports parameter-trajectory graphs |

---

# Paper summary

Let \((X,d,\preceq)\) denote a preordered metric space. The paper defines a recursive hierarchy
\[
D^{(0)}(X),D^{(1)}(X),D^{(2)}(X),\ldots
\]
in which level-\((n+1)\) atoms consist of preorder-compatible ordered pairs of level-\(n\) atoms.

The aggregation operator
\[
\mathcal B_n:K^{(n)}(X)\times K^{(n)}(X)\to K^{(n+1)}(X)
\]
forms higher-order atoms from preorder-compatible pairs. Character evaluation converts aggregation into quadratic Fourier phases indexed by preorder relations.

For coboundary characters, the evaluation reduces to preorder zeta transforms. Under finite order dimension, the implementation computes these transforms in
\[
O(c2^N\log^{r-1}(c2^N))
\]
time without explicitly constructing higher-order aggregates.

The experiments measure the resulting aggregation speedups on random-graph persistence diagrams and on persistence trajectories from graph neural network training.