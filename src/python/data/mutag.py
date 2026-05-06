from pathlib import Path
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class GraphData:
    x: torch.Tensor
    edge_index: torch.Tensor
    y: torch.Tensor
    graph_id: int


def _read_int_lines(path: Path) -> list[int]:
    with path.open("r", encoding="utf-8") as f:
        return [int(line.strip()) for line in f if line.strip()]


def _read_edges(path: Path) -> list[tuple[int, int]]:
    edges: list[tuple[int, int]] = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            left, right = line.replace(",", " ").split()[:2]
            edges.append((int(left) - 1, int(right) - 1))

    return edges


def load_mutag(root: str | Path) -> list[GraphData]:
    root = Path(root)

    graph_indicator = _read_int_lines(root / "MUTAG_graph_indicator.txt")
    graph_labels = _read_int_lines(root / "MUTAG_graph_labels.txt")
    node_labels = _read_int_lines(root / "MUTAG_node_labels.txt")
    edges = _read_edges(root / "MUTAG_A.txt")

    graph_indicator = [g - 1 for g in graph_indicator]
    num_graphs = max(graph_indicator) + 1

    label_values = sorted(set(graph_labels))
    label_to_index = {label: idx for idx, label in enumerate(label_values)}

    node_label_values = sorted(set(node_labels))
    node_label_to_index = {label: idx for idx, label in enumerate(node_label_values)}
    num_node_features = len(node_label_values)

    nodes_by_graph: list[list[int]] = [[] for _ in range(num_graphs)]
    for node_id, graph_id in enumerate(graph_indicator):
        nodes_by_graph[graph_id].append(node_id)

    local_index: dict[int, int] = {}
    for graph_id, nodes in enumerate(nodes_by_graph):
        for local_id, global_id in enumerate(nodes):
            local_index[global_id] = local_id

    edges_by_graph: list[list[tuple[int, int]]] = [[] for _ in range(num_graphs)]

    for u, v in edges:
        gu = graph_indicator[u]
        gv = graph_indicator[v]

        if gu != gv:
            raise ValueError("MUTAG edge connects nodes from different graphs.")

        edges_by_graph[gu].append((local_index[u], local_index[v]))

    graphs: list[GraphData] = []

    for graph_id in range(num_graphs):
        nodes = nodes_by_graph[graph_id]
        n = len(nodes)

        feature_ids = [
            node_label_to_index[node_labels[global_node]]
            for global_node in nodes
        ]

        x = F.one_hot(
            torch.tensor(feature_ids, dtype=torch.long),
            num_classes=num_node_features,
        ).float()

        edge_pairs = edges_by_graph[graph_id]

        if edge_pairs:
            edge_index = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)

        y = torch.tensor(label_to_index[graph_labels[graph_id]], dtype=torch.long)

        graphs.append(
            GraphData(
                x=x,
                edge_index=edge_index,
                y=y,
                graph_id=graph_id,
            )
        )

    return graphs


def make_split(
    graphs: list[GraphData],
    seed: int = 14,
    train_fraction: float = 0.8,
    val_fraction: float = 0.1,
) -> tuple[list[int], list[int], list[int]]:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1.")

    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1.")

    if train_fraction + val_fraction >= 1.0:
        raise ValueError("train_fraction + val_fraction must be less than 1.")

    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(len(graphs), generator=generator).tolist()

    n_train = int(round(train_fraction * len(graphs)))
    n_val = int(round(val_fraction * len(graphs)))

    train_idx = permutation[:n_train]
    val_idx = permutation[n_train:n_train + n_val]
    test_idx = permutation[n_train + n_val:]

    return train_idx, val_idx, test_idx