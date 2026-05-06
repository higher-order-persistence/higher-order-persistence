from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class GCNConfig:
    input_dim: int
    hidden_dim: int = 16
    output_dim: int = 2
    dropout: float = 0.5


def normalized_adjacency(edge_index: torch.Tensor, num_nodes: int, device: torch.device) -> torch.Tensor:
    adjacency = torch.zeros((num_nodes, num_nodes), dtype=torch.float32, device=device)

    if edge_index.numel() > 0:
        src = edge_index[0].to(device)
        dst = edge_index[1].to(device)

        adjacency[src, dst] = 1.0
        adjacency[dst, src] = 1.0

    adjacency = adjacency + torch.eye(num_nodes, dtype=torch.float32, device=device)

    degree = adjacency.sum(dim=1)
    degree_inv_sqrt = torch.pow(degree.clamp_min(1.0), -0.5)

    return degree_inv_sqrt[:, None] * adjacency * degree_inv_sqrt[None, :]


class GCNLayer(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(input_dim, output_dim))
        self.bias = nn.Parameter(torch.zeros(output_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor, adjacency_hat: torch.Tensor) -> torch.Tensor:
        return adjacency_hat @ x @ self.weight + self.bias


class BasicGraphGCN(nn.Module):
    def __init__(self, config: GCNConfig) -> None:
        super().__init__()
        self.config = config
        self.conv1 = GCNLayer(config.input_dim, config.hidden_dim)
        self.conv2 = GCNLayer(config.hidden_dim, config.hidden_dim)
        self.classifier = nn.Linear(config.hidden_dim, config.output_dim)
        self.dropout = config.dropout

    def forward_graph(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        device = next(self.parameters()).device
        x = x.to(device)
        edge_index = edge_index.to(device)

        adjacency_hat = normalized_adjacency(edge_index, x.shape[0], device)

        h = self.conv1(x, adjacency_hat)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)

        h = self.conv2(h, adjacency_hat)
        h = F.relu(h)

        graph_embedding = h.mean(dim=0)
        logits = self.classifier(graph_embedding)

        return logits

    def forward_batch(self, graphs) -> torch.Tensor:
        logits = [self.forward_graph(graph.x, graph.edge_index) for graph in graphs]
        return torch.stack(logits, dim=0)


def parameter_tables(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name.replace(".", "_"): parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
    }