from pathlib import Path
import argparse
import random

import numpy as np
import torch
import torch.nn.functional as F

from data.mutag import load_mutag, make_split
from data.parameter_graph import (
    reset_parameter_cache,
    write_architecture,
    append_parameter_snapshot,
    append_training_metrics,
    append_run_metadata,
)
from models.gcn import BasicGraphGCN, GCNConfig


RUNS = 30
EPOCHS = 30
HIDDEN_DIM = 16
DROPOUT = 0.5
LEARNING_RATE = 0.01
WEIGHT_DECAY = 5.0e-4
TRAIN_FRACTION = 0.8
VAL_FRACTION = 0.0
BASE_SEED = 20260502

DEFAULT_MUTAG_ROOT = Path("data") / "MUTAG"
DEFAULT_OUTPUT_ROOT = Path("results") / "raw" / "MUTAG_GCN_parameter_graph"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment.")
    return torch.device("cuda")


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    predictions = logits.argmax(dim=1)
    return float((predictions == labels).float().mean().item())


def evaluate(
    model: BasicGraphGCN,
    graphs: list,
    indices: list[int],
    device: torch.device,
) -> tuple[float, float]:
    model.eval()

    with torch.no_grad():
        batch = [graphs[i] for i in indices]
        logits = model.forward_batch(batch)
        labels = torch.stack([graph.y for graph in batch]).to(device)

        loss = F.cross_entropy(logits, labels)
        acc = accuracy(logits, labels)

    return float(loss.item()), acc


def train_one_epoch(
    model: BasicGraphGCN,
    graphs: list,
    train_indices: list[int],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    optimizer.zero_grad()

    batch = [graphs[i] for i in train_indices]
    logits = model.forward_batch(batch)
    labels = torch.stack([graph.y for graph in batch]).to(device)

    loss = F.cross_entropy(logits, labels)
    loss.backward()
    optimizer.step()

    acc = accuracy(logits.detach(), labels)
    return float(loss.item()), acc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mutag-root", type=Path, default=DEFAULT_MUTAG_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--runs", type=int, default=RUNS)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--hidden-dim", type=int, default=HIDDEN_DIM)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--base-seed", type=int, default=BASE_SEED)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = require_cuda()

    graphs = load_mutag(args.mutag_root)
    input_dim = graphs[0].x.shape[1]
    output_dim = len({int(graph.y.item()) for graph in graphs})

    args.output_root.mkdir(parents=True, exist_ok=True)

    if args.force:
        reset_parameter_cache(args.output_root)

    for run in range(args.runs):
        seed = args.base_seed + run
        set_seed(seed)

        train_idx, _, test_idx = make_split(
            graphs,
            seed=seed,
            train_fraction=TRAIN_FRACTION,
            val_fraction=VAL_FRACTION,
        )

        config = GCNConfig(
            input_dim=input_dim,
            hidden_dim=args.hidden_dim,
            output_dim=output_dim,
            dropout=args.dropout,
        )

        model = BasicGraphGCN(config).to(device)

        if run == 0:
            write_architecture(model, args.output_root)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )

        append_run_metadata(
            output_dir=args.output_root,
            run=run,
            seed=seed,
            train_size=len(train_idx),
            test_size=len(test_idx),
            input_dim=input_dim,
            hidden_dim=args.hidden_dim,
            output_dim=output_dim,
            dropout=args.dropout,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            epochs=args.epochs,
        )

        append_parameter_snapshot(
            model=model,
            output_dir=args.output_root,
            run=run,
            epoch=0,
        )

        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc = train_one_epoch(
                model=model,
                graphs=graphs,
                train_indices=train_idx,
                optimizer=optimizer,
                device=device,
            )

            test_loss, test_acc = evaluate(
                model=model,
                graphs=graphs,
                indices=test_idx,
                device=device,
            )

            append_training_metrics(
                output_dir=args.output_root,
                run=run,
                epoch=epoch,
                train_loss=train_loss,
                train_accuracy=train_acc,
                test_loss=test_loss,
                test_accuracy=test_acc,
            )

            append_parameter_snapshot(
                model=model,
                output_dir=args.output_root,
                run=run,
                epoch=epoch,
            )

            print(
                f"run={run:02d} "
                f"epoch={epoch:02d} "
                f"train_loss={train_loss:.6f} "
                f"train_acc={train_acc:.4f} "
                f"test_loss={test_loss:.6f} "
                f"test_acc={test_acc:.4f}"
            )

    print("Wrote GCN parameter cache to results/raw/MUTAG_GCN_parameter_graph")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())