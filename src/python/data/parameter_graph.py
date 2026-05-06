from pathlib import Path
from typing import Iterable

import torch
from torch import nn


def _sanitize(name: str) -> str:
    return name.replace(".", "_").replace("/", "_").replace("\\", "_")


def _append_header_if_needed(path: Path, header: str) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            f.write(header + "\n")


def write_architecture(model: nn.Module, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    path = output_dir / "architecture.csv"

    with path.open("w", encoding="utf-8") as f:
        f.write("parameter_name,parameter_kind,dim0,dim1,num_values\n")

        for name, parameter in model.named_parameters():
            safe_name = _sanitize(name)
            shape = list(parameter.shape)

            if parameter.ndim == 1:
                kind = "bias"
                dim0 = shape[0]
                dim1 = 1
            elif parameter.ndim == 2:
                kind = "weight"
                dim0 = shape[0]
                dim1 = shape[1]
            else:
                kind = "tensor"
                dim0 = shape[0] if len(shape) > 0 else 1
                dim1 = int(parameter.numel() / dim0)

            f.write(
                f"{safe_name},"
                f"{kind},"
                f"{dim0},"
                f"{dim1},"
                f"{parameter.numel()}\n"
            )


def append_parameter_snapshot(
    model: nn.Module,
    output_dir: str | Path,
    run: int,
    epoch: int,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    weights_path = output_dir / "parameter_weights.csv"

    _append_header_if_needed(
        weights_path,
        "run,epoch,parameter_name,parameter_kind,row,col,value",
    )

    with weights_path.open("a", encoding="utf-8") as f:
        for name, parameter in model.named_parameters():
            safe_name = _sanitize(name)
            values = parameter.detach().cpu()

            if values.ndim == 1:
                for row, value in enumerate(values.tolist()):
                    f.write(
                        f"{run},"
                        f"{epoch},"
                        f"{safe_name},"
                        f"bias,"
                        f"{row},"
                        f"0,"
                        f"{value:.17g}\n"
                    )

            elif values.ndim == 2:
                for row in range(values.shape[0]):
                    for col in range(values.shape[1]):
                        f.write(
                            f"{run},"
                            f"{epoch},"
                            f"{safe_name},"
                            f"weight,"
                            f"{row},"
                            f"{col},"
                            f"{float(values[row, col]):.17g}\n"
                        )

            else:
                flat = values.reshape(-1)
                for row, value in enumerate(flat.tolist()):
                    f.write(
                        f"{run},"
                        f"{epoch},"
                        f"{safe_name},"
                        f"tensor,"
                        f"{row},"
                        f"0,"
                        f"{value:.17g}\n"
                    )


def append_training_metrics(
    output_dir: str | Path,
    run: int,
    epoch: int,
    train_loss: float,
    train_accuracy: float,
    test_loss: float,
    test_accuracy: float,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    path = output_dir / "training_metrics.csv"

    _append_header_if_needed(
        path,
        "run,epoch,train_loss,train_accuracy,test_loss,test_accuracy",
    )

    with path.open("a", encoding="utf-8") as f:
        f.write(
            f"{run},"
            f"{epoch},"
            f"{train_loss:.17g},"
            f"{train_accuracy:.17g},"
            f"{test_loss:.17g},"
            f"{test_accuracy:.17g}\n"
        )


def reset_parameter_cache(output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for name in [
        "architecture.csv",
        "parameter_weights.csv",
        "training_metrics.csv",
        "run_metadata.csv",
    ]:
        path = output_dir / name
        if path.exists():
            path.unlink()


def append_run_metadata(
    output_dir: str | Path,
    run: int,
    seed: int,
    train_size: int,
    test_size: int,
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    dropout: float,
    learning_rate: float,
    weight_decay: float,
    epochs: int,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    path = output_dir / "run_metadata.csv"

    _append_header_if_needed(
        path,
        "run,seed,train_size,test_size,input_dim,hidden_dim,output_dim,"
        "dropout,learning_rate,weight_decay,epochs",
    )

    with path.open("a", encoding="utf-8") as f:
        f.write(
            f"{run},"
            f"{seed},"
            f"{train_size},"
            f"{test_size},"
            f"{input_dim},"
            f"{hidden_dim},"
            f"{output_dim},"
            f"{dropout:.17g},"
            f"{learning_rate:.17g},"
            f"{weight_decay:.17g},"
            f"{epochs}\n"
        )