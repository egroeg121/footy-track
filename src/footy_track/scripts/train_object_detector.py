"""
Script to train a YOLO object detection model.

This script downloads a dataset from Roboflow, then trains a YOLOv8 model on it.
It can be configured with command-line arguments for the model, dataset version, and number of layers to freeze.
"""

import argparse
import os
from datetime import datetime
from pathlib import Path

from roboflow import Roboflow
from ultralytics import YOLO

from footy_track.device import pick_device


def apply_mps_assigner_workaround() -> None:
    """Run ultralytics' TaskAlignedAssigner on CPU when training on MPS.

    torch-on-MPS has an advanced-indexing bug that crashes the assigner
    stochastically (RuntimeError: shape mismatch in get_box_metrics). The
    assigner is no_grad bookkeeping, so computing it on CPU is exact; the
    model forward/backward stays on MPS.
    """
    from ultralytics.utils.tal import TaskAlignedAssigner  # noqa: PLC0415

    orig = TaskAlignedAssigner.forward

    def cpu_safe(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt):
        dev = pd_scores.device
        if dev.type == "mps":
            out = orig(
                self,
                pd_scores.cpu(),
                pd_bboxes.cpu(),
                anc_points.cpu(),
                gt_labels.cpu(),
                gt_bboxes.cpu(),
                mask_gt.cpu(),
            )
            return tuple(t.to(dev) for t in out)
        return orig(
            self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt
        )

    TaskAlignedAssigner.forward = cpu_safe


def resolve_model_path(model_name: str) -> str:
    """``yolo11n`` -> ``yolo11n.pt``; an explicit ``.pt``/``.yaml`` path (e.g. fine-tuning from
    ``/mnt/storage/models/rtdetr_1920_v11/best.pt``) is used as is. Ultralytics' ``YOLO()`` returns an
    ``RTDETR`` model for an RT-DETR checkpoint, so no other change is needed to train one."""
    return model_name if model_name.endswith((".pt", ".yaml")) else f"{model_name}.pt"


def model_label(model_name: str) -> str:
    """Path-free model tag for the run name (a ``/`` in it would nest the run directory):
    ``yolo11n`` -> ``yolo11n``; ``/m/rtdetr_1920_v11/best.pt`` -> ``rtdetr_1920_v11_best``."""
    path = Path(model_name)
    stem = path.stem if model_name.endswith((".pt", ".yaml")) else path.name
    return f"{path.parent.name}_{stem}" if path.parent.name else stem


def resolve_warmup_bias_lr(
    optimizer: str, warmup_bias_lr: float | None
) -> float | None:
    """Warmup LR for the bias group; ``None`` means "leave ultralytics' own handling".

    Ultralytics ramps the bias group *down* from ``warmup_bias_lr`` (default 0.1) to ``lr0`` and
    zeroes it only for ``optimizer=auto``. With an explicit optimizer the 0.1 stays, 1000x a
    fine-tuning ``lr0`` of 1e-4, which wrecks the checkpoint. So default those to 0.0.
    """
    if warmup_bias_lr is not None:
        return warmup_bias_lr
    return None if optimizer == "auto" else 0.0


def train_detector(
    model_name: str,
    dataset_version: int,
    freeze_layers: int,
    epochs: int,
    name_prepend: str = "",
    local_dataset: str | None = None,
    imgsz: int = 640,
    batch: int = -1,
    amp: bool = True,
    device: str | None = None,
    workers: int = 8,
    cache: bool | str = True,
    project: str = "footy_scan_detection",
    rect: bool = False,
    fraction: float = 1.0,
    patience: int = 100,
    optimizer: str = "auto",
    lr0: float = 0.01,
    warmup_bias_lr: float | None = None,
):
    """
    Downloads a dataset from Roboflow (or uses a local path) and trains a YOLO detector.

    Args:
        model_name (str): The name of the YOLO model to use (e.g., 'yolo11n').
        dataset_version (int): The version of the dataset on Roboflow.
        freeze_layers (int): The number of layers to freeze during training.
        epochs (int): The number of epochs to train for.
        name_prepend (str): A string to prepend to the run name.
        local_dataset (str | None): If set, use this local YOLOv8-format dataset
            directory (containing ``data.yaml``) instead of downloading from Roboflow.
        warmup_bias_lr (float | None): Bias-group warmup LR; see ``resolve_warmup_bias_lr``.
    """
    if local_dataset:
        dataset_location = local_dataset
        print(f"Using local dataset: {dataset_location}")
    else:
        # Roboflow and dataset setup
        print("Downloading dataset from Roboflow...")
        rf = Roboflow(api_key=os.environ.get("ROBOFLOW_API_KEY"))
        project = rf.workspace("egroeg121").project("footy-track-detection")
        version = project.version(dataset_version)

        data_root = os.environ.get("DATA_ROOT", "data")
        dataset_location = os.path.join(
            data_root, f"detection_dataset/roboflow_dataset_{dataset_version}"
        )
        dataset = version.download(model_format="yolov8", location=dataset_location)
        dataset_location = dataset.location

    device = pick_device(device)
    print(f"Dataset location: {dataset_location}")

    print(f"Training device: {device}")

    # Set up training run
    run_name = f"{datetime.now():%Y-%m-%d_%H-%M}_model_name={model_label(model_name)}_dataset_version={dataset_version}_epochs={epochs}_freeze_layers={freeze_layers}_imgsz={imgsz}"
    if name_prepend:
        run_name = f"{name_prepend}_{run_name}"
    model_path = resolve_model_path(model_name)

    if device == "mps":
        apply_mps_assigner_workaround()

    print(f"Starting training for run: {run_name}")
    model = YOLO(model_path)

    warmup_bias_lr = resolve_warmup_bias_lr(optimizer, warmup_bias_lr)
    extra = {} if warmup_bias_lr is None else {"warmup_bias_lr": warmup_bias_lr}

    # Train the model
    results = model.train(
        data=os.path.join(dataset_location, "data.yaml"),
        epochs=epochs,
        imgsz=imgsz,
        freeze=freeze_layers,
        batch=batch,
        amp=amp,
        cache=cache,
        workers=workers,
        augment=True,
        plots=True,
        device=device,
        project=project,
        name=run_name,
        rect=rect,
        fraction=fraction,
        patience=patience,
        optimizer=optimizer,
        lr0=lr0,
        **extra,
    )
    print("Training complete.")
    print(f"Model and results saved to: {results.save_dir}")
    return results.results_dict["metrics/mAP50-95(B)"], os.path.join(
        results.save_dir, "weights", "best.pt"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a YOLO object detection model.")
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n",
        help="The model to use (e.g., yolo11n, yolo11m, rtdetr-l). '.pt' is appended unless the value "
        "already ends in .pt/.yaml, so a checkpoint path can be given to fine-tune from it.",
    )
    parser.add_argument(
        "--dataset-version",
        type=int,
        default=3,
        help="The version of the dataset to download from Roboflow.",
    )
    parser.add_argument(
        "--freeze",
        type=int,
        default=9,
        help="Number of layers to freeze during training.",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of epochs to train for.",
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Training image size (px). Use 1280 for small-object (ball) work.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=-1,
        help="Batch size (-1 = auto). On MPS use an explicit small batch, e.g. 4-8.",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable mixed precision (recommended on MPS).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Training device (mps, cpu, 0 for CUDA). Default: auto (cuda, mps, cpu).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="DataLoader worker processes. Was pinned to 0 under WSL2 "
        "(dxgkrnl bug); native Ubuntu has no such limit.",
    )
    parser.add_argument(
        "--cache",
        type=str,
        default="ram",
        choices=["ram", "disk", "none"],
        help="Cache decoded images in RAM (fastest, high footprint), on "
        "disk, or not at all.",
    )
    parser.add_argument(
        "--local-dataset",
        type=str,
        default=None,
        help="Path to a local YOLOv8-format dataset directory (containing data.yaml). "
        "If set, skips the Roboflow download.",
    )

    parser.add_argument(
        "--name-prepend", type=str, default="", help="Prefix for the run name."
    )
    parser.add_argument(
        "--project",
        type=str,
        default="footy_scan_detection",
        help="Ultralytics project dir (runs go to <project>/<run name>).",
    )
    parser.add_argument(
        "--rect",
        action="store_true",
        help="Rectangular batches (no mosaic): 1920x1088 instead of a 1920x1920 square. "
        "Needed to fit imgsz 1920 on an 8 GB GPU.",
    )
    parser.add_argument(
        "--fraction",
        type=float,
        default=1.0,
        help="Fraction of the train set to use (e.g. 0.05 for a smoke test).",
    )
    parser.add_argument(
        "--patience", type=int, default=100, help="Early-stop patience."
    )

    parser.add_argument(
        "--optimizer",
        type=str,
        default="auto",
        help="Ultralytics optimizer. 'auto' picks AdamW at lr~0.002 for short runs (nc=1): "
        "too hot for fine-tuning RT-DETR; use AdamW with --lr0 1e-4.",
    )
    parser.add_argument(
        "--lr0",
        type=float,
        default=0.01,
        help="Initial LR (ignored by --optimizer auto).",
    )
    parser.add_argument(
        "--warmup-bias-lr",
        type=float,
        default=None,
        help="Bias-group warmup LR. Default: 0.0 with an explicit --optimizer (ultralytics would "
        "keep 0.1); with 'auto' ultralytics sets it itself.",
    )

    args = parser.parse_args()

    train_detector(
        model_name=args.model,
        dataset_version=args.dataset_version,
        imgsz=args.imgsz,
        batch=args.batch,
        amp=not args.no_amp,
        device=args.device,
        workers=args.workers,
        cache={"ram": True, "disk": "disk", "none": False}[args.cache],
        freeze_layers=args.freeze,
        epochs=args.epochs,
        local_dataset=args.local_dataset,
        name_prepend=args.name_prepend,
        project=args.project,
        rect=args.rect,
        fraction=args.fraction,
        patience=args.patience,
        optimizer=args.optimizer,
        lr0=args.lr0,
        warmup_bias_lr=args.warmup_bias_lr,
    )
