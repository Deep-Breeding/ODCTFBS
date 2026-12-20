"""Train and evaluate ODCTFBS on aligned sequence and shape arrays."""

import argparse
import csv
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
from dataset import MyDataset, ODCTFBSDataset
from model import ODCTFBS
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    matthews_corrcoef,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from utils import cal_loss_weight, data_format


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["train", "test"], required=True)
    p.add_argument("--inputs", default="data")
    p.add_argument("--save_dir", default="results")
    # Arabidopsis uses 101 bp windows and maize uses 1,001 bp windows.
    p.add_argument("--length", type=int, choices=[101, 1001], default=101)
    p.add_argument("--num_task", type=int, default=315)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--lrf", type=float, default=0.0001)
    p.add_argument("--device", default="cpu", help="cpu or cuda:0")
    p.add_argument("--model_path", default="model/ODCTFBS.pkl")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--OHEM", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--focal_loss", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()
    if min(args.num_task, args.batch_size, args.epochs) < 1 or (
        args.mode == "train" and args.batch_size < 2
    ):
        p.error("Use positive counts and at least two samples per training batch")
    return args


def load_split(args, split):
    ds = MyDataset(args.inputs, split)
    if len(getattr(ds, split + "_seq")[0]) != args.length:
        raise ValueError("Sequence width differs from --length")
    if getattr(ds, split + "_label").shape[1] != args.num_task:
        raise ValueError("Task count differs from --num_task")
    return ds


def train(args, device):
    train_set, valid = load_split(args, "train"), load_split(args, "valid")
    data = ODCTFBSDataset(train_set, valid, None, args.batch_size)
    weights = [w.to(device) for w in cal_loss_weight(train_set).values()]
    with open(Path(args.save_dir) / "log.csv", "w", newline="") as stream:
        csv.writer(stream).writerow(
            ["epoch", "train_loss", "val_loss", "val_acc", "val_auc", "val_ap"]
        )
        model = ODCTFBS(args, data, weights, stream)
        trainer = pl.Trainer(
            max_epochs=args.epochs,
            gradient_clip_val=1.0,
            accelerator="gpu" if device.type == "cuda" else "cpu",
            devices=[device.index or 0] if device.type == "cuda" else 1,
            num_sanity_val_steps=0,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(model, datamodule=data)


def evaluate(y, scores, output):
    """Use all rows and a fixed decision threshold for each TF."""
    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["task_index", "positives", "AUROC", "AP", "ACC", "MCC"])
        for i, (target, score) in enumerate(zip(y.T, scores.T)):
            pred = score >= 0.5
            both = np.unique(target).size == 2
            writer.writerow(
                [
                    i,
                    int(target.sum()),
                    roc_auc_score(target, score) if both else "",
                    average_precision_score(target, score) if target.any() else "",
                    accuracy_score(target, pred),
                    matthews_corrcoef(target, pred),
                ]
            )


@torch.inference_mode()
def test(args, device):
    ds = load_split(args, "test")
    model = ODCTFBS(args, None, None, None)
    state = torch.load(args.model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("state_dict", state), strict=True)
    model.to(device).eval()
    batches = []
    for x, _, z in DataLoader(ds, batch_size=args.batch_size):
        seq, shape = data_format(x, z, device)
        batches.append(torch.stack(model(seq, shape), dim=1).cpu().numpy())
    scores = np.concatenate(batches)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite predictions. Check inputs and weights.")
    output = Path(args.save_dir)
    np.save(output / "predictions.npy", scores)
    print("Prediction matrix:", scores.shape)
    evaluate(ds.test_label, scores, output)


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type not in {"cuda", "cpu"} or (
        device.type == "cuda" and not torch.cuda.is_available()
    ):
        raise ValueError("Choose an available CPU or CUDA device")
    pl.seed_everything(args.seed)
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    if args.mode == "train":
        train(args, device)
    else:
        test(args, device)


if __name__ == "__main__":
    main()
