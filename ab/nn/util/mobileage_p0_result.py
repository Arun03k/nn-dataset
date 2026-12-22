"""Verify the CVL P0 result, save independent initialization artifacts and render validation curves."""
import argparse
import json
import math
import tarfile
from pathlib import Path

import torch

from ab.nn.util.mobileage_p0 import (BATCH, EPOCHS, IMAGENET, INVENTORY, PARAMS, SEED, TABLE,
                                     MobileAgeNet, best, digest, load_common, require)


def plot(history, winner, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.65), layout="constrained")
    fig.suptitle("MobileAgeNet   /   AgeDB common initialization", fontsize=16, fontweight="bold")
    x = [r["epoch"] for r in history]
    for ax, metric, label in zip(axes, ["loss", "mae"], ["Smooth L1 loss", "Mean absolute error (years)"]):
        ax.axvspan(1, 5.5, color="#e8eef4", zorder=0)
        ax.axvline(5.5, ls=":", lw=1.2, color="#627586")
        ax.set_title(label, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        for key, name, color in [("train", "Training", "#076c72"), ("val", "Validation", "#c24b19")]:
            ax.plot(x, [r[key + "_" + metric] for r in history], color=color, label=name, lw=2)
        ax.set_xticks([1, 5, 10, 20, 30, 40, 50])
        ax.set_xlabel("Epoch")
    axes[0].legend(frameon=False)
    axes[0].set_xlabel("Epoch   ·   Shading marks head-only training")
    axes[1].scatter(winner["epoch"], winner["val_mae"], color="#c24b19", edgecolor="white", s=70, zorder=5)
    axes[1].set_xlabel(f"Epoch   ·   Selected {winner['epoch']} ({winner['val_mae']:.3f} years)")
    with target.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=180)
    plt.close(fig)


def verify_result(job):
    require((job / "ssh.exit").read_text().strip() == "0", "Incomplete SSH transfer")
    progress = (job / "progress.log").read_text().splitlines()
    require("P0_COMPLETE" in progress and [s for s in progress if s.startswith("PERSISTED ")] ==
            [f"PERSISTED {e}" for e in range(1, EPOCHS + 1)], "Missing completed epochs")
    with tarfile.open(job / "result.tar") as archive:
        def read(name):
            item = archive.getmember(name)
            require(item.isfile() and item.size < 20_000_000, "Unexpected CVL file")
            return archive.extractfile(item).read()

        config = json.loads(read("run.json"))
        for key, expected in dict(model="MobileAgeNet", batch=BATCH, epochs=EPOCHS, seed=SEED, params=PARAMS,
                                  pretrained_sha256=IMAGENET, images_sha256=INVENTORY, table_sha256=TABLE,
                                  train_images=11354, val_images=1666, updates_per_epoch=178,
                                  deterministic=True).items():
            require(config[key] == expected, "Wrong contract: " + key)
        for key, path in [("runner", Path(__file__).with_name("mobileage_p0.py")),
                          ("model_sha256", Path(MobileAgeNet.__file__))]:
            require(config[key] == digest(path.read_text(encoding="utf-8").encode()), "Source mismatch")
        history = json.loads(read(f"snapshots/epoch-{EPOCHS}/history.json"))
        require([r["epoch"] for r in history] == list(range(1, EPOCHS+1)), "Incomplete history")
        for r in history:
            n = config["head_params" if r["epoch"] <= PARAMS["freeze_epochs"] else "total_params"]
            require(r["trainable"] == n and all(math.isfinite(r[k]) and r[k] >= 0
                    for k in ("train_loss", "train_mae", "val_loss", "val_mae")), "Invalid metrics")
        selected = json.loads(read("selected.json"))
        winner = best(history)
        require(selected["replay_exact"] and all(selected[k] == winner[k] for k in ("epoch", "val_mae", "val_loss")),
                "Incorrect checkpoint or replay")
        weights = read(f"snapshots/epoch-{winner['epoch']:02d}/weights.pt")
        require(digest(weights) == selected["sha256"], "Checkpoint digest mismatch")
    return config, history, selected, weights


def finalize(job):
    config, history, selected, weights = verify_result(job)
    target = job / "common"
    target.mkdir(exist_ok=False)
    path = target / "mobileagenet.pt"
    path.write_bytes(weights)
    checksum = selected["sha256"]
    (target / "SHA256SUMS").write_text(f"{checksum}  {path.name}\n", encoding="ascii")
    first = load_common(path, checksum)
    second = load_common(path, checksum)
    other = second.state_dict()
    for name, value in first.state_dict().items():
        require(torch.isfinite(value).all() and torch.equal(value, other[name])
                and value.data_ptr() != other[name].data_ptr(), "Copies differ or share memory")
    selected.update(bytes=len(weights), state_entries=len(other), independent_copies=True,
                    train_val_seconds=sum(row["seconds"] for row in history),
                    peak_allocated=max(row["peak_allocated"] for row in history),
                    peak_reserved=max(row["peak_reserved"] for row in history))
    for name, value in [("config", config), ("history", history), ("selected", selected)]:
        (target / f"{name}.json").write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    plot(history, selected, target / "curves.png")
    print(json.dumps(selected))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    folder = parser.parse_args().job.resolve()
    require(folder.is_relative_to(Path(__file__).resolve().parents[3] / "out"), "Use private output")
    finalize(folder)
