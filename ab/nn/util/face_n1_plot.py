"""Plot N1 aggregate validation results without accessing private inputs."""
import argparse
import csv
from pathlib import Path

import numpy as np


def plot(file, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with file.open(encoding="utf-8-sig") as src:
        data = {(r["metric"], r["config"]): [float(r[k]) for k in ("value", "delta", "low", "high")]
                for r in csv.DictReader(src)}
    primary = "all.macro.mae"
    names = sorted((c for metric, c in data if metric == primary), key=lambda c: data[primary, c][0])
    palette = dict(direct="#295287", pad="#047b72", align="#b05224")
    colors = [palette[s.split("_")[0]] for s in names]
    labels = [s.replace("_plain", "").replace("_", " + ").replace("wb", "WB").capitalize()
              .replace("wb", "WB").replace("both", "WB + gamma") for s in names]
    labels[names.index("direct_plain")] = "Direct (P0)"
    plt.rcParams.update({"font.size": 10, "text.color": "#192f44", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False})
    output.mkdir(exist_ok=True, parents=True)
    for filename, title, panels in [
        ("n1-effects", "Change from the local P0 control",
         [(primary, "Gap MAE · identity mean"), ("image.pooled.mae", "Image MAE")]),
        ("n1-gaps", "Signed gap bias by elapsed years",
         [(f"{g}.macro.bias", g.replace("-", "–")) for g in ("1-4", "5-9", "10-19", "20+")])
    ]:
        fig, axes = plt.subplots(1, len(panels), figsize=(11, 5.7), sharey=True)
        fig.subplots_adjust(left=.215, right=.97, top=.80, bottom=.13, wspace=.16)
        effects = filename == "n1-effects"
        fig.text(.04, .925, title, fontsize=17, weight="bold")
        line = ("Years, lower is better. Bars show paired 95% subject bootstrap intervals."
                if effects else "Years, identity means. Negative values indicate underestimated chronological gaps. Axes differ by interval.")
        fig.text(.04, .873, line)
        for ax, (metric, heading) in zip(axes, panels):
            ax.set_title(heading, fontsize=11, weight="bold")
            ax.set_ylim(len(names) - .5, -.5)
            ax.set_yticks(range(len(labels)), labels)
            ax.tick_params(axis="y", length=0)
            ax.axvline(0, color="#81919e", lw=.9, ls="--")
            for i, name in enumerate(names):
                value, delta, low, high = data[metric, name]
                if not i % 2:
                    ax.axhspan(i - .48, i + .48, color="#f0f4f7", zorder=-1)
                if effects:
                    ax.hlines(i, low, high, color=colors[i], lw=1.6)
                ax.scatter(delta if effects else value, i, color=colors[i], s=34, zorder=3)
            ax.locator_params(axis="x", nbins=5)
        fig.text(.04, .025, "AgeDB   /   L2 validation   /   Frozen MobileAgeNet   /   N1", fontsize=9)
        with (output / (filename + ".png")).open("xb") as stream:
            fig.savefig(stream, format="png", dpi=170)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.metrics, args.output)
