"""Private, train-only inspection. No model predictions or age-based sampling."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageOps

from ab.nn.transform.face_n1 import FILL, SIZE, gains, geometry, landmarker, lighting
from ab.nn.util.mobileage_p0 import TABLE, partitions, read_csv, verify


def review(root, target, asset):
    table = root / "b32-rapl-01/inputs/datalists/agedb.csv"
    verify(table, TABLE)
    parts, _ = partitions(read_csv(table))
    names = [row["path"] for row in parts["train"]]
    names.sort(key=lambda name: hashlib.sha256(name.split("_")[0].encode()).digest())
    target.mkdir(parents=True, exist_ok=False)
    records, strips = [], []
    with landmarker(asset) as detect:
        for name in names[:160]:
            with Image.open(root / "agedb-private/AgeDB" / name) as src:
                image = src.convert("RGB")
            aligned, mask, info = geometry(image, "align", detect)
            gain, valid = gains(image)
            records.append(dict(path=name, size=image.size, gains=gain.tolist(), wb_valid=valid, **info))
            views = [ImageOps.contain(image, (SIZE, SIZE)), geometry(image, "direct")[0],
                     geometry(image, "pad")[0], aligned]
            views.extend(lighting(aligned, mask, c, gain) for c in ("wb", "gamma", "both"))
            strip = Image.new("RGB", (7 * SIZE, SIZE), FILL)
            for i, view in enumerate(views):
                strip.paste(view, (SIZE * i + (SIZE - view.width) // 2, (SIZE - view.height) // 2))
            strips.append(strip)
    # First two, most non-square, most padding accepted, then one per failure mode.
    ok = [i for i, r in enumerate(records) if r["status"] == "aligned"]
    indices = ok[:2]
    if ok:
        indices.extend([max(ok, key=lambda i: max(records[i]["size"]) / min(records[i]["size"])),
                        max(ok, key=lambda i: records[i]["proposed_padding"])])
    failures = {}
    for i, record in enumerate(records):
        if record["status"] != "aligned":
            failures.setdefault(record["status"], i)
    indices = list(dict.fromkeys(indices + list(failures.values())))
    grid = Image.new("RGB", (SIZE * 7, SIZE * len(indices)))
    for row, i in enumerate(indices):
        grid.paste(strips[i], (0, row * SIZE))
    grid.save(target / "train.png")
    (target / "review.json").write_text(json.dumps(dict(records=records, indices=indices), indent=2))
    print(Counter(r["status"] for r in records))
    print("Selected rows", indices)
    for i in indices:
        print(i, {k: v for k, v in records[i].items() if k != "path"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("out"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--asset", type=Path, default=Path("out/n1-deps/face_landmarker.task"))
    args = parser.parse_args()
    review(args.root, args.output, args.asset)
