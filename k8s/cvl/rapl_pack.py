"""Create a private CVL input archive from the reviewed B3.2 training and validation rows."""
import argparse
import csv
import hashlib
import io
import tarfile
from pathlib import Path

from ab.nn.util.rapl_retrain import IMDB_SHA, LIST, MODULES, require, sha, verify_bundle


def pack(run, images, destination):
    private = Path(__file__).resolve().parents[2] / "out"
    require(destination.resolve().is_relative_to(private.resolve()), "Use the ignored out/ directory")
    bundle = run / "inputs"
    weights = run / "ir50_imdb.pt"
    verify_bundle(bundle, images)
    require(sha(weights.read_bytes()) == IMDB_SHA, "Expected the verified IR50 backbone")
    files = {f"inputs/{f}": bundle / f for f in (*MODULES, LIST)}
    files["ir50_imdb.pt"] = weights
    files["runner.py"] = Path(__file__).resolve().parents[2] / "ab/nn/util/rapl_retrain.py"
    with (bundle / LIST).open(encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream):
            name = record["filename"]
            require(record["fold"] in ("train", "val") and Path(name).name == name, "Unsafe input")
            files["images/" + name] = images / name
    require(len(files) == 13029, "Incomplete package")
    with tarfile.open(destination, mode="x:gz", compresslevel=1) as archive:
        for name, file in files.items():
            raw = file.read_text(encoding="utf-8").encode() if name == "runner.py" else file.read_bytes()
            info = tarfile.TarInfo(name)
            info.mode = 0o600
            info.size = len(raw)
            archive.addfile(info, io.BytesIO(raw))
    with destination.open("rb") as stream:
        print(hashlib.file_digest(stream, "sha256").hexdigest(), destination.stat().st_size, len(files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "images", "destination"):
        parser.add_argument(key, type=Path)
    pack(**vars(parser.parse_args()))
