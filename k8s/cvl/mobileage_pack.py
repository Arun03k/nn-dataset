"""Package P0 code, ImageNet V2 and the reviewed train/validation table for CVL."""
import argparse
import hashlib
import io
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ("nn/MobileAgeNet", "loader/agedb", "loader/agemanifest", "transform/age_eval",
           "util/age_manifest", "util/agedb_prepare", "util/agedb_integrity", "util/mobileage_p0")


def pack(run, table, output):
    from ab.nn.util.mobileage_p0 import IMAGENET, TABLE, WEIGHTS, verify

    if not output.resolve().is_relative_to((ROOT / "out").resolve()):
        raise ValueError("Store private inputs under out/")
    verify(table, TABLE)
    verify(run / WEIGHTS, IMAGENET)
    files = {"trainval.csv": table, WEIGHTS: run / WEIGHTS}
    files.update({f"ab/nn/{src}.py": ROOT / f"ab/nn/{src}.py" for src in SOURCES})
    with tarfile.open(output, "x:gz") as archive:
        # A namespace directory alone loses to the image's installed ab package.
        # Empty package markers keep the run isolated from LEMUR database startup.
        for directory in ("ab", "ab/nn", "ab/nn/nn", "ab/nn/loader", "ab/nn/transform", "ab/nn/util"):
            archive.addfile(tarfile.TarInfo(directory + "/__init__.py"))
        for target, path in files.items():
            raw = path.read_text(encoding="utf-8").encode() if target.endswith(".py") else path.read_bytes()
            info = tarfile.TarInfo(target)
            info.size, info.mode = len(raw), 0o600
            archive.addfile(info, io.BytesIO(raw))
    print(hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "table", "output"):
        parser.add_argument(key, type=Path)
    pack(**vars(parser.parse_args()))
