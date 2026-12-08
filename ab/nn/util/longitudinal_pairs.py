"""L2 signed AgeDB pair manifests and deterministic identity-balanced training sampler."""
import argparse
import csv
import hashlib
import itertools
import json
import random
import subprocess
import tempfile
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from ab.nn.util.age_longitudinal import AUDIT_SHA, PRIVATE, REPO, REVIEW_SHA, exclusions, interval
from ab.nn.util.age_manifest import SPLITS, audit, read_csv, write_csv
from ab.nn.util.agedb_prepare import FROZEN_SHA, digest, frozen_rows

VERSION = "agedb-l2-v1"
L1_SHA = "1a41c63c366e03aa4ce61505c575eeeb4a9155ef1c29cfb0fc5220d010e3f105"
FIELDS = ("pair_id", "subject_id", "anchor", "query", "delta_age", "interval", "l1_pair_id")
LOWER = (1, 5, 10, 20)


@dataclass(frozen=True)
class Photo:
    number: int
    path: str
    age: int


def partition(rows, removed):
    stats = audit(rows)
    if stats["images_without_subject_id"] or stats["known_subjects_crossing_splits"]:
        raise ValueError("Missing or overlapping subject identity")
    seen = set()
    parts = {split: defaultdict(list) for split in SPLITS}
    for r in rows:
        number = int(Path(r["path"]).name.split("_", 1)[0])
        if number in seen:
            raise ValueError("AgeDB image numbers must be unique")
        seen.add(number)
        if r["path"] not in removed:
            parts[r["split"]][r["subject_id"]].append(Photo(number, r["path"], int(r["age_years"])))
    return parts


def pair(subject, a, b):
    """Call with two distinct eligible photos of one subject. Orient using image numbers only."""
    low, high = sorted((a, b), key=lambda p: p.number)
    key = hashlib.sha256(f"{VERSION}\0{low.number}\0{high.number}".encode()).digest()
    anchor, query = (high, low) if key[0] & 1 else (low, high)
    delta = query.age - anchor.age
    return dict(pair_id=key.hex(), subject_id=subject, anchor=anchor.path, query=query.path,
                delta_age=delta, interval=interval(abs(delta)), l1_pair_id="")


def both_directions(row):
    """Expand a manifest row (including CSV input) into two views of one statistical unit."""
    delta = int(row["delta_age"])
    return (dict(row, delta_age=delta),
            dict(row, anchor=row["query"], query=row["anchor"], delta_age=-delta))


class TrainSampler:
    """Index intervals of possible partners per photo, without constructing the training pairs."""
    def __init__(self, partitions):
        self.index = {}
        for subject, photos in sorted(partitions["train"].items()):
            photos = sorted(photos, key=lambda p: (p.age, p.number))
            ages = [p.age for p in photos]
            bands = []
            for band, lower in enumerate(LOWER):
                ends, ranges = [], []
                total = 0
                for i, p in enumerate(photos):
                    start = bisect_left(ages, p.age + lower)
                    stop = (bisect_left(ages, p.age + LOWER[band + 1])
                            if band + 1 < len(LOWER) else len(ages))
                    if start < stop:
                        total += stop - start
                        ends.append(total)
                        ranges.append((i, start))
                if total:
                    bands.append((ends, ranges))
            if bands:
                self.index[subject] = (photos, bands)

    def epoch(self, epoch, *, seed=20261208, pairs_per_subject=16):
        if epoch < 0 or pairs_per_subject < 1:
            raise ValueError("Expected nonnegative epoch and positive pair budget")
        rng = random.Random(f"{VERSION}/{seed}/{epoch}")
        views = []
        for subject, (photos, bands) in self.index.items():
            order = list(range(len(bands)))
            for draw in range(pairs_per_subject):
                slot = draw % len(order)
                if slot == 0:
                    rng.shuffle(order)
                ends, ranges = bands[order[slot]]
                rank = rng.randrange(ends[-1])
                block = bisect_right(ends, rank)
                i, start = ranges[block]
                offset = rank - (ends[block - 1] if block else 0)
                views.extend(both_directions(pair(subject, photos[i], photos[start + offset])))
        rng.shuffle(views)
        return views


def reviewed_inputs():
    root = PRIVATE / "agedb-audit-20261205-01"
    rows = frozen_rows(PRIVATE / "age-phase0/subjects.csv")
    raw_audit = (root / "audit.json").read_bytes()
    raw_review = (root / "visual-review.json").read_bytes()
    if digest(raw_audit) != AUDIT_SHA or digest(raw_review) != REVIEW_SHA:
        raise ValueError("AgeDB audit or reviewed decisions changed")
    a, r = json.loads(raw_audit), json.loads(raw_review)
    groups = a["byte_duplicates"] + a["rgb_pixel_duplicates"]
    groups.extend(entry["paths"] for entry in r["pairs"] if entry["similar_composition"])
    removed = exclusions({row["path"]: row for row in rows}, groups)
    return rows, removed


def export_split(file, subjects, l1=None):
    counts, ids = Counter(), defaultdict(set)
    with file.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        for subject, photos in sorted(subjects.items()):
            for a, b in itertools.combinations(sorted(photos, key=lambda p: p.number), 2):
                row = pair(subject, a, b)
                if l1 is not None:
                    early, late = sorted((a, b), key=lambda p: (p.age, p.path))
                    previous = l1.pop((early.path, late.path))
                    if (previous["subject_id"] != subject or int(previous["true_gap"]) != late.age-early.age
                            or previous["interval"] != row["interval"]):
                        raise ValueError("L1 pair metadata mismatch")
                    row["l1_pair_id"] = previous["pair_id"]
                writer.writerow(row)
                for category in (row["interval"], "different" if row["delta_age"] else "same"):
                    counts[category] += 1
                    ids[category].add(subject)
    if l1:
        raise ValueError("Unmatched archived L1 pairs")
    return {k: [n, len(ids[k])] for k, n in counts.items()}


def build(target):
    target = target.resolve()
    if not target.is_relative_to(PRIVATE.resolve()) or target.exists():
        raise ValueError("Use a fresh private directory under out/")
    filenames = [f"{s}.csv" for s in SPLITS] + ["train-epoch0.csv", "summary.json"]
    for name in filenames:
        subprocess.run(["git", "check-ignore", "-q", "--", str(target / name)], cwd=REPO, check=True)
    rows, removed = reviewed_inputs()
    parts = partition(rows, removed)
    archive = PRIVATE / "mobileagenet-l1-v1/manifest.csv"
    if digest(archive.read_bytes()) != L1_SHA:
        raise ValueError("Archived L1 pair manifest changed")
    l1 = {(r["anchor"], r["query"]): r for r in read_csv(archive)}
    report = dict(version=VERSION, manifest_sha256=FROZEN_SHA, audit_sha256=AUDIT_SHA,
                  review_sha256=REVIEW_SHA, l1_manifest_sha256=L1_SHA, splits={}, sha256={})
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        run = Path(temp) / "run"
        run.mkdir()
        for split in SPLITS:
            original = [r for r in rows if r["split"] == split]
            sizes = Counter(r["subject_id"] for r in original)
            flow = export_split(run / f"{split}.csv", parts[split], l1 if split == "test" else None)
            report["splits"][split] = dict(raw_images=len(original), raw_subjects=len(sizes),
                                           raw_pairs=sum(n*(n-1)//2 for n in sizes.values()),
                                           removed_images=Counter(removed[r["path"]] for r in original
                                                                  if r["path"] in removed), eligible=flow)
        sample = TrainSampler(parts).epoch(0)
        write_csv(run / "train-epoch0.csv", FIELDS, sample)
        report["epoch0_views"] = len(sample)
        for file in sorted(run.glob("*.csv")):
            with file.open("rb") as stream:
                report["sha256"][file.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        (run / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        run.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
