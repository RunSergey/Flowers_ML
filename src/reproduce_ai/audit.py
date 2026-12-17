"""Read-only dataset audit, including bouquet and exact-pixel leakage checks."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def fingerprint(data):
    digest = hashlib.sha256()
    for path in sorted(Path(data).rglob("*")):
        if path.is_file() and (path.suffix == ".csv" or "train" in path.parts or "test" in path.parts):
            digest.update(str(path.relative_to(data)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def audit(data, out):
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_csv(data / "train.csv")
    classes = read_csv(data / "classes.csv")
    test = read_csv(data / "test.csv")
    template = read_csv(data / "sample_submission.csv")
    crops = read_csv(data / "train_crop_bouquets.csv")
    by_id = {r["Id"]: r for r in crops}
    assert len({r["Id"] for r in rows}) == len(rows)
    assert len({r["Id"] for r in test}) == len(test)
    assert set(r["Id"] for r in rows).isdisjoint(r["Id"] for r in test)
    assert {r["Id"] for r in template} == {r["Id"] for r in test}
    assert len(template) == len(test)
    assert {int(r["Target"]) for r in classes} == set(range(30))
    assert {r["Id"] for r in rows} == set(by_id)
    groups = defaultdict(set)
    hashes = defaultdict(list)
    sizes = []
    for r in rows:
        groups[by_id[r["Id"]]["bouquet_id"]].add(int(r["fold"]))
    assert all(len(folds) == 1 for folds in groups.values()), "Bouquet spans folds"
    for r in rows + test:
        folder = "train" if "fold" in r else "test"
        with Image.open(data / folder / (r["Id"] + ".jpg")) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
            im.load()
            sizes.append(im.size)
            digest = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
        hashes[digest].append({"Id": r["Id"], "fold": r.get("fold", "test"), "Target": r.get("Target")})
    duplicates = [rs for rs in hashes.values() if len(rs) > 1]
    cross = [rs for rs in duplicates if len({r["fold"] for r in rs}) > 1]
    assert not cross, f"Exact pixel duplicates cross folds/test: {cross[:3]}"
    counts = {}
    for fold in range(3):
        counter = Counter(int(r["Target"]) for r in rows if int(r["fold"]) == fold)
        assert set(counter) == set(range(30)), "Missing class in fold"
        counts[str(fold)] = [counter[c] for c in range(30)]
    report = dict(train_images=len(rows), test_images=len(test), bouquets=len(groups),
                  fold_class_counts=counts, exact_duplicate_groups=len(duplicates),
                  cross_fold_exact_duplicates=cross, bouquet_overlap=False,
                  image_size_quantiles=np.quantile(sizes, [0, .1, .5, .9, 1], axis=0).tolist(),
                  fingerprint=fingerprint(data))
    (out / "data_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("data", type=Path)
    cli.add_argument("out", type=Path)
    a = cli.parse_args()
    audit(a.data, a.out)
