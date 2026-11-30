"""Benchmark datasets with family-level provenance and lazy image loading."""

from dataclasses import dataclass, field
import csv
from hashlib import sha256
from itertools import product
from pathlib import Path
import re

import numpy as np
from PIL import Image

from .samples import sample_rgb
from .simulator import encode, simulate


@dataclass
class Case:
    id: str
    family: str
    label: int
    kind: str
    params: dict = field(default_factory=dict)
    path: Path | None = None
    masks: tuple = ()
    convention: str = "unavailable"


QUALITIES = (50, 70, 90, 100)
ROTATIONS = (0, 15, 45, 90)
AREAS = (.05, .10, .20, .30)
WIDTHS = (320, 480)


def synthetic_cases(profile="quick", seed=42):
    if profile not in ("quick", "full"):
        raise ValueError("Unknown experiment profile.")
    cases = []
    for index in range(12):
        family = f"scene-{seed}-{index:02d}"
        base = {"scene_seed": seed + index * 2, "donor_seed": seed + index * 2 + 1,
                "style": "landscape" if index % 2 == 0 else "facade"}
        if profile == "quick":
            conditions = [(WIDTHS[(index // 2) % 2], QUALITIES[index % 4],
                           ROTATIONS[(index * 3) % 4], AREAS[(index + index // 4) % 4])]
        else:
            conditions = product(WIDTHS, QUALITIES, ROTATIONS, AREAS)
        clean = set()
        for width, quality, rotation, area in conditions:
            params = dict(base, width=width, height=width * 3 // 4, jpeg_quality=quality)
            stem = f"{family}-w{width}-q{quality}"
            if (width, quality) not in clean:
                cases.append(Case(stem+"-clean", family, 0, "clean", params))
                clean.add((width, quality))
            for kind in ("copy-move", "splice"):
                cases.append(Case(f"{stem}-r{rotation}-a{round(100*area)}-{kind}", family, 1,
                                  kind, dict(params, rotation=rotation, area=area),
                                  convention="source-and-destination" if kind == "copy-move" else "destination"))
    return cases


def split_families(cases, seed=42):
    families = sorted({c.family for c in cases}, key=lambda f: sha256(f"{seed}/{f}".encode()).digest())
    if len(families) < 3:
        raise ValueError("At least three independent image families are required for train/validation/test.")
    n_test = max(1, round(len(families) * .20))
    n_val = max(1, round(len(families) * .20))
    return {fam: "test" if i < n_test else "validation" if i < n_test+n_val else "train"
            for i, fam in enumerate(families)}


def _safe_child(root, name):
    path = (root / name).resolve()
    if not name or Path(name).is_absolute() or not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Manifest references an invalid dataset file.")
    return path


def _manifest(root):
    cases = []
    with (root / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"image", "family", "label"}.issubset(reader.fieldnames or []):
            raise ValueError("Manifest must contain image, family and label.")
        for row in reader:
            label = int(row["label"])
            if label not in (0, 1) or not row["family"].strip():
                raise ValueError("Each manifest row needs a binary label and a nonempty family.")
            mask = (_safe_child(root, row["mask"]),) if row.get("mask") else ()
            cases.append(Case(row["image"], row["family"], label, row.get("kind") or
                              ("manipulation" if label else "clean"), path=_safe_child(root, row["image"]),
                              masks=mask, convention=row.get("convention") or "dataset-defined"))
    return cases


def real_cases(dataset, root):
    if dataset not in ("comofod", "casia", "coverage"):
        raise ValueError("Unsupported dataset.")
    if root is None or not Path(root).is_dir():
        raise ValueError(f"Supply the local {dataset} dataset root.")
    root = Path(root).resolve()
    if (root / "manifest.csv").is_file():
        cases = _manifest(root)
    else:
        extensions = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
        files = sorted(p for p in root.rglob("*") if p.suffix.lower() in extensions and p.is_file())
        if dataset == "casia":
            cases = _casia(files, root)
        else:
            cases = _paired(files, root, dataset)
    if not cases:
        raise ValueError(f"No {dataset} images recognized. Check the layout or add a manifest.csv.")
    if len({c.id for c in cases}) != len(cases):
        raise ValueError("Dataset contains duplicate image identifiers.")
    return cases


def _paired(files, root, dataset):
    # CoMoFoD variants can live in separate directories from masks. Two- and
    # three-digit identifiers distinguish the large and small source families.
    masks = {}
    for p in files:
        name = p.stem.lower()
        if dataset == "coverage" and p.parent.name.lower() == "mask":
            masks[name] = p
        if dataset == "comofod" and re.fullmatch(r"\d{2,3}_b", name):
            masks[name] = p
    out = []
    for p in files:
        name = p.stem.lower()
        if dataset == "coverage":
            match = re.fullmatch(r"(\d+)(t?)", name)
            if not match or p.parent.name.lower() != "image":
                continue
            number, tag = match.groups()
            label = int(tag == "t")
            available = tuple(masks[number+suffix] for suffix in ("copy", "forged") if number+suffix in masks)
            convention = "source-and-destination" if len(available) == 2 else (
                "destination" if number+"forged" in masks else "source")
        else:
            match = re.fullmatch(r"(\d{2,3})_(o|f)(?:_.*)?", name)
            if not match:
                continue
            number, tag = match.groups()
            label = int(tag == "f")
            available = (masks[number+"_b"],) if number+"_b" in masks else ()
            convention = "dataset-binary-mask"
        valid = available if label else ()
        out.append(Case(p.relative_to(root).as_posix(), dataset+"-"+number, label,
                        "copy-move" if label else "clean", path=p, masks=valid,
                        convention=convention if valid else "unavailable"))
    return out


def _casia(files, root):
    # Union both source-image IDs for every derivative before splitting.
    parent = {}

    def find(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    cases = []
    masks = {p.stem.lower()[:-3]: p for p in files if p.stem.lower().endswith("_gt")}
    hashes = {}
    for p in files:
        name = p.stem.lower()
        if name.endswith("_gt") or re.search(r"mask|ground.?truth", p.parent.name, flags=re.I):
            continue
        authentic = re.fullmatch(r"au_([a-z]{3})_(\d+)", name)
        if authentic:
            fam = authentic[1] + authentic[2]
            # Connect byte-identical source duplicates even if their IDs differ.
            digest = sha256(p.read_bytes()).digest()
            if digest in hashes:
                parent[find(fam)] = find(hashes[digest])
            hashes[digest] = fam
            label, kind = 0, "clean"
        elif name.startswith("tp_"):
            keys = re.findall(r"(?:^|_)([a-z]{3}\d{4,6})(?=_|$)", name)
            if len(keys) != 2:
                raise ValueError("CASIA source IDs could not be parsed. Supply a corrected family manifest.")
            fam, donor = keys
            parent[find(donor)] = find(fam)
            label, kind = 1, ("copy-move" if keys[0] == keys[1] else "splice")
        else:
            continue
        mask = (masks[name],) if label and name in masks else ()
        cases.append(Case(p.relative_to(root).as_posix(), fam, label, kind, path=p,
                          masks=mask, convention="dataset-gt" if mask else "unavailable"))
    for case in cases:
        case.family = "casia-" + find(case.family)
    return cases


def load_case(case):
    """Return decoded RGB, file format, optional aligned GT, and parameters."""
    if case.path is not None:
        with Image.open(case.path) as image:
            fmt = image.format
            rgb = np.asarray(image.convert("RGB")).copy()
        mask = None
        params = {"kind": case.kind, "mask_convention": case.convention}
        for path in case.masks:
            with Image.open(path) as ref:
                raw = np.asarray(ref.convert("L"))
            if raw.shape != rgb.shape[:2]:
                params["mask_warning"] = "Reference mask dimensions differ from image."
                return rgb, fmt, None, params
            binary = raw > (0 if int(raw.max()) <= 1 else 127)
            mask = binary if mask is None else mask | binary
        return rgb, fmt, mask, params
    rgb, fmt, mask, params, _ = render_synthetic(case)
    return rgb, fmt, mask, params


def render_synthetic(case):
    p = case.params
    w, h = p["width"], p["height"]
    rgb = sample_rgb(p["scene_seed"], w, h, p["style"])
    if not case.label:
        decoded, data, fmt = encode(rgb, p["jpeg_quality"])
        return decoded, fmt, None, p, data
    side = int(round(np.sqrt(w*h*p["area"])))
    # Put the rotated box near the opposite corner, fully within the canvas.
    angle = np.deg2rad(p["rotation"])
    extent = int(np.ceil((side-1)*(abs(np.sin(angle))+abs(np.cos(angle))) - 1e-8)) + 1
    dst = (max(0, w-extent-2), max(0, h-extent-2))
    donor = None
    if case.kind == "splice":
        donor = sample_rgb(p["donor_seed"], w, h, "facade" if p["style"] == "landscape" else "landscape")
    sim = simulate(rgb, kind=case.kind, roi=(2, 2, side, side), destination=dst,
                   rotation=p["rotation"], jpeg_quality=p["jpeg_quality"], donor=donor,
                   seed=p["scene_seed"], family_id=case.family)
    return sim.rgb, sim.format, sim.mask, {**p, **sim.parameters}, sim.encoded


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Write deterministic synthetic JPEGs, masks and a manifest.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=("quick", "full"), default="quick")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = synthetic_cases(args.profile, args.seed)
    with (args.out/"manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image","family","label","kind","mask","convention","parameters"])
        writer.writeheader()
        for case in cases:
            _, _, mask, params, encoded = render_synthetic(case)
            filename = case.id + ".jpg"
            (args.out/filename).write_bytes(encoded)
            maskname = case.id + "-mask.png" if mask is not None else ""
            if maskname:
                Image.fromarray(mask).save(args.out/maskname)
            writer.writerow(dict(image=filename, family=case.family, label=case.label, kind=case.kind,
                                 mask=maskname, convention=case.convention, parameters=json.dumps(params)))
    print(f"Wrote {len(cases)} labeled examples.")


if __name__ == "__main__":
    main()
