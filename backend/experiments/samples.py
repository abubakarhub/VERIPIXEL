"""Generate original, seeded scenes for demonstrations and synthetic controls."""

from pathlib import Path
import argparse

import cv2
import numpy as np
from PIL import Image

from backend.sample_catalog import SAMPLES
from .simulator import simulate


def _field(rng, width, height, cols, rows):
    coarse = rng.normal(0, 1, (rows, cols)).astype(np.float32)
    return cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)


def sample_rgb(seed=42, width=640, height=400, style="landscape"):
    if width < 32 or height < 32 or width * height > 8_000_000:
        raise ValueError("Sample dimensions must be at least 32 pixels and at most 8 megapixels.")
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:height, :width]
    yy = y / height
    xx = x / width
    if style == "landscape":
        sky = np.array([80, 135, 162]) + yy[..., None] * [115, 80, 32]
        cloud = np.maximum(0, _field(rng, width, height, 10, 11) - 0.6)
        scene = sky + cloud[..., None] * [20, 18, 14]
        terrain = _field(rng, width, height, 27, 22)
        rock = _field(rng, width, height, 90, 60)
        for index, color in enumerate(([129, 159, 164], [99, 131, 139], [55, 87, 93], [35, 65, 64])):
            anchors = rng.uniform(-0.14, 0.13, 8 + index * 2)
            ridge = 0.35 + 0.115 * index + np.interp(xx[0], np.linspace(0, 1, len(anchors)), anchors)
            ridge += 0.016 * np.sin(xx[0] * 48 + rng.uniform(0, 7))
            distance = yy - ridge
            relief = terrain * 6 + rock * 3 + np.sin(xx * 160 + yy * 34) * 2
            shade = np.clip(np.gradient(ridge) * width * 6, -18, 18)
            mountain = np.asarray(color) + (relief + shade[None, :])[..., None]
            if index < 2:
                snow = (distance < 0.035 + terrain * 0.018) & (shade[None, :] + rock * 5 > 3)
                mountain[snow] += [44, 39, 30]
            scene = np.where((distance >= 0)[..., None], mountain, scene)
    elif style == "facade":
        # Architectural repetition is authentic by construction in this control.
        tile_w = max(12, int(width / rng.integers(7, 13)))
        tile_h = max(14, int(height / rng.integers(5, 9)))
        u, v = x % tile_w / tile_w, y % tile_h / tile_h
        plaster = np.array([184, 146, 111]) + rng.integers(-22, 23, 3)
        scene = np.empty((height, width, 3), dtype=np.float32)
        scene[:] = plaster
        frame = (u > .15) & (u < .86) & (v > .12) & (v < .82)
        scene[frame] = [72, 74, 69]
        glass = (u > .21) & (u < .79) & (v > .17) & (v < .75)
        pane = 0.25 + .75 * ((u + v * .35) % 1)
        scene[glass] = (np.asarray([51, 77, 81]) + pane[..., None] * [45, 39, 33])[glass]
        scene[frame & (abs(u - .5) < .025)] = plaster * .67
        scene[(v > .81) & (v < .87)] = plaster * .77
        scene += (_field(rng, width, height, 19, 12) * 4)[..., None]
    else:
        raise ValueError("Choose landscape or facade.")
    grain = rng.normal(0, 2.3, (height, width, 1))
    return np.clip(scene + grain, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("samples"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for style in ("landscape", "facade"):
        Image.fromarray(sample_rgb(args.seed, style=style)).save(args.out / f"{style}.png")

    rocket = Path(__file__).resolve().parents[2] / "samples" / SAMPLES["rocket"].filename
    with Image.open(rocket) as image:
        sources = {"rocket": np.asarray(image.convert("RGB"))}
    for key in ("landscape", "facade"):
        with Image.open(args.out / SAMPLES[key].filename) as image:
            sources[key] = np.asarray(image.convert("RGB"))
    for sample in SAMPLES.values():
        edit = sample.edit
        if edit is None:
            continue
        result = simulate(sources[edit.base], kind=edit.kind, roi=edit.roi, destination=edit.destination,
                          donor=sources.get(edit.donor), brightness=edit.brightness, jpeg_quality=95,
                          seed=args.seed)
        (args.out / sample.filename).write_bytes(result.encoded)
        Image.fromarray(result.mask).save(args.out / sample.mask_filename)


if __name__ == "__main__":
    main()
