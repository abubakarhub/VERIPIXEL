import json
from io import BytesIO

import cv2
import numpy as np
import pytest
from PIL import Image

from backend.forensic.fusion import fuse
from backend.forensic.metadata import extract
from backend.forensic.pipeline import run, run_detector
from backend.experiments.samples import sample_rgb
from backend.experiments.simulator import encode


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(41)
    rgb = np.clip(rng.normal(128, 28, (256, 320, 3)), 0, 255).astype(np.uint8)
    for _ in range(90):
        color = tuple(int(x) for x in rng.integers(20, 245, 3))
        center = tuple(int(x) for x in rng.integers([0, 0], [320, 256]))
        cv2.circle(rgb, center, int(rng.integers(2, 13)), color, -1)
    return rgb


def test_ela_numerical_residual_independent_of_display(scene):
    result, maps = run_detector(scene, "JPEG", "ela", quality=84)
    stream = BytesIO()
    Image.fromarray(scene).save(stream, "JPEG", quality=84, subsampling=2)
    stream.seek(0)
    difference = np.abs(scene.astype(float) - np.asarray(Image.open(stream)))
    assert result["features"]["mean_residual"] == pytest.approx(difference.mean(), rel=1e-6)
    assert maps["ela"].shape == scene.shape[:2]
    assert maps["ela"].dtype == np.uint8
    assert maps["ela"].max() == 255


def test_png_ela_is_exploratory(scene):
    result, maps = run_detector(scene, "PNG", "ela")
    assert result["score"] is None and not result["applicable"]
    assert "Exploratory" in result["explanation"] and maps["ela"].any()


@pytest.mark.parametrize("edge", [1, 8, 24, 100])
def test_blank_and_small_images_are_inconclusive(edge):
    rgb = np.full((edge, edge, 3), 128, np.uint8)
    result, maps = run(rgb, "JPEG")
    assert result["fusion"]["status"] == "inconclusive"
    assert all(not result["detectors"][method]["applicable"] for method in ["sift", "orb"])
    assert maps["fusion"].max() == 0
    assert sum(result["histogram"]) == edge ** 2
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("method", ["sift", "orb"])
@pytest.mark.parametrize("rotation", [0, 90])
def test_copy_move_localizes_both_regions(scene, method, rotation):
    image = scene.copy()
    image[128:224, 170:266] = np.rot90(scene[20:116, 30:126], rotation // 90)
    result, maps = run_detector(image, "PNG", method)
    assert result["score"] >= 0.45 and result["features"]["inliers"] >= 6
    assert len(result["matched_pairs"]) == result["features"]["inliers"]
    assert maps[method][20:116, 30:126].any()
    assert maps[method][128:224, 170:266].any()
    assert maps[method + "_lines"].shape == scene.shape


@pytest.mark.parametrize("method", ["sift", "orb"])
def test_authentic_periodic_texture_has_no_verified_copy(method):
    tile = np.random.default_rng(2025).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    result, maps = run_detector(np.tile(tile, (4, 5, 1)), "PNG", method)
    assert result["applicable"] and result["score"] == 0
    assert not maps[method].any()


def test_weak_orb_matches_on_clean_facade_stay_low():
    # A clean training-family control with repeating windows and JPEG compression.
    pixels, _, fmt = encode(sample_rgb(56, 320, 240, "facade"), 70)
    detector, _ = run_detector(pixels, fmt, "orb")
    assert detector["applicable"] and detector["score"] < .15


@pytest.mark.parametrize("method", ["noise", "dct"])
def test_local_statistics_finite_and_registered(scene, method):
    image = scene[:249, :313]
    result, maps = run_detector(image, "JPEG", method)
    assert 0 <= result["score"] <= 1
    assert maps[method].shape == image.shape[:2]
    if method == "dct":
        features = result["features"]
        assert sum(features["ac_histogram_counts"]) == features["blocks"] * 63
    json.dumps(result, allow_nan=False)


def test_missing_metadata_and_private_gps_by_default():
    plain = Image.new("RGB", (31, 29))
    assert not extract(plain)["has_exif"]
    exif = Image.Exif()
    exif[34853] = {1: "N", 2: (12, 30, 0), 3: "W", 4: (34, 15, 0)}
    exif[305] = "Example editor"
    stream = BytesIO()
    plain.save(stream, "JPEG", exif=exif)
    stream.seek(0)
    with Image.open(stream) as image:
        hidden = extract(image)
        assert hidden["gps_present"] and "gps" not in hidden
        assert hidden["software"] == "Example editor"
        assert extract(image, True)["gps"] == {"latitude": 12.5, "longitude": -34.25}


def test_fusion_renormalizes_and_excludes_unavailable_maps():
    detectors = {name: {"score": value, "applicable": value is not None}
                 for name, value in {"sift": None, "orb": 0.75, "ela": None,
                                     "noise": 0.25, "dct": None}.items()}
    maps = {"orb": np.full((8, 8), 255, np.uint8), "noise": np.zeros((8, 8), np.uint8)}
    result, heat = fuse(detectors, maps, (8, 8))
    assert result["coverage"] == pytest.approx(0.60)
    assert result["score"] == pytest.approx((0.35 * 0.75 + 0.25 * 0.25) / 0.60)
    assert result["weights"]["ela"] == 0
    assert heat.min() == heat.max() == round(255 * 0.75 * 0.35 / 0.60)


def test_empty_fusion_reports_zero_coverage():
    result, heat = fuse({}, {}, (2, 3))
    assert result["status"] == "inconclusive" and result["score"] is None
    assert result["coverage"] == 0 and not heat.any()


def test_localizer_keeps_matching_regions_and_rejects_isolated_pixels(scene):
    from backend.forensic.highlights import highlight
    isolated = np.array([[240,0,0],[0,0,0],[0,0,210]], np.uint8)
    assert not highlight(isolated, (12,12), 180).any()
    image = scene.copy()
    image[130:226,178:274] = np.clip(scene[20:116,30:126].astype(int)-25,0,255)
    info, maps = run(image, "PNG")
    visible = maps["fusion"] > 0
    truth = np.zeros(scene.shape[:2], bool)
    truth[20:116,30:126] = truth[130:226,178:274] = True
    assert visible[20:116,30:126].any() and visible[130:226,178:274].any()
    assert (visible & truth).sum() / visible.sum() > .8
    assert np.array_equal(visible, maps["fusion"] >= 128)
    assert info["fusion"]["highlight_pixels"] == visible.sum()


def test_local_edit_mask_uses_native_coordinates_and_clears_unsupported_cells():
    from backend.forensic.local_edits import paint
    score = np.zeros((5,7),np.float32)
    score[1:4,4:] = .9
    score[0,0] = .95
    layer = paint((35,51),(score,[((4,6,15,17),.92)]),.8,.8,.008)
    expected = np.zeros((35,51),bool)
    expected[8:32,32:] = True
    expected[6:17,4:15] = True
    assert np.array_equal(layer>=128,expected)


def test_signed_ai_sample_verifies_only_with_its_embedded_credentials():
    from backend.config import ROOT
    from backend.forensic.credentials import trusted_ai_creation

    path = ROOT / "samples" / "ai-elevator-selfie.png"
    assert trusted_ai_creation(path.read_bytes(), "PNG")
    with Image.open(path) as image:
        stream = BytesIO()
        image.crop((0, 0, image.width - 1, image.height)).save(stream, "PNG")
    assert not trusted_ai_creation(stream.getvalue(), "PNG")


@pytest.mark.parametrize("sample",["facade-brightness","landscape-splice"])
def test_new_layer_finds_photometric_edit_from_pixels_alone(sample):
    from backend.config import ROOT
    with Image.open(ROOT/"samples"/f"{sample}.jpg") as im:
        _, maps = run(np.array(im.convert("RGB")),im.format)
    with Image.open(ROOT/"samples"/f"{sample}-mask.png") as ref:
        truth = np.array(ref.convert("L"))>127
    visible = maps["local_edits"]>0
    assert (visible & truth).sum() >= .10*(visible | truth).sum()
    assert np.all(maps["fusion"][visible]>=128)
