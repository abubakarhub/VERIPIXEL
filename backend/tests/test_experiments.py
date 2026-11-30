import json

import numpy as np
from PIL import Image
import pytest

from backend.experiments.datasets import load_case, real_cases, split_families, synthetic_cases
from backend.experiments.metrics import classification, mask_metrics, tune_threshold
from backend.experiments.samples import sample_rgb
from backend.experiments.simulator import simulate
from backend.experiments.train import ALGORITHMS, predict_saved, train_models


def test_seeded_copy_is_repeatable_and_exact():
    rgb = sample_rgb(7,120,80)
    original = rgb.copy()
    kwargs = dict(roi=(2,4,12,10),destination=(50,52),seed=7)
    a,b = simulate(rgb,**kwargs),simulate(rgb,**kwargs)
    assert np.array_equal(a.rgb, b.rgb) and a.encoded == b.encoded and a.parameters == b.parameters
    np.testing.assert_array_equal(a.rgb[52:62,50:62], rgb[4:14,2:14])
    assert np.count_nonzero(a.mask) == 240
    assert a.parameters["mask_convention"] == "source-and-destination"
    np.testing.assert_array_equal(rgb,original)


def test_rotated_splice_and_brightness():
    rgb = np.zeros((64,96,3), np.uint8)
    donor = np.full((40,40,3), 70, np.uint8)
    splice = simulate(rgb,kind="splice",donor=donor,roi=(2,2,6,12),destination=(20,12),
                      brightness=10,rotation=90)
    np.testing.assert_array_equal(splice.mask>0,splice.rgb[:,:,0]>0)
    assert np.count_nonzero(splice.mask) == 72 and np.max(splice.rgb) == 80
    lit = simulate(rgb,kind="brightness",roi=(2,4,5,6),brightness=100)
    assert np.count_nonzero(lit.mask) == 30
    assert np.all(lit.rgb[4:10,2:7] == 100)
    assert simulate(rgb,kind="brightness",roi=(2,4,5,6),brightness=100,jpeg_quality=50).format == "JPEG"


def test_simulation_rejects_bad_roi_or_noop():
    rgb = sample_rgb(6,100,80)
    with pytest.raises(ValueError):
        simulate(rgb,roi=(90,50,55,30))
    with pytest.raises(ValueError):
        simulate(rgb,roi=(2,2,12,20),destination=(2,2))
    with pytest.raises(ValueError):
        simulate(rgb,kind="splice")


def test_metrics_ties_and_empty_masks():
    a,b = np.array([1,1,0]),np.array([0,1,1])
    assert mask_metrics(a,b) == {"iou":pytest.approx(1/3),"pixel_f1":.5}
    assert mask_metrics(None,b)["iou"] is None
    assert mask_metrics(a*0,a*0)["iou"] is None
    result = classification([0,1,0,1],[.5,.5,.2,.9],.5)
    assert result["confusion_matrix"] == [[1,1],[0,2]]
    assert result["roc_auc"] == pytest.approx(.875)
    assert classification([0,0],[.2,.3],.5)["roc_auc"] is None
    assert tune_threshold([0,0,1,1],[.2,.4,.45,.7])[0] == pytest.approx(.45)
    assert tune_threshold([],[])[0] == .5


def test_synthetic_profiles_and_grouping():
    quick = synthetic_cases()
    full = synthetic_cases("full")
    assert len(quick) == 36 and len(full) == 3168
    for axis, desired in [("jpeg_quality",{50,70,90,100}),("rotation",{0,15,45,90}),("area",{.05,.1,.2,.3})]:
        assert {c.params[axis] for c in quick if c.label} == desired
    splits = split_families(quick)
    assert set(splits.values()) == {"train","validation","test"}
    assert splits == split_families(list(reversed(quick)))
    for case in [full[30],full[-1]]:
        rgb,fmt,mask,p = load_case(case)
        assert fmt == "JPEG" and rgb.shape[:2] == mask.shape
        assert p["destination_pixels"]/mask.size == pytest.approx(p["area"],abs=.006)


def test_threshold_respects_clean_budget_and_maximizes_recall():
    labels = [0]*10 + [1]*32 + [1]*96
    scores = [.1]*9 + [.85] + [.90]*32 + [.4]*96
    threshold, _ = tune_threshold(labels, scores)
    assert classification(labels, scores, threshold)["confusion_matrix"] == [[9,1],[0,128]]
    # With tied scores, rejecting all can be the only feasible validation decision.
    threshold, _ = tune_threshold(labels, [1.0]*len(labels))
    assert classification(labels, [1.0]*len(labels), threshold)["confusion_matrix"] == [[10,0],[128,0]]
    assert tune_threshold([0,0], [.75,.9])[0] > .9
    assert tune_threshold([1,1], [.1,.8])[0] == .5


def test_tied_recall_chooses_fewer_clean_alarms():
    labels = [0]*10 + [1]*16
    scores = [.1]*9 + [.6] + [.8]*16
    threshold, _ = tune_threshold(labels, scores)
    assert threshold == .8
    assert classification(labels, scores, threshold)["confusion_matrix"] == [[10,0],[0,16]]


def image(path, value=128, size=(32,24)):
    path.parent.mkdir(parents=True,exist_ok=True)
    Image.new("L",size,value).save(path)


def test_coverage_adapter_and_misaligned_masks(tmp_path):
    image(tmp_path/"image/1.tif")
    image(tmp_path/"image/1t.tif")
    image(tmp_path/"mask/1copy.tif",0)
    image(tmp_path/"mask/1forged.tif",255)
    a,b = real_cases("coverage",tmp_path)
    assert a.family == b.family
    assert b.convention == "source-and-destination" and len(b.masks) == 2
    assert load_case(b)[2].all()
    image(tmp_path/"mask/1forged.tif",255,(21,30))
    _,_,mask,params = load_case(b)
    assert mask is None and "mask_warning" in params


def test_comofod_postprocessed_variants_share_family(tmp_path):
    for name in ["001_O.png","001_F.png","001_B.png","variant/001_F_JC90.jpg","01_O.png"]:
        image(tmp_path/name)
    cases = real_cases("comofod",tmp_path)
    assert len(cases) == 4 and len({c.family for c in cases}) == 2
    assert all(load_case(c)[2] is not None for c in cases if c.label)


def test_casia_links_both_source_ids_and_ground_truth(tmp_path):
    for i in (1,2,3):
        image(tmp_path/f"Au/Au_nat_{i:05d}.png",i)
    for a,b in [(1,2),(2,3)]:
        stem = f"Tp_D_CRN_S_N_nat{a:05d}_nat{b:05d}_10997"
        image(tmp_path/f"Tp/{stem}.tif")
        image(tmp_path/f"groundtruth/{stem}_gt.png",255)
    cases = real_cases("casia",tmp_path)
    assert len(cases) == 5 and len({c.family for c in cases}) == 1
    assert all(c.masks for c in cases if c.label)
    with pytest.raises(ValueError):
        split_families(cases)


def test_manifest_rejects_escaped_image(tmp_path):
    root = tmp_path/"root"
    root.mkdir()
    image(tmp_path/"outside.png")
    (root/"manifest.csv").write_text("image,family,label\n../outside.png,x,1\n")
    with pytest.raises(ValueError):
        real_cases("coverage",root)


def test_portable_trained_scores_survive_json_roundtrip():
    items = [{"base":{},"label":i%2,"split":"train","features":[i%2,1]*5,"pipeline_ms":4} for i in range(12)]
    rows = []
    artifacts = train_models(items, rows, 42, {"sift":"test"})
    detectors = {k:{"applicable":True,"score":1} for k in ALGORITHMS}
    for model in artifacts.values():
        model.update(evaluation={"f1":1},dataset="synthetic")
        saved = json.loads(json.dumps(model))
        out = predict_saved(saved,{"detectors":detectors,"versions":{"sift":"test"}})
        assert out and out["score"] > .5
        assert predict_saved(saved,{"detectors":detectors,"versions":{"sift":"changed"}}) is None
