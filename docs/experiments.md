# Experiments and datasets

Run these commands in PowerShell from the repository root after setup.

## Whole-image AI-origin benchmark

### Starter CSV training

The starter experiment fits logistic regression on the two GPTTrace views and the MetaProof score from each image in the starter CSV. It uses all 10 camera photos and all 10 AI-generated images, with the two pretrained models frozen. It then chooses a separate cutoff that adds zero false flags on the calibration photos. The candidate can add flags to the existing screen.

The final test uses 24 unused camera photos each from Berkeley and MICC and 24 additional generated images each from the Nano Banana Pro and GPT Image exports, using rows 60–83. It excludes file hashes from training and earlier comparisons and screens for close copies of the training images. It measures pixel classification with user labels and signed records excluded. [Trained weights](../results/ai-origin/starter-head.json) · [Per-file test results](../results/ai-origin/starter-training-test.json)

| Fresh test set | Previous screen flagged | Screen with the trained classifier flagged |
| --- | ---: | ---: |
| Real camera photos | 2/48 | 2/48 |
| Nano Banana Pro images | 6/24 | 11/24 |
| GPT Image photos | 16/24 | 21/24 |

The app uses the trained classifier as a fallback for new uploads. Both pretrained model files must be present. The 20 training images and 96 test images are a small experiment, and the benchmark covers only the two generated-image exports listed above.

```powershell
.\.venv\Scripts\python.exe -m backend.experiments.ai_starter_training fit --model results/ai-origin/starter-head.json
.\.venv\Scripts\python.exe -m backend.experiments.ai_starter_training test --model results/ai-origin/starter-head.json --report results/ai-origin/starter-training-test.json
```

### Full-frame follow-up

On 96 additional files, the center-crop check flagged 20 of 48 AI images and 1 of 48 camera photos. With the full-frame check, AI detections rose to 24 of 48 while the camera count stayed at 1 of 48. The holdout used 24 originals each from Berkeley and MICC and 24 generated images each from the Nano Banana Pro and GPT Image exports, using rows 36–59. Exact duplicates of calibration files were excluded. The threshold was chosen on the earlier 132-file comparison. A full-frame GPTTrace score can add a flag when MetaProof also scores the image at least 0.65.

User labels are excluded from the classifier counts. The locally labeled photo matched a half-size JPEG re-export and matched none of the 96 holdout files. The uploaded photo is stored locally and omitted from the report. [Per-file results](../results/ai-origin/heldout-expanded.json)

| Labeled inputs | Count | MetaProof v3 flagged | GPTTrace ViT-S flagged |
| --- | ---: | ---: | ---: |
| Berkeley and MICC camera photos | 60 | 0 | 1 |
| Nano Banana Pro dataset | 36 | 4 | 8 |
| GPT Image dataset | 36 | 12 | 20 |
| Correct at the flag threshold | 132 | 76 | 87 |

The two classifiers received the same files. MetaProof used its 0.91 threshold. GPTTrace used a zero logit cutoff with the published center-crop preprocessing, running the fine-tuned model alone. The real examples are 30 seed-42 samples each from Berkeley's test photos and MICC's authentic images. The generated examples are the first 36 rows from each of the two public exports. Dataset training overlap was not independently established. The totals treat an unflagged real image as a correct screening decision. A UI result of **Inconclusive** does not certify a camera photo.

The two generated gallery PNGs separately passed offline C2PA validation for a trusted AI creation claim. They are excluded from the pixel benchmark. The trust anchors come from the official C2PA conformance list. [Nano Banana Pro data](https://huggingface.co/datasets/kaupane/nano-banana-pro-gen) · [GPT Image data](https://huggingface.co/datasets/Tungtom2004/Output_dataset_gptImage1) · [C2PA trust list](https://github.com/c2pa-org/conformance-public/tree/main/trust-list)

```powershell
.\.venv\Scripts\python.exe -m backend.experiments.ai_origin --report results/ai-origin/comparison.json
```

## Splice and exposure benchmark

| Test set | Clean controls flagged, previous → new | Edits caught, previous → new |
| --- | ---: | ---: |
| Berkeley, original six variants | 0 → 10 of 400 | 133 → 305 of 800 |
| CASIA, manually created splices | 0 → 9 of 372 | 0 → 3 of 58 |
| COVERAGE, reserved pairs | 4 → 5 of 60 | 22 → 22 of 60 |
| MICC-F220, image-level labels | 0 → 1 of 110 | 1 → 1 of 110 |

On Berkeley the new overlay localized 76/200 splices, 54/200 hard-edged brightness changes and 175/400 copy edits. A separate stress test localized 1/200 feathered brightness changes. The 10 clean alarms were six originals and four re-exports. The CASIA controls came from 124 distinct originals: four originals, three generic JPEG re-exports and two codec-matched re-exports showed highlights. Across the four suites there were 25 flagged clean inputs out of 942, including re-exports of the same photographs. [Per-method counts and pixel metrics](../results/local-edits/photo-test.json)

The default upload pipeline adds two OpenCV random forests to the original filtered overlay. The first compares luminance, chroma, noise and JPEG coefficient patterns with nearby blocks and the rest of the photograph. The second scores sets of four boundaries for evidence of a hard selection or pasted patch. The calibrated cutoffs suppress small or weak regions. The saved maps use native image coordinates. Custom legacy fusion weights use the original region model.

Training used 382,138 patch samples and 57,227 candidate rectangles. The CASIA split groups both source IDs of each splice with the originals and links duplicate original bytes. Seven CASIA sources also resembled Berkeley originals under perceptual hashing and luminance correlation. Their entire connected families were excluded, along with one unusable reference. After exclusions, CASIA supplied 213 training splices, 55 validation splices and 58 test splices. Berkeley uses the published train, validation and test folders. All threshold selection uses validation controls, including double-saved JPEGs with codec settings taken from a training splice and 40 genuine repeated-object photos from COVERAGE.

A clean image is flagged if the displayed overlay contains any marked pixel. A masked edit is caught when its intersection over union reaches 0.10. This permits partial localization. The JSON also records any-highlight counts, pixel precision and pixel recall. MICC-F220 provides image-level labels only. Berkeley exposure edits are controlled experiments on photographs. An extra feathered radial exposure test checks transfer beyond the rectangular selections used in training.

The photos come from the corrected *Modified Tp* archive and the separately published ground-truth masks. Extract both archives beneath `datasets/casia1`. [CASIA photo mirror](https://www.kaggle.com/datasets/saikotahmed/casia-v1) · [Mask authors and citations](https://github.com/namtpham/casia1groundtruth)

```powershell
.\.venv\Scripts\python.exe -m backend.experiments.local_edits fit
.\.venv\Scripts\python.exe -m backend.experiments.local_edits controls
.\.venv\Scripts\python.exe -m backend.experiments.local_edits test
.\.venv\Scripts\python.exe -m backend.experiments.evaluate_photo_highlights coverage datasets/coverage.parquet --report results/local-edits/coverage.json
.\.venv\Scripts\python.exe -m backend.experiments.evaluate_photo_highlights micc datasets/MICC-F220 --report results/local-edits/micc.json
```

The Parquet steps require the optional `pyarrow` reader. Fitting and calibration write candidate models beneath `results/local-edits/model`. The test commands exercise the shipped bundle in `backend/forensic/models/local-edits-v1`. The photograph test also evaluates the previous filtered mask on exactly the same inputs.

## Photographic highlight evaluation

| Final overlay | Clean images with a highlight | Edited images with a highlight | Edits localized at IoU ≥ 0.10 |
| --- | ---: | ---: | ---: |
| Berkeley held-out photos with controlled edits | 0/400 | 147/800 | 133/800 |
| COVERAGE pairs reserved from fine-detail calibration | 4/60 | 36/60 | 22/60 |
| MICC-F220, independent image-level evaluation | 0/110 | 1/110 | No pixel masks in this release |

On Berkeley, 73 of 200 direct copies and 60 of 200 transformed copies met the overlap criterion. All 200 splices and all 200 brightness changes went unmarked. Only 242 of the 1,607,283 visible pixels fell outside the known masks, but the overlay covered just 13.0% of all reference pixels. The strict default favors sparse, specific marks. These measurements apply to the overlay. The image-level evidence index has a separate decision rule.

The live region model uses 36 shallow gradient-boosted trees. It learns from sampled pixels, checks local texture agreement after aligning candidate copies and groups adjacent pixels into visible regions. The fitted numeric JSON ships with the backend. A fresh upload requires no training data or network access.

The deployed overlay adds a fine-detail check for candidate copies. It aligns the regions, subtracts local brightness, compares small-scale texture and requires agreement over a neighborhood. This helps reject similar objects photographed in different positions.

The experiment uses all 500 photos and the published train, validation and test folders. Each source produces an original, a re-export, a direct copy, a transformed copy, a splice and a local brightness edit. Donors come from the same split as their targets. Original and re-exported photos are controls for local edits. Rotations, brightness offsets, placement and JPEG or PNG output vary. The photos come from P. Arbeláez, M. Maire, C. Fowlkes and J. Malik, *Contour Detection and Hierarchical Image Segmentation*. [Berkeley BSDS500](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html)

Training uses 320 uniformly sampled locations per image. Threshold selection maximizes pooled pixel F0.5 on validation subject to at most 2% of controls showing any visible highlight. F0.5 favors precision. The test set is evaluated after the threshold is locked. The reports include both previous baselines, the old visible map (alpha above zero) and the old simulator mask (intensity at least 128).

A localized edit in these reports requires at least 10% intersection over union between the predicted and reference regions. This permissive criterion measures whether the detector found part of the right region. Pixel precision reports the fraction of highlighted pixels inside the reference. Pixel recall reports how much of the reference was covered. The controlled copy-move masks include both matching regions. The independent COVERAGE release supplies a destination-only mask, so a correct source highlight counts outside that reference.

With the BSDS500 images extracted locally, reproduce the fitted weights and the report with the following command.

```powershell
.\.venv\Scripts\python.exe -m backend.experiments.train_highlights datasets/BSR/BSDS500/data/images --model tmp/refit.json --report tmp/refit-report.json
```

For the independent check, run the following in an environment with the optional `pyarrow` reader. The evaluator checks the parquet file digest before using it. The prepared release contains 832 × 832 PNGs. B. Wen et al. introduced the original dataset in *COVERAGE – A Novel Database for Copy-move Forgery Detection*. [COVERAGE authors](https://github.com/wenbihan/coverage) · [Evaluated release](https://huggingface.co/datasets/ThaneJoss/COVERAGE)

```powershell
.\.venv\Scripts\python.exe -m backend.experiments.evaluate_coverage datasets/coverage.parquet --report tmp/coverage-report.json
```

The first Berkeley-only model marked 57 of 100 clean COVERAGE images. After seeing this aggregate result, we selected a separate fine-detail cutoff on 40 randomly selected clean controls. Both members of their pairs were excluded from the 60-pair evaluation. In those remaining pairs the extra check reduced clean alarms from 39 to 4 and reduced correctly localized edits from 41 to 22. The independent final image-level check uses all 220 MICC-F220 images and the authors' label file. Its labels support counting flagged images only. [MICC-F220 authors](https://github.com/lambertoballan/sift-forensic)

```powershell
.\.venv\Scripts\python.exe -m backend.experiments.calibrate_highlights datasets/coverage.parquet --settings tmp/confirmation.json --report tmp/reserved-coverage.json
.\.venv\Scripts\python.exe -m backend.experiments.evaluate_photo_highlights bsds500 datasets/BSR/BSDS500/data/images --report tmp/final-bsds.json
.\.venv\Scripts\python.exe -m backend.experiments.evaluate_photo_highlights micc datasets/MICC-F220 --report tmp/final-micc.json
```

## Reproduce the quick experiment

```powershell
.\.venv\Scripts\python.exe -m backend.experiments.benchmark --dataset synthetic --profile quick --seed 42 --train-models --out results\quick-low-fpr
.\.venv\Scripts\python.exe -m backend.jobs results\quick-low-fpr\summary.json
```

The second command imports the completed run into the Benchmark page. The web app can also run a fresh synthetic benchmark in the background. Refreshing the page restores the latest job. Keep separate output directories for separate CLI experiments.

The quick design contains 12 seeded families with three images per family. Each has a clean JPEG, a copy-move edit, and a splice at a matched JPEG quality and resolution. Across families it covers JPEG qualities 50, 70, 90 and 100, rotations of 0, 15, 45 and 90 degrees, and destination areas of 5%, 10%, 20% and 30%. Widths alternate between 320 and 480 pixels. Half the families depict layered terrain and half depict regularly spaced windows. Donors use a distinct seed reserved for each family.

The quick design samples conditions together. To measure individual factors while holding the other factors fixed, run the full factorial experiment. This renders 3,168 images, including 96 clean controls. Runtime depends on CPU and storage speed.

```powershell
.\.venv\Scripts\python.exe -m backend.experiments.benchmark --profile full --seed 42 --train-models --out results\full-low-fpr
```

To inspect the generated data itself, export the same JPEG bytes used by the benchmark with binary PNG masks, transform parameters and a family manifest.

```powershell
.\.venv\Scripts\python.exe -m backend.experiments.datasets --profile quick --seed 42 --out datasets\synthetic-42
```

## Ground truth

Lab coordinates use decoded pixel dimensions with the origin at the top left. A rectangle contains `x, y, width, height`. For a splice, draw the rectangle on the donor. Destination coordinates position the top left of the transformed patch's bounding box on the receiving image. Out-of-frame pixels are clipped. A same-image brightness edit changes the selected rectangle in place. The chosen offset may also brighten or darken a pasted patch. JPEG quality applies to the entire edited image. The returned pixels are decoded from the exact stored output bytes.

White mask pixels mark the selected source and visible destination footprint for copy-move, the visible pasted pixels for a splice, and the edited ROI for brightness. A rotated patch has a rotated footprint. A copy-move source remains included when the destination clips at the frame. The transform defines the mask even when a patch coincidentally matches the underlying color. The score map threshold for predicted foreground is 128 on a 0–255 scale. This value was fixed before evaluation. Numerical ELA localization uses the anomaly map. Contrast stretching an ELA display would make its display intensity unsuitable for this threshold.

The seed regenerates a synthetic scene. Given user-supplied pixels and explicit coordinates, the geometric edit is deterministic. Region positions, rotation, scale, intensity, JPEG quality, family identifier, seed and mask convention accompany each result.

## Bring a real dataset

Obtain and unpack the datasets under their respective usage terms. The application ships the adapters. Each invocation processes exactly one dataset and labels it in every record. Use the current corrected publications where available.

| `--dataset` | Recognized structure under `--dataset-root` | Family and mask policy |
| --- | --- | --- |
| `casia` | `Au/Au_nat_00033.jpg`, `Tp/Tp_D_CRN_S_N_nat00033_cha00086_11502.jpg`; optional matching `*_gt.png` under the root | Both encoded source IDs and their authentic photographs belong to one connected family. Byte-identical authentic files are also joined. Unrecognized source IDs require a corrected manifest. Supplied masks retain their dataset convention. |
| `comofod` | `001_O.png`, `001_F.png`, `001_B.png` and postprocessed `001_F_JC90.jpg`, etc. Subdirectories supported. | All O/F variants with the same zero-padded ID share a family. Two- and three-digit identifiers distinguish the size categories. The supplied binary mask provides the comparison target. |
| `coverage` | `image/1.tif`, `image/1t.tif`, `mask/1copy.tif`, `mask/1forged.tif` | Numeric pairs stay together. The adapter unions the duplicated and forged masks when both exist and records the convention when only one exists. |

CASIA filenames and corrections follow the ground-truth maintainers' notes. [CASIA annotations](https://github.com/namtpham/casia2groundtruth)

CoMoFoD's authors document the category identifiers, mask types and postprocessed suffixes. [CoMoFoD data format](https://www.vcl.fer.hr/comofod/comofod.html)

COVERAGE includes similar but genuine objects and has specific non-commercial research terms. [COVERAGE author repository](https://github.com/wenbihan/coverage)

```powershell
.\.venv\Scripts\python.exe -m backend.experiments.benchmark --dataset coverage --dataset-root datasets\COVERAGE --out results\coverage --train-models
.\.venv\Scripts\python.exe -m backend.jobs results\coverage\summary.json
```

For an alternate release layout, add a UTF-8 `manifest.csv` at the dataset root. Image and mask paths are relative to that root. Supply nonempty family IDs, connect donor and recipient families before assigning an ID, and verify labels and geometry against your release. A connected set of splices can create a large family and substantially change split sizes.

```csv
image,family,label,kind,mask,convention
image/1.tif,coverage-1,0,clean,,
image/1t.tif,coverage-1,1,copy-move,mask/1forged.tif,destination
```

A real run needs at least three independent families. Missing or misaligned masks give unavailable overlap metrics. A detected mask size mismatch appears in the record's condition. The CLI does not resize or guess the alignment of a reference mask.

## Splits, features and evaluation

A seeded hash reserves approximately 20% of families each for validation and test. All derivatives follow their family. The remaining groups supply the training data. Each algorithm selects a score cutoff on the validation families. It maximizes the number of detected edits while allowing at most one false alarm per ten applicable clean controls, rounded down to a whole-image budget. Ties favor fewer false alarms, then the higher cutoff. With only clean validation data, the cutoff respects the clean budget and a floor of 0.5. With no applicable validation controls, the fallback is 0.5. The summary records each cutoff's source and validation confusion matrix.

Every algorithm receives identical test images and splits. The table scores applicable cases at the frozen cutoff. Coverage reports the fraction with an applicable decision. Low coverage makes the baseline abstain. ROC-AUC requires both classes. The 10% cap applies on validation and does not guarantee the same rate on a new family.

SIFT and ORB v1.1 count geometric support above the minimum retained group size. A six-inlier group contributes 1/17 to the descriptor score, rising linearly to the 0.99 cap at 22 inliers. This reduces the influence of small groups on genuine repeated objects. Both the live analysis and benchmark use the revised descriptor scores. Dashboard evidence bands remain provisional. Benchmark flags use validation-selected cutoffs.

IoU is intersection divided by union. Pixel F1 is twice intersection divided by the total number of positive pixels across both masks. Results average the per-image overlap over applicable cases with aligned reference masks. Classifier-only models produce image scores. Their overlap cells remain empty. Different mask conventions are recorded per image for interpretation when comparing datasets.

Optional logistic regression and random forest use the five detector scores and five applicability flags. A missing score contributes zero and a separate missing indicator. Models fit the training families only. Each JSON model contains the numeric parameters, exact feature order, schema and detector versions, training settings, family assignments, and its held-out evaluation. The server can use the raw score from a compatible model by setting `VERIPIXEL_MODEL` to its JSON path before startup. These outputs are uncalibrated. Live dashboard suspicion bands use the provisional baseline. Validation-tuned cutoffs apply to the benchmark evaluation.

Each run writes `records.csv`, `records.jsonl`, `summary.json`, `confusion_matrix.png`, `roc.png`, and `performance.png`. Per-image rows include the label, family, split, transformation, resolution, mask convention, score, applicability, detector features, parameters and latency. Individual detector latency measures detector execution. Fusion latency includes the full pipeline. Trained latency includes detection plus inference. The summary records versions, elapsed runtime, group assignments, operating points, counts and metrics. Memory use is unmeasured.

## Original quick run with the F1 cutoff, seed 42

`conditions.csv` groups held-out decisions by resolution, edit type and recorded JPEG quality, rotation or area. It uses the same validation-selected threshold for every group of an algorithm. Counts identify the available families, clean images, manipulated images and reference masks. A rotation group containing only edits has no false-positive denominator. Blank metric cells represent an undefined measurement. The quick profile samples combinations, so a subgroup may contain very few observations.

The delivered quick run used 24 training images, 6 validation images and 6 held-out images. The test split contained 2 clean controls and 4 manipulations from 2 families. Each algorithm produced an applicable result for all six. The four manipulations supplied reference masks.

| Algorithm | Accuracy | F1 | False positive rate | ROC-AUC | Mean IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| SIFT | .667 | .800 | 1.000 | .750 | .056 |
| ORB | .667 | .800 | 1.000 | .750 | .147 |
| ELA | .500 | .400 | .000 | .625 | .000 |
| Noise | .667 | .667 | .000 | 1.000 | .016 |
| DCT | .667 | .800 | 1.000 | .563 | .015 |
| Weighted fusion | .667 | .800 | 1.000 | .875 | .000 |
| Logistic regression | .667 | .800 | 1.000 | .875 | — |
| Random forest | .833 | .857 | .000 | 1.000 | — |

At the selected fusion threshold of approximately .02135, both clean test images were flagged, as were all four edits. The fixed heatmap threshold yielded zero mean overlap. One image changes quick-run accuracy by about 17 percentage points.

## Original full sweep with the F1 cutoff, seed 42

### Comparison with the revised cutoff and copy-move scoring

The revised sweep reran all 3,168 synthetic images in 378.62 seconds with the original seed, families and split assignments. At a fusion cutoff of 0.149479, validation flagged 1 of 16 controls and caught 307 of 512 edits. On the two held-out families, fusion flagged **4 of 16 clean images (25%)** and caught **263 of 512 edits (51.4%)**, including 143 of 256 copy-moves and 120 of 256 splices. The previous result was 16 false alarms and 509 detected edits. The 10% validation cap reduced false alarms at a cost in sensitivity. Across all splits, 11 of 96 controls and 1,798 of 3,072 edits were flagged. Those pooled counts include cases used for training and cutoff selection. [Revised full summary](../results/full-low-fpr/summary.json) · [Per-condition counts and rates](../results/full-low-fpr/conditions.csv)

### Original measurements

The full run completed in 433.62 seconds. Its 3,168 images come from 12 procedural families. Eight families supplied 2,112 training images. Two families each supplied 528 validation and 528 test images. The test set contains 512 edited variants and 16 clean variants. Precision and positive-class F1 are strongly influenced by this imbalance. Flagging every test image would yield 96.97% accuracy.

| Algorithm | Accuracy | F1 | False positive rate | ROC-AUC | Mean IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| SIFT | .970 | .985 | 1.000 | .639 | .066 |
| ORB | .970 | .985 | 1.000 | .706 | .167 |
| ELA | .970 | .985 | 1.000 | .637 | .000 |
| Noise | .970 | .985 | 1.000 | .693 | .004 |
| DCT | .970 | .985 | 1.000 | .571 | .010 |
| Weighted fusion | .964 | .982 | 1.000 | .733 | .000004 |
| Logistic regression | .964 | .982 | 1.000 | .738 | — |
| Random forest | .970 | .985 | 1.000 | .816 | — |

At its validation-selected cutoff of .00698, the baseline flagged 509 of the 512 edits and all 16 clean controls. At the fixed 128/255 mask cutoff, fusion mean pixel F1 was .000008 and mean IoU was .000004. ORB gave the highest mean overlap in this sweep. These results support treating both the baseline decision threshold and the spatial cutoff as experimental. The 528 test images share just two underlying scenes. CASIA v2.0, COVERAGE and CoMoFoD were unavailable for a full real-data evaluation. The adapter tests use miniature directory fixtures.

Each JPEG-quality group contained four clean controls and 128 edits. Weighted fusion flagged all four controls at each quality. Each rotation group contained only edits and thus has an undefined false-positive rate. The CSV gives the corresponding denominators for every algorithm and condition. [Per-condition CSV](../results/full/conditions.csv)

The working directory also contains the original per-image records. [Original summary](../results/full/summary.json) · [ROC plot](../results/full/roc.png) · [Confusion matrices](../results/full/confusion_matrix.png)
