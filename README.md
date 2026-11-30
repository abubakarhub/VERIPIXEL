# VeriPixel

**Digital Image Forgery Detection and Tampered Region Localization Using Multi-Feature Forensic Analysis**

VeriPixel is a local B.Tech image-forensics workbench. Upload a JPEG or PNG, inspect five independent detector outputs, compare their spatial evidence and export a case report. The simulator creates controlled edits with known masks. The benchmark measures how often those detectors flag clean controls and how closely their highlighted regions match known edits.

## Run on Windows

Use Python 3.12 and Node.js 22 or 24 with npm. The first setup downloads dependencies. Subsequent launches use the local build, local sample images and SQLite.

```powershell
cd "C:\Users\Abubakar\Desktop\GPT PROJECTS\MY MINORPROJECT"
powershell -NoProfile -ExecutionPolicy Bypass -File .\Setup-VeriPixel.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\Start-VeriPixel.ps1
```

Open **http://127.0.0.1:8000**. The one server serves the dashboard, API and PDF downloads. Ctrl+C in its terminal stops it. Interactive API documentation is available at **http://127.0.0.1:8000/docs**.

New analyses check embedded Content Credentials for a trusted AI creation record. With no verified AI creation record, the app uses the local GPTTrace ViT-S classifier, or MetaProof v3 if only the older weights are installed. The model score is a screening signal. Reanalyze older cases to get the updated check. Setup verifies the 24 MB GPTTrace and 121 MB MetaProof model downloads. The pretrained weights are licensed CC BY-SA 4.0 and CC BY-NC-SA 4.0 respectively. [GPTTrace model](https://huggingface.co/nakas/gpttrace-cf-vit-ft-v1) · [MetaProof model](https://huggingface.co/1anc6/metaproof-detector)

Use **Label real photo** or **Label AI-generated** when you know the origin of an upload. The label immediately becomes a local training example for exact copies and closely matching re-exports. The app shows a match separately from the pretrained model's score. Labels are stored locally and can be corrected or removed from the case. For unfamiliar uploads, the classifier also checks the full frame if its center crop is below the cutoff and uses the full-frame result when MetaProof corroborates it.

If an AI label and a pixel model both support AI generation, the result shows a live **AI score with label** alongside the original model score. The label contributes only when a model's evidence score reaches 50 out of 100. The adjusted score combines these signals for display. Unlabeled, unmatched uploads and photos labeled real still get the ordinary pixel check.

![VeriPixel workspace overview captured in Chrome](docs/workspace.png)

For frontend development, run the backend and Vite in separate terminals from the project root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
npm.cmd --prefix frontend run dev
```

Vite serves the development dashboard at **http://127.0.0.1:5173** and proxies API calls to port 8000.

## Deploy with Vercel and Render

Vercel builds the Vite frontend from the repository root. Render runs the FastAPI service in a single Docker container on the **free plan**. The Docker build installs the two checksum-verified AI model files. The free plan has no persistent disk, so saved cases, reports and benchmark files are wiped whenever the service restarts or redeploys, and the service sleeps after about 15 idle minutes (the first request afterwards can take up to a minute). To keep cases, switch `render.yaml` to `plan: standard`, add a disk mounted at `/var/data` and set `VERIPIXEL_DATA_DIR` to `/var/data`.

1. In Vercel, import the GitHub repo and choose a project name and domain. Keep **Root Directory** at the repository root and leave the build, install and output overrides disabled. You can deploy the dashboard immediately. Analysis and reports become available after connecting the backend in step 3. Then open **Settings → Deployment Protection** and set **Vercel Authentication** to **Disabled**. Otherwise visitors see a Vercel login page instead of the site.
2. In Render, create a **Blueprint** from the same repo. Set `VERIPIXEL_ORIGINS` to the final Vercel origin, for example `https://your-project.vercel.app`. Separate additional trusted Vercel or custom domains with commas. Render generates `VERIPIXEL_ACCESS_PASSWORD` in the service's environment settings. Wait for the service to become healthy.
3. In Vercel, add `VERIPIXEL_BACKEND_URL` under **Environment Variables**. Use the Render HTTPS origin, for example `https://your-service.onrender.com`. Set it in every environment you intend to connect. Vercel reads the variable during the build and generates the `/api/*` rewrite. Redeploy after changing the URL.
4. Open the Vercel URL and click **Sign in to VeriPixel**. Enter `veripixel` as the username and the Render-generated password. Analyze a sample, open **Reports**, then reopen the saved case and download its PDF.

Anyone with the password can see and delete cases in this deployment. Share it only with people who should have access to the same workspace. On the free plan, download any PDF you want to keep. Cases do not survive a restart.

## A reproducible demonstration

1. Open **Analyze Image** and select a bundled sample or a local JPEG/PNG. Run the analysis and compare the original with the ELA residual, copy-move supports, noise map, DCT map and fused overlay.
2. Open **Manipulation Simulator**, choose a source region and destination, then generate a controlled copy-move. Compare its reference mask with the predicted map. Both source and destination count for copy-move. Splice and brightness references cover only the destination.
3. Open **Reports** and download the case PDF. Deleting the case removes its stored original, metadata, results and maps from the application.
4. Open **Benchmark** to start a synthetic run. Alternatively, reproduce the supplied evaluation and import the measured outputs using the commands below.

```powershell
.\.venv\Scripts\python.exe -m backend.experiments.benchmark --profile quick --seed 42 --train-models --out results/quick-low-fpr
.\.venv\Scripts\python.exe -m backend.jobs results/quick-low-fpr/summary.json
```

The **quick** profile samples compression, rotation, area and resolution across 12 families. The **full** profile crosses all settings. Examples, real-data layouts, metric denominators, split rules, generator commands and a complete results table are in [the experiment guide](docs/experiments.md).

The revised full run contains **3,168 synthetic images**. On the same 528 held-out variants from two families, weighted fusion flagged **4 of 16 clean controls** and caught **263 of 512 edits**. The original run flagged all 16 controls and caught 509 edits. The revised score gives weaker copy-move matches less weight, and each benchmark cutoff maximizes recall under a 10% validation false-positive cap. The held-out false-positive rate was 25%. [Revised summary](results/full-low-fpr/summary.json) · [Original summary](results/full/summary.json)

## Architecture

```text
React + TypeScript dashboard / CLI
               |
         FastAPI validation  ->  original bytes, SHA-256 and private EXIF context
               |
         native RGB working copy
               |
    SIFT / ORB / ELA / local noise / 8x8 DCT
               |
       applicability + fusion + maps
               |
    SQLite transaction -> history, images, case report

Simulator -> edited image + known mask -> same forensic pipeline
Benchmark -> source-family splits -> held-out metrics + CSV / JSON / PNG
```

| Location | Responsibility |
| --- | --- |
| `backend/main.py`, `service.py`, `storage.py` | HTTP routes, input validation, case creation and atomic storage |
| `backend/forensic/` | Detectors, aligned maps, EXIF reader and fusion |
| `backend/experiments/` | Sample generator, simulator, family-grouped experiments, metrics and model training |
| `backend/reports/` | Self-contained PDF reports with original preview, overlays, settings and limitations |
| `frontend/src/` | React pages, interactive controls, API client and visualizations |
| `samples/`, `datasets/`, `results/` | Bundled samples, user-supplied data and experiment exports |
| `backend/tests/` | Algorithm, experimental protocol, API and storage regression tests |

## Reading the evidence

| Method | Measurement | Interpretation |
| --- | --- | --- |
| ELA | Re-encode the decoded RGB image at quality 90 by default. Compute the channel-mean absolute difference per pixel. Clip the **display** at its 99th percentile. Compare 16-pixel blocks against similar scene detail for scoring. | Bright edges are common in intact photos. A lossless PNG receives an exploratory recompression map and no JPEG-history score. |
| SIFT and ORB | Match multiple neighbors within the image using L2 or Hamming distance. Filter self, nearby and ambiguous matches. Retain spatially distributed pairs consistent with a robust geometric transform. | Lines join corresponding keypoints. Region supports approximate both matched areas. Sparse texture limits coverage and genuine repeated objects can produce matches. |
| Local noise | Compute the grayscale Gaussian residual. Estimate block noise as 1.4826 times median absolute deviation and measure variance. Compare similarly bright, similarly textured blocks after exclusion of clipped or highly textured blocks. | Lens blur, camera denoising and illumination changes also alter the residual. |
| DCT | Compute aligned 8×8 orthonormal transforms, AC magnitude histograms, boundary-to-interior steps and variation in high-frequency AC energy fractions. | Resizing, cropping, scene texture and recompression affect the signal. Dedicated double-compression classification requires separate validation. |
| Metadata | Read a limited set of camera, time, dimensions and software fields. GPS values require an explicit reveal. | Metadata supplies context and can be absent or modified. |

The provisional fusion index is **0.35C + 0.25E + 0.25N + 0.15D**, where C is the stronger available SIFT/ORB score. For missing signals, the engine divides each retained weight by the sum of retained weights. Coverage reports the retained fraction of the original weighting. Coverage below 60% makes the result inconclusive. With sufficient coverage, the boundaries for moderate and high evidence are 40 and 70 on the 0–100 display scale. The copy-move score and the residual/noise/frequency indicators remain available separately. All these values are uncalibrated. Dark or empty maps can indicate insufficient evidence.

New uploads use a bundled gradient-boosted tree model to locate matching regions and two local random forests to detect splice and exposure evidence. One forest looks for changes in compression and color patterns across nearby blocks. The other checks the boundaries of hard-edged selections. The default **Combined evidence** layer includes all retained regions. Select **Splice and exposure evidence** to inspect the additional marks, or **Unfiltered evidence** to inspect the original weighted map. A clear overlay means the detectors lacked enough local evidence. The simulator measures the pixels the overlay displays. [Photo benchmarks and reproduction](docs/experiments.md#splice-and-exposure-benchmark)

Optional image-level logistic regression and random forest learn from detector scores and their availability flags. Artifacts are numeric JSON containing feature order, pipeline versions, split information and held-out metrics. To enable a compatible image-level model, set `VERIPIXEL_MODEL` to its local JSON path in `.env` and restart.

## API examples

```powershell
$case = curl.exe -s -F "file=@samples/rocket.jpg" -F "quality=90" http://127.0.0.1:8000/api/analyze | ConvertFrom-Json
$case.fusion
curl.exe -o case-report.pdf "http://127.0.0.1:8000/api/report/$($case.id)"
Invoke-RestMethod http://127.0.0.1:8000/api/history
```

| Endpoint | Inputs and outputs |
| --- | --- |
| `GET /api/health`, `GET /api/samples` | Server status, limits and sample catalog |
| `POST /api/analyze` | Multipart `file`, optional `quality`, `block_size` and JSON text `weights` using `copy_move`, `ela`, `noise`, `dct`. Returns case data and same-origin map URLs. |
| `POST /api/ela`, `/api/copy-move`, `/api/noise`, `/api/dct` | Run one method on an upload. Return detector data and PNG data URLs without saving a case. |
| `POST /api/metadata` | Metadata only, optional `reveal_gps=true` |
| `POST /api/simulate` | Multipart `file`, optional `donor`, mode, source rectangle `x,y,w,h`, destination `dest_x,dest_y`, rotation, scale, brightness, seed and optional JPEG quality. Returns simulated case and reference comparisons. |
| `POST /api/benchmark` | JSON with `profile`, `seed`, optional `train_models`. Returns a job identifier. |
| `GET /api/benchmark/latest`, `GET /api/benchmark/{id}` | Job state, measured metrics and artifact download URLs |
| `GET /api/history`, `GET /api/analysis/{id}` | Saved cases and complete analysis details |
| `GET /api/analysis/{id}/metadata` | Add `?reveal_gps=true` to request available location coordinates. |
| `GET /api/report/{id}`, `DELETE /api/analysis/{id}` | Download a PDF or remove a saved case and its assets |

## Storage and processing

Copy `.env.example` to `.env` for local overrides. Defaults accept one JPEG/PNG up to 16 MiB, 4 million pixels and 4096 pixels on the longer side. The service checks detected format and dimensions, verifies the encoded image and decodes it before analysis. It preserves encoded coordinates, including the orientation used by the original DCT grid. The browser preview and maps use these same coordinates. Uploaded filenames are display labels. Case identifiers address the stored data.

The default store is `data/veripixel.sqlite3`. The transaction containing a case includes the original bytes and derived display assets. The UI uses metadata-free previews, and original bytes retain any embedded EXIF. Reports omit GPS coordinates. Logical deletion from the application does not securely erase previous filesystem backups or copies already downloaded. The server is intended for one local process on loopback.

## Verification and viva notes

```powershell
.\.venv\Scripts\python.exe -m pytest -q backend/tests
npm.cmd --prefix frontend run build
```

On Windows with Python 3.12, the backend suite passed all 37 tests, with two upstream dependency deprecation warnings. The production TypeScript/Vite build also passed. The Chrome smoke test exercises all seven pages, a sample JPEG and an uploaded PNG, map controls, case restoration, simulation, benchmark results, PDF download, case deletion, light mode and mobile navigation.

To repeat the browser check with the server running and Chrome installed, use Node.js with Playwright available. Set `PLAYWRIGHT_MODULE` to the directory of an existing Playwright package if needed, then run `node scripts/browser-smoke.cjs`. Set `RUN_BENCHMARK=1` to also launch a real quick experiment from the UI. Test-created analyses are deleted at the end. A completed benchmark remains available in the local dashboard.

- **Contribution.** This project brings inspectable classical detectors, a controlled editing lab and a reproducible comparison protocol into one application. The proposed contribution is the integration and evaluation of these methods.
- **Why group by family?** Rotations, JPEG variants and edits derived from one scene share content. Keeping them in one split prevents a classifier from measuring scene memorization as generalization.
- **Why track localization separately?** An image may cross a classification threshold even when the map points to the wrong region. IoU is intersection divided by union. Pixel F1 is twice the overlap divided by the sum of predicted and reference areas.
- **What did the measured baseline do?** In the seed-42 quick benchmark, fusion flagged all six applicable held-out images. Four were manipulated, giving 4/6 accuracy and F1 of 0.80. Both authentic controls were false positives. The four available edited-image masks had mean fusion IoU of 0 at the fixed pixel cutoff. The benchmark uses a validation-selected image cutoff while dashboard bands remain provisional.
- **What remains uncertain?** Both seed-42 profiles hold out the same two synthetic image families. In the full sweep, edits outnumbered clean controls 32 to 1. Fusion had 96.4% accuracy alongside a 100% false-positive rate. Real camera pipelines, repeated objects and social-media processing can change both sensitivity and false-positive rates. Reliable identification of all inpainting, retouching or AI-generated images is outside the evaluated scope.

See [sample provenance](samples/README.md) for the public-domain launch image and procedural controls.
