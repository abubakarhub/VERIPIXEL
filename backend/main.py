"""Run with python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000."""
import base64
import json
from binascii import Error as Base64Error
from contextlib import asynccontextmanager
from hmac import compare_digest
from io import BytesIO
from pathlib import Path
from threading import BoundedSemaphore
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from starlette.formparsers import MultiPartException

from .config import ROOT, VERSION, Settings
from .blob_storage import BlobStore
from .experiments.simulator import simulate
from .forensic.ai_examples import fingerprint, training_result
from .forensic.metadata import extract
from .forensic.pipeline import run_detector
from .imaging import decode, read_upload, render_map
from .jobs import Benchmarks
from .reports.report_generator import generate_report
from .sample_catalog import SAMPLES, reference
from .schemas import Analysis, BenchmarkRequest, HistoryEntry, Job, SimulationResult
from .service import parse_weights, save_case
from .storage import Store

Upload = Annotated[UploadFile, File(description="A single-frame JPEG or PNG")]
Quality = Annotated[int, Form(ge=1, le=100)]
Block = Annotated[int, Form(ge=8, le=128)]


class LocalRequests:
    def __init__(self, app, settings):
        self.app, self.settings = app, settings

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in {"POST", "DELETE"}:
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        origin = headers.get(b"origin")
        allowed = self.settings.origins
        host = headers.get(b"host", b"")
        same_host = self.settings.serverless and origin == b"https://" + host
        if origin and origin.decode("latin1") not in allowed and not same_host:
            return await JSONResponse({"detail": "Use an approved VeriPixel dashboard."}, 403)(scope, receive, send)
        limit = self.settings.max_bytes * (2 if scope["path"] == "/api/simulate" else 1) + 128 * 1024
        if self.settings.serverless:
            limit = min(limit, 4_400_000)
        declared = headers.get(b"content-length", b"")
        error = JSONResponse({"detail": "Upload exceeds the configured request limit."}, 413)
        if declared.isdigit() and int(declared) > limit:
            return await error(scope, receive, send)
        total = 0

        async def counted():
            nonlocal total
            event = await receive()
            total += len(event.get("body", b""))
            if total > limit:
                raise MultiPartException("Upload exceeds the configured request limit.")
            return event

        async def size_checked(message):
            if total <= limit:
                await send(message)

        await self.app(scope, counted, size_checked)
        if total > limit:
            await error(scope, receive, send)


class HostedAccess:
    def __init__(self, app, password):
        self.app = app
        self.credentials = b"veripixel:" + password.encode("utf-8")

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith("/api/"):
            return await self.app(scope, receive, send)
        scheme, _, value = dict(scope["headers"]).get(b"authorization", b"").partition(b" ")
        try:
            supplied = base64.b64decode(value, validate=True) if scheme.lower() == b"basic" else b""
        except Base64Error:
            supplied = b""
        if not compare_digest(supplied, self.credentials):
            response = JSONResponse({"detail": "Sign in to VeriPixel to access the API."}, 401, headers={
                "WWW-Authenticate": 'Basic realm="VeriPixel", charset="UTF-8"',
                "Cache-Control": "private, no-store",
            })
            return await response(scope, receive, send)

        async def prevent_cache(message):
            if message["type"] == "http.response.start":
                headers = [(key, value) for key, value in message["headers"] if key != b"cache-control"]
                message = {**message, "headers": [*headers, (b"cache-control", b"private, no-store")]}
            await send(message)

        await self.app(scope, receive, prevent_cache)


def create_app(settings: Settings | None = None):
    config = settings or Settings()
    capacity = BoundedSemaphore(1)
    hosted_ready = bool(config.access_password and config.blob_configured)

    @asynccontextmanager
    async def lifespan(app):
        if config.serverless:
            if hosted_ready:
                app.state.store = BlobStore()
            yield
            return
        app.state.store = Store(config.data_dir)
        app.state.jobs = Benchmarks(app.state.store)
        app.state.jobs.recover()
        yield
        app.state.jobs.executor.shutdown(wait=True)

    app = FastAPI(title="VeriPixel", version=VERSION, lifespan=lifespan)
    app.add_middleware(LocalRequests, settings=config)
    if config.access_password:
        app.add_middleware(HostedAccess, password=config.access_password)
    app.add_middleware(CORSMiddleware, allow_origins=list(config.origins), allow_methods=["GET", "POST", "DELETE"],
                       allow_headers=["Content-Type"])

    if config.serverless and not hosted_ready:
        @app.middleware("http")
        async def storage_setup(request, call_next):
            if request.url.path.startswith("/api/"):
                return JSONResponse({"detail": "Connect private Vercel Blob and set VERIPIXEL_ACCESS_PASSWORD."}, 503,
                                    headers={"X-VeriPixel-Backend": "unconfigured", "Cache-Control": "no-store"})
            return await call_next(request)

    if config.serverless and hosted_ready:
        from vercel.blob.errors import BlobError

        @app.exception_handler(BlobError)
        async def blob_unavailable(_, __):
            return JSONResponse({"detail": "Case storage is temporarily unavailable."}, 503)

    def binary_response(content, media_type, headers):
        if config.serverless:
            return StreamingResponse(iter(lambda data=BytesIO(content): data.read(64 * 1024), b""),
                                     media_type=media_type, headers=headers)
        return Response(content, media_type=media_type, headers=headers)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_, exc):
        details = [" ".join(str(x) for x in e["loc"][1:]) + " " + e["msg"] for e in exc.errors()]
        return JSONResponse({"detail": ". ".join(details)}, 422)

    def require_case(case_id):
        analysis = app.state.store.get(case_id)
        if not analysis:
            raise HTTPException(404, "Analysis not found.")
        return analysis

    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": VERSION, "limits": {
            "max_bytes": config.max_bytes, "max_pixels": config.max_pixels, "max_side": config.max_side}}

    @app.get("/healthz", include_in_schema=False)
    def health_probe():
        return {"status": "ok"}

    @app.get("/api/sign-in", include_in_schema=False)
    def sign_in():
        return RedirectResponse("/", status_code=303)

    @app.get("/api/samples")
    def samples():
        items = []
        for key, entry in SAMPLES.items():
            with Image.open(ROOT / "samples" / entry.filename) as img:
                items.append(dict(id=key, name=entry.name, filename=entry.filename, url=f"/api/samples/{key}",
                                  width=img.width, height=img.height, description=entry.description,
                                  known_edit=reference(key, entry), known_ai=entry.known_ai))
        return items

    @app.get("/api/samples/{name}")
    def sample(name: str):
        if name not in SAMPLES:
            raise HTTPException(404, "Sample not found.")
        return FileResponse(ROOT / "samples" / SAMPLES[name].filename)

    @app.get("/api/samples/{name}/mask")
    def sample_mask(name: str):
        entry = SAMPLES.get(name)
        if entry is None or entry.edit is None:
            raise HTTPException(404, "Sample edit mask not found.")
        return FileResponse(ROOT / "samples" / entry.mask_filename)

    @app.post("/api/analyze", response_model=Analysis)
    def analyze(file: Upload, quality: Quality = 90, block_size: Block = 32,
                weights: Annotated[str | None, Form()] = None,
                sample_id: Annotated[str | None, Form()] = None):
        with capacity:
            image = read_upload(file, config)
            known_edit = None
            if sample_id is not None:
                entry = SAMPLES.get(sample_id)
                if entry is None or image.content != (ROOT / "samples" / entry.filename).read_bytes():
                    raise HTTPException(422, "The uploaded bytes do not match the selected sample.")
                known_edit = reference(sample_id, entry)
            case = save_case(app.state.store, image, quality, block_size, parse_weights(weights), known_edit=known_edit)
            case["ai_training"] = training_result(app.state.store, case, image.content)
            return case

    @app.get("/api/history", response_model=list[HistoryEntry])
    def history():
        return app.state.store.history()

    @app.get("/api/analysis/{case_id}", response_model=Analysis)
    def analysis(case_id: str):
        case = require_case(case_id)
        origin = case.get("ai_origin") or {}
        if origin.get("status") == "verified_ai" and not origin.get("proof"):
            from .forensic.credentials import trusted_ai_creation

            original = app.state.store.asset(case_id, "original")
            if original and (proof := trusted_ai_creation(original[1], case["image_format"])):
                case["ai_origin"] = {**origin, "proof": proof}
        if not case.get("simulation"):
            case["ai_training"] = training_result(app.state.store, case)
        return case

    @app.post("/api/analysis/{case_id}/ai-training")
    def label_ai_example(case_id: str, label: Annotated[Literal["ai", "real", "clear"], Form()]):
        case = require_case(case_id)
        if case.get("simulation"):
            raise HTTPException(422, "Label an uploaded image from the Analyze page.")
        if label == "real" and (case.get("ai_origin") or {}).get("status") == "verified_ai":
            raise HTTPException(422, "This file has a verified AI creation record.")
        store = app.state.store
        content = None
        if label == "clear":
            store.remove_example(case["sha256"])
        else:
            original = store.asset(case_id, "original")
            if original is None:
                raise HTTPException(404, "Original image not found.")
            content = original[1]
            aspect, probe = fingerprint(content)
            if not store.set_example(case_id, case["sha256"], label, aspect, probe):
                raise HTTPException(404, "Analysis not found.")
        return training_result(store, case, content)

    @app.get("/api/analysis/{case_id}/assets/{name}")
    def asset(case_id: str, name: str):
        data = app.state.store.asset(case_id, name)
        if not data:
            raise HTTPException(404, "Evidence asset not found.")
        return binary_response(data[1], data[0], {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    @app.delete("/api/analysis/{case_id}", status_code=204)
    def delete(case_id: str):
        if not app.state.store.delete(case_id):
            raise HTTPException(404, "Analysis not found.")
        return Response(status_code=204)

    @app.get("/api/analysis/{case_id}/metadata")
    def stored_metadata(case_id: str, reveal_gps: bool = False):
        if not reveal_gps:
            return require_case(case_id)["metadata"]
        data = app.state.store.asset(case_id, "original")
        if not data:
            raise HTTPException(404, "Analysis not found.")
        with Image.open(BytesIO(data[1])) as image:
            return extract(image, reveal_gps=True)

    @app.post("/api/metadata")
    def metadata(file: Upload, reveal_gps: Annotated[bool, Form()] = False):
        image = read_upload(file, config)
        if reveal_gps:
            with Image.open(BytesIO(image.content)) as original:
                return extract(original, reveal_gps=True)
        return image.metadata

    def detector_endpoint(names):
        def endpoint(file: Upload, quality: Quality = 90, block_size: Block = 32):
            with capacity:
                image = read_upload(file, config)
                results, images = {}, {}
                for key in names:
                    results[key], maps = run_detector(image.rgb, image.format, key, quality=quality, block_size=block_size)
                    images.update({n: "data:image/png;base64," + base64.b64encode(render_map(n, m)).decode("ascii")
                                   for n, m in maps.items()})
                return {"sha256": image.sha256, "detectors": results, "maps": images}
        return endpoint

    for path, names in {"ela": ["ela"], "copy-move": ["sift", "orb"], "noise": ["noise"], "dct": ["dct"]}.items():
        app.add_api_route(f"/api/{path}", detector_endpoint(names), methods=["POST"], name=f"measure_{path}")

    @app.get("/api/report/{case_id}")
    def report(case_id: str):
        snapshot = app.state.store.report_snapshot(case_id)
        if snapshot is None:
            raise HTTPException(404, "Analysis not found.")
        case, assets = snapshot
        pdf = generate_report(case, assets.get)
        return binary_response(pdf, "application/pdf", {
            "Content-Disposition": f'attachment; filename="VeriPixel-{case_id[:12]}.pdf"', "Cache-Control": "no-store"})

    @app.post("/api/simulate", response_model=SimulationResult)
    def simulation(file: Upload, mode: Annotated[Literal["copy_move", "copy-move", "splice", "brightness"], Form()] = "copy_move",
                   x: Annotated[int | None, Form(ge=0)] = None, y: Annotated[int | None, Form(ge=0)] = None,
                   w: Annotated[int | None, Form(gt=0)] = None, h: Annotated[int | None, Form(gt=0)] = None,
                   dest_x: Annotated[int | None, Form(ge=0)] = None, dest_y: Annotated[int | None, Form(ge=0)] = None,
                   rotation: Annotated[float, Form(ge=-360, le=360)] = 0, scale: Annotated[float, Form(ge=.1, le=4)] = 1,
                   brightness: Annotated[int, Form(ge=-255, le=255)] = 0, quality: Annotated[int | None, Form(ge=1, le=100)] = None,
                   seed: Annotated[int, Form(ge=0, le=2**31-1)] = 42, donor: Annotated[UploadFile | None, File()] = None):
        with capacity:
            base = read_upload(file, config)
            source = read_upload(donor, config).rgb if donor is not None else None
            roi, dest = (x, y, w, h), (dest_x, dest_y)
            for group in (roi, dest):
                if any(v is None for v in group) and any(v is not None for v in group):
                    raise HTTPException(422, "Supply all coordinates of a rectangle or destination together.")
            try:
                edit = simulate(base.rgb, kind=mode.replace("_", "-"), roi=roi if x is not None else None,
                                destination=dest if dest_x is not None else None, rotation=rotation, scale=scale,
                                brightness=brightness, jpeg_quality=quality, seed=seed, family_id=base.sha256, donor=source)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            generated = decode(edit.encoded, "simulated-" + Path(base.name).stem + (".jpg" if quality else ".png"), config)
            case = save_case(app.state.store, generated, simulation=(base, edit))
            return {"analysis": case, **case["simulation"]}

    @app.post("/api/benchmark", response_model=Job, status_code=202)
    def benchmark(request: BenchmarkRequest = BenchmarkRequest()):
        if config.serverless:
            raise HTTPException(501, "New benchmark runs are available in the local app. This deployment shows a recorded run.")
        return app.state.jobs.start(request)

    benchmark_dir = ROOT / "results" / "quick"
    benchmark_id = "published-quick"

    @app.get("/api/benchmark/latest", response_model=Job | None)
    def latest():
        if config.serverless:
            summary = benchmark_dir / "summary.json"
            if not summary.is_file():
                return None
            result = json.loads(summary.read_text(encoding="utf-8"))
            return Job(id=benchmark_id, status="completed", progress=1, message="Recorded quick benchmark.",
                       result=result, downloads={name: f"/api/benchmark/{benchmark_id}/files/{name}"
                       for name in result["artifacts"] if Path(name).name == name and (benchmark_dir / name).is_file()})
        return app.state.jobs.get()

    @app.get("/api/benchmark/{job_id}", response_model=Job)
    def job(job_id: str):
        record = latest() if config.serverless and job_id == benchmark_id else (
            None if config.serverless else app.state.jobs.get(job_id))
        if record is None:
            raise HTTPException(404, "Benchmark not found.")
        return record

    @app.get("/api/benchmark/{job_id}/files/{name}")
    def benchmark_file(job_id: str, name: str):
        record = job(job_id)
        if name not in (record.downloads if config.serverless else record["downloads"]):
            raise HTTPException(404, "Benchmark artifact not found.")
        if config.serverless:
            return FileResponse(benchmark_dir / name, filename=name)
        return FileResponse(app.state.jobs.root / job_id / name, filename=name)

    @app.get("/api/{unknown:path}", include_in_schema=False)
    def unknown_api(unknown: str):
        raise HTTPException(404, "API route not found.")

    dist = ROOT / "frontend" / "dist"
    if (dist / "index.html").is_file():
        if (dist / "assets").is_dir():
            app.mount("/assets", StaticFiles(directory=dist / "assets"), name="ui_assets")

        @app.get("/{route:path}", include_in_schema=False)
        def dashboard(route: str):
            candidate = (dist / route).resolve()
            if candidate.is_relative_to(dist) and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(dist / "index.html")
    return app


app = create_app()
