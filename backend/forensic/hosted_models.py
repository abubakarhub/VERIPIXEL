"""Install pinned AI weights into Vercel's function-local scratch directory."""
from hashlib import sha256
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.request import urlopen


SOURCES = {
    "gpttrace-vit.onnx": (
        "https://huggingface.co/nakas/gpttrace-cf-vit-ft-v1/resolve/207a51024ecfba7c6c1e5839cb3fdf80dc4b8ac1/onnx/model_int8.onnx",
        "9eeafb1e166965d02071f276effe2e054162908e9ff2896fd557a6768ca5e452",
    ),
    "metaproof-v3.onnx": (
        "https://huggingface.co/1anc6/metaproof-detector/resolve/a37a3e7f3169089fa42ccb2d8a1a660b4cdceee6/detector.onnx",
        "b13acb7ed5f7f4e64bc5bda3a87def6be5ed0672fa41bc71a52a4ea4a1e8309f",
    ),
}
INSTALL_LOCK = Lock()


def ensure_models(directory):
    with INSTALL_LOCK:
        directory.mkdir(parents=True, exist_ok=True)
        for name, (url, expected) in SOURCES.items():
            target = directory / name
            if target.is_file():
                continue
            pending = None
            try:
                digest = sha256()
                with NamedTemporaryFile(dir=directory, delete=False) as output:
                    pending = Path(output.name)
                    with urlopen(url, timeout=30) as source:
                        while chunk := source.read(1024 * 1024):
                            output.write(chunk)
                            digest.update(chunk)
                if digest.hexdigest() != expected:
                    raise ValueError("Model content did not match the pinned checksum.")
                pending.replace(target)
            except (OSError, ValueError):
                logging.getLogger(__name__).exception("Could not load hosted AI model %s", name)
            finally:
                if pending:
                    pending.unlink(missing_ok=True)
