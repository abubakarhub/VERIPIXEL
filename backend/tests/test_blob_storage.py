from types import SimpleNamespace

from backend.blob_storage import BlobStore


class MemoryBlob:
    class BlobNotFoundError(Exception):
        pass

    def __init__(self):
        self.files = {}

    def put_blob(self, name, content, *, access, content_type, allow_overwrite):
        assert access == "private"
        assert allow_overwrite or name not in self.files
        self.files[name] = content

    def get_blob(self, name, *, access):
        assert access == "private"
        if name not in self.files:
            raise self.BlobNotFoundError
        return SimpleNamespace(body=self.files[name])

    def query_blobs(self, *, prefix, page_size=None):
        return (SimpleNamespace(pathname=name) for name in self.files if name.startswith(prefix))

    def delete_blob(self, paths):
        for path in ([paths] if isinstance(paths, str) else paths):
            self.files.pop(path, None)


def test_blob_case_and_report_assets_survive_new_store():
    sdk = MemoryBlob()
    case_id = "a" * 32
    digest = "b" * 64
    case = dict(id=case_id, filename="sample.jpg", created_at="2026-12-01T00:00:00Z",
                width=64, height=64, elapsed_ms=12, sha256=digest,
                fusion={"score": 30, "status": "low"})
    store = BlobStore(sdk)
    assert store.history() == []
    store.save(case, {"original": ("image/jpeg", b"source"), "preview": ("image/png", b"proof")})
    assert store.set_example(case_id, digest, "real", 1.0, b"probe")

    store = BlobStore(sdk)
    assert store.history()[0]["id"] == case_id
    assert store.asset(case_id, "original") == ("image/jpeg", b"source")
    assert store.report_snapshot(case_id) == (case, {"preview": b"proof"})
    assert store.example_label(digest) == "real"
    assert store.nearby_examples(1) == [("real", b"probe")]
    assert store.delete(case_id)
    assert store.get(case_id) is None
    assert store.example_label(digest) is None
