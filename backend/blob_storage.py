"""Private Vercel Blob storage for the hosted workspace."""
import base64
import json
import re
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from zipfile import ZipFile

from .storage import history_entry


class BlobStore:
    prefix = "veripixel/v1/"

    def __init__(self, sdk=None, *, workspace=None):
        if sdk is None:
            from vercel.blob import sync as sdk
        self.sdk = sdk
        if workspace is not None:
            self.prefix = f"veripixel/v2/workspaces/{workspace}/"

    def _read(self, name):
        try:
            item = self.sdk.get_blob(self.prefix + name, access="private")
        except self.sdk.BlobNotFoundError:
            return None
        return item.body if item is not None else None

    def _json(self, name):
        content = self._read(name)
        return json.loads(content) if content is not None else None

    def _write(self, name, content, content_type, *, overwrite=False):
        self.sdk.put_blob(self.prefix + name, content, access="private",
                          content_type=content_type, allow_overwrite=overwrite)

    def _write_json(self, name, data, *, overwrite=False):
        self._write(name, json.dumps(data, allow_nan=False).encode(), "application/json", overwrite=overwrite)

    def _list_json(self, directory):
        prefix = self.prefix + directory
        paths = [blob.pathname.removeprefix(self.prefix) for blob in self.sdk.query_blobs(prefix=prefix)]
        if not paths:
            return []
        with ThreadPoolExecutor(max_workers=6) as pool:
            return [row for row in pool.map(self._json, paths) if row is not None]

    def save(self, analysis, assets):
        case_id = analysis["id"]
        data = BytesIO()
        with ZipFile(data, "w") as archive:
            for name, (_, contents) in assets.items():
                archive.writestr(name, contents)
        self._write(f"assets/{case_id}.zip", data.getvalue(), "application/zip")
        self._write_json(f"cases/{case_id}.json", {
            "analysis": analysis,
            "history": history_entry(analysis),
            "types": {name: mime for name, (mime, _) in assets.items()},
        })

    def _case(self, case_id):
        if re.fullmatch("[0-9a-f]{32}", case_id):
            return self._json(f"cases/{case_id}.json")
        return None

    def history(self):
        cases = self._list_json("cases/")
        return sorted((case["history"] for case in cases), key=lambda row: row["created_at"], reverse=True)

    def get(self, analysis_id):
        case = self._case(analysis_id)
        return case["analysis"] if case else None

    def asset(self, analysis_id, name):
        case = self._case(analysis_id)
        if case is None or name not in case["types"]:
            return None
        data = self._read(f"assets/{analysis_id}.zip")
        if data is not None:
            with ZipFile(BytesIO(data)) as archive:
                return case["types"][name], archive.read(name)
        return None

    def report_snapshot(self, analysis_id):
        case = self._case(analysis_id)
        if case is None:
            return None
        data = self._read(f"assets/{analysis_id}.zip")
        if data is None:
            return None
        with ZipFile(BytesIO(data)) as archive:
            assets = {name: archive.read(name) for name in archive.namelist() if name != "original"}
        return case["analysis"], assets

    def _example(self, digest):
        return self._json(f"labels/{digest}.json")

    def example_label(self, digest):
        row = self._example(digest)
        return row["label"] if row and self._case(row["case_id"]) else None

    def has_examples(self):
        return next(iter(self.sdk.query_blobs(prefix=self.prefix + "labels/", page_size=1)), None) is not None

    def nearby_examples(self, aspect):
        return [(row["label"], base64.b64decode(row["probe"])) for row in self._list_json("labels/")
                if aspect * .98 <= row["aspect"] <= aspect * 1.02 and self._case(row["case_id"])]

    def set_example(self, analysis_id, digest, label, aspect, fingerprint):
        if self._case(analysis_id) is None:
            return False
        self._write_json(f"labels/{digest}.json", {
            "case_id": analysis_id, "label": label, "aspect": aspect,
            "probe": base64.b64encode(fingerprint).decode("ascii"),
        }, overwrite=True)
        return True

    def remove_example(self, digest):
        self.sdk.delete_blob(self.prefix + f"labels/{digest}.json")

    def delete(self, analysis_id):
        case = self._case(analysis_id)
        if case is None:
            return False
        digest = case["analysis"]["sha256"]
        row = self._example(digest)
        paths = [f"cases/{analysis_id}.json", f"assets/{analysis_id}.zip"]
        if row and row["case_id"] == analysis_id:
            paths.append(f"labels/{digest}.json")
        self.sdk.delete_blob([self.prefix + path for path in paths])
        return True
