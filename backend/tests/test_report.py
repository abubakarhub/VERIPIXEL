from io import BytesIO

from PIL import Image
from pypdf import PdfReader
from reportlab.pdfbase.pdfmetrics import stringWidth

from backend.config import Settings
from backend.imaging import decode
from backend.reports.report_generator import generate_report, wrapped
from backend.service import save_case
from backend.storage import Store


def test_report_keeps_provenance_and_survives_deletion_after_snapshot(tmp_path):
    config = Settings(data_dir=tmp_path)
    store = Store(tmp_path)
    original = Image.new("RGB", (96, 80), "#345678")
    exif = Image.Exif()
    exif[34853] = {1: "N", 2: (12, 31, 41), 3: "W", 4: (34, 21, 44)}
    buffer = BytesIO()
    original.save(buffer, "JPEG", exif=exif)
    filename = "W" * 151 + ".jpg"
    case = save_case(store, decode(buffer.getvalue(), filename, config), quality=78)
    snapshot, assets = store.report_snapshot(case["id"])
    assert "original" not in assets
    assert store.delete(case["id"])
    assert store.report_snapshot(case["id"]) is None
    pdf = PdfReader(BytesIO(generate_report(snapshot, assets.get)))
    contents = "\n".join(page.extract_text() for page in pdf.pages)
    assert case["sha256"] in contents and "quality = 78" in contents
    assert filename in contents.replace("\n", "")
    assert "12.5280556" not in contents and "-34.3622222" not in contents
    assert "Detector observations" in contents


def test_report_breaks_long_filename_tokens_at_page_margins():
    name = "W" * 140 + "\u03b4" * 12 + ".png"
    parts = wrapped(name, 500, 12)
    assert len(parts) > 1
    assert all(stringWidth(part, "Helvetica", 12) <= 500 for part in parts)
    assert "".join(parts) == name.encode("cp1252", "backslashreplace").decode("cp1252")
