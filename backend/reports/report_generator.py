"""Generate a portable evidence record from the saved case, without rerunning detectors."""
from io import BytesIO
from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas

WIDTH, HEIGHT = A4
INK, MUTED, TEAL = "#152b3b", "#435c68", "#006e68"
LABELS = {"ela": "Error level analysis", "noise": "Noise inconsistency", "dct": "DCT block analysis",
          "sift": "SIFT copy-move", "orb": "ORB copy-move"}


def wrapped(text, width, size):
    """Break long filename/hash tokens as well as ordinary prose at PDF glyph widths."""
    text = str(text).encode("cp1252", errors="backslashreplace").decode("cp1252")
    output = []
    for part in simpleSplit(text, "Helvetica", size, width):
        piece = ""
        for character in part:
            if piece and stringWidth(piece + character, "Helvetica", size) > width:
                output.append(piece)
                piece = ""
            piece += character
        if piece:
            output.append(piece)
    return output


def generate_report(case: dict, get_image) -> bytes:
    buffer = BytesIO()
    pdf = Canvas(buffer, pagesize=A4, pageCompression=1)
    pdf.setTitle(f"VeriPixel evidence report - {case['id']}")
    pdf.setAuthor("VeriPixel local forensic workspace")

    def line(text, x, y, size=10, color=INK, font="Helvetica"):
        pdf.setFillColor(HexColor(color))
        pdf.setFont(font, size)
        pdf.drawString(x, y, str(text))

    def paragraph(text, x, y, width, size=10, color=MUTED):
        for part in wrapped(text, width, size):
            line(part, x, y, size, color)
            y -= size * 1.45
        return y

    def page(title, number):
        line("VERIPIXEL    /    FORENSIC WORKSPACE", 42, HEIGHT - 42, 9, TEAL, "Helvetica-Bold")
        line(title, 42, HEIGHT - 79, 25, INK, "Helvetica-Bold")
        pdf.setStrokeColor(HexColor("#b3c8c9"))
        pdf.line(42, HEIGHT - 95, WIDTH - 42, HEIGHT - 95)
        pdf.line(42, 43, WIDTH - 42, 43)
        line(f"CASE   {case['id']}", 42, 28, 8, MUTED)
        line(str(number), WIDTH - 50, 28, 9, TEAL)

    with Image.open(BytesIO(get_image("preview"))) as original:
        preview = original.convert("RGB")

    def photo(key, x, y, width, height):
        raw = get_image(key)
        if not raw:
            paragraph("Map unavailable for this image.", x + 4, y + height / 2, width - 8)
            return
        with Image.open(BytesIO(raw)) as source:
            if source.mode == "RGBA":
                picture = preview.resize(source.size).copy()
                picture.paste(source, mask=source.getchannel("A"))
            else:
                picture = source.convert("RGB")
            picture.thumbnail((1080, 800))
            pdf.setFillColor(HexColor("#e6edef"))
            pdf.rect(x, y, width, height, fill=1, stroke=0)
            pdf.drawImage(ImageReader(picture), x, y, width, height, preserveAspectRatio=True, anchor="c")

    def value(score):
        return "Unavailable" if score is None else f"{100 * score:.1f} / 100"

    def stat(number):
        return "unavailable" if number is None else f"{number:.2f}"

    full = WIDTH - 84
    half = (full - 14) / 2
    page("Image examination", 1)
    display_name = wrapped(case["filename"], full, 12)
    for i, part in enumerate(display_name[:2]):
        if i == 1 and len(display_name) > 2:
            part = part[:-3] + "..."
        line(part, 42, 719 - 16 * i, 12, INK)
    if case.get("simulation"):
        line("CONTROLLED EXPERIMENT  /  SIMULATED MANIPULATION", 42, 680, 8, TEAL, "Helvetica-Bold")
    line(f"{case['image_format']}   /   {case['width']} x {case['height']} pixels   /   {case['created_at']}", 42, 664)
    line("SHA-256 OF ORIGINAL BYTES", 42, 636, 8, TEAL, "Helvetica-Bold")
    line(case["sha256"], 42, 620, 8, INK, "Courier")
    photo("preview", 42, 374, half, 212)
    photo("fusion", 56 + half, 374, half, 212)
    line("Submitted image (RGB preview)", 42, 357, 10)
    line("Combined evidence overlay", 56 + half, 357, 10)
    legend_x = 56 + half
    filtered = case["fusion"].get("highlight_model")
    line("Retained" if filtered else "Weaker", legend_x, 340, 8, MUTED)
    colors = ("#a7cb7c", "#faca5b", "#f99a4b", "#f7523d") if filtered else (
        "#188f94", "#15cdb5", "#faca5b", "#f7523d")
    for index, color in enumerate(colors):
        pdf.setFillColor(HexColor(color))
        pdf.rect(legend_x + 35 + index * 12, 340, 11, 6, fill=1, stroke=0)
    line("Stronger spatial evidence", legend_x + 87, 340, 8, MUTED)
    f = case["fusion"]
    line("HEURISTIC EVIDENCE", 42, 313, 9, TEAL, "Helvetica-Bold")
    line(f"{str(f['status']).capitalize()}    {value(f['score'])}", 42, 282, 21, INK, "Helvetica-Bold")
    line(f"Available weight {100*f['coverage']:.0f}%   /   Analysis time {case['elapsed_ms']:.0f} ms", 42, 259)
    paragraph(f["explanation"], 42, 232, full)
    line("Interpretation", 42, 157, 12, INK, "Helvetica-Bold")
    paragraph("These provisional scores describe image evidence. Natural edges, repeated objects, camera processing and resaving can influence the result. A low score can occur on a manipulated image. The overlay guides inspection and does not certify authenticity.", 42, 135, full)
    pdf.showPage()

    page("Detector observations", 2)
    y = 723
    for key in ("sift", "orb", "ela", "noise", "dct"):
        d = case["detectors"][key]
        map_key = key + "_lines" if key in ("sift", "orb") and key + "_lines" in case["maps"] else key
        photo(map_key, 42, y - 107, 152, 98)
        line(LABELS[key], 210, y - 17, 14, INK, "Helvetica-Bold")
        line(f"{value(d['score'])}   /   {d['elapsed_ms']:.1f} ms", 210, y - 36, 9, TEAL)
        bottom = paragraph(d["explanation"], 210, y - 53, WIDTH - 252, 9)
        features = d["features"]
        if key in ("sift", "orb"):
            groups = features["verified_groups"]
            detail = (f"{features['keypoints']} keypoints   /   {features['inliers']} inliers"
                      f"   /   {groups} matched {'group' if groups == 1 else 'groups'}")
        elif key == "ela":
            detail = f"Residual mean {stat(features['mean_residual'])}   /   p95 {stat(features['p95_residual'])}"
        elif key == "noise":
            detail = (f"Comparable blocks {features['compared_blocks']} of {features['total_blocks']}"
                      f"   /   Median noise estimate {stat(features['median_block_mad_sigma'])}")
        else:
            detail = f"{features['blocks']} aligned blocks   /   Mean AC energy {stat(features.get('mean_ac_energy'))}"
        paragraph(detail, 210, bottom - 6, WIDTH - 252, 8, TEAL)
        y -= 131
    pdf.showPage()

    n = 3
    simulation = case.get("simulation")
    if simulation:
        page("Controlled manipulation", n)
        parameters = simulation["parameters"]
        line(f"{parameters['kind'].capitalize()} experiment", 42, 715, 15, INK, "Helvetica-Bold")
        line(f"Seed {parameters['seed']}   /   Mask convention: {parameters['mask_convention']}", 42, 692)
        for key, caption, x, y in (
                ("before", "Base image", 42, 493), ("preview", "Simulated output", 56 + half, 493),
                ("truth", "Ground truth", 42, 273), ("comparison", "Fusion prediction vs. ground truth", 56 + half, 273)):
            photo(key, x, y, half, 165)
            line(caption, x, y - 17, 10)
        line("Localization on this image", 42, 219, 13, TEAL, "Helvetica-Bold")
        metrics = simulation["metrics"]
        line(f"IoU  {stat(metrics.get('iou'))}     /     Pixel F1  {stat(metrics.get('pixel_f1'))}", 42, 194, 13)
        threshold = parameters.get("prediction_threshold_u8", 128)
        paragraph(f"The prediction uses the fused map at intensity {threshold}/255. Green marks agreement, "
                  "blue marks predicted-only pixels, and red marks ground-truth pixels missed by fusion.", 42, 169, full)
        paragraph("These scores describe a single controlled edit. Dataset-level performance is available "
                  "from a separately run benchmark.", 42, 120, full)
        pdf.showPage()
        n += 1
    page("Methods and provenance", n)
    y = 716

    def section(title, rows):
        nonlocal y, n
        lines = [part for row in rows for part in wrapped(row, full, 9)]
        if y < 78 + 21 + min(len(lines), 3) * 13:
            pdf.showPage()
            n += 1
            page("Methods and provenance", n)
            y = 716
        line(title, 42, y, 13, TEAL, "Helvetica-Bold")
        y -= 21
        for segment in lines:
            if y < 65:
                pdf.showPage()
                n += 1
                page("Methods and provenance", n)
                y = 716
            line(segment, 42, y, 9, MUTED)
            y -= 13
        y -= 13

    section("Input record", [f"Filename: {case['filename']}",
                             f"Creation time of analysis: {case['created_at']}"])
    section("Detector versions", [", ".join(f"{key} = {version}" for key, version in case["versions"].items())])
    if ai := case.get("ai_origin"):
        rows = [f"{ai['model']}. {ai['message']}"]
        if ai["score"] is not None:
            rows.append(f"Model score {value(ai['score'])}.")
        section("Whole-image AI check", rows)
    if filtered:
        section("Region highlights", [f"Model {filtered}. Visible pixels: {f['highlight_pixels']:,}.",
                                      "Both corresponding regions may be marked for a copy-move."])
    for key, label in LABELS.items():
        labels = [f"{k.replace('_', ' ')} = {v:.4g}" if isinstance(v, float)
                  else f"{k.replace('_', ' ')} = {v}" for k, v in case["detectors"][key]["parameters"].items()]
        section(label, [", ".join(labels) or "Default settings"])
    section("Fusion weights", [", ".join(f"{k} = {v:.3f}" for k, v in f["weights"].items()),
                              "Metadata is contextual and excluded from the baseline score."])
    trained = case.get("trained_fusion")
    if trained:
        section("Trained fusion", [f"{trained['algorithm']}: {value(trained['score'])}. {trained['description']}."])
    if simulation:
        params = simulation["parameters"]
        rows = [f"Original image family: {simulation['family_id']}",
                f"Source rectangle (x, y, width, height): {params['roi']}   /   Destination (x, y): {params['destination']}",
                f"Rotation: {params['rotation']} deg   /   Scale: {params['scale']}   /   Brightness offset: {params['brightness']}",
                f"JPEG quality: {params['jpeg_quality'] or 'lossless PNG'}   /   Ground-truth pixels: {params['masked_pixels']}"]
        if "donor_sha256_rgb" in params:
            rows.append(f"Donor RGB SHA-256: {params['donor_sha256_rgb']}")
        section("Simulation parameters", rows)
    section("Localization limits", ["Copy-move overlays approximate both matched regions. Match geometry does not identify the original region. ELA and DCT measure recompression and frequency variation. A dedicated double-JPEG test is outside this analysis."])
    pdf.save()
    return buffer.getvalue()
