"""Read a narrow EXIF allowlist. Only explicit requests decode location values."""

import math


def _text(value):
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value[:512].decode("utf-8", errors="replace")
    return "".join(ch for ch in str(value)[:512] if ch.isprintable()).strip() or None


def _coordinate(parts, direction, maximum):
    degrees, minutes, seconds = (float(value) for value in parts)
    if not (0 <= minutes < 60 and 0 <= seconds < 60 and degrees >= 0):
        return None
    value = degrees + minutes / 60 + seconds / 3600
    if not math.isfinite(value) or value > maximum:
        return None
    ref = _text(direction)
    if ref not in (("N", "S") if maximum == 90 else ("E", "W")):
        return None
    return round(-value if ref in {"S", "W"} else value, 7)


def extract(image, reveal_gps=False):
    result = {"width": image.width, "height": image.height, "format": image.format,
              "color_mode": image.mode, "gps_present": False, "has_exif": False,
              "camera_make": None, "camera_model": None, "software": None,
              "date_time": None, "date_time_original": None, "date_time_digitized": None,
              "orientation": None}
    try:
        exif = image.getexif()
        result["has_exif"] = bool(exif)
        sub = exif.get_ifd(34665) if 34665 in exif else {}
        fields = {"camera_make": 271, "camera_model": 272, "software": 305,
                  "date_time": 306, "date_time_original": 36867, "date_time_digitized": 36868}
        for name, tag in fields.items():
            result[name] = _text(sub.get(tag, exif.get(tag)))
        orientation = exif.get(274)
        if isinstance(orientation, int) and 1 <= orientation <= 8:
            result["orientation"] = orientation
        result["gps_present"] = 34853 in exif
        if reveal_gps and result["gps_present"]:
            gps = exif.get_ifd(34853)
            lat = _coordinate(gps[2], gps[1], 90)
            lon = _coordinate(gps[4], gps[3], 180)
            if lat is not None and lon is not None:
                result["gps"] = {"latitude": lat, "longitude": lon}
    except (ArithmeticError, IndexError, KeyError, OSError, SyntaxError, TypeError, ValueError):
        result["metadata_note"] = "Some EXIF values could not be read."
    return result
