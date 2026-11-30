"""Photo metadata with provenance: EXIF first, then an exactly-matched Google Takeout sidecar, then file mtime.

taken_at is ISO-8601 text. EXIF wall-clock time stays naive unless EXIF records an offset ("+02:00");
Takeout and mtime values are UTC instants ("Z"). A timezone is never guessed. Sort on the first 19 characters.
"""
import json
from datetime import datetime, timezone
import re

from PIL import Image

ORIENTATION, MAKE, MODEL, EXIF_IFD, GPS_IFD = 0x0112, 0x010F, 0x0110, 0x8769, 0x8825
TIME_TAGS = ((0x9003, 0x9011, "DateTimeOriginal"), (0x9004, 0x9012, "DateTimeDigitized"))  # (time, offset, name)
TAKEOUT_SUFFIXES = (".json", ".supplemental-metadata.json")


def takeout_sidecar(name: str, dir_names) -> str | None:
    """Name of the Google Takeout sidecar for `name`, only when exactly one exact-name candidate exists."""
    found = [name + suffix for suffix in TAKEOUT_SUFFIXES if name + suffix in dir_names]
    return found[0] if len(found) == 1 else None


def extract(img: Image.Image, mtime_ns: int, sidecar: dict | None = None) -> dict:
    exif = img.getexif()
    orientation = exif.get(ORIENTATION, 1)
    orientation = orientation if orientation in range(1, 9) else 1
    width, height = img.size[::-1] if orientation in (5, 6, 7, 8) else img.size
    raw = {}

    taken, source, ifd = "", "", exif.get_ifd(EXIF_IFD)
    for time_tag, offset_tag, name in TIME_TAGS:
        if taken := _exif_time(ifd.get(time_tag), ifd.get(offset_tag)):
            source, raw["exif"] = "exif", {name: str(ifd.get(time_tag)), "offset": str(ifd.get(offset_tag) or "")}
            break
    gps, gps_source = _exif_gps(exif.get_ifd(GPS_IFD)), "exif"

    if sidecar is not None:
        raw["takeout"] = {k: sidecar[k] for k in ("title", "description", "photoTakenTime", "geoData") if k in sidecar}
        if not taken and (taken := _takeout_time(sidecar)):
            source = "takeout"
        if gps is None:
            gps, gps_source = _takeout_gps(sidecar), "takeout"
    if not taken:
        taken, source = _utc(mtime_ns / 1e9), "mtime"

    return {
        "media_type": Image.MIME.get(img.format or "", ""), "width": width, "height": height,
        "orientation": orientation, "taken_at": taken, "taken_at_source": source,
        "gps_lat": gps[0] if gps else None, "gps_lon": gps[1] if gps else None, "gps_source": gps_source if gps else "",
        "camera_make": _text(exif.get(MAKE)), "camera_model": _text(exif.get(MODEL)),
        "meta_json": json.dumps(raw, ensure_ascii=False, default=str),
    }


def _text(value) -> str:
    if isinstance(value, bytes):
        value = value.decode("latin-1")
    return str(value).strip("\x00 \t\r\n") if value else ""


def _utc(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _exif_time(value, offset) -> str:
    try:
        when = datetime.strptime(_text(value), "%Y:%m:%d %H:%M:%S")   # rejects "0000:00:00 00:00:00" etc.
    except ValueError:
        return ""
    offset = _text(offset)
    return when.isoformat() + (offset if re.fullmatch(r"[+-]\d\d:\d\d", offset) else "")


def _takeout_time(sidecar: dict) -> str:
    try:
        seconds = int(sidecar["photoTakenTime"]["timestamp"])
    except (KeyError, TypeError, ValueError):
        return ""
    return _utc(seconds) if seconds > 0 else ""


def _valid(lat: float, lon: float):
    # (0, 0) is how cameras and Takeout spell "unknown"; NaN fails the range checks
    return (lat, lon) if -90 <= lat <= 90 and -180 <= lon <= 180 and (lat, lon) != (0, 0) else None


def _exif_gps(gps):
    try:
        dms = lambda v: float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600  # noqa: E731
        lat = dms(gps[2]) * (-1 if _text(gps[1]).upper() == "S" else 1)
        lon = dms(gps[4]) * (-1 if _text(gps[3]).upper() == "W" else 1)
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError):
        return None
    return _valid(lat, lon)


def _takeout_gps(sidecar: dict):
    try:
        geo = sidecar["geoData"]
        return _valid(float(geo["latitude"]), float(geo["longitude"]))
    except (KeyError, TypeError, ValueError):
        return None
