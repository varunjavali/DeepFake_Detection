"""
Metadata Analysis — Images (EXIF) + Videos (MP4 Container)
============================================================
- Images: reads EXIF via Pillow (camera make, model, GPS, timestamp, software)
- Videos: reads MP4/MOV container metadata via struct parsing (no extra libs needed)
"""

import io
import struct
import os
from typing import Tuple


AI_GENERATION_SIGNATURES = [
    "stable diffusion", "midjourney", "dall-e", "dalle", "firefly",
    "generative", "ai generated", "artificial intelligence",
    "gan", "diffusion model", "imagen", "runway",
]

HEAVY_EDITING_SIGNATURES = [
    "adobe photoshop", "gimp", "lightroom", "capture one",
    "snapseed", "facetune", "meitu", "beautycam",
]

AUTHENTIC_CAMERA_FIELDS = {
    "Make", "Model", "DateTime", "ExposureTime", "FNumber",
    "ISOSpeedRatings", "FocalLength", "Flash", "MeteringMode",
    "WhiteBalance", "ExposureProgram", "SceneCaptureType",
}


# ─────────────────────────────────────────────
# Main entry point — auto-detects image vs video
# ─────────────────────────────────────────────

def analyze_metadata(data: bytes, filename: str = "") -> Tuple[float, dict]:
    """
    Analyse metadata from image or video bytes.
    Auto-detects file type from magic bytes.
    """
    if _is_video(data):
        return _analyze_video_metadata(data)
    else:
        return _analyze_image_metadata(data)


def _is_video(data: bytes) -> bool:
    """Detect MP4/MOV by magic bytes."""
    if len(data) < 12:
        return False
    # MP4/MOV: bytes 4-8 are 'ftyp', 'moov', 'mdat', 'free', 'skip'
    box_type = data[4:8]
    return box_type in [b'ftyp', b'moov', b'mdat', b'free', b'skip', b'wide']


# ─────────────────────────────────────────────
# Image EXIF analysis
# ─────────────────────────────────────────────

def _analyze_image_metadata(image_bytes: bytes) -> Tuple[float, dict]:
    report = {
        "type":              "image",
        "available":         False,
        "fields_found":      [],
        "fields_missing":    [],
        "software":          None,
        "camera_make":       None,
        "camera_model":      None,
        "datetime":          None,
        "gps_present":       False,
        "gps":               None,
        "location_str":      None,
        "maps_url":          None,
        "suspicious_signals": [],
        "authentic_signals":  [],
    }

    try:
        from PIL import Image
        from PIL.ExifTags import TAGS

        img = Image.open(io.BytesIO(image_bytes))
        exif_data = img._getexif()

        if exif_data is None:
            fmt = img.format or ""
            report["suspicious_signals"].append("No EXIF metadata found in image")
            score = 0.75 if fmt.upper() == "JPEG" else 0.55
            return score, report

        report["available"] = True
        decoded = {}
        for tag_id, value in exif_data.items():
            tag_name = TAGS.get(tag_id, str(tag_id))
            decoded[tag_name] = value
            report["fields_found"].append(tag_name)

        report["camera_make"]  = decoded.get("Make")
        report["camera_model"] = decoded.get("Model")
        report["datetime"]     = decoded.get("DateTime") or decoded.get("DateTimeOriginal")
        report["gps_present"]  = "GPSInfo" in decoded
        if report["gps_present"]:
            gps = _extract_gps_from_exif(decoded)
            if gps:
                report["gps"] = gps
                report["location_str"] = gps.get("coords_str", "")
                report["maps_url"]     = gps.get("maps_url", "")
        report["software"]     = decoded.get("Software", "")

        sw = (report["software"] or "").lower()
        for sig in AI_GENERATION_SIGNATURES:
            if sig in sw:
                report["suspicious_signals"].append(f"AI generation software: {report['software']}")
                break
        for sig in HEAVY_EDITING_SIGNATURES:
            if sig in sw:
                report["suspicious_signals"].append(f"Editing software: {report['software']}")
                break

        for field in AUTHENTIC_CAMERA_FIELDS:
            if field not in decoded:
                report["fields_missing"].append(field)

        if report["camera_make"] and report["camera_model"]:
            report["authentic_signals"].append(f"Camera: {report['camera_make']} {report['camera_model']}")
        if report["gps_present"]:
            report["authentic_signals"].append("GPS coordinates present")
        if report["datetime"]:
            report["authentic_signals"].append(f"Timestamp: {report['datetime']}")

        missing_ratio = len(report["fields_missing"]) / len(AUTHENTIC_CAMERA_FIELDS)
        has_ai  = any("AI generation" in s for s in report["suspicious_signals"])
        has_edit = any("Editing" in s for s in report["suspicious_signals"])
        score = _compute_image_score(
            missing_ratio=missing_ratio,
            has_camera=bool(report["camera_make"]),
            has_ai_signature=has_ai,
            has_editing_signature=has_edit,
            fields_found=len(report["fields_found"]),
        )
        return score, report

    except Exception as e:
        report["error"] = str(e)
        return 0.5, report


def _compute_image_score(missing_ratio, has_camera, has_ai_signature,
                          has_editing_signature, fields_found) -> float:
    score = 0.0
    if has_ai_signature:
        score += 0.70
    elif has_editing_signature and not has_camera:
        score += 0.45
    if not has_camera:
        score += 0.20
    score += missing_ratio * 0.20
    if fields_found < 5:
        score += 0.15
    elif fields_found < 10:
        score += 0.05
    if has_camera:
        score -= 0.20
    return float(min(max(score, 0.0), 1.0))


# ─────────────────────────────────────────────
# Video MP4 container metadata
# ─────────────────────────────────────────────

def _analyze_video_metadata(video_bytes: bytes) -> Tuple[float, dict]:
    """
    Parse MP4/MOV container metadata boxes to extract:
    - Creation date/time
    - Encoder / software tool
    - Device make & model (from udta box)
    - Duration, resolution, framerate
    """
    report = {
        "type":              "video",
        "available":         False,
        "creation_time":     None,
        "encoder":           None,
        "device_make":       None,
        "device_model":      None,
        "duration_seconds":  None,
        "width":             None,
        "height":            None,
        "video_codec":       None,
        "suspicious_signals": [],
        "authentic_signals":  [],
        # Keep same keys as image report for frontend compatibility
        "camera_make":       None,
        "camera_model":      None,
        "datetime":          None,
        "gps_present":       False,
        "software":          None,
        "fields_found":      [],
        "fields_missing":    [],
    }

    try:
        boxes = _parse_mp4_boxes(video_bytes)
        _extract_video_info(boxes, video_bytes, report)

        # Map to image-compatible fields for frontend
        report["camera_make"]  = report["device_make"]
        report["camera_model"] = report["device_model"]
        report["datetime"]     = report["creation_time"]
        report["software"]     = report["encoder"]

        # Build fields_found list for frontend
        for key in ["creation_time", "encoder", "device_make", "device_model",
                    "duration_seconds", "width", "height", "video_codec"]:
            if report.get(key):
                report["fields_found"].append(key)

        report["available"] = len(report["fields_found"]) > 0

        # Authentic signals
        if report["device_make"] or report["device_model"]:
            report["authentic_signals"].append(
                f"Device: {report['device_make'] or ''} {report['device_model'] or ''}".strip())
        if report["creation_time"]:
            report["authentic_signals"].append(f"Recorded: {report['creation_time']}")
        if report["duration_seconds"]:
            report["authentic_signals"].append(
                f"Duration: {report['duration_seconds']:.1f}s")
        if report["width"] and report["height"]:
            report["authentic_signals"].append(
                f"Resolution: {report['width']}×{report['height']}")

        # Suspicious signals
        enc = (report["encoder"] or "").lower()
        for sig in AI_GENERATION_SIGNATURES:
            if sig in enc:
                report["suspicious_signals"].append(f"AI generation tool: {report['encoder']}")
                break

        # Score: videos from real cameras always have creation_time + resolution
        # AI-generated videos often lack these
        score = _compute_video_score(report)
        return score, report

    except Exception as e:
        report["error"] = str(e)
        return 0.3, report   # Neutral-low score on parse error — don't penalize


def _compute_video_score(report: dict) -> float:
    """
    Lower score = more likely real.
    Real recorded videos have creation_time, resolution, codec info.
    AI-generated videos often lack these or have suspicious encoder strings.
    """
    score = 0.30   # Base: videos default to lower suspicion than images

    has_ai_enc = any("AI generation" in s for s in report["suspicious_signals"])
    if has_ai_enc:
        score += 0.50

    # Missing basic metadata that ALL real cameras write
    if not report["creation_time"]:
        score += 0.10
    if not report["width"] or not report["height"]:
        score += 0.08
    if not report["video_codec"]:
        score += 0.05

    # Has authentic device info — reduce score
    if report["device_make"] or report["device_model"]:
        score -= 0.15
    if report["creation_time"]:
        score -= 0.10

    return float(min(max(score, 0.0), 1.0))


# ─────────────────────────────────────────────
# MP4 box parser (no external libraries)
# ─────────────────────────────────────────────

def _parse_mp4_boxes(data: bytes) -> dict:
    """Parse top-level MP4 boxes and return a dict of box_type → offset."""
    boxes = {}
    offset = 0
    while offset + 8 <= len(data):
        try:
            size = struct.unpack(">I", data[offset:offset+4])[0]
            box_type = data[offset+4:offset+8].decode("latin-1", errors="ignore")
            if size == 0:
                break
            if size == 1:   # 64-bit extended size
                if offset + 16 > len(data):
                    break
                size = struct.unpack(">Q", data[offset+8:offset+16])[0]
            boxes[box_type] = offset
            offset += size
        except Exception:
            break
    return boxes


def _extract_video_info(boxes: dict, data: bytes, report: dict):
    """Extract useful fields by scanning for known MP4 atoms."""
    raw = data

    # ── Creation time from mvhd box ──
    mvhd_off = _find_box(raw, b'mvhd')
    if mvhd_off >= 0:
        try:
            version = raw[mvhd_off + 8]
            if version == 0:   # 32-bit timestamps
                ct = struct.unpack(">I", raw[mvhd_off+12:mvhd_off+16])[0]
                duration = struct.unpack(">I", raw[mvhd_off+20:mvhd_off+24])[0]
                timescale = struct.unpack(">I", raw[mvhd_off+16:mvhd_off+20])[0]
            else:              # 64-bit timestamps
                ct = struct.unpack(">Q", raw[mvhd_off+12:mvhd_off+20])[0]
                timescale = struct.unpack(">I", raw[mvhd_off+28:mvhd_off+32])[0]
                duration  = struct.unpack(">Q", raw[mvhd_off+20:mvhd_off+28])[0]

            if ct > 0:
                # MP4 timestamps are seconds since Jan 1 1904
                import datetime
                epoch_1904 = datetime.datetime(1904, 1, 1)
                dt = epoch_1904 + datetime.timedelta(seconds=ct)
                report["creation_time"] = dt.strftime("%Y-%m-%d %H:%M:%S")

            if timescale > 0:
                report["duration_seconds"] = round(duration / timescale, 2)
        except Exception:
            pass

    # ── Video resolution from tkhd box ──
    tkhd_off = _find_box(raw, b'tkhd')
    if tkhd_off >= 0:
        try:
            version = raw[tkhd_off + 8]
            base = tkhd_off + 8 + (4 if version == 0 else 8) * 4 + 8
            # Width and height are 16.16 fixed point, 4 bytes each, near end of tkhd
            # Simplified: scan for reasonable resolution values
            w_off = tkhd_off + (76 if version == 0 else 88)
            h_off = w_off + 4
            if h_off + 4 <= len(raw):
                w = struct.unpack(">I", raw[w_off:w_off+4])[0] >> 16
                h = struct.unpack(">I", raw[h_off:h_off+4])[0] >> 16
                if 100 < w < 8000 and 100 < h < 8000:
                    report["width"]  = w
                    report["height"] = h
        except Exception:
            pass

    # ── Encoder / software from ftyp ──
    ftyp_off = _find_box(raw, b'ftyp')
    if ftyp_off >= 0:
        try:
            brand = raw[ftyp_off+8:ftyp_off+12].decode("latin-1", errors="ignore").strip()
            if brand:
                report["video_codec"] = brand
        except Exception:
            pass

    # ── Encoder string from udta/meta/©too or ©swr ──
    for tag in [b'\xa9too', b'\xa9swr', b'\xa9enc']:
        off = raw.find(tag)
        if off >= 0:
            try:
                str_len = struct.unpack(">H", raw[off+4:off+6])[0]
                enc = raw[off+8:off+8+str_len].decode("utf-8", errors="ignore").strip()
                if enc and len(enc) > 2:
                    report["encoder"] = enc
                    break
            except Exception:
                pass

    # ── Device make/model from udta box strings ──
    for tag in [b'\xa9mak', b'\xa9mod']:
        off = raw.find(tag)
        if off >= 0:
            try:
                str_len = struct.unpack(">H", raw[off+4:off+6])[0]
                val = raw[off+8:off+8+str_len].decode("utf-8", errors="ignore").strip()
                if val and len(val) > 1:
                    if tag in [b'\xa9mak']:
                        report["device_make"] = val
                    else:
                        report["device_model"] = val
            except Exception:
                pass

    # ── Fallback: scan for readable strings that look like device names ──
    if not report["device_make"] and not report["device_model"]:
        _scan_for_device_strings(raw, report)

    # ── GPS location ──
    gps = _extract_gps_from_video(raw)
    if gps:
        report["gps"]         = gps
        report["location_str"] = gps.get("coords_str", "")
        report["maps_url"]    = gps.get("maps_url", "")
        report["gps_present"] = True


def _scan_for_device_strings(raw: bytes, report: dict):
    """Fallback: scan binary for recognizable device/software strings."""
    known_makes = [
        b"Apple", b"Samsung", b"Xiaomi", b"OnePlus", b"Google",
        b"Motorola", b"Huawei", b"Sony", b"LG", b"Nokia",
        b"Canon", b"Nikon", b"GoPro", b"DJI",
    ]
    for make in known_makes:
        idx = raw.find(make)
        if idx >= 0:
            try:
                val = raw[idx:idx+32].split(b'\x00')[0].decode("utf-8", errors="ignore").strip()
                if len(val) > 2:
                    report["device_make"] = val
                    break
            except Exception:
                pass

    # Common video encoders
    known_encoders = [b"HandBrake", b"FFmpeg", b"x264", b"x265", b"HEVC", b"AVC", b"H.264"]
    for enc in known_encoders:
        if enc in raw:
            report["encoder"] = enc.decode("utf-8")
            break



# ─────────────────────────────────────────────
# GPS / Location extraction
# ─────────────────────────────────────────────

def _extract_gps_from_exif(exif_data: dict) -> dict:
    """Extract GPS coordinates from image EXIF data."""
    try:
        from PIL.ExifTags import TAGS, GPSTAGS

        gps_info = exif_data.get("GPSInfo")
        if not gps_info:
            return {}

        gps_decoded = {}
        for key, val in gps_info.items():
            tag = GPSTAGS.get(key, key)
            gps_decoded[tag] = val

        lat  = _convert_gps_coord(gps_decoded.get("GPSLatitude"),  gps_decoded.get("GPSLatitudeRef",  "N"))
        lon  = _convert_gps_coord(gps_decoded.get("GPSLongitude"), gps_decoded.get("GPSLongitudeRef", "E"))
        alt  = gps_decoded.get("GPSAltitude")

        result = {}
        if lat is not None and lon is not None:
            result["latitude"]  = round(lat, 6)
            result["longitude"] = round(lon, 6)
            result["maps_url"]  = f"https://www.google.com/maps?q={lat},{lon}"
            result["coords_str"] = f"{abs(lat):.4f}° {'N' if lat>=0 else 'S'}, {abs(lon):.4f}° {'E' if lon>=0 else 'W'}"
        if alt:
            try:
                result["altitude_m"] = round(float(alt), 1)
            except Exception:
                pass
        return result
    except Exception:
        return {}


def _convert_gps_coord(coord, ref) -> float:
    """Convert GPS DMS (degrees, minutes, seconds) tuple to decimal degrees."""
    if not coord or len(coord) < 3:
        return None
    try:
        def to_float(v):
            if hasattr(v, 'numerator'):
                return v.numerator / v.denominator
            return float(v)
        d = to_float(coord[0])
        m = to_float(coord[1])
        s = to_float(coord[2])
        decimal = d + m / 60.0 + s / 3600.0
        if ref in ["S", "W"]:
            decimal = -decimal
        return decimal
    except Exception:
        return None


def _extract_gps_from_video(raw: bytes) -> dict:
    """
    Extract GPS from MP4/MOV video container.
    iPhone & Android embed GPS in the 'udta' box as '©xyz' or 'loci' atoms.
    """
    result = {}

    # Method 1: Look for ©xyz atom (Apple iPhone format)
    # Format: 4-byte size + "©xyz" + 2-byte data len + 2-byte lang + coord string
    for tag in [b'\xa9xyz']:
        idx = raw.find(tag)
        if idx >= 0:
            try:
                data_len = struct.unpack(">H", raw[idx+4:idx+6])[0]
                coord_str = raw[idx+8:idx+8+data_len].decode("utf-8", errors="ignore").strip()
                # Format: "+lat+lon/" or "+lat-lon/"
                parsed = _parse_xyz_coord(coord_str)
                if parsed:
                    result.update(parsed)
                    return result
            except Exception:
                pass

    # Method 2: Scan for ISO 6709 coordinate strings like "+12.9716+077.5946/"
    import re
    coord_pattern = re.compile(rb'[+-]\d{1,3}\.\d{2,6}[+-]\d{1,3}\.\d{2,6}/?'  )
    matches = coord_pattern.findall(raw[:500000])  # Search first 500KB
    for match in matches:
        try:
            parsed = _parse_xyz_coord(match.decode("utf-8", errors="ignore"))
            if parsed:
                result.update(parsed)
                return result
        except Exception:
            pass

    return result


def _parse_xyz_coord(coord_str: str) -> dict:
    """Parse ISO 6709 coordinate string like '+12.9716+077.5946/' """
    import re
    coord_str = coord_str.strip().rstrip("/")
    pattern = re.compile(r'([+-]\d+\.\d+)([+-]\d+\.\d+)')
    match = pattern.search(coord_str)
    if match:
        try:
            lat = float(match.group(1))
            lon = float(match.group(2))
            if -90 <= lat <= 90 and -180 <= lon <= 180:
                return {
                    "latitude":   round(lat, 6),
                    "longitude":  round(lon, 6),
                    "maps_url":   f"https://www.google.com/maps?q={lat},{lon}",
                    "coords_str": f"{abs(lat):.4f}° {'N' if lat>=0 else 'S'}, {abs(lon):.4f}° {'E' if lon>=0 else 'W'}",
                }
        except Exception:
            pass
    return {}

def _find_box(data: bytes, box_type: bytes) -> int:
    """Find a box by type, returns offset or -1."""
    offset = 0
    while offset + 8 <= len(data):
        try:
            size = struct.unpack(">I", data[offset:offset+4])[0]
            bt   = data[offset+4:offset+8]
            if bt == box_type:
                return offset
            if size < 8:
                break
            offset += size
        except Exception:
            break
    # Fallback: direct search (for nested boxes)
    idx = data.find(box_type)
    return idx - 4 if idx > 4 else -1