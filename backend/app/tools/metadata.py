"""Metadata forensic tool (EXIF, IPTC DigitalSourceType / XMP, PNG chunks, video atoms).

Design rules:
* Missing or stripped EXIF is NEVER treated as strong fake evidence (neutral score 0.50)
  and gets lowered reliability, because social and messaging platforms routinely strip EXIF.
* Generic FFmpeg / Lavf / x264 transcode tags get only a mild score and low reliability,
  because platforms re-encode authentic uploaded video.
* IPTC ``DigitalSourceType`` values are split by provenance meaning:
  - Fully synthetic/algorithmic (``trainedAlgorithmicMedia``, ``algorithmicMedia``,
    ``virtualRecording``) -> highest score (~0.92, high reliability).
  - Composite / localized AI edit on a capture (``compositeWithTrainedAlgorithmicMedia``,
    ``compositeSynthetic``, ``algorithmicallyEnhanced``, ``compositeCapture``, Apple Photos
    Clean Up) -> moderate-high manipulated score (~0.70) with lower reliability (~0.58) and
    explicit finding wording that part of a real photo was AI-edited.
  - ``minorHumanEdits`` -> mild score (~0.55, low-moderate reliability).
  - ``digitalCapture`` / ``computationalCapture`` -> authentic-leaning (~0.15–0.22).
* Whenever an edit or AI marker co-occurs with camera ``Make``/``Model`` EXIF, ``details``
  records ``camera_exif_present: True`` alongside ``marker_type`` so downstream verdict
  fusion (Phase 5) can distinguish an edited real capture from a fully generated image.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image, UnidentifiedImageError
from pymongo.asynchronous.database import AsyncDatabase

from app.config import Settings
from app.models import MediaType, PlatformType, Post, ToolResult

AI_MARKERS: tuple[tuple[str, str], ...] = (
    ("stable diffusion", "Stable Diffusion"),
    ("comfyui", "ComfyUI"),
    ("automatic1111", "AUTOMATIC1111"),
    ("midjourney", "Midjourney"),
    ("dall-e", "DALL-E"),
    ("dalle", "DALL-E"),
    ("adobe firefly", "Adobe Firefly"),
    ("flux.1", "Flux"),
    ("black forest labs", "Flux"),
    ("novelai", "NovelAI"),
    ("invokeai", "InvokeAI"),
    ("imagen", "Google Imagen"),
    ("sora", "OpenAI Sora"),
    ("runway", "Runway"),
    ("pika", "Pika"),
    ("elevenlabs", "ElevenLabs"),
    ("c2pa.ai_generated", "C2PA AI-generated assertion"),
)

AI_INFO_KEYS = frozenset({"parameters", "prompt", "workflow", "dream", "sd-metadata"})

COMPOSITE_TOOL_MARKERS: tuple[tuple[str, str], ...] = (
    ("apple photos clean up", "Apple Photos Clean Up"),
    ("google magic editor", "Google Magic Editor"),
    ("magic eraser", "Magic Eraser"),
    ("generative fill", "Generative Fill"),
)

# Note: bare "photoshop" is matched carefully on parsed software values (never raw XMP
# namespace prefixes like xmlns:photoshop or photoshop:DateCreated).
EDITOR_MARKERS: tuple[tuple[str, str], ...] = (
    ("adobe photoshop", "Adobe Photoshop"),
    ("photoshop", "Adobe Photoshop"),
    ("gimp", "GIMP"),
    ("after effects", "Adobe After Effects"),
    ("premiere", "Adobe Premiere"),
    ("affinity photo", "Affinity Photo"),
    ("pixelmator", "Pixelmator"),
    ("paint.net", "Paint.NET"),
    ("capcut", "CapCut"),
    ("faceapp", "FaceApp"),
    ("deepfacelab", "DeepFaceLab"),
    ("faceswap", "FaceSwap"),
    ("picsart", "PicsArt"),
)

TRANSCODE_MARKERS: tuple[tuple[str, str], ...] = (
    ("lavf", "FFmpeg/Lavf"),
    ("ffmpeg", "FFmpeg"),
    ("handbrake", "HandBrake"),
    ("libx264", "libx264"),
    ("libx265", "libx265"),
    ("x264", "x264"),
)

CAMERA_VIDEO_MARKERS: tuple[tuple[str, str], ...] = (
    ("com.apple.quicktime.make", "Apple QuickTime camera make"),
    ("com.apple.quicktime.model", "Apple QuickTime camera model"),
    ("com.android.capture.fps", "Android camera capture"),
    ("gopro", "GoPro camera"),
    ("dji", "DJI camera"),
)

# IPTC DigitalSourceType canonical lookup (keyed by lowercase code name)
SYNTHETIC_SOURCE_TYPES: dict[str, str] = {
    "trainedalgorithmicmedia": "trainedAlgorithmicMedia",
    "algorithmicmedia": "algorithmicMedia",
    "virtualrecording": "virtualRecording",
}

AI_COMPOSITE_SOURCE_TYPES: dict[str, str] = {
    "compositewithtrainedalgorithmicmedia": "compositeWithTrainedAlgorithmicMedia",
    "compositesynthetic": "compositeSynthetic",
    "algorithmicallyenhanced": "algorithmicallyEnhanced",
}

NON_AI_COMPOSITE_SOURCE_TYPES: dict[str, str] = {
    "compositecapture": "compositeCapture",
    "composite": "composite",
}

MINOR_EDIT_SOURCE_TYPES: dict[str, str] = {
    "minorhumanedits": "minorHumanEdits",
}

CAPTURE_SOURCE_TYPES: dict[str, tuple[str, str]] = {
    "digitalcapture": ("digitalCapture", "digital_capture"),
    "computationalcapture": ("computationalCapture", "computational_capture"),
    "negativefilm": ("negativeFilm", "digital_capture"),
    "positivefilm": ("positiveFilm", "digital_capture"),
    "print": ("print", "digital_capture"),
}

ALL_KNOWN_SOURCE_TYPES: dict[str, str] = {
    **SYNTHETIC_SOURCE_TYPES,
    **AI_COMPOSITE_SOURCE_TYPES,
    **NON_AI_COMPOSITE_SOURCE_TYPES,
    **MINOR_EDIT_SOURCE_TYPES,
    **{k: v[0] for k, v in CAPTURE_SOURCE_TYPES.items()},
}

_DST_URI_RE = re.compile(
    r"digitalsourcetype[/\"'=:>\s]+(?:https?://cv\.iptc\.org/newscodes/digitalsourcetype/)?([A-Za-z]+)",
    re.IGNORECASE,
)
_DST_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    + "|".join(sorted(ALL_KNOWN_SOURCE_TYPES, key=len, reverse=True))
    + r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)

_TAG_DATETIME = 306
_TAG_DATETIME_ORIGINAL = 36867
_TAG_DATETIME_DIGITIZED = 36868
_TAG_EXPOSURE_TIME = 33434
_TAG_FNUMBER = 33437
_TAG_ISO = 34855
_TAG_LENS_MODEL = 42036
_TAG_COMPOSITE_IMAGE = 42080
_TAG_USER_COMMENT = 37510

_EXIF_DT_RE = re.compile(r"^(\d{4}):(\d{2}):(\d{2})\s+(\d{2}):(\d{2}):(\d{2})")


@dataclass
class _ParsedXMP:
    digital_source_types: list[str] = field(default_factory=list)
    composite_image: int | None = None
    credit: str | None = None
    creator_tool: str | None = None
    software_agents: list[str] = field(default_factory=list)
    text_values: list[str] = field(default_factory=list)


def _decode_val(val: Any) -> str:
    if isinstance(val, bytes):
        if val.startswith((b"ASCII\x00\x00\x00", b"UNICODE\x00")):
            val = val[8:]
        return val.decode("utf-8", "ignore").strip("\x00 ")
    return str(val).strip("\x00 ")


def _local_xml_name(name: str) -> str:
    if "}" in name:
        return name.rsplit("}", 1)[-1]
    if ":" in name:
        return name.rsplit(":", 1)[-1]
    return name


def _normalize_dst_code(raw_val: str) -> str | None:
    cleaned = raw_val.strip().rstrip("/\"' ")
    if "/" in cleaned:
        cleaned = cleaned.rsplit("/", 1)[-1]
    low = cleaned.lower()
    if low in ALL_KNOWN_SOURCE_TYPES:
        return ALL_KNOWN_SOURCE_TYPES[low]
    return cleaned or None


def _extract_dst_from_blob(text: str) -> list[str]:
    """Extract canonical IPTC DigitalSourceType codes using strict token boundaries."""
    found: list[str] = []
    for m in _DST_URI_RE.finditer(text):
        norm = _normalize_dst_code(m.group(1))
        if norm and norm not in found:
            found.append(norm)
    for m in _DST_TOKEN_RE.finditer(text):
        norm = ALL_KNOWN_SOURCE_TYPES.get(m.group(1).lower())
        if norm and norm not in found:
            found.append(norm)
    return found


def _parse_xmp(raw_xmp: str) -> _ParsedXMP:
    parsed = _ParsedXMP()
    if not raw_xmp.strip():
        return parsed

    # Locate the XML root (<x:xmpmeta ...> or <rdf:RDF ...>) inside optional <?xpacket?> wrappers
    xml_body = raw_xmp
    start_match = re.search(r"<(?:x:xmpmeta|rdf:RDF)\b", raw_xmp)
    end_match = re.search(r"</(?:x:xmpmeta|rdf:RDF)>", raw_xmp)
    if start_match and end_match and end_match.end() > start_match.start():
        xml_body = raw_xmp[start_match.start() : end_match.end()]

    def record_kv(local_key: str, val: str) -> None:
        v = val.strip()
        if not v:
            return
        k_low = local_key.lower()
        if k_low == "digitalsourcetype":
            norm = _normalize_dst_code(v)
            if norm and norm not in parsed.digital_source_types:
                parsed.digital_source_types.append(norm)
        elif k_low == "compositeimage":
            try:
                parsed.composite_image = int(v)
            except ValueError:
                pass
        elif k_low == "credit":
            parsed.credit = v
            parsed.text_values.append(v)
        elif k_low == "creatortool":
            parsed.creator_tool = v
            parsed.text_values.append(v)
        elif k_low == "softwareagent":
            if v not in parsed.software_agents:
                parsed.software_agents.append(v)
            parsed.text_values.append(v)
        elif k_low not in ("about", "xmptk", "instanceid", "documentid", "originaldocumentid"):
            parsed.text_values.append(v)

    try:
        root = ET.fromstring(xml_body)
        for elem in root.iter():
            for attr_name, attr_val in elem.attrib.items():
                if attr_name.startswith("{http://www.w3.org/2000/xmlns/}") or attr_name.startswith("xmlns"):
                    continue
                record_kv(_local_xml_name(attr_name), attr_val)
            if elem.text and elem.text.strip():
                record_kv(_local_xml_name(elem.tag), elem.text)
    except ET.ParseError:
        # Fallback attribute extraction if XMP packet is truncated/non-well-formed
        for m in re.finditer(r'([A-Za-z0-9_]+:[A-Za-z0-9_]+)="([^"]*)"', raw_xmp):
            attr_name, attr_val = m.group(1), m.group(2)
            if not attr_name.lower().startswith("xmlns"):
                record_kv(_local_xml_name(attr_name), attr_val)

    for code in _extract_dst_from_blob(raw_xmp):
        if code not in parsed.digital_source_types:
            parsed.digital_source_types.append(code)
    return parsed


def _match_markers(texts: list[str], table: tuple[tuple[str, str], ...]) -> list[str]:
    joined = "\n".join(texts).lower()
    found: list[str] = []
    for needle, label in table:
        if needle in joined and label not in found:
            found.append(label)
    return found


def _parse_exif_dt(raw: str | None) -> datetime | None:
    if not raw:
        return None
    m = _EXIF_DT_RE.match(raw.strip())
    if not m:
        return None
    try:
        y, mo, d, h, mi, s = (int(g) for g in m.groups())
        return datetime(y, mo, d, h, mi, s, tzinfo=timezone.utc)
    except ValueError:
        return None


def _missing_exif_reliability(platform_type: PlatformType) -> float:
    if platform_type in (PlatformType.MESSAGING, PlatformType.SOCIAL):
        return 0.15
    return 0.25


def _inspect_image_metadata(path: Path, post: Post) -> ToolResult:
    try:
        with Image.open(path) as img:
            fmt = img.format or "UNKNOWN"
            width, height = img.size
            info_dict = dict(img.info or {})
            exif = img.getexif()
            exif_ifd: dict[int, Any] = {}
            try:
                exif_ifd = dict(exif.get_ifd(ExifTags.IFD.Exif) or {})
            except Exception:  # noqa: BLE001
                exif_ifd = {}
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return ToolResult(
            score=0.50,
            finding="Image could not be decoded for metadata inspection.",
            reliability=0.0,
            details={"applicable": True, "decodable": False, "error": str(exc)},
        )

    non_xmp_texts: list[str] = []
    xmp_packets: list[str] = []
    ai_key_hits: list[str] = []
    for k, v in info_dict.items():
        key_s = str(k)
        key_low = key_s.lower()
        if key_low in AI_INFO_KEYS:
            ai_key_hits.append(key_s)
        if not isinstance(v, (str, bytes)):
            continue
        decoded = _decode_val(v)
        if "xmp" in key_low or "<x:xmpmeta" in decoded or "<rdf:RDF" in decoded:
            xmp_packets.append(decoded)
        else:
            non_xmp_texts.append(decoded)

    xmp_info = _parse_xmp("\n".join(xmp_packets)) if xmp_packets else _ParsedXMP()

    def get_tag(tag_id: int) -> Any:
        return exif.get(tag_id) if tag_id in exif else exif_ifd.get(tag_id)

    make = _decode_val(get_tag(ExifTags.Base.Make)) if get_tag(ExifTags.Base.Make) else None
    model = _decode_val(get_tag(ExifTags.Base.Model)) if get_tag(ExifTags.Base.Model) else None
    software = (
        _decode_val(get_tag(ExifTags.Base.Software)) if get_tag(ExifTags.Base.Software) else None
    )
    dt_mod_raw = _decode_val(get_tag(_TAG_DATETIME)) if get_tag(_TAG_DATETIME) else None
    dt_orig_raw = (
        _decode_val(get_tag(_TAG_DATETIME_ORIGINAL)) if get_tag(_TAG_DATETIME_ORIGINAL) else None
    )
    dt_dig_raw = (
        _decode_val(get_tag(_TAG_DATETIME_DIGITIZED)) if get_tag(_TAG_DATETIME_DIGITIZED) else None
    )
    user_comment = (
        _decode_val(get_tag(_TAG_USER_COMMENT)) if get_tag(_TAG_USER_COMMENT) else None
    )

    raw_comp = get_tag(_TAG_COMPOSITE_IMAGE)
    composite_image: int | None = xmp_info.composite_image
    if raw_comp is not None:
        try:
            composite_image = int(raw_comp)
        except (TypeError, ValueError):
            pass

    has_optics = any(
        get_tag(t) is not None
        for t in (_TAG_EXPOSURE_TIME, _TAG_FNUMBER, _TAG_ISO, _TAG_LENS_MODEL)
    )

    # Semantic text values only (never raw XML namespace prefixes like xmlns:photoshop)
    semantic_texts = [*non_xmp_texts, *xmp_info.text_values]
    for field_val in (make, model, software, user_comment):
        if field_val:
            semantic_texts.append(field_val)

    dst_codes = list(xmp_info.digital_source_types)
    for code in _extract_dst_from_blob("\n".join(non_xmp_texts + ([user_comment] if user_comment else []))):
        if code not in dst_codes:
            dst_codes.append(code)
    dst_lows = [c.lower() for c in dst_codes]
    primary_dst = dst_codes[0] if dst_codes else None

    ai_hits = _match_markers(semantic_texts, AI_MARKERS)
    for k in ai_key_hits:
        label = f"PNG '{k}' generation chunk"
        if label not in ai_hits:
            ai_hits.append(label)
    for low_code in dst_lows:
        if low_code in SYNTHETIC_SOURCE_TYPES:
            lbl = f"IPTC DigitalSourceType={SYNTHETIC_SOURCE_TYPES[low_code]}"
            if lbl not in ai_hits:
                ai_hits.append(lbl)

    composite_hits = _match_markers(semantic_texts, COMPOSITE_TOOL_MARKERS)
    has_ai_composite_dst = False
    has_non_ai_composite_dst = False
    for low_code in dst_lows:
        if low_code in AI_COMPOSITE_SOURCE_TYPES:
            has_ai_composite_dst = True
            lbl = f"IPTC DigitalSourceType={AI_COMPOSITE_SOURCE_TYPES[low_code]}"
            if lbl not in composite_hits:
                composite_hits.insert(0, lbl)
        elif low_code in NON_AI_COMPOSITE_SOURCE_TYPES:
            has_non_ai_composite_dst = True
            lbl = f"IPTC DigitalSourceType={NON_AI_COMPOSITE_SOURCE_TYPES[low_code]}"
            if lbl not in composite_hits:
                composite_hits.insert(0, lbl)

    editor_hits = _match_markers(semantic_texts, EDITOR_MARKERS)
    transcode_hits = _match_markers(semantic_texts, TRANSCODE_MARKERS)

    dt_mod = _parse_exif_dt(dt_mod_raw)
    dt_orig = _parse_exif_dt(dt_orig_raw)
    contradictions: list[str] = []
    if dt_mod and dt_orig and (dt_orig - dt_mod) > timedelta(seconds=60):
        contradictions.append(
            f"EXIF DateTime ({dt_mod_raw}) predates DateTimeOriginal ({dt_orig_raw})"
        )
    if dt_orig and dt_orig > post.ingested_at + timedelta(days=1):
        contradictions.append(
            f"EXIF DateTimeOriginal ({dt_orig_raw}) is in the future relative to post ingestion"
        )

    has_any_exif = bool(len(exif) > 0 or len(exif_ifd) > 0)
    camera_exif_present = bool(make or model)
    has_capture_context = bool(dt_orig_raw or dt_dig_raw or has_optics)
    cam_name = " ".join(p for p in (make, model) if p)

    details: dict[str, Any] = {
        "applicable": True,
        "format": fmt,
        "dimensions": [width, height],
        "has_exif": has_any_exif,
        "camera_exif_present": camera_exif_present,
        "camera_make": make,
        "camera_model": model,
        "software": software or xmp_info.creator_tool,
        "xmp_credit": xmp_info.credit,
        "digital_source_type": primary_dst,
        "digital_source_types": dst_codes,
        "composite_image": composite_image,
        "datetime_original": dt_orig_raw,
        "datetime_modified": dt_mod_raw,
        "has_exposure_optics": has_optics,
        "marker_type": None,
        "ai_markers": ai_hits,
        "composite_markers": composite_hits,
        "editor_markers": editor_hits,
        "transcode_markers": transcode_hits,
        "timestamp_contradictions": contradictions,
    }

    # 1. Fully synthetic / trained algorithmic generation
    if ai_hits:
        details["marker_type"] = "synthetic_ai"
        cam_note = f" (camera EXIF '{cam_name}' also present)" if camera_exif_present else ""
        return ToolResult(
            score=0.92,
            finding=f"Embedded metadata contains explicit AI-generation markers ({', '.join(ai_hits)}){cam_note}.",
            reliability=0.90,
            details=details,
        )

    # 2. Composite / localized AI inpainting on a real capture (e.g. Apple Photos Clean Up)
    if composite_hits:
        is_ai_comp = has_ai_composite_dst or bool(
            _match_markers(semantic_texts, COMPOSITE_TOOL_MARKERS)
        )
        details["marker_type"] = "ai_composite_edit" if is_ai_comp else "composite_edit"
        cam_note = f" while retaining camera EXIF ({cam_name})" if camera_exif_present else ""
        if is_ai_comp:
            finding = (
                f"Metadata indicates that part of a real photo was AI-edited "
                f"({', '.join(composite_hits)}){cam_note}."
            )
        else:
            finding = (
                f"Metadata indicates that part of a real photo was AI-edited or composited "
                f"({', '.join(composite_hits)}){cam_note}."
            )
        score = 0.76 if contradictions else 0.70
        rel = 0.65 if contradictions else 0.58
        return ToolResult(score=score, finding=finding, reliability=rel, details=details)

    # 3. Dedicated editing software & timestamp contradictions
    if editor_hits and contradictions:
        details["marker_type"] = "editor_and_timestamp_contradiction"
        return ToolResult(
            score=0.80,
            finding=(
                f"Metadata shows editing software ({', '.join(editor_hits)}) and a timestamp "
                f"contradiction ({contradictions[0]})."
            ),
            reliability=0.75,
            details=details,
        )

    if contradictions:
        details["marker_type"] = "timestamp_contradiction"
        return ToolResult(
            score=0.74,
            finding=f"EXIF timestamps are internally inconsistent: {contradictions[0]}.",
            reliability=0.70,
            details=details,
        )

    if editor_hits:
        details["marker_type"] = "editor_software"
        return ToolResult(
            score=0.74,
            finding=f"Metadata indicates post-processing in editing software ({', '.join(editor_hits)}).",
            reliability=0.70,
            details=details,
        )

    # 4. IPTC minorHumanEdits (routine crop/exposure/color retouching)
    minor_code = next((c for c in dst_lows if c in MINOR_EDIT_SOURCE_TYPES), None)
    if minor_code is not None:
        details["marker_type"] = "minor_human_edit"
        return ToolResult(
            score=0.55,
            finding=(
                f"IPTC DigitalSourceType={MINOR_EDIT_SOURCE_TYPES[minor_code]} indicates "
                "minor human retouching (crop, color, or exposure adjustment)."
            ),
            reliability=0.35,
            details=details,
        )

    # 5. Generic FFmpeg/Lavf transcode tags (without camera hardware EXIF)
    if transcode_hits and not camera_exif_present:
        details["marker_type"] = "transcode"
        return ToolResult(
            score=0.54,
            finding=(
                f"File carries generic transcode tags ({', '.join(transcode_hits)}), "
                "which platforms commonly apply to authentic media."
            ),
            reliability=0.20,
            details=details,
        )

    # 6. Authentic camera capture (EXIF Make/Model + capture context, or IPTC digital/computationalCapture)
    capture_code = next((c for c in dst_lows if c in CAPTURE_SOURCE_TYPES), None)
    if camera_exif_present and (has_capture_context or capture_code is not None):
        if capture_code is not None:
            canon_dst, m_type = CAPTURE_SOURCE_TYPES[capture_code]
            details["marker_type"] = m_type
            dst_note = f" and IPTC DigitalSourceType={canon_dst}"
        else:
            details["marker_type"] = "camera_exif"
            dst_note = ""
        return ToolResult(
            score=0.15,
            finding=f"Consistent camera EXIF present ({cam_name}){dst_note} with capture timestamps/optics.",
            reliability=0.70,
            details=details,
        )

    if capture_code is not None:
        canon_dst, m_type = CAPTURE_SOURCE_TYPES[capture_code]
        details["marker_type"] = m_type
        return ToolResult(
            score=0.22,
            finding=f"Metadata declares IPTC DigitalSourceType={canon_dst} with no editing or synthetic markers.",
            reliability=0.55,
            details=details,
        )

    if camera_exif_present or has_capture_context:
        details["marker_type"] = "partial_camera_exif"
        return ToolResult(
            score=0.25,
            finding="Partial camera EXIF metadata present with no editing or synthetic markers.",
            reliability=0.50,
            details=details,
        )

    # 7. Missing / stripped EXIF
    rel = _missing_exif_reliability(post.platform_type)
    return ToolResult(
        score=0.50,
        finding=(
            f"No camera EXIF metadata present (common on {post.platform_type.value} platforms "
            "that strip metadata on upload; inconclusive on its own)."
        ),
        reliability=rel,
        details=details,
    )


def _inspect_video_metadata(path: Path, post: Post) -> ToolResult:
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            head = fh.read(131072)
            tail = b""
            if size > 131072:
                fh.seek(max(131072, size - 131072))
                tail = fh.read(131072)
    except OSError as exc:
        return ToolResult(
            score=0.50,
            finding="Video file could not be read for metadata inspection.",
            reliability=0.0,
            details={"applicable": True, "decodable_container": False, "error": str(exc)},
        )

    valid_container = (
        b"ftyp" in head[:64]
        or head.startswith(b"\x1a\x45\xdf\xa3")
        or (head.startswith(b"RIFF") and b"AVI " in head[:16])
    )
    if not valid_container:
        return ToolResult(
            score=0.50,
            finding="Video container header is unrecognized or unparsed; metadata check inconclusive.",
            reliability=0.0,
            details={"applicable": True, "decodable_container": False, "file_size": size},
        )

    blob_text = (head + b"\n" + tail).decode("latin-1", "ignore")
    dst_codes = _extract_dst_from_blob(blob_text)
    dst_lows = [c.lower() for c in dst_codes]

    ai_hits = _match_markers([blob_text], AI_MARKERS)
    for low_code in dst_lows:
        if low_code in SYNTHETIC_SOURCE_TYPES:
            lbl = f"IPTC DigitalSourceType={SYNTHETIC_SOURCE_TYPES[low_code]}"
            if lbl not in ai_hits:
                ai_hits.append(lbl)

    composite_hits = _match_markers([blob_text], COMPOSITE_TOOL_MARKERS)
    for low_code in dst_lows:
        if low_code in AI_COMPOSITE_SOURCE_TYPES:
            lbl = f"IPTC DigitalSourceType={AI_COMPOSITE_SOURCE_TYPES[low_code]}"
            if lbl not in composite_hits:
                composite_hits.insert(0, lbl)
        elif low_code in NON_AI_COMPOSITE_SOURCE_TYPES:
            lbl = f"IPTC DigitalSourceType={NON_AI_COMPOSITE_SOURCE_TYPES[low_code]}"
            if lbl not in composite_hits:
                composite_hits.insert(0, lbl)

    editor_hits = _match_markers([blob_text], EDITOR_MARKERS)
    transcode_hits = _match_markers([blob_text], TRANSCODE_MARKERS)
    camera_hits = _match_markers([blob_text], CAMERA_VIDEO_MARKERS)
    camera_exif_present = bool(camera_hits)

    details: dict[str, Any] = {
        "applicable": True,
        "decodable_container": True,
        "file_size": size,
        "camera_exif_present": camera_exif_present,
        "digital_source_type": dst_codes[0] if dst_codes else None,
        "digital_source_types": dst_codes,
        "marker_type": None,
        "ai_markers": ai_hits,
        "composite_markers": composite_hits,
        "editor_markers": editor_hits,
        "transcode_markers": transcode_hits,
        "camera_markers": camera_hits,
    }

    if ai_hits:
        details["marker_type"] = "synthetic_ai"
        return ToolResult(
            score=0.92,
            finding=f"Video container metadata contains explicit AI-generation markers ({', '.join(ai_hits)}).",
            reliability=0.88,
            details=details,
        )

    if composite_hits:
        details["marker_type"] = "ai_composite_edit"
        return ToolResult(
            score=0.70,
            finding=(
                f"Video container metadata indicates composite/AI-edited capture "
                f"({', '.join(composite_hits)})."
            ),
            reliability=0.58,
            details=details,
        )

    if editor_hits:
        details["marker_type"] = "editor_software"
        return ToolResult(
            score=0.74,
            finding=f"Video container carries editing/compositing software markers ({', '.join(editor_hits)}).",
            reliability=0.68,
            details=details,
        )

    minor_code = next((c for c in dst_lows if c in MINOR_EDIT_SOURCE_TYPES), None)
    if minor_code is not None:
        details["marker_type"] = "minor_human_edit"
        return ToolResult(
            score=0.55,
            finding=f"Video declares IPTC DigitalSourceType={MINOR_EDIT_SOURCE_TYPES[minor_code]}.",
            reliability=0.35,
            details=details,
        )

    capture_code = next((c for c in dst_lows if c in CAPTURE_SOURCE_TYPES), None)
    if camera_hits or capture_code is not None:
        details["marker_type"] = (
            CAPTURE_SOURCE_TYPES[capture_code][1] if capture_code else "camera_exif"
        )
        tags = camera_hits or [f"IPTC DigitalSourceType={CAPTURE_SOURCE_TYPES[capture_code][0]}"]  # type: ignore[index]
        return ToolResult(
            score=0.20,
            finding=f"Video container retains hardware/capture provenance tags ({', '.join(tags)}).",
            reliability=0.65,
            details=details,
        )

    if transcode_hits:
        details["marker_type"] = "transcode"
        return ToolResult(
            score=0.54,
            finding=(
                f"Video carries standard encoder/transcode tags ({', '.join(transcode_hits)}), "
                "which platforms routinely add during upload re-encoding."
            ),
            reliability=0.20,
            details=details,
        )

    rel = _missing_exif_reliability(post.platform_type)
    return ToolResult(
        score=0.50,
        finding=(
            f"Video container has no device or generator tags (commonly stripped on "
            f"{post.platform_type.value} platforms; inconclusive on its own)."
        ),
        reliability=rel,
        details=details,
    )


async def run(
    post: Post,
    *,
    db: AsyncDatabase | None = None,
    settings: Settings | None = None,
) -> ToolResult:
    """Inspect embedded image/video metadata and return a calibrated ``ToolResult``."""
    del db, settings

    if post.media_type is MediaType.TEXT:
        return ToolResult(
            score=0.50,
            finding="Text-only post has no media metadata to inspect.",
            reliability=0.0,
            details={"applicable": False, "media_type": "text"},
        )

    if not post.media_path:
        return ToolResult(
            score=0.50,
            finding="Post has no media file path attached.",
            reliability=0.0,
            details={"applicable": True, "error": "missing_media_path"},
        )

    path = Path(post.media_path)
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return ToolResult(
                score=0.50,
                finding="Media file is missing or empty; metadata inspection unavailable.",
                reliability=0.0,
                details={"applicable": True, "error": "missing_or_empty_file"},
            )
    except OSError as exc:
        return ToolResult(
            score=0.50,
            finding="Media file could not be accessed.",
            reliability=0.0,
            details={"applicable": True, "error": str(exc)},
        )

    if post.media_type is MediaType.IMAGE:
        return _inspect_image_metadata(path, post)
    return _inspect_video_metadata(path, post)
