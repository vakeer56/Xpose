from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import pytest
from PIL import ExifTags, Image, PngImagePlugin

from app.models import MediaType, PlatformType, Post
from app.tools import metadata

BASE_TIME = datetime(2026, 12, 11, 10, 0, 0, tzinfo=timezone.utc)


def run(coro):
    return asyncio.run(coro)


def make_post(media_path: Path | None, **kw) -> Post:
    defaults = dict(
        platform_type=PlatformType.SOCIAL,
        author_handle="@tester",
        author_followers=400,
        account_age_days=300,
        caption="Sample post",
        media_path=str(media_path) if media_path else None,
        media_type=MediaType.IMAGE,
        ingested_at=BASE_TIME,
    )
    defaults.update(kw)
    return Post(**defaults)


def _build_xmp_packet(
    *,
    digital_source_type: str | None = None,
    credit: str | None = None,
    composite_image: int | None = None,
    creator_tool: str = "27.0",
    include_photoshop_ns_date: bool = True,
) -> bytes:
    attrs = ['rdf:about=""', f'xmp:CreatorTool="{creator_tool}"']
    if include_photoshop_ns_date:
        attrs.append('photoshop:DateCreated="2026-09-06T14:57:01"')
    if composite_image is not None:
        attrs.append(f'exif:CompositeImage="{composite_image}"')
    if credit is not None:
        attrs.append(f'photoshop:Credit="{credit}"')
    if digital_source_type is not None:
        uri = (
            digital_source_type
            if digital_source_type.startswith("http")
            else f"http://cv.iptc.org/newscodes/digitalsourcetype/{digital_source_type}"
        )
        attrs.append(f'Iptc4xmpExt:DigitalSourceType="{uri}"')
    attr_str = " ".join(attrs)
    xml = (
        '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="XMP Core 6.0.0">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description '
        'xmlns:exif="http://ns.adobe.com/exif/1.0/" '
        'xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/" '
        'xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" '
        'xmlns:xmp="http://ns.adobe.com/xap/1.0/" '
        f"{attr_str}/>"
        "</rdf:RDF></x:xmpmeta>"
        '<?xpacket end="w"?>'
    )
    return xml.encode("utf-8")


def _write_iphone_style_jpeg(
    path: Path,
    *,
    xmp: bytes | None = None,
    composite_image_exif: int | None = 2,
    include_camera_exif: bool = True,
) -> Path:
    img = Image.new("RGB", (640, 480), (95, 140, 185))
    exif = Image.Exif()
    if include_camera_exif:
        exif[ExifTags.Base.Make] = "Apple"
        exif[ExifTags.Base.Model] = "iPhone 16 Plus"
        exif[ExifTags.Base.Software] = "27.0"
        ifd = exif.get_ifd(ExifTags.IFD.Exif)
        ifd[36867] = "2026:09:06 14:57:01"  # DateTimeOriginal
        ifd[33437] = (16, 10)  # FNumber
        if composite_image_exif is not None:
            ifd[42080] = composite_image_exif  # CompositeImage = 2
    save_kw: dict = {"format": "JPEG", "exif": exif.tobytes()}
    if xmp is not None:
        save_kw["xmp"] = xmp
    img.save(path, **save_kw)
    return path


def test_clean_camera_photo_stays_near_015_even_with_xmp_and_hdr_composite(tmp_path):
    # Untouched phone photo with standard iOS HDR CompositeImage=2 and XMP photoshop:DateCreated
    clean_no_dst = _write_iphone_style_jpeg(
        tmp_path / "clean_hdr.jpg",
        xmp=_build_xmp_packet(composite_image=2),
    )
    clean_comp_cap = _write_iphone_style_jpeg(
        tmp_path / "clean_computational.jpg",
        xmp=_build_xmp_packet(digital_source_type="computationalCapture", composite_image=2),
    )
    clean_dig_cap = _write_iphone_style_jpeg(
        tmp_path / "clean_digital.jpg",
        xmp=_build_xmp_packet(digital_source_type="digitalCapture"),
    )

    for p in (clean_no_dst, clean_comp_cap, clean_dig_cap):
        res = run(metadata.run(make_post(p)))
        assert res.score == pytest.approx(0.15)
        assert res.reliability == pytest.approx(0.70)
        assert res.details["camera_exif_present"] is True
        assert res.details["editor_markers"] == []
        assert res.details["ai_markers"] == []


def test_apple_photos_clean_up_composite_xmp_with_camera_exif(tmp_path):
    # Reproduces Apple Photos Clean Up XMP: compositeWithTrainedAlgorithmicMedia + CompositeImage=2 + camera EXIF
    cleanup_jpg = _write_iphone_style_jpeg(
        tmp_path / "apple_cleanup.jpg",
        xmp=_build_xmp_packet(
            digital_source_type="compositeWithTrainedAlgorithmicMedia",
            credit="Apple Photos Clean Up",
            composite_image=2,
        ),
        composite_image_exif=2,
    )

    res = run(metadata.run(make_post(cleanup_jpg)))
    assert res.score == pytest.approx(0.70)
    assert res.reliability == pytest.approx(0.58)
    assert "part of a real photo was AI-edited" in res.finding
    assert res.details["camera_exif_present"] is True
    assert res.details["marker_type"] == "ai_composite_edit"
    assert res.details["digital_source_type"] == "compositeWithTrainedAlgorithmicMedia"
    assert res.details["composite_image"] == 2
    # Must NOT misfire on substring trainedAlgorithmicMedia or xmlns:photoshop
    assert res.details["ai_markers"] == []
    assert res.details["editor_markers"] == []


def test_iptc_digital_source_type_tiers_and_camera_exif_cooccurrence(tmp_path):
    # 1. Fully synthetic trainedAlgorithmicMedia (even when camera EXIF is spoofed/attached)
    synth_with_cam = _write_iphone_style_jpeg(
        tmp_path / "synth_cam.jpg",
        xmp=_build_xmp_packet(digital_source_type="trainedAlgorithmicMedia"),
        include_camera_exif=True,
    )
    r_synth = run(metadata.run(make_post(synth_with_cam)))
    assert r_synth.score == pytest.approx(0.92)
    assert r_synth.reliability == pytest.approx(0.90)
    assert r_synth.details["camera_exif_present"] is True
    assert r_synth.details["marker_type"] == "synthetic_ai"

    # 2. algorithmicMedia without camera EXIF
    alg_only = _write_iphone_style_jpeg(
        tmp_path / "alg_only.jpg",
        xmp=_build_xmp_packet(digital_source_type="algorithmicMedia"),
        include_camera_exif=False,
    )
    r_alg = run(metadata.run(make_post(alg_only)))
    assert r_alg.score == pytest.approx(0.92)
    assert r_alg.details["camera_exif_present"] is False
    assert r_alg.details["marker_type"] == "synthetic_ai"

    # 3. minorHumanEdits -> mild score
    minor_jpg = _write_iphone_style_jpeg(
        tmp_path / "minor_edits.jpg",
        xmp=_build_xmp_packet(digital_source_type="minorHumanEdits"),
        include_camera_exif=True,
    )
    r_minor = run(metadata.run(make_post(minor_jpg)))
    assert r_minor.score == pytest.approx(0.55)
    assert r_minor.reliability == pytest.approx(0.35)
    assert r_minor.details["camera_exif_present"] is True
    assert r_minor.details["marker_type"] == "minor_human_edit"

    # 4. digitalCapture without camera EXIF -> authentic-leaning
    cap_no_exif = _write_iphone_style_jpeg(
        tmp_path / "cap_no_exif.jpg",
        xmp=_build_xmp_packet(digital_source_type="digitalCapture"),
        include_camera_exif=False,
    )
    r_cap = run(metadata.run(make_post(cap_no_exif)))
    assert r_cap.score == pytest.approx(0.22)
    assert r_cap.details["marker_type"] == "digital_capture"


def test_missing_exif_lowers_reliability_and_stays_neutral(tmp_path):
    path = tmp_path / "stripped_social.jpg"
    Image.new("RGB", (1280, 960), (90, 140, 100)).save(path, format="JPEG")

    res_msg = run(metadata.run(make_post(path, platform_type=PlatformType.MESSAGING)))
    res_vid_plat = run(metadata.run(make_post(path, platform_type=PlatformType.VIDEO)))

    assert res_msg.score == pytest.approx(0.50)
    assert res_msg.reliability == pytest.approx(0.15)
    assert res_vid_plat.score == pytest.approx(0.50)
    assert res_vid_plat.reliability == pytest.approx(0.25)


def test_planted_ai_generated_image_markers_score_high(tmp_path):
    path = tmp_path / "planted_ai.png"
    img = Image.new("RGB", (1024, 1024), (150, 60, 180))
    info = PngImagePlugin.PngInfo()
    info.add_text("parameters", "cinematic rally crowd, Steps: 28, ComfyUI, Stable Diffusion XL")
    img.save(path, format="PNG", pnginfo=info)

    res = run(metadata.run(make_post(path)))
    assert res.score >= 0.90
    assert res.reliability >= 0.85
    assert res.details["marker_type"] == "synthetic_ai"
    assert res.details["camera_exif_present"] is False
    assert "Stable Diffusion" in res.finding or "ComfyUI" in res.finding


def test_planted_photoshop_and_timestamp_contradiction_score_high(tmp_path):
    path = tmp_path / "planted_manipulated.jpg"
    img = Image.new("RGB", (1200, 800), (120, 90, 60))
    exif = Image.Exif()
    exif[ExifTags.Base.Make] = "Nikon"
    exif[ExifTags.Base.Model] = "Z8"
    exif[ExifTags.Base.Software] = "Adobe Photoshop 25.0"
    exif[306] = "2024:01:01 10:00:00"  # DateTime (modified)
    exif[36867] = "2025:06:15 14:30:00"  # DateTimeOriginal (later!)
    img.save(path, format="JPEG", exif=exif.tobytes())

    res = run(metadata.run(make_post(path)))
    assert res.score == pytest.approx(0.80)
    assert res.reliability == pytest.approx(0.75)
    assert res.details["camera_exif_present"] is True
    assert res.details["marker_type"] == "editor_and_timestamp_contradiction"
    assert res.details["editor_markers"] == ["Adobe Photoshop"]
    assert len(res.details["timestamp_contradictions"]) == 1


def test_ffmpeg_lavf_video_reencode_has_low_score_and_low_reliability(tmp_path):
    lavf_mp4 = tmp_path / "authentic_transcoded.mp4"
    lavf_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00encoder=Lavf60.16.100" + b"\x00" * 64)

    ai_mp4 = tmp_path / "planted_sora.mp4"
    ai_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00generator=Sora trainedAlgorithmicMedia")

    dummy_mp4 = tmp_path / "placeholder.mp4"
    dummy_mp4.write_bytes(b"PLACEHOLDER-VIDEO-0000000000")

    res_lavf = run(metadata.run(make_post(lavf_mp4, media_type=MediaType.VIDEO)))
    res_ai = run(metadata.run(make_post(ai_mp4, media_type=MediaType.VIDEO)))
    res_dummy = run(metadata.run(make_post(dummy_mp4, media_type=MediaType.VIDEO)))

    assert res_lavf.score == pytest.approx(0.54)
    assert res_lavf.reliability == pytest.approx(0.20)
    assert res_ai.score >= 0.90 and res_ai.reliability >= 0.85
    assert res_dummy.score == pytest.approx(0.50) and res_dummy.reliability == 0.0


def test_text_post_returns_zero_reliability():
    res = run(metadata.run(make_post(None, media_type=MediaType.TEXT)))
    assert res.score == 0.50 and res.reliability == 0.0
