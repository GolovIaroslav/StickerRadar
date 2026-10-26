"""Caption generation never depends on query labels and does not overwrite media."""
from __future__ import annotations

import pytest
from PIL import Image

from scripts.generate_caption_shadow import (
    FIELDS,
    PROMPT,
    caption_fields,
    make_image,
)


def test_only_four_well_typed_visual_fields_are_accepted():
    text = '{"visual_scene":"red bird","emotion":"joy",' \
           '"conversational_intent":"celebrate",' \
           '"humor_context":"surreal"}'
    result = caption_fields(text)
    assert result == dict(zip(FIELDS, ("red bird", "joy", "celebrate", "surreal")))
    assert caption_fields("prefix " + text[:-1]) is None
    assert caption_fields(text.replace('"joy"', "null")) is None


def test_generic_prompt_has_no_oracle_target_or_search_query():
    assert "visual_scene" in PROMPT
    assert "conversational_intent" in PROMPT
    assert "target" not in PROMPT.lower()
    assert "correct" not in PROMPT.lower()


def test_image_render_white_alpha_and_does_not_overwrite(tmp_path):
    src = tmp_path / "s.webp"
    img = Image.new("RGBA", (64, 32), (0, 0, 0, 0))
    img.putpixel((1, 1), (255, 0, 0, 255))
    img.save(src, lossless=True)
    output = tmp_path / "out.png"
    assert make_image(src, output) == 1
    with Image.open(output) as rendered:
        assert rendered.mode == "RGB"
        assert rendered.getpixel((0, 0)) == (255, 255, 255)
        assert rendered.getpixel((1, 1))[0] > 200
    with pytest.raises(FileExistsError):
        make_image(src, output)


def test_one_frame_video_falls_back_to_time_zero(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts.generate_caption_shadow import sampled_video

    source = tmp_path / "tiny.webm"
    source.write_bytes(b"fixture")
    seen = []

    def run(argv, **kwargs):
        seen.append(argv)
        if argv[0] == "ffprobe":
            return SimpleNamespace(returncode=0, stdout="0.033000")
        if "-ss" in argv:
            return SimpleNamespace(returncode=1)
        Image.new("RGB", (64, 64), "white").save(argv[-1])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("scripts.generate_caption_shadow.subprocess.run", run)
    frames = sampled_video(source, tmp_path)
    assert len(frames) == 1
    assert frames[0].name == "fallback.png"
    assert sum("-ss" in cmd for cmd in seen) == 3
