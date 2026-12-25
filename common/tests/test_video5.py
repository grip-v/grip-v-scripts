import builtins
import io
import json
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

from common import ladder5 as L5
from common import video5


def _dummy_modules():
    sim = types.SimpleNamespace(
        build=lambda rng: {"n": rng.randint(2, 6)},
        check=lambda scene: [],
    )

    def build_questions(scene, rng):
        qs = []
        for lv in range(1, 6):
            gt = scene["n"] + lv
            opts, letter = L5.mc(rng, gt, L5.near_ints(gt))
            qs.append(
                L5.question(
                    lv,
                    f"sum_{lv}",
                    f"What is n + {lv}?",
                    gt,
                    opts,
                    letter,
                    requires_motion=lv > 1,
                    params={"offset": lv},
                )
            )
        return qs

    questions = types.SimpleNamespace(build=build_questions, LADDER="five")
    answers = types.SimpleNamespace(answer=lambda key, params, scene: scene["n"] + params["offset"])
    render_mod = types.SimpleNamespace(
        duration=lambda scene: 0.25,
        frame=lambda scene, t: Image.new("RGB", (16, 16), (10, 20, 30)),
    )
    return sim, questions, answers, render_mod


def test_hex_rgb():
    assert video5.hex_rgb("#ff8000") == (255, 128, 0)
    assert video5.hex_rgb("001122") == (0, 17, 34)


def test_generate_and_validate_roundtrip_handles_blank_lines(tmp_path):
    sim, questions, answers, render_mod = _dummy_modules()
    out_dir = tmp_path / "ds"
    video5.run_generate(
        "dummy",
        tmp_path,
        sim,
        questions,
        render_mod,
        ["--n", "3", "--seed", "10", "--output-dir", str(out_dir), "--no-render"],
    )
    ann_path = out_dir / "annotations.jsonl"
    # Trailing blank lines should be tolerated during validation
    ann_path.write_text(ann_path.read_text(encoding="utf8") + "\n\n", encoding="utf8")

    video5.run_validate(
        "dummy",
        tmp_path,
        sim,
        questions,
        answers,
        render_mod,
        ["--dataset-dir", str(out_dir), "--skip-video"],
    )
    report = (out_dir / "validation_report.txt").read_text(encoding="utf8")
    assert "RESULT: 3 samples, 15 questions, 0 mismatches" in report


def test_validate_records_exception_in_answers_and_writes_report(tmp_path):
    sim, questions, _, render_mod = _dummy_modules()
    out_dir = tmp_path / "ds"
    video5.run_generate(
        "dummy",
        tmp_path,
        sim,
        questions,
        render_mod,
        ["--n", "1", "--seed", "0", "--output-dir", str(out_dir), "--no-render"],
    )

    def broken_answer(key, params, scene):
        if key == "sum_2":
            raise RuntimeError("recompute exploded")
        return scene["n"] + params["offset"]

    bad_answers = types.SimpleNamespace(answer=broken_answer)
    with pytest.raises(SystemExit):
        video5.run_validate(
            "dummy",
            tmp_path,
            sim,
            questions,
            bad_answers,
            render_mod,
            ["--dataset-dir", str(out_dir), "--skip-video"],
        )
    report = (out_dir / "validation_report.txt").read_text(encoding="utf8")
    assert "recompute exploded" in report
    assert "RESULT: 1 samples, 5 questions, 1 mismatches" in report


def test_video_errors_checks_existence_and_nonempty_even_without_cv2(tmp_path):
    meta = {"fps": 24, "resolution": [1280, 720], "duration_s": 1.0}
    orig_import = builtins.__import__

    def block_cv2(name, *args, **kwargs):
        if name == "cv2":
            raise ImportError("no cv2")
        return orig_import(name, *args, **kwargs)

    builtins.__import__ = block_cv2
    try:
        missing = video5._video_errors(tmp_path / "missing.mp4", meta)
        assert any("missing video" in e for e in missing)

        empty_file = tmp_path / "empty.mp4"
        empty_file.write_bytes(b"")
        empty_errs = video5._video_errors(empty_file, meta)
        assert any("empty video" in e for e in empty_errs)
    finally:
        builtins.__import__ = orig_import


def test_encode_cleans_up_subprocess_and_partial_file_on_render_error(tmp_path):
    out_path = tmp_path / "videos" / "clip.mp4"

    class FakeProc:
        def __init__(self):
            self.stdin = io.BytesIO()
            self.terminated = False
            self.waited = False
            self._rc = None

        def poll(self):
            return self._rc

        def terminate(self):
            self.terminated = True
            self._rc = -15

        def wait(self):
            self.waited = True
            if self._rc is None:
                self._rc = 0
            return self._rc

    fake_proc = FakeProc()

    def fake_popen(cmd, stdin=None):
        out_path.write_bytes(b"partial-data")
        return fake_proc

    def failing_frame(scene, t):
        raise ValueError("bad frame")

    render_mod = types.SimpleNamespace(duration=lambda s: 0.25, frame=failing_frame)
    orig_popen = video5.subprocess.Popen
    video5.subprocess.Popen = fake_popen
    try:
        with pytest.raises(ValueError, match="bad frame"):
            video5.encode(render_mod, {}, out_path)
    finally:
        video5.subprocess.Popen = orig_popen

    assert fake_proc.stdin.closed
    assert fake_proc.terminated and fake_proc.waited
    assert not out_path.exists()
