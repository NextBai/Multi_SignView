"""Tests for tools/verify_features.py using synthetic feature trees."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "verify_features.py"
_SPEC = importlib.util.spec_from_file_location("verify_features", TOOL)
assert _SPEC is not None and _SPEC.loader is not None
vf = importlib.util.module_from_spec(_SPEC)
sys.modules["verify_features"] = vf
_SPEC.loader.exec_module(vf)


def make_features(root: Path) -> Path:
    features = root / "features"
    (features / "audio_features").mkdir(parents=True)
    (features / "mediapipe_features" / "again").mkdir(parents=True)
    return features


def test_pointer_is_detected(tmp_path: Path) -> None:
    features = make_features(tmp_path)
    pointer = features / "audio_features" / "again_max_fusion_24d.npy"
    pointer.write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:" + "0" * 64 + "\n"
        "size 224\n",
        encoding="utf-8",
    )

    result = vf.classify(pointer)
    assert result.kind == "pointer"
    assert result.note == "0" * 64


def test_real_tensor_reports_shape(tmp_path: Path) -> None:
    features = make_features(tmp_path)
    path = features / "audio_features" / "again_mean_fusion_24d.npy"
    np.save(path, np.zeros((5, 24), dtype=np.float32))

    result = vf.classify(path)
    assert result.kind == "tensor"
    assert result.shape == (5, 24)
    assert vf.check_dim_contract(path, result) is None


def test_dim_contract_flags_wrong_last_axis(tmp_path: Path) -> None:
    features = make_features(tmp_path)
    path = features / "audio_features" / "again_mean_fusion_24d.npy"
    np.save(path, np.zeros((5, 23), dtype=np.float32))

    issue = vf.check_dim_contract(path, vf.classify(path))
    assert issue is not None
    assert "last dim 24" in issue


def test_unreadable_file_does_not_raise(tmp_path: Path) -> None:
    features = make_features(tmp_path)
    path = features / "mediapipe_features" / "again" / "again_001.npy"
    path.write_bytes(b"not a numpy file")

    result = vf.classify(path)
    assert result.kind in {"unreadable", "pointer"}


def test_scan_counts_each_kind(tmp_path: Path) -> None:
    features = make_features(tmp_path)
    np.save(features / "mediapipe_features" / "again" / "again_001.npy", np.zeros((3, 24), dtype=np.float32))
    (features / "mediapipe_features" / "again" / "again_002.npy").write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:" + "1" * 64 + "\nsize 1\n",
        encoding="utf-8",
    )
    (features / "audio_features" / "again_max_fusion_24d.npy").write_bytes(b"garbage")

    totals, per_group, problems = vf.scan(features)
    assert totals["tensor"] == 1
    assert totals["pointer"] == 1
    assert totals["unreadable"] == 1
    assert per_group["mediapipe_features"]["tensor"] == 1
    assert not problems


def test_mapping_reports_missing_paths(tmp_path: Path) -> None:
    features = make_features(tmp_path)
    mapping = {
        "again": {
            "word": "again",
            "modalities": {
                "visual": {
                    "mediapipe_dir": "features/mediapipe_features/again",
                    "optical_flow_dir": "features/optical_flow_features/again",
                    "available": True,
                },
                "audio": {
                    "features_json": "features/audio_features/again_audio_features.json",
                    "fusion_variants": ["features/audio_features/again_max_fusion_24d.npy"],
                },
            },
        }
    }
    (features / "trimodal_mapping.json").write_text(json.dumps(mapping), encoding="utf-8")

    problems = vf.check_mapping(features)
    joined = " ".join(problems)
    assert "optical_flow_features/again" in joined
    assert "again_audio_features.json" in joined
    assert "again_max_fusion_24d.npy" in joined


def test_manifest_lists_only_tensors(tmp_path: Path) -> None:
    features = make_features(tmp_path)
    np.save(features / "mediapipe_features" / "again" / "again_001.npy", np.zeros((3, 24), dtype=np.float32))
    (features / "mediapipe_features" / "again" / "again_002.npy").write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:" + "2" * 64 + "\nsize 1\n",
        encoding="utf-8",
    )

    manifest = vf.write_manifest(features)
    lines = [line for line in manifest.read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
    assert len(lines) == 1
    assert lines[0].startswith("mediapipe_features/again/again_001.npy\t3x24\t")


def test_cli_returns_nonzero_when_problems_exist(tmp_path: Path) -> None:
    features = make_features(tmp_path)
    np.save(features / "audio_features" / "again_max_fusion_24d.npy", np.zeros((2, 23), dtype=np.float32))
    (features / "trimodal_mapping.json").write_text("{}", encoding="utf-8")

    assert vf.main(["--features", str(features), "--quiet"]) == 1


@pytest.mark.parametrize("relative", ["features/audio_features", "features/mediapipe_features"])
def test_groups_are_optional(tmp_path: Path, relative: str) -> None:
    features = tmp_path / "features"
    features.mkdir()
    (features / "trimodal_mapping.json").write_text("{}", encoding="utf-8")
    (tmp_path / relative).mkdir(parents=True)

    totals, _, _ = vf.scan(features)
    assert sum(totals.values()) == 0
