"""Integrity check for the feature artefacts under ``features/``.

The repository mixes three kinds of ``.npy`` files:

* real NumPy arrays (``tensor``)
* Git LFS pointer files (``pointer``) - the repository has no tracked
  ``.gitattributes``, so these never get replaced with the actual arrays
* files NumPy cannot open at all (``unreadable``)

Only ``tensor`` entries are usable. This script reports the mix per feature
group, validates the ``_24d`` naming contract and the words referenced by
``trimodal_mapping.json``, and can emit a manifest of the real tensors so a
downstream consumer can verify it received the same bytes.

Usage::

    python tools/verify_features.py                     # summary + mapping check
    python tools/verify_features.py --write-manifest     # also write features/MANIFEST.sha256
    python tools/verify_features.py --fail-on-pointer    # exit 1 if any pointer is left
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FEATURES = "features"
POINTER_PREFIX = "version https://git-lfs.github.com/spec/"
DIM_SUFFIX = "_24d"
EXPECTED_LAST_DIM = 24
GROUPS = (
    "audio_features",
    "mediapipe_features",
    "optical_flow_features",
    "semantic_features",
    "text_embeddings",
)


@dataclass(frozen=True)
class Result:
    kind: str  # "tensor" | "pointer" | "unreadable"
    shape: tuple[int, ...] | None = None
    note: str = ""


def classify(path: Path) -> Result:
    """Classify one ``.npy`` file without loading its payload."""
    with path.open("rb") as handle:
        head = handle.read(256)
    if head.startswith(POINTER_PREFIX.encode()):
        note = ""
        for line in head.decode("utf-8", "replace").splitlines():
            if line.startswith("oid sha256:"):
                note = line.split(":", 1)[1].strip()
                break
        return Result("pointer", None, note)

    try:
        array = np.load(path, mmap_mode="r", allow_pickle=False)
    except Exception as exc:  # noqa: BLE001 - report, never crash the scan
        return Result("unreadable", None, " ".join(str(exc).split())[:120])
    return Result("tensor", tuple(array.shape))


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_npy(root: Path):
    yield from sorted(root.rglob("*.npy"))


def check_dim_contract(path: Path, result: Result) -> str | None:
    """`*_24d.npy` must end in 24 on the last axis."""
    if result.kind != "tensor" or not path.stem.endswith(DIM_SUFFIX):
        return None
    shape = result.shape or ()
    if not shape:
        return f"{path}: expected a 2-D array ending in {EXPECTED_LAST_DIM}, got a scalar"
    if shape[-1] != EXPECTED_LAST_DIM:
        return f"{path}: {DIM_SUFFIX} implies last dim {EXPECTED_LAST_DIM}, got shape {shape}"
    return None


def check_mapping(features: Path) -> list[str]:
    """Every word in the mapping must point at paths that exist on disk."""
    mapping_path = features / "trimodal_mapping.json"
    if not mapping_path.is_file():
        return [f"{mapping_path}: missing"]
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    if not isinstance(mapping, dict) or not mapping:
        return [f"{mapping_path}: expected a non-empty object"]

    root = features.parent
    problems: list[str] = []
    for word, entry in sorted(mapping.items()):
        if not isinstance(entry, dict):
            problems.append(f"{word}: entry is not an object")
            continue
        modalities = entry.get("modalities", {})
        visual = modalities.get("visual", {}) or {}
        audio = modalities.get("audio", {}) or {}

        for key in ("mediapipe_dir", "optical_flow_dir"):
            rel = visual.get(key)
            if rel and not (root / rel).is_dir():
                problems.append(f"{word}: {key} -> {rel} is not a directory")
        for key in ("features_json",):
            rel = audio.get(key)
            if rel and not (root / rel).is_file():
                problems.append(f"{word}: {key} -> {rel} is missing")
        for rel in audio.get("fusion_variants", []) or []:
            if not (root / rel).is_file():
                problems.append(f"{word}: fusion variant {rel} is missing")
    return problems


def scan(features: Path) -> tuple[Counter, dict[str, Counter], list[str]]:
    totals: Counter = Counter()
    per_group: dict[str, Counter] = {}
    problems: list[str] = []

    for group in GROUPS:
        group_dir = features / group
        if not group_dir.is_dir():
            continue
        counts: Counter = Counter()
        for path in iter_npy(group_dir):
            result = classify(path)
            counts[result.kind] += 1
            totals[result.kind] += 1
            issue = check_dim_contract(path, result)
            if issue:
                problems.append(issue)
        per_group[group] = counts
    return totals, per_group, problems


def write_manifest(features: Path) -> Path:
    out = features / "MANIFEST.sha256"
    lines = ["# path\tshape\tsha256"]
    for path in iter_npy(features):
        result = classify(path)
        if result.kind != "tensor":
            continue
        rel = path.relative_to(features).as_posix()
        shape = "x".join(str(dim) for dim in (result.shape or ()))
        lines.append(f"{rel}\t{shape}\t{sha256_of(path)}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", default=FEATURES, help="feature root (default: features)")
    parser.add_argument("--write-manifest", action="store_true", help="write features/MANIFEST.sha256")
    parser.add_argument("--fail-on-pointer", action="store_true", help="exit 1 if LFS pointers remain")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    features = Path(args.features)
    if not features.is_dir():
        print(f"error: {features} is not a directory", file=sys.stderr)
        return 2

    totals, per_group, problems = scan(features)
    if not args.quiet:
        total = sum(totals.values())
        print(f"feature root: {features.resolve()}")
        print(f"npy files: {total}  " + "  ".join(f"{k}={v}" for k, v in sorted(totals.items())))
        for group, counts in per_group.items():
            print(f"  {group}: " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))

    mapping_problems = check_mapping(features)
    all_problems = problems + mapping_problems
    if all_problems:
        print(f"\n{len(all_problems)} problem(s):")
        for line in all_problems[:40]:
            print(f"  - {line}")
        if len(all_problems) > 40:
            print(f"  ... and {len(all_problems) - 40} more")

    if args.write_manifest:
        manifest = write_manifest(features)
        print(f"manifest: {manifest} ({len(manifest.read_text(encoding='utf-8').splitlines()) - 1} tensors)")

    status = 0
    if all_problems:
        status = 1
    if args.fail_on_pointer and totals.get("pointer"):
        print(f"error: {totals['pointer']} Git LFS pointer file(s) are still unresolved", file=sys.stderr)
        status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
