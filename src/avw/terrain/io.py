"""Deterministic NPZ serialization and SHA-256 integrity enforcement.

Standard `numpy.savez_compressed` embeds the current wall-clock timestamp inside
the ZIP header, causing the SHA-256 hash to change on every build. `save_deterministic_npz`
writes sorted entries with a fixed ZIP timestamp so identical inputs produce
byte-identical files.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_FIXED_ZIP_TIME = (1980, 1, 1, 0, 0, 0)


class TerrainIntegrityError(RuntimeError):
    """Raised when terrain_v1.npz is missing or its SHA-256 does not match site.yml."""


def sha256_file(path: str | Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_deterministic_npz(path: str | Path, arrays: dict[str, np.ndarray]) -> str:
    """Write arrays to a byte-deterministic compressed NPZ and return its SHA-256."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(out, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for key in sorted(arrays.keys()):
            buf = io.BytesIO()
            np.save(buf, np.ascontiguousarray(arrays[key]), allow_pickle=False)
            zinfo = zipfile.ZipInfo(filename=f"{key}.npy", date_time=_FIXED_ZIP_TIME)
            zinfo.compress_type = zipfile.ZIP_DEFLATED
            zinfo.external_attr = 0o644 << 16
            zf.writestr(zinfo, buf.getvalue())

    return sha256_file(out)


def load_verified_terrain(site_config_path: str | Path = "config/site.yml") -> dict[str, np.ndarray]:
    """Load terrain NPZ ONLY if its SHA-256 matches config/site.yml.

    Refuses to run when the terrain hash is unapproved or mismatched.
    """
    cfg: dict[str, Any] = yaml.safe_load(Path(site_config_path).read_text(encoding="utf-8"))
    tcfg = cfg["terrain"]
    expected = str(tcfg.get("sha256", "")).strip().lower()
    npz_path = Path(tcfg["npz_path"])

    if not expected or expected == "pending_approval":
        raise TerrainIntegrityError(
            f"Terrain is not yet approved in {site_config_path} (terrain.sha256={expected!r}). "
            "Approve Phase 1 previews and store the frozen SHA-256 before running downstream phases."
        )
    if not npz_path.exists():
        raise TerrainIntegrityError(f"Terrain file not found: {npz_path}")

    actual = sha256_file(npz_path)
    if actual != expected:
        raise TerrainIntegrityError(
            f"Terrain SHA-256 mismatch for {npz_path}: expected {expected}, got {actual}. "
            "Refusing to run on unverified terrain."
        )

    with np.load(npz_path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}
