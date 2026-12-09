"""Server-side logical-key store for memt-v2 snapshots (YUZURI_MEMORY_STORE_ROOT).

Implements:
  - Strict logical-key resolution (no absolute paths, no .., no symlinks)
  - GET /v1/memory/manifest?key=<rel>
  - Verified read-only snapshot loading (HTTP 400 / 404 / 409)
  - Atomic multi-chapter POST /v1/memory/swap with full pre-verification and rollback on any error.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    import torch

from yuzuri.memt.format import (
    MemtError,
    assert_valid_chapter_id,
    assert_valid_project_id,
    assert_valid_staging_prefix,
    load_and_verify_memt_v2_snapshot,
    resolve_logical_key,
    verify_memt_v2_dir,
)


def default_store_root() -> Path:
    return Path(os.environ.get("YUZURI_MEMORY_STORE_ROOT", "/srv/memt_store"))


class MemtSnapshotStore:
    """Thread-safe logical-key store for memt-v2 snapshots on the inference server filesystem."""

    def __init__(self, root: Optional[str | Path] = None):
        self.root = Path(root) if root is not None else default_store_root()

    def ensure_root(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        return self.root.resolve()

    def resolve(self, rel_key: str) -> Path:
        self.ensure_root()
        return resolve_logical_key(self.root, rel_key)

    def get_manifest(self, rel_key: str) -> Dict[str, Any]:
        """Verify and return manifest.json for a logical key (HTTP 400 / 404 / 409)."""
        path = self.resolve(rel_key)
        manifest_path = path / "manifest.json"
        if not manifest_path.is_file():
            raise MemtError(404, "snapshot_not_found", f"Snapshot not found: {rel_key!r}")
        return verify_memt_v2_dir(path)

    def verify_for_mount(
        self,
        rel_key: str,
        *,
        expected_sha256: str,
        expected_arch_signature: Optional[str] = None,
        expected_adapter_sha256: Optional[str] = None,
    ) -> Tuple[Path, Dict[str, Any]]:
        """Validate path + manifest + .safetensors hashes before admitting a readonly mount request."""
        path = self.resolve(rel_key)
        manifest = verify_memt_v2_dir(
            path,
            expected_sha256=expected_sha256,
            expected_arch_signature=expected_arch_signature,
            expected_adapter_sha256=expected_adapter_sha256,
        )
        return path, manifest

    def load_for_mount(
        self,
        rel_key: str,
        *,
        expected_sha256: str,
        expected_arch_signature: Optional[str] = None,
        expected_adapter_sha256: Optional[str] = None,
        out_dtype: Any = None,
    ) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        path = self.resolve(rel_key)
        return load_and_verify_memt_v2_snapshot(
            path,
            expected_sha256=expected_sha256,
            expected_arch_signature=expected_arch_signature,
            expected_adapter_sha256=expected_adapter_sha256,
            out_dtype=out_dtype,
        )

    def atomic_swap(
        self,
        *,
        project_id: str,
        staging_prefix: str,
        chapters: List[str],
        expected_sha256: Dict[str, str],
        keep_backup: bool = False,
    ) -> Dict[str, Any]:
        """Verify all staged chapters, then atomically swap them into live positions on the same FS.

        If any verification fails -> HTTP 400 / 404 / 409 before touching any live file.
        If any rename fails mid-swap -> rolls back every swapped chapter to its pre-swap state.
        """
        assert_valid_project_id(project_id)
        assert_valid_staging_prefix(project_id, staging_prefix)
        if not isinstance(chapters, list) or not chapters:
            raise MemtError(400, "empty_chapters", "chapters must be a non-empty list.")
        if not isinstance(expected_sha256, dict):
            raise MemtError(400, "invalid_expected_sha256", "expected_sha256 must be a dict mapping chapter_id -> sha256.")

        seen: set[str] = set()
        for ch in chapters:
            assert_valid_chapter_id(ch)
            if ch in seen:
                raise MemtError(400, "duplicate_chapter", f"Duplicate chapter_id in swap list: {ch!r}")
            seen.add(ch)
            sha = expected_sha256.get(ch)
            if not isinstance(sha, str) or len(sha) != 64:
                raise MemtError(
                    400,
                    "missing_expected_sha256",
                    f"Missing or invalid 64-hex expected_sha256 for chapter {ch!r}.",
                )

        root = self.ensure_root()

        # Phase 1: Full fail-closed pre-verification of every staged chapter before mutating anything
        plan: List[Tuple[str, Path, Path]] = []
        for ch in chapters:
            src_key = f"{staging_prefix}/{ch}.memt"
            dst_key = f"{project_id}/{ch}.memt"
            src_path = resolve_logical_key(root, src_key)
            dst_path = resolve_logical_key(root, dst_key)
            if not src_path.is_dir():
                raise MemtError(404, "staging_snapshot_not_found", f"Staged snapshot missing: {src_key!r}")
            manifest = verify_memt_v2_dir(src_path, expected_sha256=expected_sha256[ch])
            if manifest.get("project_id") != project_id or manifest.get("chapter_id") != ch:
                raise MemtError(
                    409,
                    "manifest_identity_mismatch",
                    f"Staged manifest identity ({manifest.get('project_id')}/{manifest.get('chapter_id')}) "
                    f"does not match requested ({project_id}/{ch}).",
                )
            plan.append((ch, src_path, dst_path))

        # Phase 2: Same-FS atomic swap with full rollback ledger
        backup_rel = f"{project_id}/.backup_{int(time.time() * 1000)}_{os.getpid()}"
        backup_dir = root / backup_rel
        backup_dir.mkdir(parents=True, exist_ok=False)

        moved_live_to_backup: List[Tuple[Path, Path]] = []
        moved_stage_to_live: List[Tuple[Path, Path]] = []
        try:
            for ch, src_path, dst_path in plan:
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                if dst_path.exists():
                    bkp_path = backup_dir / f"{ch}.memt"
                    os.replace(dst_path, bkp_path)
                    moved_live_to_backup.append((dst_path, bkp_path))
                os.replace(src_path, dst_path)
                moved_stage_to_live.append((src_path, dst_path))
        except Exception as exc:
            # Roll back in reverse order
            for src_path, dst_path in reversed(moved_stage_to_live):
                if dst_path.exists():
                    os.replace(dst_path, src_path)
            for dst_path, bkp_path in reversed(moved_live_to_backup):
                if bkp_path.exists():
                    os.replace(bkp_path, dst_path)
            shutil.rmtree(backup_dir, ignore_errors=True)
            raise MemtError(500, "swap_rollback", f"Atomic swap failed and rolled back cleanly: {exc}") from exc

        # Clean up empty staging dir if all chapters moved out
        staging_dir = root / staging_prefix
        try:
            if staging_dir.is_dir() and not any(staging_dir.iterdir()):
                staging_dir.rmdir()
        except OSError:
            pass

        returned_backup: Optional[str] = None
        if keep_backup and moved_live_to_backup:
            returned_backup = backup_rel
        else:
            shutil.rmtree(backup_dir, ignore_errors=True)

        return {
            "status": "ok",
            "project_id": project_id,
            "swapped": [f"{project_id}/{ch}.memt" for ch in chapters],
            "backup_prefix": returned_backup,
        }
