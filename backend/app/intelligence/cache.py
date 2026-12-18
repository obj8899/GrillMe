"""File-based persistent caching for RepositoryKnowledgeProfile instances."""

import json
import logging
from pathlib import Path

from pydantic import ValidationError

from backend.app.core.config import settings
from backend.app.intelligence.models import RepositoryKnowledgeProfile

logger = logging.getLogger(__name__)


def _sanitize_repo_id(repo_id: str) -> str:
    """Convert 'owner/repo' into a safe filesystem string 'owner__repo'."""
    return repo_id.strip().lower().replace("/", "__").replace("\\", "__")


class ProfileCache:
    """Thread-safe disk cache for RepositoryKnowledgeProfile documents."""

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        self.cache_dir = Path(cache_dir or settings.knowledge_profile_cache_dir)
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            logger.warning("Could not create cache directory %s: %s", self.cache_dir, exc)

    def _get_cache_path(self, repo_id: str, content_hash: str) -> Path:
        """Derive safe file path for a repository knowledge profile."""
        safe_repo = _sanitize_repo_id(repo_id)
        short_hash = content_hash[:16]
        return self.cache_dir / f"{safe_repo}_{short_hash}.json"

    def _get_meta_path(self, repo_id: str, content_hash: str) -> Path:
        """Derive sidecar version-binding path for a cached profile."""
        safe_repo = _sanitize_repo_id(repo_id)
        short_hash = content_hash[:16]
        return self.cache_dir / f"{safe_repo}_{short_hash}.meta"

    def _read_version_meta(self, repo_id: str, content_hash: str) -> dict[str, str]:
        """Read sidecar version metadata if present and valid."""
        meta_path = self._get_meta_path(repo_id, content_hash)
        if not meta_path.is_file():
            return {}
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return {str(k): str(v) for k, v in raw.items() if v is not None}
        except Exception:
            pass
        return {}

    def bind_version(
        self,
        repo_id: str,
        content_hash: str,
        index_fingerprint: str | None = None,
        commit_sha: str | None = None,
    ) -> None:
        """Bind an indexed vector fingerprint and/or commit SHA to a cached profile hash."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        meta_path = self._get_meta_path(repo_id, content_hash)
        existing = self._read_version_meta(repo_id, content_hash)
        existing["repo_id"] = repo_id.strip().lower()
        existing["content_hash"] = content_hash
        if index_fingerprint:
            existing["index_fingerprint"] = index_fingerprint
        if commit_sha:
            existing["commit_sha"] = commit_sha

        temp_path = meta_path.with_suffix(".tmp")
        try:
            temp_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
            temp_path.replace(meta_path)
        except Exception as exc:
            logger.warning("Failed to write profile version metadata for '%s': %s", repo_id, exc)
            try:
                temp_path.unlink(missing_ok=True)
            except Exception:
                pass

    def get(self, repo_id: str, content_hash: str) -> RepositoryKnowledgeProfile | None:
        """Retrieve a cached profile if it exists and matches the content hash.

        Returns None if missing, unparseable, or corrupted.
        """
        path = self._get_cache_path(repo_id, content_hash)
        if not path.is_file():
            return None

        try:
            text = path.read_text(encoding="utf-8")
            data = json.loads(text)
            profile = RepositoryKnowledgeProfile.model_validate(data)
            logger.info(
                "Knowledge profile cache HIT for '%s' (hash: %s)",
                repo_id,
                content_hash[:8],
            )
            return profile
        except (json.JSONDecodeError, ValidationError) as exc:
            logger.warning(
                "Knowledge profile cache for '%s' is corrupted or invalid (%s). Evicting.",
                repo_id,
                exc,
            )
            try:
                path.unlink(missing_ok=True)
            except Exception:
                pass
            return None
        except Exception as exc:
            logger.warning("Failed to read knowledge profile cache for '%s': %s", repo_id, exc)
            return None

    def get_latest(self, repo_id: str) -> RepositoryKnowledgeProfile | None:
        """Retrieve the most recently cached valid profile for a repository by repo_id alone.

        Note: Does not verify indexed repository version compatibility. Interview creation
        must use get_verified() with indexed version metadata instead.
        """
        if not self.cache_dir.is_dir():
            return None

        safe_repo = _sanitize_repo_id(repo_id)
        candidates = sorted(
            self.cache_dir.glob(f"{safe_repo}_*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for path in candidates:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                profile = RepositoryKnowledgeProfile.model_validate(data)
                logger.info(
                    "Latest knowledge profile cache HIT for '%s' (path: %s)",
                    repo_id,
                    path.name,
                )
                return profile
            except (json.JSONDecodeError, ValidationError) as exc:
                logger.warning(
                    "Cached profile '%s' for '%s' is invalid (%s). Skipping.",
                    path.name,
                    repo_id,
                    exc,
                )
            except Exception as exc:
                logger.warning("Failed reading cached profile '%s': %s", path.name, exc)
        return None

    def get_verified(
        self,
        repo_id: str,
        expected_content_hash: str | None = None,
        expected_index_fingerprint: str | None = None,
        expected_commit_sha: str | None = None,
    ) -> RepositoryKnowledgeProfile | None:
        """Retrieve a cached profile ONLY if version metadata matches the indexed repository.

        Repository identifiers alone never establish compatibility: at least one
        verifiable version token (content_hash, index_fingerprint, or commit_sha) must
        match without any conflicting version mismatch.
        """
        if not self.cache_dir.is_dir():
            return None

        if expected_content_hash:
            profile = self.get(repo_id, expected_content_hash)
            if profile is None:
                logger.warning(
                    "Profile version mismatch for '%s': no profile matches content_hash=%s.",
                    repo_id,
                    expected_content_hash[:8],
                )
                return None

            meta = self._read_version_meta(repo_id, profile.content_hash)
            bound_fp = meta.get("index_fingerprint")
            if expected_index_fingerprint and bound_fp and bound_fp != expected_index_fingerprint:
                logger.warning(
                    "Profile index_fingerprint mismatch for '%s' (cached=%s, indexed=%s).",
                    repo_id,
                    bound_fp[:8],
                    expected_index_fingerprint[:8],
                )
                return None

            bound_sha = meta.get("commit_sha")
            if expected_commit_sha and bound_sha and bound_sha != expected_commit_sha:
                logger.warning(
                    "Profile commit_sha mismatch for '%s' (cached=%s, indexed=%s).",
                    repo_id,
                    bound_sha[:8],
                    expected_commit_sha[:8],
                )
                return None

            return profile

        if not expected_index_fingerprint and not expected_commit_sha:
            logger.info(
                "No repository version metadata available for '%s'; "
                "refusing repo_id-only cache match.",
                repo_id,
            )
            return None

        safe_repo = _sanitize_repo_id(repo_id)
        candidates = sorted(
            self.cache_dir.glob(f"{safe_repo}_*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for path in candidates:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                profile = RepositoryKnowledgeProfile.model_validate(data)
            except (json.JSONDecodeError, ValidationError, OSError):
                continue

            meta = self._read_version_meta(repo_id, profile.content_hash)
            bound_fp = meta.get("index_fingerprint")
            bound_sha = meta.get("commit_sha")

            if expected_index_fingerprint:
                if bound_fp == expected_index_fingerprint:
                    if expected_commit_sha and bound_sha and bound_sha != expected_commit_sha:
                        continue
                    return profile
                if bound_fp and bound_fp != expected_index_fingerprint:
                    continue

            if expected_commit_sha and bound_sha == expected_commit_sha and not bound_fp:
                return profile

        logger.warning(
            "No cached profile verified against indexed version for '%s' "
            "(fingerprint=%s, commit=%s).",
            repo_id,
            expected_index_fingerprint[:8] if expected_index_fingerprint else "none",
            expected_commit_sha[:8] if expected_commit_sha else "none",
        )
        return None

    def set(self, profile: RepositoryKnowledgeProfile) -> None:
        """Persist a knowledge profile atomically to disk."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._get_cache_path(profile.repo_id, profile.content_hash)
        temp_path = path.with_suffix(".tmp")

        try:
            json_text = profile.model_dump_json(indent=2)
            temp_path.write_text(json_text, encoding="utf-8")
            temp_path.replace(path)
            logger.info(
                "Persisted knowledge profile for '%s' to cache (path: %s)",
                profile.repo_id,
                path.name,
            )
        except Exception as exc:
            logger.warning(
                "Failed to write knowledge profile cache for '%s': %s",
                profile.repo_id,
                exc,
            )
            try:
                temp_path.unlink(missing_ok=True)
            except Exception:
                pass

    def invalidate(self, repo_id: str) -> int:
        """Evict all cached profiles and version metadata for a specific repository.

        Returns number of files deleted.
        """
        safe_repo = _sanitize_repo_id(repo_id)
        deleted_count = 0
        if not self.cache_dir.is_dir():
            return 0

        for pattern in (f"{safe_repo}_*.json", f"{safe_repo}_*.meta"):
            for path in self.cache_dir.glob(pattern):
                try:
                    path.unlink(missing_ok=True)
                    deleted_count += 1
                except Exception as exc:
                    logger.warning("Failed to delete cache file %s: %s", path, exc)

        return deleted_count

    def clear(self) -> int:
        """Clear all cached profiles and version metadata across all repositories."""
        deleted_count = 0
        if not self.cache_dir.is_dir():
            return 0

        for pattern in ("*.json", "*.meta"):
            for path in self.cache_dir.glob(pattern):
                try:
                    path.unlink(missing_ok=True)
                    deleted_count += 1
                except Exception as exc:
                    logger.warning("Failed to delete cache file %s: %s", path, exc)

        return deleted_count
