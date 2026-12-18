"""Repository Understanding Agent for synthesizing structured codebase knowledge profiles."""

import hashlib
import logging
from datetime import UTC, datetime
from typing import Any

from backend.app.ingestion.models import CodeChunk, RepoMetadata
from backend.app.intelligence.cache import ProfileCache
from backend.app.intelligence.models import RepositoryKnowledgeProfile
from backend.app.intelligence.prompts import build_repository_understanding_prompt
from backend.app.llm.base import BaseLLMProvider
from backend.app.llm.models import LLMRequest

logger = logging.getLogger(__name__)


def compute_content_hash(
    file_paths: list[str] | None = None,
    readme_content: str | None = None,
    manifest_contents: dict[str, str] | None = None,
    commit_sha: str | None = None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint of repository artifacts.

    Used as the invalidation key for cached RepositoryKnowledgeProfile instances.
    """
    hasher = hashlib.sha256()

    if commit_sha:
        hasher.update(commit_sha.strip().encode("utf-8"))

    if file_paths:
        sorted_files = sorted(file_paths)
        hasher.update(",".join(sorted_files).encode("utf-8"))

    if readme_content:
        hasher.update(readme_content.strip().encode("utf-8"))

    if manifest_contents:
        for manifest_path in sorted(manifest_contents.keys()):
            hasher.update(manifest_path.encode("utf-8"))
            hasher.update(manifest_contents[manifest_path].strip().encode("utf-8"))

    return hasher.hexdigest()


class RepositoryUnderstandingAgent:
    """Agent that analyzes repository structure, manifests, README, and AST code chunks

    to synthesize a grounded RepositoryKnowledgeProfile using an injected LLM provider.
    """

    def __init__(
        self,
        llm_provider: BaseLLMProvider,
        cache: ProfileCache | None = None,
    ) -> None:
        self.llm_provider = llm_provider
        self.cache = cache or ProfileCache()

    async def analyze_repository(
        self,
        repo_id: str,
        metadata: RepoMetadata | dict[str, Any] | None = None,
        file_paths: list[str] | None = None,
        readme_content: str | None = None,
        manifest_contents: dict[str, str] | None = None,
        code_chunks: list[CodeChunk] | list[dict[str, Any]] | None = None,
        commit_sha: str | None = None,
        force_refresh: bool = False,
    ) -> RepositoryKnowledgeProfile:
        """Extract or retrieve a comprehensive RepositoryKnowledgeProfile.

        Checks disk cache first unless force_refresh is True. If cache miss,
        invokes the LLM provider with untrusted data boundaries, validates
        the schema, and persists the result to disk cache.
        """
        normalized_repo_id = repo_id.strip().lower()

        # Extract commit_sha from metadata if not explicitly provided
        effective_commit_sha = commit_sha
        if not effective_commit_sha and isinstance(metadata, RepoMetadata):
            effective_commit_sha = metadata.commit_sha
        elif not effective_commit_sha and isinstance(metadata, dict):
            effective_commit_sha = metadata.get("commit_sha")

        # Step 1: Compute deterministic content fingerprint
        content_hash = compute_content_hash(
            file_paths=file_paths,
            readme_content=readme_content,
            manifest_contents=manifest_contents,
            commit_sha=effective_commit_sha,
        )

        # Step 2: Cache check (unless force_refresh is requested)
        if not force_refresh:
            cached_profile = self.cache.get(normalized_repo_id, content_hash)
            if cached_profile is not None:
                return cached_profile

        # Step 3: Build prompts with untrusted data delimiters and prompt injection directives
        system_instruction, user_prompt = build_repository_understanding_prompt(
            repo_id=normalized_repo_id,
            metadata=metadata,
            file_paths=file_paths,
            readme_content=readme_content,
            manifest_contents=manifest_contents,
            code_chunks=code_chunks,
        )

        request = LLMRequest(
            prompt=user_prompt,
            system_instruction=system_instruction,
            temperature=0.1,  # Low temperature for factual architectural precision
        )

        # Step 4: Invoke LLM provider for structured JSON generation
        # NOTE: If this fails (e.g. auth, quota, network), it raises explicitly.
        # Zero silent fallback to mock.
        profile, _ = await self.llm_provider.generate_structured(
            request, RepositoryKnowledgeProfile
        )

        # Step 5: Enforce canonical identifiers and metadata invariants
        timestamp = datetime.now(UTC).isoformat()
        profile_dict = profile.model_dump()
        profile_dict["repo_id"] = normalized_repo_id
        profile_dict["content_hash"] = content_hash
        if not profile_dict.get("generated_at"):
            profile_dict["generated_at"] = timestamp

        # If repo had no README, record this in unknown_areas if not already present
        if not readme_content or not readme_content.strip():
            readme_note = "No README documentation provided in repository archive."
            if readme_note not in profile_dict["unknown_areas"]:
                profile_dict["unknown_areas"].append(readme_note)

        # If repo is minimal (<5 files), ensure verified_facts mentions minimal nature
        if file_paths and len(file_paths) < 5:
            minimal_note = f"Repository contains a minimal footprint ({len(file_paths)} files)."
            if minimal_note not in profile_dict["verified_facts"]:
                profile_dict["verified_facts"].append(minimal_note)

        # Step 6: Validate finalized profile model
        finalized_profile = RepositoryKnowledgeProfile.model_validate(profile_dict)

        # Step 7: Persist to cache and bind version metadata if commit SHA is known
        self.cache.set(finalized_profile)
        if effective_commit_sha:
            self.cache.bind_version(
                normalized_repo_id,
                content_hash,
                commit_sha=effective_commit_sha,
            )

        return finalized_profile
