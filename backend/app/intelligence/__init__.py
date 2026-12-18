"""Intelligence package for repository understanding, blueprint planning, and memory."""

from backend.app.intelligence.blueprint import (
    HYBRID_STAGE_ORDER,
    BlueprintConcept,
    InterviewBlueprint,
    InterviewBlueprintGenerator,
    InterviewStage,
    StageBlueprint,
)
from backend.app.intelligence.cache import ProfileCache
from backend.app.intelligence.coverage import (
    ConceptCoverageRecord,
    ConceptCoverageTracker,
    ConceptStatus,
    GroundingAssessment,
    UnderstandingStatus,
    is_substantive_answer,
)
from backend.app.intelligence.dependencies import (
    get_llm_provider,
    get_profile_cache,
    get_repository_understanding_agent,
)
from backend.app.intelligence.diversity import (
    DiversityAssessment,
    DiversityController,
    InvestigationAngle,
    compute_objective_similarity,
)
from backend.app.intelligence.memory import (
    ConversationMemoryController,
    ConversationMemoryState,
    FollowUpOpportunity,
    QuestionAlignment,
    RevisitRecord,
    TechnicalClaimRecord,
    TurnMemoryEntry,
    resolve_question_concept_alignment,
)
from backend.app.intelligence.models import (
    DataFlowSummary,
    DecisionSummary,
    ModuleSummary,
    RepositoryKnowledgeProfile,
)
from backend.app.intelligence.progression import (
    AdaptiveProgressionController,
    ProgressionDecision,
)
from backend.app.intelligence.prompts import (
    KNOWLEDGE_EXTRACTION_SYSTEM_PROMPT,
    UNTRUSTED_REPO_DATA_DIRECTIVE,
    build_repository_understanding_prompt,
)
from backend.app.intelligence.question_generator import (
    ConversationalQuestionGenerator,
    build_aligned_fallback_question,
    build_aligned_rubric,
    build_generation_context,
    validate_generated_question,
)
from backend.app.intelligence.question_models import (
    BoundedClaimItem,
    BoundedEvidenceItem,
    BoundedTurnSummary,
    FollowUpType,
    GeneratedQuestionPayload,
    GenerationMetrics,
    QuestionGenerationContext,
    QuestionValidationResult,
)
from backend.app.intelligence.question_prompts import (
    CONVERSATIONAL_INTERVIEWER_SYSTEM_PROMPT,
    UNTRUSTED_INTERVIEW_DATA_DIRECTIVE,
    format_generation_prompt,
)
from backend.app.intelligence.repository_understanding import (
    RepositoryUnderstandingAgent,
    compute_content_hash,
)

__all__ = [
    "AdaptiveProgressionController",
    "BlueprintConcept",
    "BoundedClaimItem",
    "BoundedEvidenceItem",
    "BoundedTurnSummary",
    "CONVERSATIONAL_INTERVIEWER_SYSTEM_PROMPT",
    "ConceptCoverageRecord",
    "ConceptCoverageTracker",
    "ConceptStatus",
    "ConversationalQuestionGenerator",
    "ConversationMemoryController",
    "ConversationMemoryState",
    "DataFlowSummary",
    "DecisionSummary",
    "DiversityAssessment",
    "DiversityController",
    "FollowUpOpportunity",
    "FollowUpType",
    "GeneratedQuestionPayload",
    "GenerationMetrics",
    "GroundingAssessment",
    "HYBRID_STAGE_ORDER",
    "InterviewBlueprint",
    "InterviewBlueprintGenerator",
    "InterviewStage",
    "InvestigationAngle",
    "KNOWLEDGE_EXTRACTION_SYSTEM_PROMPT",
    "ModuleSummary",
    "ProfileCache",
    "ProgressionDecision",
    "QuestionAlignment",
    "QuestionGenerationContext",
    "QuestionValidationResult",
    "RepositoryKnowledgeProfile",
    "RepositoryUnderstandingAgent",
    "RevisitRecord",
    "StageBlueprint",
    "TechnicalClaimRecord",
    "TurnMemoryEntry",
    "UNTRUSTED_INTERVIEW_DATA_DIRECTIVE",
    "UNTRUSTED_REPO_DATA_DIRECTIVE",
    "UnderstandingStatus",
    "build_aligned_fallback_question",
    "build_aligned_rubric",
    "build_generation_context",
    "build_repository_understanding_prompt",
    "compute_content_hash",
    "compute_objective_similarity",
    "format_generation_prompt",
    "get_llm_provider",
    "get_profile_cache",
    "get_repository_understanding_agent",
    "is_substantive_answer",
    "resolve_question_concept_alignment",
    "validate_generated_question",
]
