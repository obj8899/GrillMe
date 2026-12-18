"""Data models for repository knowledge profiles and structural understanding."""

from pydantic import BaseModel, Field


class ModuleSummary(BaseModel):
    """Summary of an individual module or major source file."""

    file_path: str = Field(..., description="Relative file path within repository")
    purpose: str = Field(..., description="Primary responsibility and purpose of this module")
    key_symbols: list[str] = Field(
        default_factory=list,
        description="Key classes, functions, or exports defined in this module",
    )
    dependencies: list[str] = Field(
        default_factory=list,
        description="Key internal modules or external packages imported/used",
    )


class DataFlowSummary(BaseModel):
    """Description of an end-to-end data pipeline or workflow across modules."""

    flow_name: str = Field(..., description="Concise name for the workflow or pipeline")
    description: str = Field(
        ..., description="Explanation of how data transitions through the system"
    )
    entry_point: str = Field(
        ..., description="Initial trigger, endpoint, or entry function initiating the flow"
    )
    stages: list[str] = Field(
        default_factory=list,
        description="Ordered sequence of stages or components involved in the flow",
    )


class DecisionSummary(BaseModel):
    """Significant architectural, design, or engineering choice and its trade-offs."""

    decision: str = Field(..., description="The concrete engineering or architectural decision")
    rationale: str = Field(..., description="Why this choice was selected")
    trade_offs: list[str] = Field(
        default_factory=list,
        description="Known drawbacks, constraints, or alternatives rejected",
    )


class RepositoryKnowledgeProfile(BaseModel):
    """Comprehensive, evidence-grounded structural knowledge profile of a repository.

    Synthesizes project mission, architecture, components, data flows, decisions,
    and ground-truth citations to anchor Phase 7 technical interviews.
    """

    repo_id: str = Field(..., description="Normalized repository identifier, e.g. 'owner/repo'")
    project_name: str = Field(..., description="Human-readable project title")
    purpose: str = Field(..., description="High-level project mission and what it accomplishes")
    problem_statement: str = Field(
        ..., description="Specific problem or use case this project addresses"
    )
    core_functionality: list[str] = Field(
        default_factory=list,
        description="Primary features and technical capabilities offered",
    )
    target_audience: str = Field(
        default="Developers",
        description="Target users or consumers (e.g. developers, end-users, DevOps)",
    )
    tech_stack: list[str] = Field(
        default_factory=list,
        description="Core languages, frameworks, storage, and critical libraries",
    )
    system_architecture: str = Field(
        ..., description="Architectural pattern and component organization description"
    )
    key_modules: list[ModuleSummary] = Field(
        default_factory=list,
        description="Essential modules, their responsibilities, and key symbols",
    )
    data_flows: list[DataFlowSummary] = Field(
        default_factory=list,
        description="Primary end-to-end data pipelines and execution flows",
    )
    engineering_decisions: list[DecisionSummary] = Field(
        default_factory=list,
        description="Key engineering trade-offs, architecture choices, and rationale",
    )
    known_limitations: list[str] = Field(
        default_factory=list,
        description="Current technical limitations, missing features, or stubbed areas",
    )
    evidence_references: list[str] = Field(
        default_factory=list,
        description="Verifiable source file citations and symbols backing this profile",
    )
    generated_at: str = Field(..., description="ISO 8601 UTC timestamp of profile generation")
    content_hash: str = Field(
        ..., description="Deterministic SHA-256 hash of analyzed repository artifacts"
    )
    confidence_score: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Confidence score in the completeness of the extracted profile",
    )
    verified_facts: list[str] = Field(
        default_factory=list,
        description="Statements directly proven by code, README, or manifest evidence",
    )
    inferences: list[str] = Field(
        default_factory=list,
        description="Deductions made from architecture patterns and dependency structure",
    )
    unknown_areas: list[str] = Field(
        default_factory=list,
        description="Aspects unclear or indeterminable from the available repository files",
    )
