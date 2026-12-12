"""A modular, self-correcting harness for one small local model."""

from agent.harness.answers import AnswerPlan, ChatEnhancer, answer_issues, plan_answer
from agent.harness.context import (
    ContextBudget,
    ContextBuilder,
    ContextItem,
    ContextPackage,
    ContextPlan,
    ContextPlanner,
)
from agent.harness.calls import CallLog, ModelCall
from agent.harness.claims import Diagnostic
from agent.harness.evaluation import Evaluation, assess
from agent.harness.evidence import EvidenceEntry, EvidenceRegistry
from agent.harness.findings import Finding, FindingStore
from agent.harness.harness import (
    STAGES,
    Harness,
    HarnessConfig,
    HarnessResult,
    StepOutcome,
    format_result,
    index_summary,
)
from agent.harness.knowledge import KnowledgeIndex
from agent.harness.memory import MemoryStore
from agent.harness.orchestrator import Orchestrator, Plan, classify, format_plan
from agent.harness.protocol import parse_protocol, strip_protocol_leak
from agent.harness.registry import ToolRegistry
from agent.harness.requirements import (
    Requirement,
    RequirementResult,
    derive_requirements,
    evaluate_requirements,
)
from agent.harness.research import ResearchPipeline, Source, StaticProvider
from agent.harness.specialists import SPECIALISTS, for_agent
from agent.harness.tasks import TaskManager, TaskRecord
from agent.harness.telemetry import Metrics, MetricsStore
from agent.harness.verify import (
    ValidationDecision,
    VerificationReport,
    check_code_symbols,
    final_report,
    quality_gate,
    verify_answer,
)

__all__ = [
    "AnswerPlan",
    "CallLog",
    "ChatEnhancer",
    "ContextBudget",
    "ContextBuilder",
    "ContextItem",
    "ContextPackage",
    "ContextPlan",
    "ContextPlanner",
    "Diagnostic",
    "Evaluation",
    "EvidenceEntry",
    "EvidenceRegistry",
    "Finding",
    "FindingStore",
    "Harness",
    "HarnessConfig",
    "HarnessResult",
    "KnowledgeIndex",
    "MemoryStore",
    "Metrics",
    "ModelCall",
    "MetricsStore",
    "Orchestrator",
    "Plan",
    "Requirement",
    "RequirementResult",
    "ResearchPipeline",
    "SPECIALISTS",
    "Source",
    "STAGES",
    "StaticProvider",
    "StepOutcome",
    "TaskManager",
    "TaskRecord",
    "ToolRegistry",
    "ValidationDecision",
    "VerificationReport",
    "answer_issues",
    "assess",
    "check_code_symbols",
    "classify",
    "derive_requirements",
    "evaluate_requirements",
    "final_report",
    "for_agent",
    "format_plan",
    "format_result",
    "index_summary",
    "parse_protocol",
    "plan_answer",
    "quality_gate",
    "strip_protocol_leak",
    "verify_answer",
]
