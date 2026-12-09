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
from agent.harness.evaluation import Evaluation, assess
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
from agent.harness.registry import ToolRegistry
from agent.harness.research import ResearchPipeline, Source, StaticProvider
from agent.harness.specialists import SPECIALISTS, for_agent
from agent.harness.tasks import TaskManager, TaskRecord
from agent.harness.telemetry import Metrics, MetricsStore
from agent.harness.verify import (
    ValidationDecision,
    VerificationReport,
    check_code_symbols,
    quality_gate,
    verify_answer,
)

__all__ = [
    "AnswerPlan",
    "ChatEnhancer",
    "ContextBudget",
    "ContextBuilder",
    "ContextItem",
    "ContextPackage",
    "ContextPlan",
    "ContextPlanner",
    "Evaluation",
    "Harness",
    "HarnessConfig",
    "HarnessResult",
    "KnowledgeIndex",
    "MemoryStore",
    "Metrics",
    "MetricsStore",
    "Orchestrator",
    "Plan",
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
    "for_agent",
    "format_plan",
    "format_result",
    "index_summary",
    "plan_answer",
    "quality_gate",
    "verify_answer",
]
