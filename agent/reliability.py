"""Retries, deadlines and cancellation for calls that cross a process boundary.

`LocalLLMClient` deliberately never retried: a retried completion can double a
bill or replay a turn the user already saw. That is the right default for a
request, and the wrong one for a flaky local server, so retrying is a policy a
caller opts into and a deadline a caller owns.

Three pieces, all dependency-free and injectable for tests:

- ``RetryPolicy`` — how many attempts, how long to wait, which HTTP statuses are
  worth another try. Connection errors, timeouts, 429 and 5xx retry; every other
  4xx does not, because the request itself was wrong.
- ``Deadline`` — a wall-clock budget for a whole operation, not one request.
- ``CancellationToken`` — check between steps so a caller can stop a run that is
  in progress, which the stream abort rollback alone could not do.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, TypeVar

from agent.llm_client import (
    LLMConnectionError,
    LLMHTTPError,
    LLMTimeoutError,
)

T = TypeVar("T")

# Statuses where the same request has a plausible chance of succeeding later.
# 400/401/404 are the request's fault, so retrying only wastes the budget.
RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


class CancelledError(RuntimeError):
    """The caller cancelled the work."""


class DeadlineExceeded(TimeoutError):
    """The overall budget for an operation elapsed."""


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 1
    base_delay: float = 0.5
    max_delay: float = 4.0
    retry_status: frozenset[int] = RETRYABLE_STATUS

    def __post_init__(self) -> None:
        if isinstance(self.max_attempts, bool) or not isinstance(
            self.max_attempts, int
        ):
            raise ValueError("max_attempts must be an integer")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if not 0 <= self.base_delay <= 60:
            raise ValueError("base_delay must be between 0 and 60 seconds")
        if not 0 <= self.max_delay <= 300:
            raise ValueError("max_delay must be between 0 and 300 seconds")
        if not isinstance(self.retry_status, frozenset) or not all(
            isinstance(status, int) and 100 <= status <= 599
            for status in self.retry_status
        ):
            raise ValueError("retry_status must be a set of HTTP status codes")

    def delay(self, attempt: int) -> float:
        """Exponential backoff for the attempt that just failed (1-based)."""
        return min(self.base_delay * (2 ** (attempt - 1)), self.max_delay)


def is_retryable(exc: BaseException, policy: RetryPolicy) -> bool:
    if isinstance(exc, (CancelledError, DeadlineExceeded)):
        return False
    if isinstance(exc, (LLMConnectionError, LLMTimeoutError)):
        return True
    if isinstance(exc, LLMHTTPError):
        return exc.status_code in policy.retry_status
    return False


def retry_call(
    operation: Callable[[], T],
    policy: RetryPolicy,
    *,
    sleep: Callable[[float], None] = time.sleep,
    on_retry: Callable[[int, BaseException, float], None] | None = None,
    deadline: "Deadline | None" = None,
    cancel: "CancellationToken | None" = None,
) -> T:
    """Run ``operation``, retrying only failures the policy calls retryable."""
    attempt = 0
    while True:
        if cancel is not None:
            cancel.check()
        if deadline is not None:
            deadline.check()
        attempt += 1
        try:
            return operation()
        except Exception as exc:
            if attempt >= policy.max_attempts or not is_retryable(exc, policy):
                raise
            delay = policy.delay(attempt)
            if deadline is not None:
                remaining = deadline.remaining()
                if remaining is not None:
                    if remaining <= 0:
                        raise DeadlineExceeded(
                            f"deadline of {deadline.seconds:g}s elapsed"
                        ) from exc
                    delay = min(delay, remaining)
            if on_retry is not None:
                on_retry(attempt, exc, delay)
            sleep(delay)


@dataclass
class Deadline:
    """A wall-clock budget shared by every call in one operation."""

    seconds: float
    _started: float | None = None

    def __post_init__(self) -> None:
        if self.seconds <= 0:
            raise ValueError("seconds must be positive")
        # The budget starts when the object is created, not at the first call:
        # work done before the first retry must still count against it.
        if self._started is None:
            self._started = time.monotonic()

    def _elapsed(self) -> float:
        assert self._started is not None
        return time.monotonic() - self._started

    def remaining(self) -> float | None:
        return max(0.0, self.seconds - self._elapsed())

    @property
    def expired(self) -> bool:
        return self.remaining() == 0.0

    def check(self) -> None:
        if self.expired:
            raise DeadlineExceeded(f"deadline of {self.seconds:g}s elapsed")


class RetryingClient:
    """A client wrapper that applies a retry policy and a shared deadline.

    The plain client still never retries: a caller opts in here, so an eval run
    measures the model while a long job can survive a server restart. Streaming
    is not retried once tokens have arrived — re-issuing would duplicate output
    the user already saw — so only the initial connection benefits.
    """

    def __init__(
        self,
        client,
        policy: RetryPolicy | None = None,
        *,
        deadline: "Deadline | None" = None,
        cancel: "CancellationToken | None" = None,
        on_retry: Callable[[int, BaseException, float], None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client = client
        self.policy = policy or RetryPolicy(max_attempts=2)
        self.deadline = deadline
        self.cancel = cancel
        self.on_retry = on_retry
        self._sleep = sleep

    def chat(self, messages, **kwargs):
        return retry_call(
            lambda: self._client.chat(messages, **kwargs),
            self.policy,
            deadline=self.deadline,
            cancel=self.cancel,
            on_retry=self.on_retry,
            sleep=self._sleep,
        )

    def chat_stream(self, *args, **kwargs):
        if self.cancel is not None:
            self.cancel.check()
        return self._client.chat_stream(*args, **kwargs)

    def __getattr__(self, name):
        # Tokenizers, model discovery and anything else pass straight through.
        return getattr(self._client, name)


class CancellationToken:
    """A flag one thread sets and a running loop polls between steps.

    Polling, not killing: the loop always finishes the call it is in, so a
    cancelled turn still rolls back cleanly instead of leaving a half-written
    transcript.
    """

    def __init__(self) -> None:
        self._cancelled = False
        self.reason = ""

    def cancel(self, reason: str = "cancelled by caller") -> None:
        self._cancelled = True
        self.reason = reason

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def check(self) -> None:
        if self._cancelled:
            raise CancelledError(self.reason or "cancelled")
