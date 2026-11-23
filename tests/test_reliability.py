import unittest

from agent.llm_client import (
    LLMConnectionError,
    LLMHTTPError,
    LLMTimeoutError,
)
from agent.reliability import (
    CancellationToken,
    CancelledError,
    Deadline,
    DeadlineExceeded,
    RetryPolicy,
    RetryingClient,
    retry_call,
)


class PolicyTests(unittest.TestCase):
    def test_defaults_never_retry(self):
        self.assertEqual(RetryPolicy().max_attempts, 1)

    def test_validation(self):
        for kwargs in (
            {"max_attempts": 0},
            {"max_attempts": True},
            {"base_delay": -1},
            {"max_delay": 1000},
            {"retry_status": {200}},
        ):
            with self.assertRaises(ValueError):
                RetryPolicy(**kwargs)

    def test_delay_doubles_then_caps(self):
        policy = RetryPolicy(base_delay=0.5, max_delay=1.5)

        self.assertEqual(
            [policy.delay(n) for n in (1, 2, 3, 4)], [0.5, 1.0, 1.5, 1.5]
        )


class RetryCallTests(unittest.TestCase):
    def test_connection_errors_are_retried_and_the_sleep_is_recorded(self):
        calls = []
        sleeps = []

        def operation():
            calls.append(1)
            if len(calls) < 3:
                raise LLMConnectionError("down")
            return "ok"

        result = retry_call(
            operation,
            RetryPolicy(max_attempts=3, base_delay=0.1),
            sleep=sleeps.append,
        )

        self.assertEqual(result, "ok")
        self.assertEqual(len(calls), 3)
        self.assertEqual(sleeps, [0.1, 0.2])

    def test_a_client_error_is_not_retried(self):
        calls = []

        def operation():
            calls.append(1)
            raise LLMHTTPError(400, "bad request")

        with self.assertRaises(LLMHTTPError):
            retry_call(operation, RetryPolicy(max_attempts=3), sleep=lambda _: None)

        self.assertEqual(len(calls), 1)

    def test_a_retryable_status_is_retried(self):
        attempts = []

        def operation():
            attempts.append(1)
            if len(attempts) == 1:
                raise LLMHTTPError(503, "busy")
            return 1

        self.assertEqual(
            retry_call(operation, RetryPolicy(max_attempts=2), sleep=lambda _: None),
            1,
        )
        self.assertEqual(len(attempts), 2)

    def test_timeouts_are_retried(self):
        attempts = []

        def operation():
            attempts.append(1)
            raise LLMTimeoutError("slow")

        with self.assertRaises(LLMTimeoutError):
            retry_call(operation, RetryPolicy(max_attempts=2), sleep=lambda _: None)

        self.assertEqual(len(attempts), 2)

    def test_a_cancelled_call_does_not_run(self):
        cancel = CancellationToken()
        cancel.cancel("user pressed stop")

        with self.assertRaises(CancelledError):
            retry_call(lambda: "never", RetryPolicy(), cancel=cancel)

    def test_an_expired_deadline_stops_before_the_first_attempt(self):
        import time

        deadline = Deadline(0.0001)
        time.sleep(0.01)
        calls = []

        def operation():
            calls.append(1)
            raise LLMConnectionError("down")

        with self.assertRaises(DeadlineExceeded):
            retry_call(
                operation,
                RetryPolicy(max_attempts=5, base_delay=0),
                deadline=deadline,
                sleep=lambda _: None,
            )
        # The budget was already gone, so the operation never ran at all.
        self.assertEqual(len(calls), 0)


class DeadlineTests(unittest.TestCase):
    def test_negative_budget_is_rejected(self):
        with self.assertRaises(ValueError):
            Deadline(0)

    def test_remaining_decreases_and_check_raises(self):
        deadline = Deadline(0.01)
        self.assertGreater(deadline.remaining(), 0)
        import time

        time.sleep(0.02)
        self.assertTrue(deadline.expired)
        with self.assertRaises(DeadlineExceeded):
            deadline.check()


class RetryingClientTests(unittest.TestCase):
    class Flaky:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise LLMConnectionError("down")
            return "reply"

        def count_tokens(self, text):
            return 7

    def test_chat_is_retried_and_other_methods_pass_through(self):
        inner = self.Flaky()
        client = RetryingClient(
            inner, RetryPolicy(max_attempts=2), sleep=lambda _: None
        )

        self.assertEqual(client.chat([{"role": "user", "content": "hi"}]), "reply")
        self.assertEqual(inner.calls, 2)
        self.assertEqual(client.count_tokens("x"), 7)


if __name__ == "__main__":
    unittest.main()
