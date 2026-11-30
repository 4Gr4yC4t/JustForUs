"""Tests for TS-10 — security monitoring and anomaly detection."""

import logging
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from monitoring import (
    Alert,
    AnomalyDetector,
    AnomalyThresholds,
    MetricsStore,
    Monitor,
    RequestRecord,
    new_request_id,
    summarize,
)


def make_record(
    request_id,
    *,
    status="completed",
    completed_at=100.0,
    user_id=1,
    chat_id=1,
    injection_outcome=None,
    input_tokens=0,
    output_tokens=0,
    actual_cost=0.0,
    estimated_cost=0.0,
):
    return RequestRecord(
        request_id=request_id,
        user_id=user_id,
        chat_id=chat_id,
        model="m",
        provider="p",
        started_at=completed_at - 1.0,
        completed_at=completed_at,
        status=status,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        actual_cost=actual_cost,
        estimated_cost=estimated_cost,
        injection_outcome=injection_outcome,
    )


class RequestIdTests(unittest.TestCase):
    def test_ids_are_unique(self):
        ids = {new_request_id() for _ in range(1000)}
        self.assertEqual(len(ids), 1000)


class MetricsStoreTests(unittest.TestCase):
    def test_retention_is_bounded(self):
        store = MetricsStore(max_events=2)
        store.add(make_record("1", completed_at=1.0))
        store.add(make_record("2", completed_at=2.0))
        store.add(make_record("3", completed_at=3.0))
        self.assertEqual(len(store), 2)
        self.assertEqual([r.request_id for r in store.recent()], ["2", "3"])

    def test_clear(self):
        store = MetricsStore()
        store.add(make_record("1"))
        store.clear()
        self.assertEqual(len(store), 0)


class SummarizeTests(unittest.TestCase):
    def test_aggregates_by_status_model_user_chat(self):
        records = [
            make_record("1", status="completed", user_id=1, chat_id=10,
                        input_tokens=10, output_tokens=5, actual_cost=0.1),
            make_record("2", status="rejected", user_id=1, chat_id=10),
            make_record("3", status="failed", user_id=2, chat_id=20,
                        input_tokens=20, output_tokens=10, actual_cost=0.2),
        ]
        summary = summarize(records)
        self.assertEqual(summary["totals"]["requests"], 3)
        self.assertEqual(summary["totals"]["input_tokens"], 30)
        self.assertEqual(summary["totals"]["output_tokens"], 15)
        self.assertAlmostEqual(summary["totals"]["actual_cost"], 0.3)
        self.assertEqual(summary["by_status"], {"completed": 1, "rejected": 1, "failed": 1})
        self.assertEqual(summary["by_model"]["m"]["requests"], 3)
        self.assertEqual(summary["by_user"][1]["requests"], 2)
        self.assertEqual(summary["by_chat"][10]["requests"], 2)


class AnomalyDetectorTests(unittest.TestCase):
    def make_detector(self, **thresholds):
        return AnomalyDetector(
            AnomalyThresholds(**thresholds),
            window_seconds=60.0,
            alert_cooldown_seconds=0.0,
            min_samples=3,
        )

    def records_at(self, *times):
        return [make_record(f"r{i}", completed_at=t) for i, t in enumerate(times)]

    def test_no_alerts_when_all_disabled(self):
        detector = self.make_detector()
        records = self.records_at(1.0, 2.0, 3.0)
        self.assertEqual(detector.check(records[-1], records), [])

    def test_request_rate_alert(self):
        detector = self.make_detector(max_requests_per_minute=1.0)
        records = self.records_at(*[100.0 + i for i in range(10)])
        alerts = detector.check(records[-1], records)
        self.assertEqual([a.name for a in alerts], ["high_request_rate"])

    def test_error_rate_alert(self):
        detector = self.make_detector(max_error_rate=0.5)
        records = [
            make_record(f"r{i}", status="failed" if i < 6 else "completed",
                        completed_at=100.0 + i)
            for i in range(10)
        ]
        alerts = detector.check(records[-1], records)
        self.assertEqual([a.name for a in alerts], ["high_error_rate"])

    def test_injection_rate_alert(self):
        detector = self.make_detector(max_injection_rate=0.5)
        records = [
            make_record(f"r{i}", injection_outcome="blocked" if i < 6 else "safe",
                        completed_at=100.0 + i)
            for i in range(10)
        ]
        alerts = detector.check(records[-1], records)
        self.assertEqual([a.name for a in alerts], ["high_injection_rate"])

    def test_cost_alert(self):
        detector = self.make_detector(max_cost_per_minute=1.0)
        records = [
            make_record(f"r{i}", actual_cost=0.5, completed_at=100.0 + i)
            for i in range(3)
        ]  # 1.5 total in the window -> > 1.0/min
        alerts = detector.check(records[-1], records)
        self.assertEqual([a.name for a in alerts], ["high_cost"])

    def test_alert_cooldown(self):
        detector = AnomalyDetector(
            AnomalyThresholds(max_requests_per_minute=1.0),
            window_seconds=60.0,
            alert_cooldown_seconds=60.0,
            min_samples=3,
        )
        records = self.records_at(*[100.0 + i for i in range(10)])
        first = detector.check(records[-1], records)
        second = detector.check(make_record("r10", completed_at=101.0), records + [make_record("r10", completed_at=101.0)])
        self.assertEqual(len(first), 1)
        self.assertEqual(second, [])


class MonitorTests(unittest.TestCase):
    def make_monitor(self, **kwargs):
        values = {"model": "test-model", "provider": "test", "max_events": 100}
        values.update(kwargs)
        return Monitor(**values)

    def test_records_and_summarizes(self):
        monitor = self.make_monitor()
        tracker = monitor.tracker(user_id=1, chat_id=2)
        tracker.finish(status="completed", input_tokens=10, output_tokens=5)
        self.assertEqual(monitor.summary()["totals"]["requests"], 1)

    def test_retention_bounded(self):
        monitor = self.make_monitor(max_events=2)
        for i in range(5):
            monitor.tracker(user_id=1, chat_id=1).finish(status="completed")
        self.assertEqual(len(monitor.recent()), 2)

    def test_structured_log_contains_no_content_or_credentials(self):
        monitor = self.make_monitor()
        with self.assertLogs("monitoring", level=logging.INFO) as captured:
            monitor.tracker(user_id=1, chat_id=2).finish(
                status="completed", reason="ok"
            )
        line = "\n".join(captured.output)
        self.assertIn("status=completed", line)
        self.assertIn("id=", line)
        # Metadata only: never message content or credentials.
        self.assertNotIn("sk-", line)
        self.assertNotIn("token=", line)

    def test_clear(self):
        monitor = self.make_monitor()
        monitor.tracker(user_id=1, chat_id=1).finish(status="completed")
        monitor.clear()
        self.assertEqual(monitor.summary()["totals"]["requests"], 0)


if __name__ == "__main__":
    unittest.main()
