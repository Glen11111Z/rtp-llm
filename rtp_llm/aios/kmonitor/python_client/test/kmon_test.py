import os
import threading
import unittest
from unittest import mock

from rtp_llm.aios.kmonitor.python_client.kmonitor.kmonitor import KMonitor, MetricTypes
from rtp_llm.aios.kmonitor.python_client.kmonitor.metrics.metric_factory import (
    MetricFactory,
)
from rtp_llm.aios.kmonitor.python_client.kmonitor.report_worker import (
    ReportWorker,
    report_worker,
)
from rtp_llm.aios.kmonitor.python_client.kmonitor.utils.hippo_helper import HippoHelper


class KmonTest(unittest.TestCase):
    def setUp(self) -> None:
        pass

    def tearDown(self):
        pass

    def test_hippo_tags_include_cluster_from_env(self) -> None:
        with mock.patch.dict(
            os.environ, {"SHENNONG_TAG_CLUSTER": "ASI_SH_HHPAI_EA120_02"}, clear=True
        ), mock.patch.object(HippoHelper, "is_hippo_env", return_value=True):
            tags = HippoHelper.get_hippo_tags()
        self.assertEqual(tags["cluster"], "ASI_SH_HHPAI_EA120_02")

        with mock.patch.dict(
            os.environ, {"HIPPO_CLUSTER": "zjk_cluster"}, clear=True
        ):
            self.assertEqual(HippoHelper.get_cluster(), "zjk_cluster")

    def test_injected_report_worker_and_before_report_callbacks(self) -> None:
        sentinel = lambda: {"global": "kept"}  # noqa: E731
        orig_before_report = report_worker.before_report
        report_worker.before_report = sentinel
        try:
            with mock.patch.object(
                HippoHelper, "is_hippo_env", return_value=False
            ), mock.patch.object(ReportWorker, "start"):
                isolated = ReportWorker(lifecycle_name="test-isolated-worker")
            isolated.flume = mock.Mock()
            isolated.before_report = lambda: {"a": "1"}
            isolated.register_before_report(lambda: {"b": "2"})

            kmon = KMonitor({"tag_x": "xx"}, worker=isolated)
            self.assertIs(kmon.report_worker, isolated)
            self.assertIs(report_worker.before_report, sentinel)

            metric = kmon.register_gauge_metric("isolated_metric")
            metric.report(3.0)
            isolated.do_report()

            isolated.flume.send_batch.assert_called_once()
            sent_events = isolated.flume.send_batch.call_args.args[0]
            self.assertEqual(len(sent_events), 1)
            body = sent_events[0].body.decode("utf-8")
            self.assertIn("a=1", body)
            self.assertIn("b=2", body)
            self.assertIn("tag_x=xx", body)

            isolated.register_before_report(lambda: None)
            metric.report(4.0)
            isolated.do_report()
            self.assertEqual(isolated.flume.send_batch.call_count, 1)
        finally:
            report_worker.before_report = orig_before_report

    def test_new_allocated_report_worker_without_init_supports_do_report_and_callbacks(
        self,
    ) -> None:
        worker = ReportWorker.__new__(ReportWorker)
        worker._runtime_tag_keys = set()
        worker._runtime_tags = {}
        worker.metrics = {}
        worker.metric_lock = threading.Lock()
        worker.report_lock = threading.Lock()
        worker.before_report = lambda: {"is_serving": "true"}
        worker.flume = mock.Mock()

        metric = MetricFactory.create_metric(
            MetricTypes.GAUGE_METRIC, "bare_worker_metric", {}
        )
        worker.register_metric(metric)
        metric.report(1.0)
        worker.do_report()

        worker.flume.send_batch.assert_called_once()
        first_body = worker.flume.send_batch.call_args.args[0][0].body.decode("utf-8")
        self.assertIn("is_serving=true", first_body)

        worker.register_before_report(lambda: {"extra": "ok"})
        metric.report(2.0)
        worker.do_report()
        self.assertEqual(worker.flume.send_batch.call_count, 2)
        second_body = worker.flume.send_batch.call_args.args[0][0].body.decode("utf-8")
        self.assertIn("is_serving=true", second_body)
        self.assertIn("extra=ok", second_body)

        self.assertIsNone(ReportWorker._before_report_callbacks)
        bare = ReportWorker.__new__(ReportWorker)
        bare._runtime_tag_keys = set()
        bare._runtime_tags = {}
        bare.metrics = {}
        bare.metric_lock = threading.Lock()
        bare.report_lock = threading.Lock()
        bare.flume = mock.Mock()
        bare_metric = MetricFactory.create_metric(
            MetricTypes.GAUGE_METRIC, "bare_worker_no_before_report", {}
        )
        bare.register_metric(bare_metric)
        bare_metric.report(3.0)
        bare.do_report()
        bare.flume.send_batch.assert_called_once()
        bare_body = bare.flume.send_batch.call_args.args[0][0].body.decode("utf-8")
        self.assertNotIn("is_serving=true", bare_body)
        self.assertNotIn("extra=ok", bare_body)

    def test_qps_metric(self) -> None:
        metric = MetricFactory.create_metric(MetricTypes.ACC_METRIC, "test", {})
        metric.report(1, {"key": "v1"})
        metric.report(1, {"key": "v2"})
        metric.report(1, {"key": "v1"})
        metric.report(2, {"key": "v2"})
        points = metric.fetch_reported_data()
        self.assertEqual(len(points), 3)
        self.assertDictEqual(points[0].tags, {})
        self.assertDictEqual(points[1].tags, {"key": "v1"})
        self.assertDictEqual(points[2].tags, {"key": "v2"})
        self.assertAlmostEqual(points[1].value * 1.5, points[2].value)
        report_worker.stop()

    def test_report(self) -> None:
        kmon = KMonitor({"tag_a": "aa"})
        metric_name = "test_metric"
        kmon.register_metric(MetricTypes.GAUGE_METRIC, metric_name)
        kmon.report_metric(metric_name, 2.5)
        kmon.report_metric(metric_name, 3.6)
        kmon.report_metric(metric_name, 4.7)
        kmon.report_metric(metric_name, 5.8)
        self.assertFalse(report_worker.started)
        events = report_worker.get_report_events()
        self.assertEqual(4, len(events))
        for i in range(0, 4):
            print(events[i])
            tokens = events[i].body.decode("utf-8").split(" ")
            self.assertEqual(tokens[0], metric_name)
            self.assertAlmostEqual(float(tokens[2]), 2.5 + 1.1 * i)
            self.assertEqual(tokens[3], "tag_a=aa")


unittest.main()
