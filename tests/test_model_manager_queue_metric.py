"""The engine queue that scale-out reads from /metrics."""

import unittest

import model_manager as mm


class EngineWaitingCountTests(unittest.TestCase):
    def test_vllm_omni_stages_are_summed(self):
        text = (
            "# HELP vllm:num_requests_waiting Number of requests waiting.\n"
            "# TYPE vllm:num_requests_waiting gauge\n"
            'vllm:num_requests_waiting{engine="0",stage="thinker"} 2.0\n'
            'vllm:num_requests_waiting{engine="1",stage="talker"} 3.0\n'
        )
        self.assertEqual(5, mm._engine_waiting_count(text, "vllm"))

    def test_a_longer_name_is_another_metric(self):
        text = (
            'vllm:num_requests_waiting_by_reason{reason="capacity"} 7.0\n'
            'vllm:num_requests_waiting{engine="0"} 1.0\n'
        )
        self.assertEqual(1, mm._engine_waiting_count(text, "vllm"))

    def test_unparsable_series_are_skipped(self):
        text = (
            'vllm:num_requests_waiting{engine="0"} NaN\n'
            'vllm:num_requests_waiting{engine="1"} +Inf\n'
            'vllm:num_requests_waiting{engine="2"} 4.0\n'
        )
        self.assertEqual(4, mm._engine_waiting_count(text, "vllm"))

    def test_sglang_series_are_summed(self):
        text = (
            'sglang:num_queue_reqs{tp_rank="0"} 1.0\n'
            'sglang:num_queue_reqs{tp_rank="1"} 2.0\n'
            'sglang:num_queue_reqs_extra 9.0\n'
        )
        self.assertEqual(3, mm._engine_waiting_count(text, "sglang"))

    def test_no_metric_is_zero(self):
        self.assertEqual(0, mm._engine_waiting_count("", "vllm"))


if __name__ == "__main__":
    unittest.main()
