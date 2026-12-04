"""New requests fill the lowest slot first, so the others can fall idle.

On 2026-12-03 five A100 replicas split about 15 requests a minute evenly; none was
ever idle long enough to be reclaimed, so shared cards 3 and 7 stayed taken.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import model_manager as mm


def _backends(*active, slots=None):
    slots = slots or range(len(active))
    return [SimpleNamespace(slot=SimpleNamespace(slot_id=s), _active_requests=n)
            for s, n in zip(slots, active)]


def _pick(backends, pack=2):
    router = mm.DynamicRouter([], {})
    with patch.object(mm, "PACK_REQUESTS", pack):
        return router._pick(backends)


class PackedDispatchTests(unittest.TestCase):
    def test_light_load_stays_on_the_lowest_slot(self):
        backends = _backends(1, 0, 0)
        self.assertIs(backends[0], _pick(backends))

    def test_the_next_slot_takes_over_at_the_limit(self):
        backends = _backends(2, 0, 0)
        self.assertIs(backends[1], _pick(backends))

    def test_order_is_by_slot_not_by_list_position(self):
        backends = _backends(0, 0, slots=[7, 3])
        self.assertIs(backends[1], _pick(backends))

    def test_all_at_the_limit_falls_back_to_least_connections(self):
        backends = _backends(4, 2, 3)
        self.assertIs(backends[1], _pick(backends))

    def test_zero_spreads_requests_as_before(self):
        backends = _backends(1, 0, 0)
        self.assertIs(backends[1], _pick(backends, pack=0))

    def test_an_image_request_packs_within_the_instances_that_take_images(self):
        backends = _backends(0, 0, slots=[1, 3])   # VISION_GPU_IDS already filtered
        self.assertIs(backends[0], _pick(backends))

    def test_never_past_what_an_instance_admits_at_once(self):
        backends = _backends(8, 0)
        backends[0]._gate = SimpleNamespace(capacity=8)
        with patch.object(mm, "SCALE_OUT_BUSY_REQUESTS", 0):
            self.assertIs(backends[1], _pick(backends, pack=9))

    def test_never_past_the_busy_scale_out_threshold(self):
        backends = _backends(3, 0)
        with patch.object(mm, "SCALE_OUT_BUSY_REQUESTS", 3):
            self.assertIs(backends[1], _pick(backends, pack=4))

    def test_the_instance_images_need_takes_text_only_while_idle(self):
        backends = _backends(0, 0, slots=[0, 1])
        backends[0].vision, backends[1].vision = False, True   # VISION_GPU_IDS=1
        self.assertIs(backends[1], _pick(backends))
        backends[1]._active_requests = 1                       # keep its room for images
        self.assertIs(backends[0], _pick(backends))

    def test_text_goes_to_a_text_instance_once_the_image_one_has_a_request(self):
        backends = _backends(1, 0, slots=[0, 1])               # gpu4: images on slot 0
        backends[0].vision, backends[1].vision = True, False
        self.assertIs(backends[1], _pick(backends))

    def test_a_guaranteed_card_with_room_comes_before_a_shared_one(self):
        # A100: 0,1,2 guaranteed (images on 1), 3 and 7 shared; in flight 2,1,2,0,0.
        backends = _backends(2, 1, 2, 0, 0, slots=range(5))
        for b, gpu in zip(backends, [0, 1, 2, 3, 7]):
            b.slot.gpu_id = gpu
            b.vision = gpu == 1
        with patch.object(mm, "GUARANTEED_GPU_INDICES", frozenset({0, 1, 2})):
            self.assertIs(backends[1], _pick(backends))

    def test_an_idle_image_instance_on_a_shared_card_is_not_warmed_first(self):
        backends = _backends(0, 0, slots=[0, 1])
        backends[0].slot.gpu_id, backends[1].slot.gpu_id = 0, 1
        backends[0].vision, backends[1].vision = False, True
        with patch.object(mm, "GUARANTEED_GPU_INDICES", frozenset({0})):
            self.assertIs(backends[0], _pick(backends))

    def test_one_fewer_moves_when_it_brings_the_other_to_the_threshold(self):
        router = mm.DynamicRouter([], {})
        backends = _backends(3, 2)
        with patch.object(mm, "PACK_REQUESTS", 2), patch.object(mm, "SCALE_OUT_BUSY_REQUESTS", 3):
            self.assertIsNotNone(router._rebind_target(backends[0], backends))
            short = _backends(4, 3)      # already at the threshold: stays
            self.assertIsNone(router._rebind_target(short[0], short))

    def test_a_bound_task_moves_only_where_the_turn_is_admitted_at_once(self):
        router = mm.DynamicRouter([], {})
        backends = _backends(11, 9, 8)
        for b in backends:
            b._gate = SimpleNamespace(capacity=8)
        with patch.object(mm, "PACK_REQUESTS", 2), patch.object(mm, "SCALE_OUT_BUSY_REQUESTS", 3):
            self.assertIsNone(router._rebind_target(backends[0], backends))   # all full: stay
            backends[2]._active_requests = 7
            self.assertIs(backends[2], router._rebind_target(backends[0], backends))

    def test_dispatch_never_asks_nvidia_smi(self):
        backends = _backends(2, 0, slots=[0, 1])
        for b, gpu in zip(backends, [0, 1]):
            b.slot.gpu_id = gpu
        with patch.object(mm.subprocess, "run", side_effect=AssertionError("shelled out")), \
                patch.object(mm, "GUARANTEED_GPU_UUIDS", frozenset({"u"})):
            _pick(backends)

    def test_a_moved_task_goes_to_a_guaranteed_card_before_a_shared_one(self):
        router = mm.DynamicRouter([], {})
        backends = _backends(3, 1, 1, 0, 0, slots=range(5))
        for b, gpu in zip(backends, [0, 1, 2, 3, 7]):
            b.slot.gpu_id = gpu
        with patch.object(mm, "PACK_REQUESTS", 2), patch.object(mm, "SCALE_OUT_BUSY_REQUESTS", 3), \
                patch.object(mm, "GUARANTEED_GPU_INDICES", frozenset({0, 1, 2})):
            self.assertIs(backends[1], router._rebind_target(backends[0], backends))

    def test_a_moved_task_never_goes_to_a_shorter_window(self):
        router = mm.DynamicRouter([], {})
        backends = _backends(3, 0)
        backends[0]._window, backends[1]._window = 131072, 65536
        with patch.object(mm, "PACK_REQUESTS", 2), patch.object(mm, "SCALE_OUT_BUSY_REQUESTS", 3):
            self.assertIsNone(router._rebind_target(backends[0], backends))
            backends[0]._window = 65536
            self.assertIs(backends[1], router._rebind_target(backends[0], backends))

    def test_only_one_image_instance_is_kept_warm_by_text(self):
        backends = _backends(1, 0, 0, slots=[0, 1, 2])
        backends[0].vision, backends[1].vision, backends[2].vision = True, True, False
        self.assertIs(backends[2], _pick(backends))

    def test_new_requests_pack_only_on_the_widest_window(self):
        backends = _backends(1, 0, slots=[0, 1])
        backends[0]._window, backends[1]._window = 32768, 49152
        self.assertIs(backends[1], _pick(backends))
        backends[1]._active_requests = 2                  # past packing: still the widest
        backends[1]._gate = SimpleNamespace(capacity=8)
        self.assertIs(backends[1], _pick(backends))
        backends[1]._active_requests = 8                  # widest at its gate: the shorter one
        self.assertIs(backends[0], _pick(backends))

    def test_an_unknown_window_is_never_room_for_a_moved_task(self):
        router = mm.DynamicRouter([], {})
        backends = _backends(3, 0)
        backends[0]._window = 131072                      # backends[1] unreadable
        with patch.object(mm, "PACK_REQUESTS", 2), patch.object(mm, "SCALE_OUT_BUSY_REQUESTS", 3):
            self.assertIsNone(router._rebind_target(backends[0], backends))

    def test_an_adopted_engine_at_an_older_window_is_not_a_move_target(self):
        router = mm.DynamicRouter([], {})
        backends = _backends(3, 0)
        backends[0]._window, backends[1]._window = 131072, 65536
        with patch.object(mm, "PACK_REQUESTS", 2), patch.object(mm, "SCALE_OUT_BUSY_REQUESTS", 3):
            self.assertIsNone(router._rebind_target(backends[0], backends))

    def test_window_lengths_with_units_are_read_as_vllm_reads_them(self):
        self.assertEqual(131072, mm._parse_model_len("128K"))
        self.assertEqual(128000, mm._parse_model_len("128k"))
        self.assertEqual(65536, mm._parse_model_len("65536"))
        self.assertEqual(25600, mm._parse_model_len("25.6k"))
        self.assertIsNone(mm._parse_model_len("auto"))
        self.assertIsNone(mm._parse_model_len(None))

    def test_the_window_is_read_off_the_engine_command_line(self):
        import io
        cmd = b"\x00".join([b"python", b"-m", b"vllm", b"--max-model-len", b"65536", b""])
        real_open = open

        def fake_open(path, *a, **k):
            return io.BytesIO(cmd) if path == "/proc/123/cmdline" else real_open(path, *a, **k)
        with patch("builtins.open", fake_open):
            self.assertEqual(65536, mm._engine_model_len(123))
        self.assertIsNone(mm._engine_model_len(None))
        cmd = cmd.replace(b"--max-model-len", b"--context-length")    # SGLang
        with patch("builtins.open", fake_open):
            self.assertEqual(65536, mm._engine_model_len(123))

    def test_a_bound_task_moves_past_the_busy_threshold_to_a_slot_with_room(self):
        router = mm.DynamicRouter([], {})
        backends = _backends(3, 0)
        with patch.object(mm, "PACK_REQUESTS", 2), patch.object(mm, "SCALE_OUT_BUSY_REQUESTS", 3):
            self.assertIsNotNone(router._rebind_target(backends[0], backends))
            under = _backends(2, 0)
            self.assertIsNone(router._rebind_target(under[0], under))     # not past it yet
            even = _backends(4, 3)
            self.assertIsNone(router._rebind_target(even[0], even))       # one apart, both busy: stay
            heavy = _backends(10, 2)
            self.assertIsNotNone(router._rebind_target(heavy[0], heavy))      # past packing too
        with patch.object(mm, "PACK_REQUESTS", 0):
            self.assertIsNone(router._rebind_target(backends[0], backends))   # rollback


if __name__ == "__main__":
    unittest.main()
