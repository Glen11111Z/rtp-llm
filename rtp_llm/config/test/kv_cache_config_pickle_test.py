import pickle
from unittest import TestCase, main

from rtp_llm.config.test.kv_cache_event_test_values import KV_CACHE_EVENT_FIELD_VALUES
from rtp_llm.ops import (
    CacheOffloadPolicy,
    DataType,
    KVCacheConfig,
    KVCacheSpecDesc,
    LinearAttentionConfig,
    TpCacheTransferMode,
)

BASE_EVENT_FIELD_VALUES = {
    name: value
    for name, value in KV_CACHE_EVENT_FIELD_VALUES.items()
    if name != "kv_cache_event_snapshot_interval_ms"
}
EVENT_PICKLE_FIELDS = tuple(BASE_EVENT_FIELD_VALUES)


def _version_thirty_four_state(config):
    # Historical wire slots for the two retired block options and four staging counts.
    state = config.__getstate__()
    return (
        state[0], 34, *state[2:7], 16, *state[7:16], -1, *state[16:24], 256,
        *state[24:79], None, None, None, *state[79:84],
    )


def _version_thirty_one_state(config):
    state = _version_thirty_four_state(config)
    # v31 stored the HOST SWA ratio immediately before dsv41_decoder_swa_pool_blocks.
    return (state[0], 31, *state[2:71], 1.0, *state[71:87])


def _version_twenty_two_state(config):
    state = _version_thirty_four_state(config)
    # v22 stored host placement at index 53 and the HOST SWA ratio at index 72.
    return (state[0], 22, *state[2:53], True, *state[53:71], 1.0, *state[71:78])


def _version_twenty_state(config):
    state = _version_twenty_two_state(config)
    return (
        state[0],
        20,
        *state[2:72],
        # FULL watermarks
        0.90,
        0.95,
        0.94,
        0.97,
        0.96,
        0.98,
        *state[72:75],
        # KVCM backend and replica count
        2,
        3,
        state[75],
        # CRC slots, async transfer, disk read and write threads
        3,
        False,
        3,
        5,
        state[76],
        # Frozen abort bounds
        0.35,
        0.45,
        state[77],
        # Frozen recovery interval and query timeout
        2500,
        750,
        *state[78:],
    )


class LinearAttentionConfigBindingsTest(TestCase):
    def test_reclaim_capability_defaults_off_with_previous_constructor(self):
        config = LinearAttentionConfig(
            4, 128, 16, 48, 128, DataType.TYPE_FP32, DataType.TYPE_BF16
        )
        self.assertFalse(config.supports_history_state_reclaim)
        self.assertEqual(config.ssm_state_dtype, DataType.TYPE_FP32)

    def test_model_can_declare_reclaim_capability(self):
        config = LinearAttentionConfig(supports_history_state_reclaim=True)
        self.assertTrue(config.supports_history_state_reclaim)
        config.supports_history_state_reclaim = False
        self.assertFalse(config.supports_history_state_reclaim)


class KVCacheConfigPickleTest(TestCase):
    def test_tier_pool_weights_round_trip_and_older_versions_default(self):
        config = KVCacheConfig()
        config.dsv41_decoder_swa_pool_blocks = 512
        config.kvcm_task_timeout_ms = 23000
        config.kv_cache_pool_block_weights = '{"full":4}'
        config.memory_cache_pool_block_weights = '{"full":2,"swa":1}'
        config.disk_cache_pool_block_weights = '{"kv":{"group_tags":["full","swa"],"weight":1}}'
        state = config.__getstate__()
        self.assertEqual(pickle.loads(pickle.dumps(config)).__getstate__(), state)
        self.assertEqual(state[68:70], (512, 23000))
        legacy = _version_thirty_one_state(config)
        restored = KVCacheConfig.__new__(KVCacheConfig)
        restored.__setstate__(legacy)
        self.assertEqual(restored.__getstate__(), state)
        for version, size in ((28, 83), (29, 86)):
            with self.subTest(version=version):
                previous = KVCacheConfig.__new__(KVCacheConfig)
                previous.__setstate__((state[0], version, *legacy[2:size]))
                self.assertEqual(previous.kv_cache_pool_block_weights, '{"full":4}')
                self.assertEqual(previous.memory_cache_pool_block_weights, "")
                self.assertEqual(previous.disk_cache_pool_block_weights, "")

    def test_legacy_nondefault_host_ratio_requires_migration(self):
        state = _version_thirty_one_state(KVCacheConfig())
        restored = KVCacheConfig.__new__(KVCacheConfig)
        with self.assertRaisesRegex(RuntimeError, "MEMORY_CACHE_POOL_BLOCK_WEIGHTS"):
            restored.__setstate__((*state[:71], 0.5, *state[72:]))

    def test_eviction_config_round_trip_and_v25_defaults(self):
        config = KVCacheConfig()
        config.host_cache_evict_mib_per_sec = 123
        config.block_tree_last_tier_evict_strategy = "watermark"
        config.device_cache_evict_mib_per_sec = 456
        config.memory_cache_max_descriptors_per_transfer_batch = 3
        state = config.__getstate__()
        self.assertEqual(state[77:79], ("watermark", 456))
        self.assertEqual(pickle.loads(pickle.dumps(config)).__getstate__(), state)
        previous = KVCacheConfig.__new__(KVCacheConfig)
        legacy = _version_thirty_one_state(config)
        previous.__setstate__((state[0], 25, *legacy[2:81]))
        self.assertEqual(previous.host_cache_evict_mib_per_sec, 123)
        self.assertEqual(previous.__getstate__()[77:79], ("on_demand", 0))
        self.assertEqual(previous.memory_cache_max_descriptors_per_transfer_batch, 3)
        for version, limits in ((26, (0, 5)), (27, (3, 5, 7)), (28, ())):
            with self.subTest(version=version):
                previous = KVCacheConfig.__new__(KVCacheConfig)
                previous.__setstate__((state[0], version, *legacy[2:83], *limits))
                self.assertEqual(previous.__getstate__(), state)

    def test_v28_pickle_uses_offload_defaults(self):
        config = KVCacheConfig()
        config.enable_sparse_kv_offload = True
        config.sparse_kv_offload_policy = "lru"
        config.block_tree_last_tier_evict_strategy = "watermark"
        state = config.__getstate__()
        legacy = _version_thirty_one_state(config)
        restored = KVCacheConfig.__new__(KVCacheConfig)
        restored.__setstate__((state[0], 28, *legacy[2:83]))
        self.assertFalse(restored.enable_sparse_kv_offload)
        self.assertEqual(restored.sparse_kv_offload_policy, "shared_rr")
        self.assertEqual(restored.block_tree_last_tier_evict_strategy, "watermark")

    def test_pool_block_weights_binding_defaults_empty_and_preserves_raw_json(self):
        config = KVCacheConfig()
        self.assertEqual(config.kv_cache_pool_block_weights, "")
        raw = '{"full": 8, "linear": 1, "draft-linear": 2}'
        config.kv_cache_pool_block_weights = raw
        self.assertEqual(config.kv_cache_pool_block_weights, raw)
        self.assertIn(f"kv_cache_pool_block_weights: {raw}\n", config.to_string())

    def test_pool_block_weights_round_trip_preserves_other_cache_policies(self):
        config = KVCacheConfig()
        config.kv_cache_pool_block_weights = '{"full":7,"linear":2}'
        config.enable_linear_cache_reclaim = True
        config.reserve_block_ratio = 9
        config.kv_cache_event_instance_group = "weighted-pools"
        state = config.__getstate__()
        self.assertEqual(state[:2], ("KVCacheConfig", 36))
        self.assertEqual(len(state), 91)
        self.assertEqual(state[76], config.kv_cache_pool_block_weights)
        self.assertTrue(state[75])
        self.assertFalse(state[89])
        self.assertEqual(state[90], 4096)

        restored = pickle.loads(pickle.dumps(config))
        self.assertEqual(restored.__getstate__(), state)
        self.assertEqual(
            restored.kv_cache_pool_block_weights, config.kv_cache_pool_block_weights
        )
        self.assertTrue(restored.enable_linear_cache_reclaim)
        self.assertEqual(restored.reserve_block_ratio, 9)
        self.assertEqual(restored.kv_cache_event_instance_group, "weighted-pools")

    def test_batch_private_reuse_fields_round_trip_and_v29_defaults_off(self):
        config = KVCacheConfig()
        config.enable_reuse_cache_in_batch = True
        config.block_tree_batch_private_max_entries = 128
        state = config.__getstate__()
        self.assertEqual(state[:2], ("KVCacheConfig", 36))
        self.assertEqual(len(state), 91)
        self.assertEqual(state[89:], (True, 128))
        restored = pickle.loads(pickle.dumps(config))
        self.assertTrue(restored.enable_reuse_cache_in_batch)
        self.assertEqual(restored.block_tree_batch_private_max_entries, 128)

        legacy = _version_thirty_one_state(config)
        previous = KVCacheConfig.__new__(KVCacheConfig)
        previous.__setstate__((state[0], 29, *legacy[2:86]))
        self.assertFalse(previous.enable_reuse_cache_in_batch)
        self.assertEqual(previous.block_tree_batch_private_max_entries, 4096)

        main_v36 = KVCacheConfig.__new__(KVCacheConfig)
        main_v36.__setstate__(state[:89])
        self.assertFalse(main_v36.enable_reuse_cache_in_batch)
        self.assertEqual(main_v36.block_tree_batch_private_max_entries, 4096)

        legacy_dev_v30 = KVCacheConfig.__new__(KVCacheConfig)
        legacy_dev_v30.__setstate__((state[0], 30, *legacy[2:86], True, 128))
        self.assertTrue(legacy_dev_v30.enable_reuse_cache_in_batch)
        self.assertEqual(legacy_dev_v30.block_tree_batch_private_max_entries, 128)

        main_v30 = KVCacheConfig.__new__(KVCacheConfig)
        main_v30.__setstate__((state[0], 30, *legacy[2:86], True, "pickle-secret"))
        self.assertFalse(main_v30.enable_reuse_cache_in_batch)
        self.assertEqual(main_v30.block_tree_batch_private_max_entries, 4096)
        self.assertTrue(main_v30.enable_synthetic_kv_cache)
        self.assertEqual(main_v30.synthetic_kv_cache_auth_token, "pickle-secret")

    def test_v34_retired_slots_are_dropped_in_v35(self):
        config = KVCacheConfig()
        config.memory_cache_size_mb = 173
        config.test_block_num = 31
        config.enable_device_cache = False
        config.disk_to_device_timeout_ms = 901
        config.device_eviction_policy = "fifo"
        config.block_tree_last_tier_evict_strategy = "watermark"
        config.device_cache_evict_mib_per_sec = 456
        config.memory_cache_pool_block_weights = '{"full":3}'
        config.disk_cache_pool_block_weights = '{"full":5}'
        config.btc_device_copy_backend = "3d"
        legacy = list(_version_thirty_four_state(config))
        for index, value in zip((7, 17, 26, 82, 83, 84), (8, 1, 128, 3, 5, 7)):
            legacy[index] = value
        restored = KVCacheConfig.__new__(KVCacheConfig)
        restored.__setstate__(tuple(legacy))
        self.assertEqual(restored.__getstate__(), config.__getstate__())

        # The staging branch wrote a distinct v26 layout with the same length as v35.
        staging_only = KVCacheConfig.__new__(KVCacheConfig)
        v31 = _version_thirty_one_state(config)
        staging_only.__setstate__((v31[0], 26, *v31[2:81], 3, 5, 7))
        self.assertEqual(staging_only.block_tree_last_tier_evict_strategy, "on_demand")
        self.assertEqual(staging_only.device_cache_evict_mib_per_sec, 0)

    def test_synthetic_kv_cache_fields_round_trip_and_v29_defaults(self):
        config = KVCacheConfig()
        config.enable_synthetic_kv_cache = True
        config.synthetic_kv_cache_auth_token = "pickle-secret"
        state = config.__getstate__()
        self.assertEqual(state[:2], ("KVCacheConfig", 36))
        self.assertEqual(len(state), 91)
        self.assertEqual(state[81:83], (True, "pickle-secret"))
        restored = pickle.loads(pickle.dumps(config))
        self.assertTrue(restored.enable_synthetic_kv_cache)
        self.assertEqual(restored.synthetic_kv_cache_auth_token, "pickle-secret")
        self.assertEqual(restored.__getstate__(), state)

        previous = KVCacheConfig.__new__(KVCacheConfig)
        legacy = _version_thirty_one_state(config)
        previous.__setstate__((state[0], 29, *legacy[2:86]))
        self.assertFalse(previous.enable_synthetic_kv_cache)
        self.assertEqual(previous.synthetic_kv_cache_auth_token, "")

        main_v30 = KVCacheConfig.__new__(KVCacheConfig)
        main_v30.__setstate__((state[0], 30, *legacy[2:86], *state[81:83]))
        self.assertEqual(main_v30.__getstate__(), state)

        shared_v32 = KVCacheConfig.__new__(KVCacheConfig)
        shared_v32.__setstate__((state[0], 32, *_version_thirty_four_state(config)[2:87]))
        self.assertEqual(shared_v32.__getstate__()[2:81], state[2:81])
        self.assertFalse(shared_v32.enable_synthetic_kv_cache)
        self.assertEqual(shared_v32.synthetic_kv_cache_auth_token, "")

    def test_v36_combines_v29_to_v35_layouts_and_hbm_share_denominator(self):
        config = KVCacheConfig()
        config.memory_cache_pool_block_weights = '{"full":2,"swa":1}'
        config.disk_cache_pool_block_weights = '{"full":1}'
        config.enable_synthetic_kv_cache = True
        config.synthetic_kv_cache_auth_token = "pickle-secret"
        config.btc_device_copy_backend = "3d"
        config.enable_sparse_kv_offload = True
        config.sparse_kv_offload_host_mb_per_rank = 512
        config.sparse_kv_offload_hot_rows = 128
        config.sparse_kv_offload_policy = "lru"
        config.sparse_kv_offload_hbm_share_denominator = 4
        state = config.__getstate__()
        legacy = _version_thirty_one_state(config)
        staging = (3, 5, 7)
        tier_weights = ('{"full":2,"swa":1}', '{"full":1}')
        synthetic = (True, "pickle-secret")
        backend = ("3d",)
        offload_v31 = (True, 512, 128, "lru")
        offload_v34 = offload_v31 + (4,)
        self.assertEqual(state[:2], ("KVCacheConfig", 36))
        self.assertEqual(
            state[79:],
            tier_weights + synthetic + backend + offload_v34 + (False, 4096),
        )
        self.assertEqual(pickle.loads(pickle.dumps(config)).__getstate__(), state)

        defaults = KVCacheConfig().__getstate__()
        default_denom = (3,)
        for version, tail, expected_tail in (
            (29, staging, defaults[79:]),
            (
                29,
                offload_v31,
                defaults[79:84] + offload_v31 + default_denom + defaults[89:],
            ),
            (30, staging + synthetic, defaults[79:81] + synthetic + defaults[83:]),
            (
                30,
                staging + offload_v31,
                defaults[79:84] + offload_v31 + default_denom + defaults[89:],
            ),
            (
                31,
                staging + synthetic + offload_v31,
                defaults[79:81]
                + synthetic
                + defaults[83:84]
                + offload_v31
                + default_denom
                + defaults[89:],
            ),
            (
                32,
                staging + synthetic + offload_v34,
                defaults[79:81]
                + synthetic
                + defaults[83:84]
                + offload_v34
                + defaults[89:],
            ),
        ):
            with self.subTest(version=version, tail=tail):
                restored = KVCacheConfig.__new__(KVCacheConfig)
                restored.__setstate__((state[0], version, *legacy[2:83], *tail))
                self.assertEqual(restored.__getstate__(), state[:79] + expected_tail)

        v34_offload = KVCacheConfig.__new__(KVCacheConfig)
        v34_offload.__setstate__((state[0], 34, *_version_thirty_four_state(config)[2:89], *offload_v34))
        self.assertEqual(
            v34_offload.__getstate__(),
            state[:83] + defaults[83:84] + offload_v34 + defaults[89:],
        )

        v35_restored = KVCacheConfig.__new__(KVCacheConfig)
        v35_restored.__setstate__((state[0], 35, *state[2:84]))
        self.assertEqual(v35_restored.__getstate__(), state[:84] + defaults[84:])

        v33_restored = KVCacheConfig.__new__(KVCacheConfig)
        v33_restored.__setstate__((state[0], 33, *_version_thirty_four_state(config)[2:89]))
        self.assertEqual(v33_restored.__getstate__(), state[:83] + defaults[83:])

        for invalid_denom in (-1, 1, 2**32):
            with self.subTest(invalid_denom=invalid_denom):
                bad = KVCacheConfig.__new__(KVCacheConfig)
                with self.assertRaises(RuntimeError):
                    bad.__setstate__((*state[:88], invalid_denom, *state[89:]))

    def test_version_nine_state_keeps_reclaim_and_defaults_pool_weights_empty(self):
        config = KVCacheConfig()
        config.enable_linear_cache_reclaim = True
        config.kv_cache_pool_block_weights = '{"full":8,"linear":1}'
        state = config.__getstate__()
        # Historical v9 branch state: mainline v8 layout (rebuilt through
        # the v22 helper) plus the reclaim flag at index 70.
        v22_state = _version_twenty_two_state(config)
        previous = (v22_state[0], 9, *v22_state[2:70], state[75])
        original = tuple(list(previous))
        restored = KVCacheConfig.__new__(KVCacheConfig)
        restored.__setstate__(previous)
        self.assertEqual(previous, original)
        self.assertTrue(restored.enable_linear_cache_reclaim)
        self.assertEqual(restored.kv_cache_pool_block_weights, "")

    def test_linear_cache_reclaim_defaults_off_and_round_trips(self):
        config = KVCacheConfig()
        self.assertFalse(config.enable_linear_cache_reclaim)
        config.enable_linear_cache_reclaim = True
        restored = pickle.loads(pickle.dumps(config))
        self.assertTrue(restored.enable_linear_cache_reclaim)

    def test_previous_event_state_defaults_linear_reclaim_off(self):
        config = KVCacheConfig()
        config.enable_linear_cache_reclaim = True
        # Older layouts carry a retired host-placement flag at index 53, so
        # build the legacy shape through the v22 helper before truncating.
        v22_state = _version_twenty_two_state(config)
        previous = (v22_state[0], 7, *v22_state[2:69])
        restored = KVCacheConfig.__new__(KVCacheConfig)
        restored.__setstate__(previous)
        self.assertFalse(restored.enable_linear_cache_reclaim)

    def test_event_fields_round_trip_with_block_tree_configuration(self):
        config = KVCacheConfig()
        config.block_tree_task_pool_size = 6
        config.block_tree_transfer_worker_count = 7
        config.host_cache_evict_mib_per_sec = 80
        config.enable_disk_cache = True
        config.disk_cache_paths = "/tmp/cache"
        for name, value in BASE_EVENT_FIELD_VALUES.items():
            setattr(config, name, value)
        for enable_crc in (False, True):
            with self.subTest(enable_crc=enable_crc):
                config.enable_crc = enable_crc
                config.enable_linear_cache_reclaim = True
                config.kv_cache_pool_block_weights = '{"full":7,"linear":2}'
                state = config.__getstate__()
                v22_state = _version_twenty_two_state(config)
                self.assertEqual(len(state), 91)
                self.assertEqual(state[:2], ("KVCacheConfig", 36))
                self.assertEqual(state[60:65], tuple(BASE_EVENT_FIELD_VALUES.values()))
                self.assertIs(state[65], enable_crc)
                self.assertEqual(state[73], 6)
                self.assertTrue(state[75])
                self.assertEqual(state[76], '{"full":7,"linear":2}')
                self.assertEqual(state[81:83], (False, ""))
                self.assertEqual(
                    state[84:], (False, 0, 2048, "shared_rr", 3, False, 4096)
                )
                # Restoring fields must not mutate the supplied tuple.
                original_state = tuple(list(state))
                direct = KVCacheConfig.__new__(KVCacheConfig)
                direct.__setstate__(state)
                self.assertEqual(state, original_state)
                self.assertEqual(direct.__getstate__(), original_state)
                restored = pickle.loads(pickle.dumps(config))
                self.assertIs(restored.enable_crc, enable_crc)
                self.assertEqual(restored.block_tree_task_pool_size, 6)
                self.assertTrue(restored.enable_linear_cache_reclaim)
                self.assertEqual(
                    restored.kv_cache_pool_block_weights, '{"full":7,"linear":2}'
                )
                self.assertEqual(restored.block_tree_transfer_worker_count, 7)
                self.assertEqual(
                    restored.host_cache_evict_mib_per_sec, 80
                )
                self.assertTrue(restored.enable_disk_cache)
                self.assertEqual(restored.disk_cache_paths, "/tmp/cache")
                for name, value in BASE_EVENT_FIELD_VALUES.items():
                    self.assertEqual(getattr(restored, name), value, name)
                self.assertIn(f"enable_crc: {int(enable_crc)}\n", restored.to_string())
                self.assertIn("block_tree_task_pool_size: 6\n", restored.to_string())
                # A mainline version-8 state (crc tail, no reclaim / pool weights)
                # must still decode with crc preserved and reclaim defaulted off;
                # build it through the v22 helper to restore the retired flag at 53.
                crc_only = (v22_state[0], 8, *v22_state[2:70])
                restored_crc_only = KVCacheConfig.__new__(KVCacheConfig)
                restored_crc_only.__setstate__(crc_only)
                self.assertIs(restored_crc_only.enable_crc, enable_crc)
                self.assertFalse(restored_crc_only.enable_linear_cache_reclaim)
                self.assertEqual(restored_crc_only.kv_cache_pool_block_weights, "")

    def test_copy_backend_round_trip_and_older_layouts(self):
        config = KVCacheConfig()
        for backend in ("auto", "staged", "3d"):
            config.btc_device_copy_backend = backend
            self.assertEqual(pickle.loads(pickle.dumps(config)).btc_device_copy_backend, backend)
        state = config.__getstate__()
        previous = KVCacheConfig.__new__(KVCacheConfig)
        previous.__setstate__((state[0], 33, *_version_thirty_four_state(config)[2:89]))
        self.assertEqual(previous.btc_device_copy_backend, "auto")

        legacy = _version_thirty_one_state(config)
        branch = KVCacheConfig.__new__(KVCacheConfig)
        branch.__setstate__((state[0], 31, *legacy[2:86], *state[81:84]))
        self.assertEqual(branch.__getstate__(), state)

    def test_previous_versions_disable_write_rate_limit(self):
        source = KVCacheConfig()
        source.host_cache_evict_mib_per_sec = 80
        state = _version_twenty_state(source)
        for version, size in (
            (6, 64),
            (7, 69),
            (8, 70),
            (9, 72),
            (10, 78),
            (11, 80),
            (12, 84),
            (13, 88),
            (14, 89),
            (15, 90),
            (16, 91),
        ):
            with self.subTest(version=version):
                previous = (state[0], version, *state[2:size])
                original_state = tuple(list(previous))
                restored = KVCacheConfig.__new__(KVCacheConfig)
                restored.__setstate__(previous)
                self.assertEqual(previous, original_state)
                self.assertEqual(
                    restored.host_cache_evict_mib_per_sec, 0
                )
                self.assertFalse(restored.enable_linear_cache_reclaim)

    def test_version_seven_preserves_events_and_enables_crc_by_default(self):
        source = KVCacheConfig()
        source.enable_crc = False
        for name, value in BASE_EVENT_FIELD_VALUES.items():
            setattr(source, name, value)
        state = _version_twenty_two_state(source)
        previous = (state[0], 7, *state[2:69])
        original_state = tuple(list(previous))
        restored = KVCacheConfig.__new__(KVCacheConfig)
        restored.__setstate__(previous)
        self.assertEqual(previous, original_state)
        self.assertTrue(restored.enable_crc)
        for name, value in BASE_EVENT_FIELD_VALUES.items():
            self.assertEqual(getattr(restored, name), value, name)

    def test_previous_block_tree_state_uses_event_defaults(self):
        source = KVCacheConfig()
        source.enable_crc = False
        source.dsv4_fixed_pool_blocks = 17
        source.block_tree_transfer_worker_count = 7
        state = _version_twenty_two_state(source)
        previous = (state[0], 6, *state[2:64])
        restored = KVCacheConfig.__new__(KVCacheConfig)
        restored.__setstate__(previous)
        self.assertEqual(restored.dsv4_fixed_pool_blocks, 17)
        self.assertEqual(restored.block_tree_transfer_worker_count, 7)
        self.assertTrue(restored.enable_crc)
        defaults = KVCacheConfig()
        self.assertEqual(restored.kv_cache_pool_block_weights, "")
        for name in EVENT_PICKLE_FIELDS:
            self.assertEqual(getattr(restored, name), getattr(defaults, name), name)

    def test_version_twelve_preserves_snapshot_and_task_timeout(self):
        source = KVCacheConfig()
        source.enable_crc = False
        source.block_tree_transfer_worker_count = 7
        source.kvcm_task_timeout_ms = 23000
        source.kv_cache_event_snapshot_interval_ms = 45000
        state = _version_twenty_state(source)
        previous = (state[0], 12, *state[2:84])
        original = tuple(list(previous))
        restored = KVCacheConfig.__new__(KVCacheConfig)
        restored.__setstate__(previous)
        self.assertEqual(previous, original)
        self.assertEqual(restored.__getstate__()[:71], source.__getstate__()[:71])

    def test_legacy_states_ignore_retired_options(self):
        source = KVCacheConfig()
        source.dsv41_decoder_swa_pool_blocks = 512
        source.kvcm_task_timeout_ms = 23000
        source.kv_cache_event_snapshot_interval_ms = 45000
        source.host_to_disk_timeout_ms = 5000
        source.host_cache_evict_mib_per_sec = 80
        source.block_tree_task_pool_size = 6
        source.block_tree_frozen_force_release_timeout_ms = 120000

        state = source.__getstate__()
        v22_state = _version_twenty_two_state(source)
        for previous in (
            _version_twenty_state(source),
            (state[0], 21, *v22_state[2:77], 0.35, 0.45, *v22_state[77:]),
        ):
            with self.subTest(version=previous[1]):
                original = tuple(list(previous))
                restored = KVCacheConfig.__new__(KVCacheConfig)
                restored.__setstate__(previous)
                self.assertEqual(previous, original)
                self.assertEqual(restored.__getstate__(), state)
                self.assertFalse(
                    hasattr(restored, "block_pool_frozen_abort_lower_ratio")
                )
                self.assertFalse(
                    hasattr(restored, "block_pool_frozen_abort_upper_ratio")
                )

    def test_version_twenty_two_ignores_fixed_pool_host_placement(self):
        config = KVCacheConfig()
        config.dsv4_fixed_pool_blocks = 512
        config.dsv4_hca_state_pool_blocks = 256
        config.block_tree_full_prefix_scan_interval_ms = 1500
        config.block_tree_transfer_worker_count = 5
        config.block_tree_frozen_force_release_timeout_ms = 120000

        restored = KVCacheConfig.__new__(KVCacheConfig)
        restored.__setstate__(_version_twenty_two_state(config))
        self.assertEqual(restored.__getstate__(), config.__getstate__())

    def test_disk_timeout_defaults_and_overrides_survive_worker_round_trips(self):
        self.assertEqual(KVCacheConfig().disk_to_device_timeout_ms, 3000)
        self.assertEqual(KVCacheConfig().host_to_disk_timeout_ms, 3000)
        config = KVCacheConfig()
        config.disk_to_device_timeout_ms = 200
        config.host_to_disk_timeout_ms = 45000
        config.kvcm_task_timeout_ms = 23000
        for _ in range(2):
            config = pickle.loads(pickle.dumps(config))
            self.assertEqual(config.disk_to_device_timeout_ms, 200)
            self.assertEqual(config.host_to_disk_timeout_ms, 45000)
            self.assertEqual(config.kvcm_task_timeout_ms, 23000)

    def test_older_versions_use_default_host_to_disk_timeout(self):
        source = KVCacheConfig()
        source.disk_to_device_timeout_ms = 4321
        source.host_to_disk_timeout_ms = 45000
        source.kvcm_task_timeout_ms = 23000
        state = _version_twenty_state(source)
        for version, size in ((12, 84), (13, 88)):
            with self.subTest(version=version):
                previous = (state[0], version, *state[2:size])
                restored = KVCacheConfig.__new__(KVCacheConfig)
                restored.__setstate__(previous)
                self.assertEqual(restored.disk_to_device_timeout_ms, 4321)
                self.assertEqual(restored.host_to_disk_timeout_ms, 3000)
                self.assertEqual(restored.kvcm_task_timeout_ms, 23000)

    def test_tail_and_pool_configuration_survives_worker_round_trips(self):
        config = KVCacheConfig()
        config.reuse_cache_tail_blocks = 13
        config.linear_pool_blocks = 31
        config.swa_pool_blocks = 17
        for _ in range(2):
            config = pickle.loads(pickle.dumps(config))
            self.assertEqual(config.reuse_cache_tail_blocks, 13)
            self.assertEqual(config.linear_pool_blocks, 31)
            self.assertEqual(config.swa_pool_blocks, 17)
        self.assertFalse(hasattr(config, "linear_step"))
        self.assertFalse(hasattr(config, "linear_cache_tail_blocks"))

    def test_version_nine_uses_offload_defaults(self):
        source = KVCacheConfig()
        source.enable_crc = False
        source.reuse_cache_tail_blocks = 13
        source.linear_pool_blocks = 31
        source.swa_pool_blocks = 17
        source.enable_sparse_kv_offload = True
        source.sparse_kv_offload_host_mb_per_rank = 1024
        state = _version_twenty_two_state(source)
        previous = (state[0], 9, *state[2:72])
        restored = KVCacheConfig.__new__(KVCacheConfig)
        restored.__setstate__(previous)
        self.assertEqual(restored.reuse_cache_tail_blocks, 13)
        self.assertEqual(restored.linear_pool_blocks, 31)
        self.assertEqual(restored.swa_pool_blocks, 17)
        self.assertFalse(restored.enable_crc)
        self.assertFalse(restored.enable_sparse_kv_offload)

    def test_version_eight_uses_new_retention_defaults(self):
        source = KVCacheConfig()
        source.enable_crc = False
        source.reuse_cache_tail_blocks = 13
        state = list(_version_twenty_two_state(source)[:70])
        state[1] = 8
        state[10] = 4  # Historical checkpoint interval, not a tail count.
        previous = tuple(state)
        restored = KVCacheConfig.__new__(KVCacheConfig)
        restored.__setstate__(previous)
        self.assertEqual(previous, tuple(state))
        self.assertEqual(restored.reuse_cache_tail_blocks, 2147483647)
        self.assertEqual(restored.linear_pool_blocks, 0)
        self.assertEqual(restored.swa_pool_blocks, 0)
        self.assertFalse(restored.enable_crc)

    def test_pool_settings_round_trip_and_version10_defaults(self):
        config = KVCacheConfig()
        config.memory_cache_pool_block_weights = '{"full":2,"swa":1}'
        config.dsv41_decoder_swa_pool_blocks = 512
        restored = pickle.loads(pickle.dumps(config))
        self.assertEqual(restored.memory_cache_pool_block_weights, config.memory_cache_pool_block_weights)
        self.assertEqual(restored.dsv41_decoder_swa_pool_blocks, 512)
        state = _version_twenty_state(config)
        previous = (state[0], 10, *state[2:78])
        legacy = KVCacheConfig.__new__(KVCacheConfig)
        legacy.__setstate__(previous)
        self.assertEqual(legacy.memory_cache_pool_block_weights, "")
        self.assertEqual(legacy.dsv41_decoder_swa_pool_blocks, 0)
        self.assertEqual(previous[1], 10)

    def test_remote_timeout_and_snapshot_fields_survive_worker_round_trips(self):
        config = KVCacheConfig()
        values = {
            "kvcm_task_timeout_ms": 12345,
            "kv_cache_event_snapshot_interval_ms": 45000,
        }
        for name, value in values.items():
            setattr(config, name, value)
        for _ in range(2):
            config = pickle.loads(pickle.dumps(config))
            for name, value in values.items():
                self.assertEqual(getattr(config, name), value, name)
        state = _version_twenty_state(config)
        legacy_state = (state[0], 11, *state[2:80])
        legacy = KVCacheConfig.__new__(KVCacheConfig)
        legacy.__setstate__(legacy_state)
        defaults = KVCacheConfig()
        for name in values:
            self.assertEqual(getattr(legacy, name), getattr(defaults, name), name)

    def test_frozen_force_release_timeout_defaults_boundaries_and_validation(self):
        name = "block_tree_frozen_force_release_timeout_ms"
        config = KVCacheConfig()
        self.assertEqual(getattr(config, name), 300000)
        for timeout in (0, 1, 120000, 1200000, 2**31 - 1):
            with self.subTest(timeout=timeout):
                setattr(config, name, timeout)
                for _ in range(2):
                    config = pickle.loads(pickle.dumps(config))
                    self.assertEqual(getattr(config, name), timeout)
                    self.assertEqual(config.__getstate__()[74], timeout)
                    self.assertIn(f"{name}: {timeout}\n", config.to_string())
        for timeout in (-1, 2**31):
            with self.subTest(timeout=timeout), self.assertRaisesRegex(
                RuntimeError, "invalid KVCacheConfig frozen recovery timing"
            ):
                state = KVCacheConfig().__getstate__()
                restored = KVCacheConfig.__new__(KVCacheConfig)
                restored.__setstate__((*state[:74], timeout, *state[75:]))

    def test_previous_versions_use_default_frozen_force_release_timeout(self):
        source = KVCacheConfig()
        source.block_tree_task_pool_size = 6
        source.block_tree_transfer_worker_count = 7
        source.block_tree_frozen_force_release_timeout_ms = 120000
        state = _version_twenty_state(source)
        for version, size in (
            (6, 64),
            (7, 69),
            (8, 70),
            (9, 72),
            (10, 78),
            (11, 80),
            (12, 84),
            (13, 88),
            (14, 89),
            (15, 90),
            (16, 91),
            (17, 92),
            (18, 94),
            (19, 95),
        ):
            with self.subTest(version=version):
                previous = (state[0], version, *state[2:size])
                original = tuple(list(previous))
                restored = KVCacheConfig.__new__(KVCacheConfig)
                restored.__setstate__(previous)
                self.assertEqual(previous, original)
                self.assertEqual(
                    restored.block_tree_frozen_force_release_timeout_ms, 300000
                )
                self.assertEqual(
                    restored.block_tree_task_pool_size, 6 if version == 19 else 4
                )
                self.assertEqual(restored.block_tree_transfer_worker_count, 7)

    def test_malformed_event_states_are_rejected(self):
        state = KVCacheConfig().__getstate__()
        for malformed in (
            state[:-1],
            state + ("extra",),
            (state[0], 34, *state[2:]),
            (state[0], 35, *_version_thirty_four_state(KVCacheConfig())[2:]),
            (state[0], 99, *state[2:]),
            ("OtherConfig", *state[1:]),
        ):
            with self.subTest(state=malformed), self.assertRaisesRegex(
                RuntimeError, "invalid KVCacheConfig state"
            ):
                restored = KVCacheConfig.__new__(KVCacheConfig)
                restored.__setstate__(malformed)

    def test_offload_round_trip_and_previous_event_state(self):
        source = KVCacheConfig()
        source.enable_sparse_kv_offload = True
        source.sparse_kv_offload_host_mb_per_rank = 1024
        restored = pickle.loads(pickle.dumps(source))
        self.assertTrue(restored.enable_sparse_kv_offload)
        self.assertEqual(restored.sparse_kv_offload_host_mb_per_rank, 1024)
        state = source.__getstate__()
        previous = (state[0], 7, *_version_twenty_two_state(source)[2:69])
        restored = KVCacheConfig.__new__(KVCacheConfig)
        restored.__setstate__(previous)
        defaults = KVCacheConfig()
        self.assertEqual(
            restored.enable_sparse_kv_offload, defaults.enable_sparse_kv_offload
        )
        self.assertEqual(
            restored.sparse_kv_offload_host_mb_per_rank,
            defaults.sparse_kv_offload_host_mb_per_rank,
        )
        self.assertFalse(restored.enable_sparse_kv_offload)

    def test_offload_fields_round_trip_and_validation(self):
        source = KVCacheConfig()
        self.assertEqual(source.sparse_kv_offload_policy, "shared_rr")
        self.assertEqual(source.sparse_kv_offload_hot_rows, 2048)
        source.sparse_kv_offload_host_mb_per_rank = 4096
        source.sparse_kv_offload_hot_rows = 4096
        source.sparse_kv_offload_policy = "lru"
        restored = pickle.loads(pickle.dumps(source))
        self.assertEqual(restored.sparse_kv_offload_host_mb_per_rank, 4096)
        self.assertEqual(restored.sparse_kv_offload_hot_rows, 4096)
        self.assertEqual(restored.sparse_kv_offload_policy, "lru")
        self.assertEqual(restored.sparse_kv_offload_hbm_share_denominator, 3)
        source.sparse_kv_offload_hbm_share_denominator = 0
        self.assertEqual(
            pickle.loads(pickle.dumps(source)).sparse_kv_offload_hbm_share_denominator,
            0,
        )
        auto_source = KVCacheConfig()
        auto_source.enable_sparse_kv_offload = True
        auto_source.sparse_kv_offload_hot_rows = 0
        auto_state = auto_source.__getstate__()
        self.assertEqual(auto_state[:2], ("KVCacheConfig", 36))
        self.assertEqual(auto_state[-3], 0)
        auto_restored = pickle.loads(pickle.dumps(auto_source))
        self.assertTrue(auto_restored.enable_sparse_kv_offload)
        self.assertEqual(auto_restored.sparse_kv_offload_hot_rows, 0)
        self.assertEqual(auto_restored.__getstate__(), auto_state)

        state = source.__getstate__()
        for bad_state in (
            (*state[:-3], -1, *state[-2:]),
            (*state[:-2], "invalid", state[-1]),
        ):
            with self.subTest(bad_state=bad_state[-3:]), self.assertRaises(
                RuntimeError
            ):
                KVCacheConfig.__new__(KVCacheConfig).__setstate__(bad_state)

    def test_v23_state_uses_offload_defaults(self):
        config = KVCacheConfig()
        config.block_tree_task_pool_size = 6
        config.enable_sparse_kv_offload = True
        config.sparse_kv_offload_policy = "lru"
        state = config.__getstate__()
        legacy = _version_thirty_one_state(config)
        restored = KVCacheConfig.__new__(KVCacheConfig)
        restored.__setstate__((state[0], 23, *legacy[2:79]))
        self.assertEqual(restored.block_tree_task_pool_size, 6)
        self.assertFalse(restored.enable_sparse_kv_offload)
        self.assertEqual(restored.sparse_kv_offload_policy, "shared_rr")

    def test_descriptor_offload_round_trip_and_main_compat(self):
        desc = KVCacheSpecDesc()
        desc.tag = "default"
        desc.tp_transfer_mode = TpCacheTransferMode.REPLICATED
        policy = CacheOffloadPolicy()
        policy.enabled = True
        policy.max_selected_rows = 256
        policy.max_requests = 8
        policy.eviction_policy = "lru"
        policy.runtime_group = 7
        desc.offload = policy
        restored = pickle.loads(pickle.dumps(desc))
        self.assertEqual(restored.tag, "default")
        self.assertEqual(restored.tp_transfer_mode, TpCacheTransferMode.REPLICATED)
        self.assertTrue(restored.offload.enabled)
        self.assertEqual(restored.offload.max_selected_rows, 256)
        self.assertEqual(restored.offload.max_requests, 8)
        self.assertEqual(restored.offload.eviction_policy, "lru")
        self.assertEqual(restored.offload.runtime_group, 7)

        state = desc.__getstate__()
        self.assertEqual(len(state), 22)
        self.assertEqual(state[20], TpCacheTransferMode.REPLICATED)

        # main 21-field state (with tp_transfer_mode at index 20)
        main_21 = KVCacheSpecDesc.__new__(KVCacheSpecDesc)
        main_21.__setstate__((*state[:20], TpCacheTransferMode.MHA_HEADS))
        self.assertEqual(main_21.tp_transfer_mode, TpCacheTransferMode.MHA_HEADS)
        self.assertIsNone(main_21.offload)

        # legacy 20-field state
        legacy_20 = KVCacheSpecDesc.__new__(KVCacheSpecDesc)
        legacy_20.__setstate__(state[:20])
        self.assertEqual(legacy_20.tag, "default")
        self.assertEqual(legacy_20.tp_transfer_mode, TpCacheTransferMode.LEGACY)
        self.assertIsNone(legacy_20.offload)

        with self.assertRaises(RuntimeError):
            CacheOffloadPolicy.__new__(CacheOffloadPolicy).__setstate__(
                (True, 256, 8, "rr")
            )


if __name__ == "__main__":
    main()
