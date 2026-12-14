import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, call, patch

import grpc
import torch

from rtp_llm.async_decoder_engine.embedding.interface import (
    EngineInputs,
    EngineOutputs,
)
from rtp_llm.embedding.embedding_endpoint import EmbeddingEndpoint


class _FakeRpcError(grpc.RpcError):
    def code(self):
        return grpc.StatusCode.UNAVAILABLE

    def details(self):
        return "unavailable"


class TestEmbeddingEndpointLifecycle(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _make_endpoint(channel):
        endpoint = object.__new__(EmbeddingEndpoint)
        endpoint.address = "localhost:12345"
        endpoint.host_service = None
        endpoint._channel_pool = MagicMock()
        endpoint._channel_pool.get = AsyncMock(return_value=channel)
        endpoint._channel_pool.close = AsyncMock()
        return endpoint

    async def test_close_closes_channel_pool(self):
        endpoint = object.__new__(EmbeddingEndpoint)
        channel_pool = MagicMock()
        channel_pool.close = AsyncMock()
        endpoint._channel_pool = channel_pool

        await endpoint.close()

        channel_pool.close.assert_awaited_once()

    async def test_wait_if_transient_failure_skips_ready_channel(self):
        channel = MagicMock()
        channel.get_state.return_value = grpc.ChannelConnectivity.READY
        channel.channel_ready = AsyncMock()
        endpoint = self._make_endpoint(channel)

        await endpoint._wait_if_transient_failure(channel)

        channel.get_state.assert_called_once_with(try_to_connect=False)
        channel.channel_ready.assert_not_awaited()

    async def test_wait_if_transient_failure_recovers_before_timeout(self):
        channel = MagicMock()
        channel.get_state.side_effect = [
            grpc.ChannelConnectivity.TRANSIENT_FAILURE,
            grpc.ChannelConnectivity.CONNECTING,
        ]
        channel.channel_ready = AsyncMock(return_value=None)
        endpoint = self._make_endpoint(channel)

        await endpoint._wait_if_transient_failure(channel, timeout_s=1.0)

        self.assertEqual(
            channel.get_state.call_args_list,
            [call(try_to_connect=False), call(try_to_connect=True)],
        )
        channel.channel_ready.assert_awaited_once()

    async def test_wait_if_transient_failure_timeout_and_propagates_rpc_error(self):
        channel = MagicMock()
        channel.get_state.return_value = grpc.ChannelConnectivity.TRANSIENT_FAILURE

        async def _never_ready():
            await asyncio.sleep(10.0)

        channel.channel_ready = AsyncMock(side_effect=_never_ready)
        endpoint = self._make_endpoint(channel)
        orig_wait = endpoint._wait_if_transient_failure
        endpoint._wait_if_transient_failure = lambda ch: orig_wait(ch, timeout_s=0.05)

        stub = MagicMock()
        stub.embedding = AsyncMock(side_effect=_FakeRpcError())
        inputs = EngineInputs(
            token_ids=torch.tensor([1, 2]),
            token_type_ids=torch.tensor([0, 0]),
            input_lengths=torch.tensor([2]),
        )
        output = EngineOutputs(outputs=None, input_length=0)

        with (
            patch(
                "rtp_llm.embedding.embedding_endpoint.pb2_grpc.EmbeddingRpcServiceStub",
                return_value=stub,
            ),
            self.assertRaises(grpc.RpcError),
        ):
            await endpoint.generate_embeddings_grpc(inputs, output)

        self.assertEqual(
            channel.get_state.call_args_list,
            [call(try_to_connect=False), call(try_to_connect=True)],
        )
        channel.channel_ready.assert_awaited_once()
        stub.embedding.assert_awaited_once()

    async def test_start_profile_waits_if_transient_failure(self):
        channel = MagicMock()
        endpoint = self._make_endpoint(channel)
        endpoint._wait_if_transient_failure = AsyncMock()
        stub = MagicMock()
        stub.StartProfile = AsyncMock(return_value=None)

        with patch(
            "rtp_llm.embedding.embedding_endpoint.pb2_grpc.EmbeddingRpcServiceStub",
            return_value=stub,
        ):
            result = await endpoint.start_profile(
                {"trace_name": "t", "start_step": 1, "num_steps": 2}
            )

        self.assertEqual(result, {"status": "ok"})
        endpoint._wait_if_transient_failure.assert_awaited_once_with(channel)
        stub.StartProfile.assert_awaited_once()


class TestExtractProfileConfig(unittest.TestCase):
    def test_no_profile_config(self):
        request = {"input": "hello"}
        config = EmbeddingEndpoint._extract_profile_config(request)
        self.assertEqual(config["gen_timeline"], False)
        self.assertEqual(config["profile_step"], 1)
        self.assertEqual(config["profile_trace_name"], "")

    def test_generate_config(self):
        request = {
            "input": "hello",
            "generate_config": {
                "gen_timeline": True,
                "profile_step": 3,
                "profile_trace_name": "my_trace",
            },
        }
        config = EmbeddingEndpoint._extract_profile_config(request)
        self.assertEqual(config["gen_timeline"], True)
        self.assertEqual(config["profile_step"], 3)
        self.assertEqual(config["profile_trace_name"], "my_trace")

    def test_extra_configs(self):
        request = {
            "input": "hello",
            "extra_configs": {"gen_timeline": True, "profile_step": 2},
        }
        config = EmbeddingEndpoint._extract_profile_config(request)
        self.assertEqual(config["gen_timeline"], True)
        self.assertEqual(config["profile_step"], 2)

    def test_generate_config_overrides_extra_configs(self):
        request = {
            "extra_configs": {"gen_timeline": False, "profile_step": 5},
            "generate_config": {"gen_timeline": True, "profile_step": 1},
        }
        config = EmbeddingEndpoint._extract_profile_config(request)
        self.assertEqual(config["gen_timeline"], True)
        self.assertEqual(config["profile_step"], 1)

    def test_type_coercion(self):
        request = {
            "generate_config": {
                "gen_timeline": 1,
                "profile_step": "3",
                "profile_trace_name": 123,
            },
        }
        config = EmbeddingEndpoint._extract_profile_config(request)
        self.assertEqual(config["gen_timeline"], True)
        self.assertEqual(config["profile_step"], 3)
        self.assertEqual(config["profile_trace_name"], "123")

    def test_invalid_extra_configs_type(self):
        request = {"extra_configs": "not_a_dict", "generate_config": None}
        config = EmbeddingEndpoint._extract_profile_config(request)
        self.assertEqual(config["gen_timeline"], False)
        self.assertEqual(config["profile_step"], 1)

    def test_string_false_is_false(self):
        request = {"generate_config": {"gen_timeline": "false"}}
        config = EmbeddingEndpoint._extract_profile_config(request)
        self.assertEqual(config["gen_timeline"], False)

    def test_string_true_is_true(self):
        request = {"generate_config": {"gen_timeline": "True"}}
        config = EmbeddingEndpoint._extract_profile_config(request)
        self.assertEqual(config["gen_timeline"], True)

    def test_invalid_profile_step_falls_back(self):
        request = {"generate_config": {"gen_timeline": True, "profile_step": "abc"}}
        config = EmbeddingEndpoint._extract_profile_config(request)
        self.assertEqual(config["gen_timeline"], True)
        self.assertEqual(config["profile_step"], 1)


if __name__ == "__main__":
    unittest.main()
