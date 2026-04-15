import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from vllm.config import CompilationMode, CUDAGraphMode
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
)

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.worker.model_runner_v1 import (
    NPUModelRunner,
    _post_process_cudagraph_mode,
)


class TestNPUModelRunnerKVCache(unittest.TestCase):
    def _build_runner(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.device = torch.device("cpu")
        runner.use_sparse = False
        runner.use_sparse_c8_indexer = False
        runner.use_hybrid_blocks = False
        runner.hybrid_with_attn_and_mamba = False
        runner.runner_only_attn_layers = set()
        runner.is_kv_consumer = False
        runner.vllm_config = MagicMock()
        runner.vllm_config.kv_transfer_config = None
        runner.model_config = MagicMock()
        runner.model_config.use_mla = True
        backend = MagicMock()
        backend.get_kv_cache_shape.side_effect = lambda num_blocks, block_size, num_kv_heads, head_size: (
            2,
            num_blocks,
            block_size,
            num_kv_heads,
            head_size,
        )
        runner.attn_backend = backend
        return runner

    def test_allocate_kv_cache_uses_layer_spec_for_draft_gqa(self):
        runner = self._build_runner()
        kv_cache_spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=8,
            head_size=64,
            head_size_v=64,
            dtype=torch.float16,
        )
        kv_cache_config = KVCacheConfig(
            num_blocks=2,
            kv_cache_tensors=[KVCacheTensor(size=kv_cache_spec.page_size_bytes * 2, shared_by=["draft_attn"])],
            kv_cache_groups=[KVCacheGroupSpec(layer_names=["draft_attn"], kv_cache_spec=kv_cache_spec)],
        )

        kv_cache_raw_tensors = runner._allocate_kv_cache_tensors(kv_cache_config)
        k_cache_raw, v_cache_raw = kv_cache_raw_tensors["draft_attn"]

        self.assertEqual(k_cache_raw.numel(), kv_cache_spec.page_size_bytes)
        self.assertEqual(v_cache_raw.numel(), kv_cache_spec.page_size_bytes)

    def test_reshape_kv_cache_uses_layer_spec_for_draft_gqa(self):
        runner = self._build_runner()
        kv_cache_spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=8,
            head_size=64,
            head_size_v=64,
            dtype=torch.float16,
        )
        kv_cache_config = KVCacheConfig(
            num_blocks=2,
            kv_cache_tensors=[KVCacheTensor(size=kv_cache_spec.page_size_bytes * 2, shared_by=["draft_attn"])],
            kv_cache_groups=[KVCacheGroupSpec(layer_names=["draft_attn"], kv_cache_spec=kv_cache_spec)],
        )
        kv_cache_raw_tensors = runner._allocate_kv_cache_tensors(kv_cache_config)
        runner._kv_cache_spec_attn_group_iterator = lambda: [
            SimpleNamespace(
                kv_cache_spec=kv_cache_spec,
                backend=runner.attn_backend,
                layer_names=["draft_attn"],
            )
        ]

        kv_caches = runner._reshape_kv_cache_tensors(kv_cache_config, kv_cache_raw_tensors)
        k_cache, v_cache = kv_caches["draft_attn"]

        self.assertEqual(k_cache.shape, (2, 16, 8, 64))
        self.assertEqual(v_cache.shape, (2, 16, 8, 64))


class TestNPUModelRunnerOutputTokenIds(unittest.TestCase):
    def _build_runner(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.device = torch.device("cpu")
        runner.vllm_config = MagicMock()
        runner.model_config = MagicMock()
        return runner

    @patch("vllm_ascend.worker.model_runner_v1.lmhead_tp_enable")
    def test_sample_updates_output_token_ids_before_sampler(self, mock_lmhead_tp_enable):
        """Verify output_token_ids are updated before sampler is called"""
        mock_lmhead_tp_enable.return_value = False

        # Build input batch with historical sampled tokens
        input_batch = MagicMock()
        input_batch.sampling_metadata.output_token_ids = [
            [1, 2, 3, -1],
            [4, 5, -1],
        ]
        input_batch.num_reqs = 2
        input_batch.prev_req_id_to_index = {
            "req0": 0,
            "req1": 1,
        }
        input_batch.sampled_token_ids_cpu = torch.tensor([6, 7])
        input_batch.async_copy_ready_event = MagicMock()
        input_batch.async_copy_ready_event.synchronize = MagicMock()

        # Simulate the real behavior of InputBatch.update_async_output_token_ids
        def mock_update_output_token_ids():
            output_token_ids = input_batch.sampling_metadata.output_token_ids
            sampled_ids = input_batch.sampled_token_ids_cpu.tolist()

            for index, req_id in enumerate(input_batch.prev_req_id_to_index):
                prev_index = input_batch.prev_req_id_to_index[req_id]
                req_output = output_token_ids[index]
                if req_output and req_output[-1] == -1:
                    req_output[-1] = sampled_ids[prev_index]

        input_batch.update_async_output_token_ids.side_effect = mock_update_output_token_ids

        # Build runner and inject dependencies
        runner = self._build_runner()
        runner.input_batch = input_batch
        runner.sampler = MagicMock(return_value=MagicMock())

        # Call sample method
        logits = torch.randn(2, 32000)
        runner._sample(logits=logits, spec_decode_metadata=None)

        # Verify sampler and update_async_output_token_ids were called
        runner.sampler.assert_called_once()
        input_batch.update_async_output_token_ids.assert_called_once()

        # Verify output_token_ids were updated before sampler is called
        call_kwargs = runner.sampler.call_args[1]
        actual_sampling_metadata = call_kwargs["sampling_metadata"]
        actual_output_token_ids = actual_sampling_metadata.output_token_ids
        self.assertEqual(actual_output_token_ids[0], [1, 2, 3, 6])
        self.assertEqual(actual_output_token_ids[1], [4, 5, 7])


# ---------------------------------------------------------------------------
# Tests for _build_attn_state — attention state transition logic
# ---------------------------------------------------------------------------
class TestBuildAttnState(unittest.TestCase):
    """Cover every branch of _build_attn_state."""

    def _build_runner(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.speculative_config = None
        runner.scheduler_config = MagicMock()
        runner.scheduler_config.enable_chunked_prefill = False
        runner.decode_threshold = 1
        runner.input_batch = MagicMock()
        return runner

    # -- PrefillNoCache branch --
    def test_prefill_no_cache_all_new_requests(self):
        """All requests have zero computed tokens -> PrefillNoCache."""
        runner = self._build_runner()
        num_reqs = 3
        runner.input_batch.num_computed_tokens_cpu = np.array([0, 0, 0])
        num_scheduled = np.array([10, 20, 30])
        num_valid = np.array([10, 20, 30])

        state = runner._build_attn_state(num_reqs, num_scheduled, num_valid)
        self.assertEqual(state, AscendAttentionState.PrefillNoCache)
        self.assertEqual(runner.attn_state, AscendAttentionState.PrefillNoCache)

    def test_mtp_prefill_short_prompts_becomes_spec_decoding(self):
        """MTP with all short prompts (<= decode_threshold) -> SpecDecoding."""
        runner = self._build_runner()
        runner.speculative_config = MagicMock()
        runner.speculative_config.method = "mtp"
        runner.decode_threshold = 3
        num_reqs = 2
        runner.input_batch.num_computed_tokens_cpu = np.array([0, 0])
        num_scheduled = np.array([2, 3])
        num_valid = np.array([2, 3])

        state = runner._build_attn_state(num_reqs, num_scheduled, num_valid)
        self.assertEqual(state, AscendAttentionState.SpecDecoding)

    def test_mtp_prefill_long_prompts_stays_prefill(self):
        """MTP with some long prompts (> decode_threshold) -> PrefillNoCache."""
        runner = self._build_runner()
        runner.speculative_config = MagicMock()
        runner.speculative_config.method = "mtp"
        runner.decode_threshold = 3
        num_reqs = 2
        runner.input_batch.num_computed_tokens_cpu = np.array([0, 0])
        num_scheduled = np.array([2, 10])  # second prompt is long
        num_valid = np.array([2, 10])

        state = runner._build_attn_state(num_reqs, num_scheduled, num_valid)
        self.assertEqual(state, AscendAttentionState.PrefillNoCache)

    # -- DecodeOnly branch --
    def test_decode_only_all_single_tokens(self):
        """All requests schedule exactly 1 token -> DecodeOnly."""
        runner = self._build_runner()
        num_reqs = 3
        runner.input_batch.num_computed_tokens_cpu = np.array([10, 20, 30])
        num_scheduled = np.array([1, 1, 1])
        num_valid = np.array([1, 1, 1])

        state = runner._build_attn_state(num_reqs, num_scheduled, num_valid)
        self.assertEqual(state, AscendAttentionState.DecodeOnly)
        self.assertEqual(runner.attn_state, AscendAttentionState.DecodeOnly)

    def test_mtp_decode_becomes_spec_decoding(self):
        """MTP with all single-token decode -> SpecDecoding."""
        runner = self._build_runner()
        runner.speculative_config = MagicMock()
        runner.speculative_config.method = "mtp"
        num_reqs = 2
        runner.input_batch.num_computed_tokens_cpu = np.array([5, 10])
        num_scheduled = np.array([1, 1])
        num_valid = np.array([1, 1])

        state = runner._build_attn_state(num_reqs, num_scheduled, num_valid)
        self.assertEqual(state, AscendAttentionState.SpecDecoding)
        self.assertEqual(runner.attn_state, AscendAttentionState.SpecDecoding)

    # -- SpecDecoding / ChunkedPrefill via num_valid_tokens==1 --
    def test_spec_decoding_all_valid_one_with_spec_config(self):
        """num_valid==1 with speculative config -> SpecDecoding."""
        runner = self._build_runner()
        runner.speculative_config = MagicMock()
        runner.speculative_config.method = "eagle"
        num_reqs = 2
        runner.input_batch.num_computed_tokens_cpu = np.array([5, 10])
        num_scheduled = np.array([4, 4])
        num_valid = np.array([1, 1])

        state = runner._build_attn_state(num_reqs, num_scheduled, num_valid)
        self.assertEqual(state, AscendAttentionState.SpecDecoding)
        # Non-MTP spec decoding -> self.attn_state is ChunkedPrefill
        self.assertEqual(runner.attn_state, AscendAttentionState.ChunkedPrefill)

    def test_chunked_prefill_all_valid_one_no_spec(self):
        """num_valid==1 without spec config -> ChunkedPrefill."""
        runner = self._build_runner()
        num_reqs = 2
        runner.input_batch.num_computed_tokens_cpu = np.array([5, 10])
        num_scheduled = np.array([4, 4])
        num_valid = np.array([1, 1])

        state = runner._build_attn_state(num_reqs, num_scheduled, num_valid)
        self.assertEqual(state, AscendAttentionState.ChunkedPrefill)

    # -- ChunkedPrefill via splitfuse --
    def test_chunked_prefill_splitfuse(self):
        """enable_chunked_prefill with mixed batch -> ChunkedPrefill."""
        runner = self._build_runner()
        runner.scheduler_config.enable_chunked_prefill = True
        num_reqs = 2
        runner.input_batch.num_computed_tokens_cpu = np.array([5, 0])
        num_scheduled = np.array([10, 20])
        num_valid = np.array([10, 20])

        state = runner._build_attn_state(num_reqs, num_scheduled, num_valid)
        self.assertEqual(state, AscendAttentionState.ChunkedPrefill)

    # -- PrefillCacheHit fallback --
    def test_prefill_cache_hit(self):
        """Some computed tokens, multi-token scheduling -> PrefillCacheHit."""
        runner = self._build_runner()
        num_reqs = 2
        runner.input_batch.num_computed_tokens_cpu = np.array([5, 10])
        num_scheduled = np.array([10, 20])
        num_valid = np.array([10, 20])

        state = runner._build_attn_state(num_reqs, num_scheduled, num_valid)
        self.assertEqual(state, AscendAttentionState.PrefillCacheHit)
        self.assertEqual(runner.attn_state, AscendAttentionState.PrefillCacheHit)

    # -- attn_state field for MTP vs non-MTP --
    def test_mtp_spec_decoding_preserves_attn_state(self):
        """MTP spec decoding keeps self.attn_state = SpecDecoding."""
        runner = self._build_runner()
        runner.speculative_config = MagicMock()
        runner.speculative_config.method = "mtp"
        num_reqs = 2
        runner.input_batch.num_computed_tokens_cpu = np.array([5, 10])
        num_scheduled = np.array([1, 1])
        num_valid = np.array([1, 1])

        state = runner._build_attn_state(num_reqs, num_scheduled, num_valid)
        self.assertEqual(state, AscendAttentionState.SpecDecoding)
        self.assertEqual(runner.attn_state, AscendAttentionState.SpecDecoding)


# ---------------------------------------------------------------------------
# Tests for _sync_metadata_across_dp
# ---------------------------------------------------------------------------
class TestSyncMetadataAcrossDP(unittest.TestCase):
    """Cover dp_size==1, skip-allreduce, and full-allreduce paths."""

    def _build_runner(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.dp_size = 1
        runner.dp_rank = 0
        return runner

    def test_dp_size_one_returns_unchanged(self):
        """dp_size=1 -> (num_tokens, None, with_prefill)."""
        runner = self._build_runner()
        result = runner._sync_metadata_across_dp(num_tokens=42, with_prefill=True)
        self.assertEqual(result, (42, None, True))

    def test_dp_size_one_default_flags(self):
        """dp_size=1 with default flags -> (num_tokens, None, False)."""
        runner = self._build_runner()
        result = runner._sync_metadata_across_dp(num_tokens=10)
        self.assertEqual(result, (10, None, False))

    @patch("vllm_ascend.worker.model_runner_v1.should_skip_allreduce_across_dp_group")
    def test_skip_allreduce_returns_broadcast_tensor(self, mock_skip):
        """Skip allreduce -> uniform padding tensor."""
        mock_skip.return_value = True
        runner = self._build_runner()
        runner.dp_size = 2
        runner.dp_rank = 0
        runner.vllm_config = MagicMock()

        num_tokens, padding, with_prefill = runner._sync_metadata_across_dp(
            num_tokens=64, with_prefill=False, is_draft_model=False
        )
        self.assertEqual(num_tokens, 64)
        self.assertIsNotNone(padding)
        self.assertEqual(padding.tolist(), [64, 64])
        self.assertFalse(with_prefill)


# ---------------------------------------------------------------------------
# Tests for _sample
# ---------------------------------------------------------------------------
class TestSample(unittest.TestCase):
    """Cover _sample branches: normal, spec_decode, lmhead_tp, None logits."""

    def _build_runner(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.device = torch.device("cpu")
        runner.vllm_config = MagicMock()
        runner.model_config = MagicMock()
        return runner

    @patch("vllm_ascend.worker.model_runner_v1.lmhead_tp_enable")
    def test_sample_with_spec_decode_calls_rejection_sampler(self, mock_lmhead):
        """spec_decode_metadata provided -> rejection_sampler used."""
        mock_lmhead.return_value = False
        runner = self._build_runner()
        runner.input_batch = MagicMock()
        runner.rejection_sampler = MagicMock(return_value=MagicMock())

        logits = torch.randn(5, 32000)
        spec_meta = MagicMock()
        spec_meta.logits_indices = list(range(5))

        runner._sample(logits=logits, spec_decode_metadata=spec_meta)

        runner.rejection_sampler.assert_called_once()
        call_args = runner.rejection_sampler.call_args
        self.assertIs(call_args[0][0], spec_meta)
        self.assertIsNone(call_args[0][1])  # draft_probs
        self.assertIs(call_args[0][2], logits)

    @patch("vllm_ascend.worker.model_runner_v1.lmhead_tp_enable")
    def test_sample_lmhead_tp_slices_logits(self, mock_lmhead):
        """lmhead_tp=True -> logits sliced to num_reqs."""
        mock_lmhead.return_value = True
        runner = self._build_runner()
        runner.input_batch = MagicMock()
        runner.input_batch.num_reqs = 2
        runner.sampler = MagicMock(return_value=MagicMock())

        logits = torch.randn(5, 32000)
        runner._sample(logits=logits, spec_decode_metadata=None)

        call_kwargs = runner.sampler.call_args[1]
        self.assertEqual(call_kwargs["logits"].shape[0], 2)

    @patch("vllm_ascend.worker.model_runner_v1.lmhead_tp_enable")
    def test_sample_lmhead_tp_with_spec_decode(self, mock_lmhead):
        """lmhead_tp + spec_decode -> logits sliced to len(logits_indices)."""
        mock_lmhead.return_value = True
        runner = self._build_runner()
        runner.input_batch = MagicMock()
        runner.rejection_sampler = MagicMock(return_value=MagicMock())

        logits = torch.randn(10, 32000)
        spec_meta = MagicMock()
        spec_meta.logits_indices = [0, 1, 2]

        runner._sample(logits=logits, spec_decode_metadata=spec_meta)
        call_args = runner.rejection_sampler.call_args[0]
        self.assertEqual(call_args[2].shape[0], 3)

    @patch("vllm_ascend.worker.model_runner_v1.lmhead_tp_enable")
    def test_sample_none_logits_no_slice(self, mock_lmhead):
        """logits=None -> no slicing."""
        mock_lmhead.return_value = True
        runner = self._build_runner()
        runner.input_batch = MagicMock()
        runner.input_batch.num_reqs = 2
        runner.sampler = MagicMock(return_value=MagicMock())

        runner._sample(logits=None, spec_decode_metadata=None)
        call_kwargs = runner.sampler.call_args[1]
        self.assertIsNone(call_kwargs["logits"])

    @patch("vllm_ascend.worker.model_runner_v1.lmhead_tp_enable")
    def test_sample_none_logits_spec_decode_no_slice(self, mock_lmhead):
        """logits=None + spec_decode -> no slicing, rejection_sampler called."""
        mock_lmhead.return_value = True
        runner = self._build_runner()
        runner.input_batch = MagicMock()
        runner.rejection_sampler = MagicMock(return_value=MagicMock())

        spec_meta = MagicMock()
        spec_meta.logits_indices = [0, 1]
        runner._sample(logits=None, spec_decode_metadata=spec_meta)
        call_args = runner.rejection_sampler.call_args[0]
        self.assertIsNone(call_args[2])


# ---------------------------------------------------------------------------
# Tests for _use_aclgraph
# ---------------------------------------------------------------------------
class TestUseAclGraph(unittest.TestCase):
    """Cover the three conditions in _use_aclgraph."""

    def _build_runner(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.compilation_config = MagicMock()
        runner.model_config = MagicMock()
        return runner

    def test_aclgraph_enabled(self):
        runner = self._build_runner()
        runner.compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE
        runner.compilation_config.mode = CompilationMode.VLLM_COMPILE
        runner.model_config.enforce_eager = False
        self.assertTrue(runner._use_aclgraph())

    def test_aclgraph_disabled_by_cudagraph_none(self):
        runner = self._build_runner()
        runner.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
        runner.compilation_config.mode = CompilationMode.VLLM_COMPILE
        runner.model_config.enforce_eager = False
        self.assertFalse(runner._use_aclgraph())

    def test_aclgraph_disabled_by_enforce_eager(self):
        runner = self._build_runner()
        runner.compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE
        runner.compilation_config.mode = CompilationMode.VLLM_COMPILE
        runner.model_config.enforce_eager = True
        self.assertFalse(runner._use_aclgraph())


# ---------------------------------------------------------------------------
# Tests for _post_process_cudagraph_mode (module-level function)
# ---------------------------------------------------------------------------
class TestPostProcessCudagraphMode(unittest.TestCase):
    def test_all_same_mode(self):
        tensor = torch.zeros(2, 3, dtype=torch.int32)
        tensor[1, :] = 2
        self.assertEqual(_post_process_cudagraph_mode(tensor), 2)

    def test_one_rank_none(self):
        """One rank NONE (0) -> returns 0."""
        tensor = torch.zeros(2, 3, dtype=torch.int32)
        tensor[1, 0] = 2
        tensor[1, 1] = 0
        tensor[1, 2] = 1
        self.assertEqual(_post_process_cudagraph_mode(tensor), 0)

    def test_mixed_nonzero_modes(self):
        """PIECEWISE(1) and FULL(2) -> min=1."""
        tensor = torch.zeros(2, 3, dtype=torch.int32)
        tensor[1, 0] = 2
        tensor[1, 1] = 1
        tensor[1, 2] = 2
        self.assertEqual(_post_process_cudagraph_mode(tensor), 1)

    def test_single_rank(self):
        tensor = torch.zeros(2, 1, dtype=torch.int32)
        tensor[1, 0] = 1
        self.assertEqual(_post_process_cudagraph_mode(tensor), 1)


# ---------------------------------------------------------------------------
# Tests for _sync_batch_across_dp
# ---------------------------------------------------------------------------
class TestSyncBatchAcrossDP(unittest.TestCase):
    def _build_runner(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.dp_size = 1
        runner.dp_rank = 0
        runner.vllm_config = MagicMock()
        return runner

    def test_dp_size_one_returns_early(self):
        runner = self._build_runner()
        result = runner._sync_batch_across_dp(num_tokens_padded=32, cudagraph_mode=1)
        self.assertEqual(result, (False, None, 1))

    @patch("vllm_ascend.worker.model_runner_v1.should_skip_allreduce_across_dp_group")
    def test_skip_allreduce(self, mock_skip):
        mock_skip.return_value = True
        runner = self._build_runner()
        runner.dp_size = 2
        runner.dp_rank = 0
        should_ubatch, padding, mode = runner._sync_batch_across_dp(num_tokens_padded=64, cudagraph_mode=2)
        self.assertFalse(should_ubatch)
        self.assertEqual(padding.tolist(), [64, 64])
        self.assertEqual(mode, 2)


# ---------------------------------------------------------------------------
# Tests for _pad_for_sequence_parallelism
# ---------------------------------------------------------------------------
class TestPadForSequenceParallelism(unittest.TestCase):
    def _build_runner(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.vllm_config = MagicMock()
        runner.vllm_config.parallel_config.tensor_parallel_size = 4
        return runner

    @patch("vllm_ascend.worker.model_runner_v1.enable_sp_by_pass")
    @patch("vllm_ascend.worker.model_runner_v1.enable_sp")
    def test_no_sp_no_padding(self, mock_sp, mock_bypass):
        mock_sp.return_value = False
        mock_bypass.return_value = False
        runner = self._build_runner()
        self.assertEqual(runner._pad_for_sequence_parallelism(17), 17)

    @patch("vllm_ascend.worker.model_runner_v1.enable_sp_by_pass")
    @patch("vllm_ascend.worker.model_runner_v1.enable_sp")
    def test_sp_pads_to_tp_multiple(self, mock_sp, mock_bypass):
        mock_sp.return_value = True
        mock_bypass.return_value = False
        runner = self._build_runner()
        self.assertEqual(runner._pad_for_sequence_parallelism(17), 20)

    @patch("vllm_ascend.worker.model_runner_v1.enable_sp_by_pass")
    @patch("vllm_ascend.worker.model_runner_v1.enable_sp")
    def test_sp_already_aligned(self, mock_sp, mock_bypass):
        mock_sp.return_value = True
        mock_bypass.return_value = False
        runner = self._build_runner()
        self.assertEqual(runner._pad_for_sequence_parallelism(20), 20)

    @patch("vllm_ascend.worker.model_runner_v1.enable_sp_by_pass")
    @patch("vllm_ascend.worker.model_runner_v1.enable_sp")
    def test_sp_bypass_pads_to_tp_multiple(self, mock_sp, mock_bypass):
        mock_sp.return_value = False
        mock_bypass.return_value = True
        runner = self._build_runner()
        self.assertEqual(runner._pad_for_sequence_parallelism(5), 8)


# ---------------------------------------------------------------------------
# Tests for get_model
# ---------------------------------------------------------------------------
class TestGetModel(unittest.TestCase):
    def test_get_model_returns_raw_model(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        mock_model = MagicMock()
        mock_model.__class__ = type("RegularModel", (), {})
        runner.model = mock_model
        self.assertIs(runner.get_model(), mock_model)

    def test_get_model_unwraps_aclgraph(self):
        """When model is ACLGraphWrapper, unwrap() is returned."""
        from vllm_ascend.worker.model_runner_v1 import ACLGraphWrapper

        runner = NPUModelRunner.__new__(NPUModelRunner)
        inner_model = MagicMock()

        # Create an object that passes isinstance(obj, ACLGraphWrapper)
        wrapper = MagicMock(spec=ACLGraphWrapper)
        wrapper.unwrap.return_value = inner_model
        runner.model = wrapper
        self.assertIs(runner.get_model(), inner_model)


# ---------------------------------------------------------------------------
# Tests for _bookkeeping_sync
# ---------------------------------------------------------------------------
class TestBookkeepingSync(unittest.TestCase):
    """Cover sync vs async scheduling paths."""

    def _build_runner(self, use_async=False, num_spec_tokens=0):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.device = torch.device("cpu")
        runner.use_async_scheduling = use_async
        runner.num_spec_tokens = num_spec_tokens
        runner.max_model_len = 1024
        runner.num_discarded_requests = 0
        runner.discard_request_indices = MagicMock()
        runner.discard_request_indices.np = np.array([], dtype=np.int64)

        input_batch = MagicMock()
        input_batch.req_ids = ["req0", "req1"]
        input_batch.req_id_to_index = {"req0": 0, "req1": 1}
        input_batch.generators = {}
        input_batch.num_tokens_no_spec = np.array([5, 10])
        input_batch.num_tokens = np.array([5, 10])
        input_batch.token_ids_cpu = np.zeros((2, 1024), dtype=np.int64)
        input_batch.is_token_ids = np.zeros((2, 1024), dtype=bool)
        input_batch.vocab_size = 32000
        runner.input_batch = input_batch

        runner.requests = {
            "req0": MagicMock(output_token_ids=[]),
            "req1": MagicMock(output_token_ids=[]),
        }
        runner._to_list = lambda x: x.tolist() if hasattr(x, "tolist") else list(x)
        runner._get_prompt_logprobs_dict = MagicMock(return_value={})
        return runner

    def test_sync_scheduling_single_token(self):
        """Sync path with max_gen_len==1 -> _to_list produces valid tokens."""
        runner = self._build_runner(use_async=False)

        sampler_output = MagicMock()
        sampler_output.sampled_token_ids = torch.tensor([[42], [99]])
        sampler_output.logprobs_tensors = None

        scheduler_output = MagicMock()
        scheduler_output.num_scheduled_tokens = {"req0": 1, "req1": 1}
        scheduler_output.total_num_scheduled_tokens = 2

        result = runner._bookkeeping_sync(scheduler_output, sampler_output, None, torch.zeros(2, 8), 2, None)
        logprobs_lists, valid_sampled, prompt_logprobs, req_ids, req_id_to_idx, invalid = result
        self.assertEqual(valid_sampled, [[42], [99]])
        self.assertIsNone(logprobs_lists)
        self.assertEqual(invalid, [])

    def test_async_scheduling_stores_prev_sampled(self):
        """Async path caches prev_sampled_token_ids."""
        runner = self._build_runner(use_async=True, num_spec_tokens=0)

        sampler_output = MagicMock()
        sampler_output.sampled_token_ids = torch.tensor([[42], [99]])
        sampler_output.logprobs_tensors = None

        scheduler_output = MagicMock()
        scheduler_output.num_scheduled_tokens = {"req0": 1, "req1": 1}
        scheduler_output.total_num_scheduled_tokens = 2

        result = runner._bookkeeping_sync(scheduler_output, sampler_output, None, torch.zeros(2, 8), 2, None)
        _, valid_sampled, _, _, _, _ = result
        self.assertEqual(valid_sampled, [])
        self.assertTrue(torch.equal(runner.input_batch.prev_sampled_token_ids, sampler_output.sampled_token_ids))

    def test_async_scheduling_builds_prev_req_id_to_index(self):
        """Async path builds prev_req_id_to_index from current req_ids."""
        runner = self._build_runner(use_async=True, num_spec_tokens=0)

        sampler_output = MagicMock()
        sampler_output.sampled_token_ids = torch.tensor([[42], [99]])
        sampler_output.logprobs_tensors = None

        scheduler_output = MagicMock()
        scheduler_output.num_scheduled_tokens = {"req0": 1, "req1": 1}
        scheduler_output.total_num_scheduled_tokens = 2

        runner._bookkeeping_sync(scheduler_output, sampler_output, None, torch.zeros(2, 8), 2, None)
        self.assertEqual(runner.input_batch.prev_req_id_to_index, {"req0": 0, "req1": 1})

    def test_sync_scheduling_updates_token_ids_cpu(self):
        """Sync path writes sampled tokens into token_ids_cpu."""
        runner = self._build_runner(use_async=False)

        sampler_output = MagicMock()
        sampler_output.sampled_token_ids = torch.tensor([[42], [99]])
        sampler_output.logprobs_tensors = None

        scheduler_output = MagicMock()
        scheduler_output.num_scheduled_tokens = {"req0": 1, "req1": 1}
        scheduler_output.total_num_scheduled_tokens = 2

        runner._bookkeeping_sync(scheduler_output, sampler_output, None, torch.zeros(2, 8), 2, None)
        # req0 had num_tokens_no_spec=5, so token_ids_cpu[0, 5] should be 42
        self.assertEqual(runner.input_batch.token_ids_cpu[0, 5], 42)
        # req1 had num_tokens_no_spec=10, so token_ids_cpu[1, 10] should be 99
        self.assertEqual(runner.input_batch.token_ids_cpu[1, 10], 99)

    def test_async_scheduling_writes_placeholder_minus_one(self):
        """Async path writes -1 placeholder into token_ids_cpu."""
        runner = self._build_runner(use_async=True, num_spec_tokens=0)

        sampler_output = MagicMock()
        sampler_output.sampled_token_ids = torch.tensor([[42], [99]])
        sampler_output.logprobs_tensors = None

        scheduler_output = MagicMock()
        scheduler_output.num_scheduled_tokens = {"req0": 1, "req1": 1}
        scheduler_output.total_num_scheduled_tokens = 2

        runner._bookkeeping_sync(scheduler_output, sampler_output, None, torch.zeros(2, 8), 2, None)
        self.assertEqual(runner.input_batch.token_ids_cpu[0, 5], -1)
        self.assertEqual(runner.input_batch.token_ids_cpu[1, 10], -1)


# ---------------------------------------------------------------------------
# Tests for _init_device_properties and use_cp
# ---------------------------------------------------------------------------
class TestSimpleProperties(unittest.TestCase):
    def test_init_device_properties_sets_num_sms_none(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner._init_device_properties()
        self.assertIsNone(runner.num_sms)

    def test_use_cp_true(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.pcp_size = 2
        runner.dcp_size = 1
        self.assertTrue(runner.use_cp)

    def test_use_cp_false(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.pcp_size = 1
        runner.dcp_size = 1
        self.assertFalse(runner.use_cp)

    def test_use_cp_dcp_triggers(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.pcp_size = 1
        runner.dcp_size = 2
        self.assertTrue(runner.use_cp)


if __name__ == "__main__":
    unittest.main()
