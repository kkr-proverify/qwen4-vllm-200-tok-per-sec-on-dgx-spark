# SPDX-License-Identifier: Apache-2.0 (as distributed with trymirai/Qwen4-35B-A3B-S)
# Modified for the NVIDIA DGX Spark (GB10, SM121) by the dgx-spark-omarchy-qwen4s project; see patches/ for the changes.
"""Qwen4Exp model classes whose token embedding and output head are trellis matrices.

vLLM builds `embed_tokens` (VocabParallelEmbedding) and `lm_head` (ParallelLMHead) without a quantization config, so
each would allocate a bf16 [248320, 2048] table (1.02 GB) and expect it in the checkpoint. While these subclasses
construct, the two names in vLLM's Qwen4Exp modules build a trellis embedding and a head that asks our quantization
config instead. The MTP drafter gets placeholders: vLLM hands it the target's embedding and head after loading. The
classes register under vLLM's own names, so everything keyed on the architecture (the n-gram engram setup) still
applies, and they behave exactly like vLLM's unless the checkpoint is Qwen4 S. The package's n-gram table is int4
(ngram-int4/): NgramInt4Table replaces vLLM's pinned-host table.
"""

import json
from contextlib import contextmanager
from pathlib import Path

import torch
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.models.qwen4_exp.nvidia import model as qwen_model
from vllm.models.qwen4_exp.nvidia import mtp as qwen_mtp
from vllm.models.qwen4_exp.nvidia import ngram_embedding as qwen_ngram
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

from qwen4_s import ops
from qwen4_s.quant import Qwen4SConfig, device

EMBEDDING = "model.language_model.embed_tokens.weight"


class TrellisEmbedding(torch.nn.Module):
    def __init__(self, config: Qwen4SConfig) -> None:
        super().__init__()
        self.trellis = ops.register(ops.Embedding(config.package(), EMBEDDING, device()))
        ops.compile_all()

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return ops.embed_op(ids.reshape(-1), self.trellis).view(*ids.shape, -1)


class SharedPlaceholder(torch.nn.Module):
    """The drafter's embedding or head before vLLM swaps in the target's."""

    def forward(self, *args, **kwargs):
        raise AssertionError("the MTP drafter uses the target's embedding and head")


@contextmanager
def trellis_vocabulary(module, quant_config, embedding, head):
    if not isinstance(quant_config, Qwen4SConfig):
        yield
        return
    original = module.VocabParallelEmbedding, module.ParallelLMHead
    module.VocabParallelEmbedding = embedding
    module.ParallelLMHead = head
    try:
        yield
    finally:
        module.VocabParallelEmbedding, module.ParallelLMHead = original


class NgramInt4Table(torch.nn.Module):
    """vLLM's pinned-host n-gram table (Qwen4ExpPLEPinnedHostEmbedding) for an int4 table: the rows stay int4 in pinned
    host memory, and the lookup reads them through UVA and writes bf16 rows (so dequantize is a cast).

    When ops.INLINE_NGRAM is True (default on unified-memory GB10), supports_prefetch is False and forward() runs
    ngram_int4_rows inline on the current stream inside a graph-capturable custom op (no breakable_cudagraph split or
    side-stream sync)."""

    supports_prefetch = not ops.INLINE_NGRAM

    def __init__(self, directory: Path, num_embeddings: int, embedding_dim: int, *, params_dtype, padding_size, prefix,
                 embedding_method, num_ngram_heads: int, max_total_tokens: int, data_parallel_rank: int,
                 reduce_results: bool) -> None:
        super().__init__()
        del params_dtype, padding_size, prefix, embedding_method, reduce_results  # vLLM's bf16 table arguments
        assert embedding_dim == 128 and data_parallel_rank == 0, (embedding_dim, data_parallel_rank)
        self.codes, self.scales = ops.load_ngram_int4(directory)
        assert num_embeddings == len(self.codes), (num_embeddings, len(self.codes))
        self.org_vocab_size = num_embeddings  # vLLM's load_weights sizes checkpoint shards from it (the package has none)
        self.weight = self.codes  # vLLM logs the table's dtype, device and pinning
        self.codes_uva = get_accelerator_view_from_cpu_tensor(self.codes)
        self.scales_uva = get_accelerator_view_from_cpu_tensor(self.scales)
        if ops.INLINE_NGRAM:
            self._lookup_id = ops.register(ops.NgramLookup(self.codes_uva, self.scales_uva))
            self.stream = None
            self.rows = None
        else:
            self._lookup_id = None
            self.stream = torch.cuda.Stream(device=self.codes_uva.device)
            self.rows = torch.empty(max_total_tokens, num_ngram_heads, embedding_dim, dtype=torch.bfloat16,
                                    device=self.codes_uva.device)
        ops.compile_all()

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        assert self._lookup_id is not None
        return ops.ngram_int4_op(ngram_ids, self._lookup_id)

    @eager_break_during_capture
    def start_prefetch(self, ngram_ids: torch.Tensor) -> None:
        assert ngram_ids.dtype == torch.int64 and ngram_ids.is_contiguous()
        self.stream.wait_stream(torch.cuda.current_stream())
        ngram_ids.record_stream(self.stream)
        with torch.cuda.stream(self.stream):
            ops.kernel("ngram_int4_rows")(grid=(ngram_ids.numel(), 1, 1), block=(16, 1, 1),
                                          args=[self.codes_uva, self.scales_uva, ngram_ids, self.rows])

    @eager_break_during_capture
    def _finish(self, rows: torch.Tensor, output: torch.Tensor) -> None:
        torch.cuda.current_stream().wait_stream(self.stream)
        output.copy_(rows[: output.shape[0]].flatten(-2))

    def finalize_prefetch(self, total_tokens: int) -> torch.Tensor:
        output = self.rows.new_empty(total_tokens, self.rows.shape[1] * self.rows.shape[2])
        self._finish(self.rows, output)
        return output

    def dequantize(self, embeddings: torch.Tensor, output_dtype: torch.dtype) -> torch.Tensor:
        return embeddings.to(output_dtype)


@contextmanager
def int4_ngram_table(quant_config):
    """NgramInt4Table where vLLM builds its pinned-host table, reading the package's ngram-int4/ (FORMAT.md)."""
    if not isinstance(quant_config, Qwen4SConfig):
        yield
        return
    directory = Path(quant_config.package_dir, "ngram-int4")

    class device_table(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            raise AssertionError("the int4 n-gram table needs --engram-config '{\"cpu_offload\": true}'")

    class BoundNgramInt4Table(NgramInt4Table):
        def __init__(self, *args, **kwargs):
            super().__init__(directory, *args, **kwargs)

    original = qwen_ngram.Qwen4ExpPLEPinnedHostEmbedding, qwen_ngram.Qwen4ExpPLEDeviceEmbedding
    qwen_ngram.Qwen4ExpPLEPinnedHostEmbedding = BoundNgramInt4Table
    qwen_ngram.Qwen4ExpPLEDeviceEmbedding = device_table
    try:
        yield
    finally:
        qwen_ngram.Qwen4ExpPLEPinnedHostEmbedding, qwen_ngram.Qwen4ExpPLEDeviceEmbedding = original


class Qwen4SForConditionalGeneration(qwen_model.Qwen4ExpForConditionalGeneration):
    def __init__(self, *, vllm_config, prefix: str = "model") -> None:
        config = vllm_config.quant_config
        if not isinstance(config, Qwen4SConfig):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            return
        original_head = qwen_model.ParallelLMHead

        def head(vocab: int, hidden: int, prefix: str = "", **kwargs):
            kwargs["quant_config"] = config
            return original_head(vocab, hidden, prefix=prefix, **kwargs)

        trellis_index = json.load(open(Path(config.package_dir, "trellis.safetensors.index.json")))["weight_map"]
        original_embedding = qwen_model.VocabParallelEmbedding  # a bf16 embedding ships in the dense part
        embedding = (lambda *args, **kwargs: TrellisEmbedding(config)) if f"{EMBEDDING}.trellis" in trellis_index else original_embedding
        with trellis_vocabulary(qwen_model, config, embedding, head), int4_ngram_table(config):
            super().__init__(vllm_config=vllm_config, prefix=prefix)


class Qwen4SMTP(qwen_mtp.Qwen4ExpMTP):
    """Untested: the drafter's own layer is bf16; it borrows the target's trellis embedding and head."""

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        if not isinstance(vllm_config.quant_config, Qwen4SConfig):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            self._draft_top_head_id: int | None = None
            return
        trellis_index = json.load(open(Path(vllm_config.quant_config.package_dir, "trellis.safetensors.index.json")))["weight_map"]
        drafter_embedding = (lambda *args, **kwargs: SharedPlaceholder()) if f"{EMBEDDING}.trellis" in trellis_index else qwen_mtp.VocabParallelEmbedding
        with trellis_vocabulary(qwen_mtp, vllm_config.quant_config, drafter_embedding,
                                lambda *args, **kwargs: SharedPlaceholder()):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._draft_top_head_id = None

    def _init_draft_top_head(self, head_module) -> None:
        trellis_id = getattr(head_module, "trellis", None)
        if trellis_id is None:
            return
        full_head = ops.LAYERS[trellis_id]
        draft_head = ops.DraftTopHead(full_head, ops.DRAFT_VOCAB_SIZE)
        self._draft_top_head_id = ops.register(draft_head)
        mode = "trellis" if draft_head.dense is not None else "levels"
        eff_vocab = draft_head.vocab_size if draft_head.vocab_ids is not None else full_head.matrix.rows
        print(f"[qwen4_s] Initialized FR-Spec DraftTopHead: vocab={eff_vocab} mode={mode} split_ctas={ops.SPLIT_CTAS}",
              flush=True)

    def __setattr__(self, name: str, value) -> None:
        super().__setattr__(name, value)
        if name == "lm_head" and hasattr(value, "trellis"):
            self._init_draft_top_head(value)

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._draft_top_head_id is None:
            self._init_draft_top_head(self.lm_head)
        assert self._draft_top_head_id is not None, "Qwen4SMTP.get_top_tokens requires target trellis lm_head"
        return ops.draft_top_tokens_op(hidden_states.reshape(-1, hidden_states.shape[-1]).contiguous(),
                                       self._draft_top_head_id)
