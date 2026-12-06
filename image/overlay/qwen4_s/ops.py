# SPDX-License-Identifier: Apache-2.0 (as distributed with trymirai/Qwen4-35B-A3B-S)
# Modified for the NVIDIA DGX Spark (GB10, SM121) by the dgx-spark-omarchy-qwen4s project; see patches/ for the changes.
"""Qwen4 S trellis layers on CUDA: runtime-compiled kernels (kernels.cu) behind torch custom ops.

A stored matrix (FORMAT.md) is moved to the GPU once, re-laid out as interleaved big-endian words (kernels.cu). Per call
the input is rotated and quantized to two int8 planes once, then:
  linear / head:  resident as level bytes, decoded once at load (decoding the trellis per call is ALU-bound, ~2.5x
                  slower at one token than reading bytes); 1 token: levels_gemv (dp4a); 2-8 tokens: levels_mma (int8
                  tensor cores, as fast at 8 tokens as at 1); longer: cuBLAS int8 GEMM.
  routed experts: trellis words (kept compressed: decoded per call); <= PAIR_TOKENS tokens: the (token, expert) pairs
                  grouped by expert (moe_route), each expert's chunks decoded once for its pairs, then silu * up,
                  rotation, the down gemv the same way and the weighted sum; longer: every expert decoded to bf16 once
                  and one torch._grouped_mm per matrix. A slot whose expert id is -1 (vLLM's "no expert", e.g. in
                  CUDA-graph warmup) contributes nothing.
All paths but the bf16 grouped one finish the same exact int32 dot products, so a token's output does not depend on its
batch.
"""

import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch
from safetensors import safe_open

from qwen4_s.package import Matrix, Package, tape_bytes

SOURCE = (Path(__file__).parent / "kernels.cu").read_text()
LEVELS_TOKENS = 8  # cuBLAS int8 GEMM needs 2 tokens > 16 rows; levels_mma takes up to 8 tokens (N = 8)
PAIR_TOKENS = 128  # 128 * topk(8) = 1024, fits moe_route's 1024-thread CTA and covers DFlash2 CUDA-graph captures
TRANSFORM_THREADS = {2048: 128, 4096: 256, 512: 32}  # kernels.cu TRANSFORM(..., WARPS): 32 WARPS
SPLIT_CTAS = int(os.environ.get("QWEN4S_SPLIT_CTAS", "96"))  # tuned for GB10's 48 SMs (2 CTAs/SM)
TRELLIS_DENSE = os.environ.get("QWEN4S_TRELLIS_DENSE", "1") == "1"  # on-the-fly trellis decode for tokens <= 8
INLINE_NGRAM = os.environ.get("QWEN4S_INLINE_NGRAM", "1") == "1"  # graph-capturable inline UVA n-gram lookup
DRAFT_VOCAB_SIZE = int(os.environ.get("QWEN4S_DRAFT_VOCAB_SIZE", "65536"))  # FR-Spec draft vocab size (0 = full)
HC_INT8 = os.environ.get("QWEN4S_HC_INT8", "0") == "1"  # quality-gated per-row W8A16 HC projections (default OFF)


@cache
def module() -> "torch.cuda._utils._CudaModule":
    binary, _ = torch.cuda._utils._nvrtc_compile(SOURCE, "levels", nvcc_options=["-std=c++17"])
    return torch.cuda._utils._cuda_load_module(binary)


@cache
def kernel(name: str):
    return getattr(module(), name)


def compile_all() -> None:
    """Compile and look up every kernel up front, so nothing compiles during CUDA graph capture."""
    names = [f"{kind}_{n}" for kind in ("transform", "rotate") for n in TRANSFORM_THREADS]
    names += ["act_transform_512", "act_rotate_512", "moe_route", "moe_combine", "levels", "expert_dequant", "embed_rows",
              "decode_rows", "ngram_int4_rows"]
    names += [f"moe_gemv_{site}_{pairs}" for site in ("gate_up", "down") for pairs in ("p1", "p4", "p8")]
    names += [f"prefill_output_{out}" for out in ("bf16", "f32")]
    names += [f"{kind}_{out}" for kind in ("levels_gemv", "levels_mma") for out in ("bf16", "f32")]
    names += [f"trellis_dense_{out}_m{m}" for out in ("bf16", "f32") for m in (1, 2, 3, 4, 8)]
    names += [f"trellis_dense_mma_{out}" for out in ("bf16", "f32")]
    names += [f"hc_down_silu_int8_m{m}" for m in (1, 2, 3, 4, 8)]
    names += ["hc_up_gate_mix_int8_mma"]
    for name in names:
        kernel(name)


def row_words(cols: int, bits: int) -> int:
    return (16 + (cols // 2 - 1) * bits + 31) // 32


def kernel_words(tapes: torch.Tensor, rows: int, cols: int, bits: int) -> torch.Tensor:
    """Byte tapes [rows * tape_bytes] -> int32 words [rows / 32, W, 32]: each row's stream as big-endian words, 32 rows
    interleaved per word."""
    assert rows % 32 == 0
    stride, words = tape_bytes(cols, bits), row_words(cols, bits)
    padded = torch.zeros(rows, 4 * words, dtype=torch.uint8, device=tapes.device)
    padded[:, :stride] = tapes.view(rows, stride)
    big_endian = padded.view(rows, words, 4).flip(-1).contiguous().view(torch.int32).view(rows, words)
    return big_endian.view(rows // 32, 32, words).transpose(1, 2).contiguous()


@dataclass
class Stored:
    """A stored matrix (E = 1) or expert stack in kernel layout."""

    rows: int
    cols: int
    bits: list[int]
    words: torch.Tensor  # int32, all experts' kernel words back to back
    word_offset: torch.Tensor  # int64 [E]: first word of each expert
    bits_gpu: torch.Tensor  # uint8 [E]
    scales: torch.Tensor  # float32 [E, rows]

    @staticmethod
    def load(matrix: Matrix, device: torch.device) -> "Stored":
        tapes = matrix.tapes.to(device)
        parts, offsets, total = [], [], 0
        for expert, bits in enumerate(matrix.bits):
            size = matrix.rows * tape_bytes(matrix.cols, bits)
            part = kernel_words(tapes[matrix.offsets[expert] : matrix.offsets[expert] + size], matrix.rows, matrix.cols, bits)
            parts.append(part.view(-1))
            offsets.append(total)
            total += part.numel()
        parts.append(torch.zeros(32, dtype=torch.int32, device=device))  # the last chunk's next-word read stays in bounds
        return Stored(matrix.rows, matrix.cols, matrix.bits, torch.cat(parts),
                      torch.tensor(offsets, dtype=torch.int64, device=device),
                      torch.tensor(matrix.bits, dtype=torch.uint8, device=device), matrix.scales.to(device))

    @staticmethod
    def stack(blocks: list["Stored"]) -> "Stored":
        """Row blocks that read the same input (E = 1, same cols and T) as one matrix: one kernel launch."""
        first = blocks[0]
        assert all(len(b.bits) == 1 and b.bits == first.bits and b.cols == first.cols for b in blocks)
        words = torch.cat([b.words[:-32] for b in blocks] + [first.words[-32:]])  # one zero pad at the end
        return Stored(sum(b.rows for b in blocks), first.cols, first.bits, words, first.word_offset, first.bits_gpu,
                      torch.cat([b.scales for b in blocks], dim=1))


class Rotation:
    """x_rot = R (signs * x), R = kron(H, Q), quantized (transform_<cols>) or as bf16 (rotate_<cols>)."""

    def __init__(self, package: Package, cols: int, device: torch.device) -> None:
        signs, q = package.rotation(cols)
        self.cols = cols
        self.signs = signs.to(device)
        self.small_q = q.reshape(-1).contiguous().to(device)

    def quantize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert x.data_ptr() % 16 == 0  # the transform kernels load x in vectors
        tokens = x.shape[0]
        q = torch.empty(tokens, self.cols // 4, 2, dtype=torch.int32, device=x.device)
        stats = torch.empty(tokens, 8, dtype=torch.float32, device=x.device)
        kernel(f"transform_{self.cols}")(grid=(tokens, 1, 1), block=(TRANSFORM_THREADS[self.cols], 1, 1),
                                         args=[x, self.signs, self.small_q, q, stats])
        return q, stats

    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        assert x.data_ptr() % 16 == 0
        out = torch.empty_like(x)
        kernel(f"rotate_{self.cols}")(grid=(x.shape[0], 1, 1), block=(TRANSFORM_THREADS[self.cols], 1, 1),
                                      args=[x, self.signs, self.small_q, out])
        return out


@cache
def rotation(package: Package, cols: int, device: torch.device) -> Rotation:
    return Rotation(package, cols, device)


def planes(q: torch.Tensor) -> torch.Tensor:
    """q [tokens, cols / 4, 2] words -> int8 [2 * tokens, cols]: plane 0 of every token, then plane 1."""
    tokens, groups, _ = q.shape
    return q.permute(2, 0, 1).contiguous().view(torch.int8).view(2 * tokens, 4 * groups)


class Resident:
    """A matrix as level + 54 bytes [rows, cols] (int8), with its row scales [rows]. levels_gemv (32-row CTAs) and
    levels_mma (16-row CTAs) cut the columns into split_one / split_few slices when the matrix has too few row blocks to
    fill the GPU; acc and counter are the slices' int32 sums and arrival counts (zero between calls; the kernels reset
    them)."""

    def __init__(self, levels: torch.Tensor, scales: torch.Tensor) -> None:
        self.rows, self.cols = levels.shape
        self.levels, self.scales = levels, scales
        self.split_one = max(1, min(-(-SPLIT_CTAS // (self.rows // 32)), self.cols // 16 // 128))  # >= 4 steps a lane
        self.split_few = max(1, min(-(-SPLIT_CTAS // (self.rows // 16)), self.cols // 64 // 8))  # >= 1 span a warp
        used = max(self.split_one, self.split_few) > 1  # unsplit calls never touch them
        self.acc = torch.zeros(LEVELS_TOKENS, 2, self.rows * used, dtype=torch.int32, device=levels.device)
        self.counter = torch.zeros(self.rows // 16 * used, dtype=torch.int32, device=levels.device)

    @staticmethod
    def decode(block: Stored) -> "Resident":
        """A stored matrix (E = 1) decoded once."""
        assert len(block.bits) == 1
        levels = torch.empty(block.rows, block.cols, dtype=torch.int8, device=block.words.device)
        kernel("levels")(grid=(block.rows // 32, 1, 1), block=(256, 1, 1),
                         args=[block.words, block.bits[0], block.cols, levels])
        return Resident(levels, block.scales[0].contiguous())


def matmul(x: torch.Tensor, rotate: Rotation, matrix: Resident, dtype: torch.dtype) -> torch.Tensor:
    """[tokens, matrix.rows] (bf16 or float32) = the matrix applied to x."""
    tokens = x.shape[0]
    suffix = {torch.bfloat16: "bf16", torch.float32: "f32"}[dtype]
    out = torch.empty(tokens, matrix.rows, dtype=dtype, device=x.device)
    q, stats = rotate.quantize(x)
    if tokens == 1:
        kernel(f"levels_gemv_{suffix}")(grid=(matrix.rows // 32, matrix.split_one, 1), block=(256, 1, 1),
                                        args=[matrix.levels, matrix.cols, matrix.scales, q, stats, out, matrix.acc,
                                              matrix.counter])
        return out
    if tokens <= LEVELS_TOKENS:
        kernel(f"levels_mma_{suffix}")(grid=(matrix.rows // 16, matrix.split_few, 1), block=(256, 1, 1),
                                       args=[matrix.levels, matrix.cols, matrix.scales, q, tokens, stats, out,
                                             matrix.acc, matrix.counter])
        return out
    products = torch._int_mm(planes(q), matrix.levels.t())
    kernel(f"prefill_output_{suffix}")(grid=(-(-matrix.rows // 256), tokens, 1), block=(256, 1, 1),
                                       args=[products, tokens, matrix.rows, matrix.scales, stats, out])
    return out


class TrellisDense:
    """A stored dense matrix (E = 1) kept in compressed trellis words for on-the-fly decode (tokens <= 8)."""

    def __init__(self, stored: Stored) -> None:
        assert len(stored.bits) == 1 and stored.rows % 32 == 0 and stored.cols % 64 == 0
        self.stored = stored
        self.rows, self.cols = stored.rows, stored.cols
        self.bits = stored.bits[0]
        self.scales = stored.scales[0].contiguous()
        chunks = self.cols // 64
        self.split = max(1, min(-(-SPLIT_CTAS // (self.rows // 32)), max(1, chunks // 8)))
        used = self.split > 1
        dev = stored.words.device
        self.acc = torch.zeros(LEVELS_TOKENS, 2, self.rows * used, dtype=torch.int32, device=dev)
        self.counter = torch.zeros(self.rows // 32 * used, dtype=torch.int32, device=dev)


def trellis_matmul(x: torch.Tensor, rotate: Rotation, dense: TrellisDense, dtype: torch.dtype) -> torch.Tensor:
    """[tokens, dense.rows] (bf16 or float32) computed directly from compressed trellis words (1 <= tokens <= 8)."""
    tokens = x.shape[0]
    suffix = {torch.bfloat16: "bf16", torch.float32: "f32"}[dtype]
    out = torch.empty(tokens, dense.rows, dtype=dtype, device=x.device)
    q, stats = rotate.quantize(x)
    kname = f"trellis_dense_{suffix}_m1" if tokens == 1 else f"trellis_dense_mma_{suffix}"
    kernel(kname)(
        grid=(dense.rows // 32, dense.split, 1),
        block=(256, 1, 1),
        args=[dense.stored.words, dense.bits, dense.cols, dense.scales, q, tokens, stats, out, dense.acc,
              dense.counter],
    )
    return out


class Linear:
    """vLLM's fused linear: the stored matrices of its row blocks, stacked (they share one input)."""

    def __init__(self, package: Package, names: list[str], device: torch.device) -> None:
        stored = Stored.stack([Stored.load(package.matrix(name), device) for name in names])
        self.matrix = Resident.decode(stored)
        self.dense = TrellisDense(stored) if TRELLIS_DENSE else None
        self.rotation = rotation(package, self.matrix.cols, device)
        self.out_features = self.matrix.rows

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.dense is not None and 1 <= x.shape[0] <= LEVELS_TOKENS:
            return trellis_matmul(x, self.rotation, self.dense, torch.bfloat16)
        return matmul(x, self.rotation, self.matrix, torch.bfloat16)


class Head:
    """lm_head: float32 logits (the MTP drafter shares it)."""

    def __init__(self, package: Package, name: str, device: torch.device) -> None:
        stored = Stored.load(package.matrix(name), device)
        self.matrix = Resident.decode(stored)
        self.dense = TrellisDense(stored) if TRELLIS_DENSE else None
        self.rotation = rotation(package, self.matrix.cols, device)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.dense is not None and 1 <= x.shape[0] <= LEVELS_TOKENS:
            return trellis_matmul(x, self.rotation, self.dense, torch.float32)
        return matmul(x, self.rotation, self.matrix, torch.float32)


class DraftTopHead:
    """FR-Spec reduced-vocabulary draft head returning mapped argmax token IDs (int64) in full vocab space.

    Selects the first (vocab_size - 64) BPE tokens [0 .. vocab_size-64) plus the 32-aligned special-token block
    [248032 .. 248096) covering all 33 Qwen4 special tokens (<|im_end|>, <think>, </think>, <tool_call>, etc.).
    """

    SPECIAL_START = 248032  # 7751 * 32; covers all added_tokens 248044..248076
    SPECIAL_END = 248096    # 7753 * 32 (64 rows)

    def __init__(self, full_head: Head, vocab_size: int) -> None:
        self.full_head = full_head
        self.vocab_size = vocab_size
        if vocab_size <= 0 or vocab_size >= full_head.matrix.rows:
            self.vocab_ids = None
            self.matrix = None
            self.dense = None
            self.rotation = full_head.rotation
            return
        assert vocab_size % 32 == 0 and vocab_size >= 128 and vocab_size <= self.SPECIAL_START + 64, vocab_size
        prefix_rows = vocab_size - (self.SPECIAL_END - self.SPECIAL_START)
        dev = full_head.matrix.levels.device
        self.vocab_ids = torch.cat([
            torch.arange(0, prefix_rows, dtype=torch.int64, device=dev),
            torch.arange(self.SPECIAL_START, self.SPECIAL_END, dtype=torch.int64, device=dev),
        ])
        sub_levels = torch.cat([
            full_head.matrix.levels[:prefix_rows],
            full_head.matrix.levels[self.SPECIAL_START : self.SPECIAL_END],
        ], dim=0).contiguous()
        sub_scales = torch.cat([
            full_head.matrix.scales[:prefix_rows],
            full_head.matrix.scales[self.SPECIAL_START : self.SPECIAL_END],
        ], dim=0).contiguous()
        self.matrix = Resident(sub_levels, sub_scales)
        self.rotation = full_head.rotation
        if full_head.dense is not None:
            s = full_head.dense.stored
            w_group = row_words(s.cols, s.bits[0]) * 32
            g_pre = prefix_rows // 32
            g_sp0 = self.SPECIAL_START // 32
            g_sp1 = self.SPECIAL_END // 32
            sub_words = torch.cat([
                s.words[: g_pre * w_group],
                s.words[g_sp0 * w_group : g_sp1 * w_group],
                torch.zeros(32, dtype=torch.int32, device=dev),
            ])
            sub_stored = Stored(vocab_size, s.cols, s.bits, sub_words, s.word_offset, s.bits_gpu,
                                sub_scales.unsqueeze(0))
            self.dense = TrellisDense(sub_stored)
        else:
            self.dense = None

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax

        if self.vocab_ids is None:
            return greedy_argmax(self.full_head(x))
        if self.dense is not None and 1 <= x.shape[0] <= LEVELS_TOKENS:
            logits = trellis_matmul(x, self.rotation, self.dense, torch.float32)
        else:
            logits = matmul(x, self.rotation, self.matrix, torch.float32)
        idx = greedy_argmax(logits)
        return self.vocab_ids.index_select(0, idx)


    def topk(self, x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (global_ids [T, k] int64, values [T, k] float32) for DFlash2 candidate selection."""
        if self.vocab_ids is None:
            logits = self.full_head(x)
            vals, ids = torch.topk(logits, k, dim=-1)
            return ids.to(torch.int64), vals.float()
        if self.dense is not None and 1 <= x.shape[0] <= LEVELS_TOKENS:
            logits = trellis_matmul(x, self.rotation, self.dense, torch.float32)
        else:
            logits = matmul(x, self.rotation, self.matrix, torch.float32)
        vals, local_ids = torch.topk(logits, k, dim=-1)
        global_ids = self.vocab_ids.index_select(0, local_ids.reshape(-1)).view_as(local_ids)
        return global_ids, vals.float()


class HCInt8Down:
    """Per-row symmetric W8A16 HC down (+ optional inject) projection with fused SiLU."""

    def __init__(self, weight: torch.Tensor, rank: int, hc_count: int, use_combine: bool) -> None:
        self.rank = rank
        self.hc_count = hc_count
        self.use_combine = use_combine
        self.n_rows = rank + hc_count if use_combine else rank
        self.cols = weight.shape[1]
        w = weight[: self.n_rows].float()
        max_abs = w.abs().amax(dim=-1).clamp(min=1e-8)
        self.scales = (max_abs / 127.0).contiguous()
        self.w_q = (w / self.scales[:, None]).round().clamp(-127, 127).to(torch.int8).contiguous()

    def __call__(self, xn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = xn.shape[0]
        tag = f"m{tokens}" if tokens <= 4 else "m8"
        out_low = torch.empty(tokens, self.rank, dtype=torch.bfloat16, device=xn.device)
        out_inj = torch.empty(tokens, self.hc_count if self.use_combine else 1, dtype=torch.bfloat16, device=xn.device)
        kernel(f"hc_down_silu_int8_{tag}")(
            grid=(self.n_rows, 1, 1),
            block=(256, 1, 1),
            args=[xn.contiguous(), self.w_q, self.scales, self.cols, self.rank, self.hc_count, tokens,
                  out_low, out_inj],
        )
        return out_low, out_inj


class HCInt8Up:
    """Per-row symmetric W8A16 HC up projection + fused sigmoid + 4-stream gated mean."""

    def __init__(self, weight: torch.Tensor, hidden: int) -> None:
        assert weight.shape == (4 * hidden, 256), weight.shape
        self.hidden = hidden
        w = weight.float()
        max_abs = w.abs().amax(dim=-1).clamp(min=1e-8)
        self.scales = (max_abs / 127.0).contiguous()
        self.w_q = (w / self.scales[:, None]).round().clamp(-127, 127).to(torch.int8).contiguous()

    def __call__(self, low: torch.Tensor, xn: torch.Tensor) -> torch.Tensor:
        tokens = low.shape[0]
        out = torch.empty(tokens, self.hidden, dtype=torch.bfloat16, device=xn.device)
        kernel("hc_up_gate_mix_int8_mma")(
            grid=(self.hidden // 16, 1, 1),
            block=(128, 1, 1),
            args=[low.contiguous(), xn.contiguous(), self.w_q, self.scales, self.hidden, tokens, out],
        )
        return out


class NgramLookup:
    """Graph-capturable inline UVA lookup for int4 n-gram tables."""

    def __init__(self, codes_uva: torch.Tensor, scales_uva: torch.Tensor) -> None:
        self.codes_uva = codes_uva
        self.scales_uva = scales_uva

    def __call__(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        ids = ngram_ids.contiguous()
        out = torch.empty(*ids.shape, 128, dtype=torch.bfloat16, device=ids.device)
        if ids.numel() > 0:
            kernel("ngram_int4_rows")(grid=(ids.numel(), 1, 1), block=(16, 1, 1),
                                      args=[self.codes_uva, self.scales_uva, ids, out])
        return out


class Experts:
    """Routed experts of one layer: gate_up [256, 1024, 2048] and down [256, 2048, 512]."""

    def __init__(self, package: Package, prefix: str, device: torch.device) -> None:
        self.gate_up = Stored.load(package.matrix(f"{prefix}.gate_up_proj"), device)
        self.down = Stored.load(package.matrix(f"{prefix}.down_proj"), device)
        self.rotate_in = rotation(package, self.gate_up.cols, device)
        self.rotate_down = rotation(package, self.down.cols, device)
        self.identity = torch.arange(1025, dtype=torch.int32, device=device)  # one token: each pair its own group

    def __call__(self, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
        if x.shape[0] <= PAIR_TOKENS:
            return self.pairs(x, topk_weights, topk_ids)
        return self.grouped(x, topk_weights, topk_ids)

    def pairs(self, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
        tokens, topk = topk_ids.shape
        count = tokens * topk
        assert topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()  # the kernels read vLLM's ids in place
        assert count <= 1024  # moe_route's one CTA
        if tokens == 1:  # top-k experts are distinct: every pair is its own group
            group_expert, group_start, order, pairs = topk_ids, self.identity[: count + 1], self.identity[:count], "p1"
        else:
            pairs = "p8" if tokens >= 5 else "p4"
            order = torch.empty(count, dtype=torch.int32, device=x.device)
            group_expert = torch.empty(count, dtype=torch.int32, device=x.device)
            group_start = torch.empty(count + 1, dtype=torch.int32, device=x.device)
            kernel("moe_route")(grid=(1, 1, 1), block=(1024, 1, 1),
                                args=[topk_ids, count, order, group_expert, group_start])
        q, stats = self.rotate_in.quantize(x)
        g, d, r = self.gate_up, self.down, self.rotate_down
        gu_block = 256 if pairs == "p1" else 128
        dn_block = 64 if pairs == "p8" else 128
        gate_up = torch.empty(count, g.rows, dtype=torch.bfloat16, device=x.device)
        kernel(f"moe_gemv_gate_up_{pairs}")(grid=(g.rows // 32, count, 1), block=(gu_block, 1, 1),
                                            args=[g.words, g.word_offset, g.bits_gpu, g.scales, group_expert,
                                                  group_start, order, topk, q, stats, gate_up])
        down_q = torch.empty(count, d.cols // 4, 2, dtype=torch.int32, device=x.device)
        down_stats = torch.empty(count, 8, dtype=torch.float32, device=x.device)
        kernel("act_transform_512")(grid=(count, 1, 1), block=(32, 1, 1),
                                    args=[gate_up, r.signs, r.small_q, down_q, down_stats])
        y = torch.empty(count, d.rows, dtype=torch.bfloat16, device=x.device)
        kernel(f"moe_gemv_down_{pairs}")(grid=(d.rows // 32, count, 1), block=(dn_block, 1, 1),
                                         args=[d.words, d.word_offset, d.bits_gpu, d.scales, group_expert, group_start,
                                               order, 1, down_q, down_stats, y])
        out = torch.empty(tokens, d.rows, dtype=torch.bfloat16, device=x.device)
        kernel("moe_combine")(grid=(tokens, d.rows // 256, 1), block=(256, 1, 1),
                              args=[y, topk_weights.float().contiguous(), topk_ids, topk, d.rows, out])
        return out

    @staticmethod
    def dequant(stored: Stored) -> torch.Tensor:
        """Every expert's rotated weights as bf16 [E, rows, cols]."""
        experts = len(stored.bits)
        out = torch.empty(experts, stored.rows, stored.cols, dtype=torch.bfloat16, device=stored.words.device)
        kernel("expert_dequant")(grid=(experts, stored.rows // 32, 1), block=(256, 1, 1),
                                 args=[stored.words, stored.word_offset, stored.bits_gpu, stored.scales, stored.rows,
                                       stored.cols, out])
        return out

    def grouped(self, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
        """A long input routes to nearly every expert: each is decoded to bf16 once, one torch._grouped_mm per matrix
        runs over the pairs sorted by expert, and moe_combine sums each token's slots in order like the pairs path.
        No host sync: vLLM's "no expert" slots (-1) run through expert 0 and moe_combine skips them."""
        tokens, topk = topk_ids.shape
        count, experts = tokens * topk, len(self.gate_up.bits)
        flat = topk_ids.reshape(-1).long().clamp(min=0)
        order = torch.argsort(flat, stable=True)
        offsets = torch.searchsorted(flat[order], torch.arange(1, experts + 1, device=x.device)).to(torch.int32)
        gate_up = torch._grouped_mm(torch.index_select(self.rotate_in.rotate(x), 0, order // topk),
                                    self.dequant(self.gate_up).transpose(1, 2), offs=offsets)
        hidden = torch.empty(count, self.down.cols, dtype=torch.bfloat16, device=x.device)
        r = self.rotate_down
        kernel("act_rotate_512")(grid=(count, 1, 1), block=(32, 1, 1), args=[gate_up, r.signs, r.small_q, hidden])
        y_sorted = torch._grouped_mm(hidden, self.dequant(self.down).transpose(1, 2), offs=offsets)
        rank = torch.empty_like(order)
        rank[order] = torch.arange(count, device=x.device)
        y = torch.index_select(y_sorted, 0, rank)
        out = torch.empty(tokens, self.down.rows, dtype=torch.bfloat16, device=x.device)
        ids = topk_ids.to(torch.int32).contiguous()
        kernel("moe_combine")(grid=(tokens, self.down.rows // 256, 1), block=(256, 1, 1),
                              args=[y, topk_weights.float().contiguous(), ids, topk, self.down.rows, out])
        return out


class Embedding:
    """Token embedding rows decoded on lookup (byte tapes kept as stored)."""

    def __init__(self, package: Package, name: str, device: torch.device) -> None:
        matrix = package.matrix(name)
        assert matrix.experts == 1 and matrix.cols == 2048
        self.tapes = matrix.tapes.to(device)
        self.scales = matrix.scales[0].contiguous().to(device)
        self.bits, self.row_bytes, self.cols = matrix.bits[0], tape_bytes(matrix.cols, matrix.bits[0]), matrix.cols
        signs, q = package.rotation(matrix.cols)
        self.signs, self.small_q = signs.to(device), q.reshape(-1).contiguous().to(device)

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.reshape(-1).to(torch.int32)
        out = torch.empty(ids.numel(), self.cols, dtype=torch.bfloat16, device=ids.device)
        kernel("embed_rows")(grid=(ids.numel(), 1, 1), block=(256, 1, 1),
                             args=[ids, self.tapes, self.row_bytes, self.bits, self.scales, self.signs, self.small_q, out])
        return out


def load_ngram_int4(directory: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """The int4 n-gram table (FORMAT.md: directory/shard_NNN.safetensors) in pinned host memory: codes uint8 [rows, 64]
    and scales bf16 [rows], the checkpoint's 128 shards back to back."""
    files = sorted(directory.glob("shard_*.safetensors"))
    assert len(files) == 128, f"{directory}: {len(files)} shards"
    sizes = []
    for file in files:
        with safe_open(file, "pt") as handle:
            sizes.append(handle.get_slice("scales").get_shape()[0])
    codes = torch.empty(sum(sizes), 64, dtype=torch.uint8, device="cpu", pin_memory=True)  # vLLM builds under cuda
    scales = torch.empty(sum(sizes), dtype=torch.bfloat16, device="cpu", pin_memory=True)
    start = 0
    for file, size in zip(files, sizes):
        with safe_open(file, "pt") as handle:
            codes[start : start + size] = handle.get_tensor("codes")
            scales[start : start + size] = handle.get_tensor("scales")
        start += size
    return codes, scales


# torch.compile and CUDA graphs see opaque ops; the layers live in registries indexed by an int.
LAYERS: list = []


def register(layer) -> int:
    LAYERS.append(layer)
    return len(LAYERS) - 1


@torch.library.custom_op("qwen4_s::linear", mutates_args=())
def linear_op(x: torch.Tensor, layer: int) -> torch.Tensor:
    return LAYERS[layer](x)


@linear_op.register_fake
def _(x: torch.Tensor, layer: int) -> torch.Tensor:
    return x.new_empty(x.shape[0], LAYERS[layer].out_features, dtype=torch.bfloat16)


@torch.library.custom_op("qwen4_s::logits", mutates_args=())
def logits_op(x: torch.Tensor, layer: int) -> torch.Tensor:
    return LAYERS[layer](x)


@logits_op.register_fake
def _(x: torch.Tensor, layer: int) -> torch.Tensor:
    return x.new_empty(x.shape[0], LAYERS[layer].matrix.rows, dtype=torch.float32)


@torch.library.custom_op("qwen4_s::embed", mutates_args=())
def embed_op(ids: torch.Tensor, layer: int) -> torch.Tensor:
    return LAYERS[layer](ids)


@embed_op.register_fake
def _(ids: torch.Tensor, layer: int) -> torch.Tensor:
    return ids.new_empty(ids.numel(), LAYERS[layer].cols, dtype=torch.bfloat16)


@torch.library.custom_op("qwen4_s::draft_top_tokens", mutates_args=())
def draft_top_tokens_op(x: torch.Tensor, layer: int) -> torch.Tensor:
    return LAYERS[layer](x)


@draft_top_tokens_op.register_fake
def _(x: torch.Tensor, layer: int) -> torch.Tensor:
    return x.new_empty(x.shape[0], dtype=torch.int64)


@torch.library.custom_op("qwen4_s::ngram_int4", mutates_args=())
def ngram_int4_op(ngram_ids: torch.Tensor, layer: int) -> torch.Tensor:
    return LAYERS[layer](ngram_ids)


@ngram_int4_op.register_fake
def _(ngram_ids: torch.Tensor, layer: int) -> torch.Tensor:
    return ngram_ids.new_empty(*ngram_ids.shape, 128, dtype=torch.bfloat16)


@torch.library.custom_op("qwen4_s::draft_topk_tokens", mutates_args=())
def draft_topk_tokens_op(x: torch.Tensor, layer: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    return LAYERS[layer].topk(x, k)


@draft_topk_tokens_op.register_fake
def _(x: torch.Tensor, layer: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        x.new_empty(x.shape[0], k, dtype=torch.int64),
        x.new_empty(x.shape[0], k, dtype=torch.float32),
    )


@torch.library.custom_op("qwen4_s::hc_down_int8", mutates_args=())
def hc_down_int8_op(xn: torch.Tensor, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    return LAYERS[layer](xn)


@hc_down_int8_op.register_fake
def _(xn: torch.Tensor, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    h = LAYERS[layer]
    return (
        xn.new_empty(xn.shape[0], h.rank, dtype=torch.bfloat16),
        xn.new_empty(xn.shape[0], h.hc_count if h.use_combine else 1, dtype=torch.bfloat16),
    )


@torch.library.custom_op("qwen4_s::hc_up_int8", mutates_args=())
def hc_up_int8_op(low: torch.Tensor, xn: torch.Tensor, layer: int) -> torch.Tensor:
    return LAYERS[layer](low, xn)


@hc_up_int8_op.register_fake
def _(low: torch.Tensor, xn: torch.Tensor, layer: int) -> torch.Tensor:
    return xn.new_empty(xn.shape[0], LAYERS[layer].hidden, dtype=torch.bfloat16)
