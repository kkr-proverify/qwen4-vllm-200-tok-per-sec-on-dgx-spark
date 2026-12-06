// SPDX-License-Identifier: Apache-2.0 (as distributed with trymirai/Qwen4-35B-A3B-S)
// Modified for the NVIDIA DGX Spark (GB10, SM121) by the dgx-spark-omarchy-qwen4s project; see patches/ for the changes.
//
// Qwen4 S kernels, compiled at runtime with NVRTC (torch.cuda._utils._nvrtc_compile): no CUDA toolkit needed.
//
// A trellis row of `cols` rotated weights is a 16-bit state path of cols / 2 steps (FORMAT.md). Its tape is the MSB-first
// bit stream [state_0 (16 bits)][symbol_1 (T bits)]..., so state_t is the 16-bit window at bit t * T. Step t emits
// columns 2t, 2t + 1 as scale * (c * level_j + d_j), level_j = level(byte j of fmix(state_t)), c = 1 / RMS,
// d_j = -MEAN_j / RMS.
//
// GPU layout (built at load from the file's byte tapes): rows in groups of 32, each row's tape as W big-endian 32-bit
// words (bit 0 of the stream is the top bit of word 0), interleaved [group][word][lane] so a warp (lane = row) reads one
// word of its 32 rows as one 128-byte load. A chunk = 32 steps = 64 columns = T words exactly, so chunk k of every row
// starts at word k * T, and with the chunk's T words plus the next one every state of the chunk is a funnel shift at a
// compile-time offset.
//
// A layer y = W x runs in the rotated domain: x_rot = (H (x) Q)(signs * x) is quantized per token to two int8 planes
// x_rot ~ s * (q0 + q1 / 254), and every path computes the exact int32 dot products coarse = sum (level + 54) q0 and
// fine = sum (level + 54) q1 per (token, row) and finishes them in output_float, so a token's output is the same whichever
// path its batch takes:
//   routed experts: moe_gemv decodes the trellis words of each expert once for its (token, expert) pairs (<= 64 tokens);
//   backbone linears and the head: decoded once at load to level bytes (`levels`), then levels_gemv (1 token),
//   levels_mma (2-8 tokens) or cuBLAS int8 GEMM + prefill_output (longer).

typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
typedef signed char s8;
typedef long long i64;

#define MEAN0 1.5769348f
#define MEAN1 1.4910126f
#define RMS 19.183672f

__device__ __forceinline__ u32 fmix_hash(u32 state) {
    u32 x = state * 0xCFCCB83Fu + 0x584B4AA3u;
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    return x ^ (x >> 16);
}

// Bytes 0, 1 of fmix_hash(s0) and of fmix_hash(s1) as one word. Only the low half of the last step x ^ (x >> 16) is
// used, and it is lo16(x) ^ hi16(x): two byte_perms and one xor for both states.
__device__ __forceinline__ u32 fmix_hash_pair(u32 s0, u32 s1) {
    u32 x0 = s0 * 0xCFCCB83Fu + 0x584B4AA3u, x1 = s1 * 0xCFCCB83Fu + 0x584B4AA3u;
    x0 ^= x0 >> 16;
    x1 ^= x1 >> 16;
    x0 *= 0x85EBCA6Bu;
    x1 *= 0x85EBCA6Bu;
    return __byte_perm(x0, x1, 0x5410) ^ __byte_perm(x0, x1, 0x7632);
}

// level(b) + 54 for each byte of h, in [0, 109].
__device__ __forceinline__ u32 levels_plus_54(u32 h) {
    const u32 nibble_pairs = (h & 0x33333333u) + ((h >> 2) & 0x33333333u);
    const u32 pairs = (nibble_pairs + (nibble_pairs >> 4)) & 0x0F0F0F0Fu;
    return (pairs << 3) + (((h & 0x0F0F0F0Fu) * 3u) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ int byte_level(u32 b) {
    const u32 pairs = (b & 3u) + ((b >> 2) & 3u) + ((b >> 4) & 3u) + ((b >> 6) & 3u);
    return static_cast<int>(8u * pairs + ((3u * (b & 15u)) & 15u)) - 54;
}

// acc + sum_i a.u8[i] * b.s8[i]
__device__ __forceinline__ int dp4a_us(u32 a, u32 b, int acc) {
    int result;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(result) : "r"(a), "r"(b), "r"(acc));
    return result;
}

__device__ __forceinline__ float bf16_to_float(u16 value) { return __int_as_float(static_cast<u32>(value) << 16); }

__device__ __forceinline__ u16 float_to_bf16(float value) {
    u16 bits;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return bits;
}

// Words per row of a `cols`-wide tape at T bits per step: ceil((16 + (cols / 2 - 1) T) / 32).
__device__ __forceinline__ int row_words(int cols, int bits) { return (16 + (cols / 2 - 1) * bits + 31) / 32; }

// The 32 states of one chunk from its T words and the next one, handed out in pairs as one word of four levels + 54
// (columns 4g .. 4g + 3 of the chunk) to use(word, g); g is a compile-time constant inside `use`.
template <int T, typename Use>
__device__ __forceinline__ void decode_chunk(const u32 (&w)[T + 1], Use&& use) {
#pragma unroll
    for (int g = 0; g < 16; ++g) {
        const int b0 = 2 * g * T, b1 = (2 * g + 1) * T;
        const u32 s0 = __funnelshift_l(w[b0 / 32 + 1], w[b0 / 32], b0 % 32) >> 16;
        const u32 s1 = __funnelshift_l(w[b1 / 32 + 1], w[b1 / 32], b1 % 32) >> 16;
        use(levels_plus_54(fmix_hash_pair(s0, s1)), g);
    }
}

template <int T>
__device__ __forceinline__ void load_chunk(const u32* __restrict__ lane_words, int chunk, u32 (&w)[T + 1]) {
#pragma unroll
    for (int i = 0; i <= T; ++i) w[i] = __ldg(lane_words + (chunk * T + i) * 32);
}

// y = rowscale * (c * s * ((coarse - 54 sum_q0) + (fine - 54 sum_q1) / 254) + sum_r d_r S_r) from the exact dot
// products coarse = sum (level + 54) q0 and fine = sum (level + 54) q1. token = {s, sum q0, sum q1, S_0 .. S_3, 0}.
__device__ __forceinline__ float output_float(int coarse, int fine, const float* __restrict__ token, float rowscale) {
    constexpr float c = 1.0f / RMS, d0 = -MEAN0 / RMS, d1 = -MEAN1 / RMS;
    coarse -= 54 * __float2int_rn(token[1]);
    fine -= 54 * __float2int_rn(token[2]);
    const float offsets = d0 * token[3] + d1 * token[4] + d0 * token[5] + d1 * token[6];
    const float dot = c * token[0] * (static_cast<float>(coarse) + static_cast<float>(fine) * (1.0f / 254.0f));
    return rowscale * (dot + offsets);
}

template <typename Out>
__device__ __forceinline__ void store(Out* y, i64 index, float value);
template <>
__device__ __forceinline__ void store<u16>(u16* y, i64 index, float value) { y[index] = float_to_bf16(value); }
template <>
__device__ __forceinline__ void store<float>(float* y, i64 index, float value) { y[index] = value; }

#define SWITCH_BITS(bits, ...)                    \
    switch (bits) {                               \
        case 3: { constexpr int T = 3; __VA_ARGS__; break; }   \
        case 4: { constexpr int T = 4; __VA_ARGS__; break; }   \
        case 5: { constexpr int T = 5; __VA_ARGS__; break; }   \
        case 6: { constexpr int T = 6; __VA_ARGS__; break; }   \
        case 7: { constexpr int T = 7; __VA_ARGS__; break; }   \
        case 8: { constexpr int T = 8; __VA_ARGS__; break; }   \
        case 9: { constexpr int T = 9; __VA_ARGS__; break; }   \
        case 10: { constexpr int T = 10; __VA_ARGS__; break; } \
        default: __trap();                        \
    }

// ---------------------------------------------------------------------------------------------------------------
// Input transform: x_rot = (H_WIDTH (x) Q_ORDER)(signs * x) for one token per CTA (Qwen4: every width is a power of 2,
// so ORDER = 1 and Q = [1]), quantized to q [cols / 4] uint2
// (plane 0 word, plane 1 word of columns 4g .. 4g + 3) and stats {s, sum q0, sum q1, residue 0..3, 0}, residue r =
// s * (sum q0 + sum q1 / 254) over columns = r mod 4.
// s = max |x_rot| / 127, q0 = round(x / s), q1 = round((x / s - q0) * 254). With `act`, the input is first the MoE
// activation silu(gate) * up of a [2 * cols] gate-up row, rounded to bf16 as vLLM's silu_and_mul does.
//
// Thread t of the CTA's WARPS warps holds the R = WIDTH / (32 WARPS) consecutive Hadamard indices from t R, with all
// ORDER odd components: the contiguous columns t R ORDER .. (t + 1) R ORDER - 1, in registers. The Walsh-Hadamard
// strides below R run in registers, strides R .. 16 R by warp shuffles, larger ones through shared memory; each stride
// is one a + b / a - b butterfly per pair, in increasing stride order.

template <int WIDTH, int ORDER, int WARPS, bool ACT, bool QUANT>
__device__ __forceinline__ void transform_body(const u16* __restrict__ x, const float* __restrict__ signs,
                                               const float* __restrict__ small_q, uint2* __restrict__ q,
                                               float* __restrict__ stats, u16* __restrict__ rotated) {
    constexpr int R = WIDTH / (32 * WARPS), COLS = R * ORDER, THREADS = 32 * WARPS;
    __shared__ float exchange[WARPS > 1 ? COLS * THREADS : 1];  // [column of the thread][thread]: no bank conflicts
    __shared__ float warp_max[WARPS];
    __shared__ int warp_sums[WARPS][8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, first = tid * COLS;
    float mix[ORDER * ORDER];
#pragma unroll
    for (int i = 0; i < ORDER * ORDER; ++i) mix[i] = __ldg(small_q + i);
    static_assert(COLS % 4 == 0, "a q word (4 columns) must stay within one thread");
    float v[COLS];
#pragma unroll
    for (int g = 0; g < COLS / 4; ++g) {  // 4 columns per vector load (x is 16-byte aligned, asserted by the caller)
        const float4 sign = __ldg(reinterpret_cast<const float4*>(signs + first) + g);
        const uint2 word = *reinterpret_cast<const uint2*>(x + first + 4 * g);
        const u16 in[4] = {static_cast<u16>(word.x), static_cast<u16>(word.x >> 16), static_cast<u16>(word.y),
                           static_cast<u16>(word.y >> 16)};
        const float sign4[4] = {sign.x, sign.y, sign.z, sign.w};
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float value = bf16_to_float(in[r]);
            if constexpr (ACT) {
                const uint2 up_word = *reinterpret_cast<const uint2*>(x + WIDTH * ORDER + first + 4 * g);
                const u16 up = static_cast<u16>((r < 2 ? up_word.x : up_word.y) >> (16 * (r & 1)));
                value = bf16_to_float(float_to_bf16(value / (1.0f + __expf(-value)) * bf16_to_float(up)));
            }
            v[4 * g + r] = value * sign4[r];
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {  // the odd factor: out[o] = sum_c Q[o][c] in[c] at each Hadamard index
        float in[ORDER];
#pragma unroll
        for (int c = 0; c < ORDER; ++c) in[c] = v[r * ORDER + c];
#pragma unroll
        for (int o = 0; o < ORDER; ++o) {
            float acc = 0.0f;
#pragma unroll
            for (int c = 0; c < ORDER; ++c) acc += mix[o * ORDER + c] * in[c];
            v[r * ORDER + o] = acc;
        }
    }
#pragma unroll
    for (int stride = 1; stride < R; stride <<= 1)
#pragma unroll
        for (int r = 0; r < R; ++r)
            if ((r & stride) == 0)
#pragma unroll
                for (int o = 0; o < ORDER; ++o) {
                    const float a = v[r * ORDER + o], b = v[(r + stride) * ORDER + o];
                    v[r * ORDER + o] = a + b;
                    v[(r + stride) * ORDER + o] = a - b;
                }
#pragma unroll
    for (int m = 1; m < 32; m <<= 1)
#pragma unroll
        for (int j = 0; j < COLS; ++j) {
            const float other = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? other - v[j] : v[j] + other;
        }
#pragma unroll
    for (int s = 1; s < WARPS; s <<= 1) {
#pragma unroll
        for (int j = 0; j < COLS; ++j) exchange[j * THREADS + tid] = v[j];
        __syncthreads();
        float other[COLS];
#pragma unroll
        for (int j = 0; j < COLS; ++j) other[j] = exchange[j * THREADS + (tid ^ (32 * s))];
        __syncthreads();
#pragma unroll
        for (int j = 0; j < COLS; ++j) v[j] = (warp & s) ? other[j] - v[j] : v[j] + other[j];
    }
    const float normalization = rsqrtf(static_cast<float>(WIDTH));
    if constexpr (!QUANT) {  // bf16 x_rot for the grouped bf16 GEMM path
#pragma unroll
        for (int j = 0; j < COLS; ++j) rotated[first + j] = float_to_bf16(v[j] * normalization);
        return;
    }
    float maximum = 0.0f;
#pragma unroll
    for (int j = 0; j < COLS; ++j) maximum = fmaxf(maximum, fabsf(v[j] * normalization));
    for (int offset = 16; offset > 0; offset >>= 1) maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset));
    if constexpr (WARPS > 1) {
        if (lane == 0) warp_max[warp] = maximum;
        __syncthreads();
#pragma unroll
        for (int w = 0; w < WARPS; ++w) maximum = fmaxf(maximum, warp_max[w]);
    }
    const float step = maximum > 0.0f ? maximum / 127.0f : 1.0f, inverse = 1.0f / step;
    int local[8] = {};  // per residue class: sum q0 (0..3), sum q1 (4..7)
#pragma unroll
    for (int g = 0; g < COLS / 4; ++g) {
        u32 plane0 = 0, plane1 = 0;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float scaled = v[4 * g + r] * normalization * inverse;
            const int coarse = min(127, max(-127, __float2int_rn(scaled)));
            const int fine = min(127, max(-127, __float2int_rn((scaled - coarse) * 254.0f)));
            plane0 |= (static_cast<u32>(coarse) & 0xFFu) << (8 * r);
            plane1 |= (static_cast<u32>(fine) & 0xFFu) << (8 * r);
            local[r] += coarse;
            local[4 + r] += fine;
        }
        q[first / 4 + g] = make_uint2(plane0, plane1);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
        for (int offset = 16; offset > 0; offset >>= 1) local[i] += __shfl_xor_sync(0xffffffffu, local[i], offset);
    if constexpr (WARPS > 1) {
        if (lane == 0)
#pragma unroll
            for (int i = 0; i < 8; ++i) warp_sums[warp][i] = local[i];
        __syncthreads();
        if (tid == 0)
            for (int w = 1; w < WARPS; ++w)
#pragma unroll
                for (int i = 0; i < 8; ++i) local[i] += warp_sums[w][i];
    }
    if (tid == 0) {
        stats[0] = step;
        stats[1] = static_cast<float>(local[0] + local[1] + local[2] + local[3]);
        stats[2] = static_cast<float>(local[4] + local[5] + local[6] + local[7]);
#pragma unroll
        for (int r = 0; r < 4; ++r) stats[3 + r] = step * (static_cast<float>(local[r]) + static_cast<float>(local[4 + r]) / 254.0f);
        stats[7] = 0.0f;
    }
}

// grid (tokens): x [tokens, N] bf16 -> q [tokens, N / 4], stats [tokens, 8]; block 32 WARPS threads
#define TRANSFORM(N, WIDTH, ORDER, WARPS)                                                                           \
    extern "C" __global__ void __launch_bounds__(32 * WARPS)                                                       \
        transform_##N(const u16* x, const float* signs, const float* small_q, uint2* q, float* stats) {            \
        const i64 token = blockIdx.x;                                                                               \
        transform_body<WIDTH, ORDER, WARPS, false, true>(x + token * N, signs, small_q, q + token * (N / 4),       \
                                                         stats + token * 8, nullptr);                               \
    }                                                                                                               \
    extern "C" __global__ void __launch_bounds__(32 * WARPS)                                                       \
        rotate_##N(const u16* x, const float* signs, const float* small_q, u16* rotated) {                         \
        const i64 token = blockIdx.x;                                                                               \
        transform_body<WIDTH, ORDER, WARPS, false, false>(x + token * N, signs, small_q, nullptr, nullptr,          \
                                                          rotated + token * N);                                     \
    }
TRANSFORM(2048, 2048, 1, 4)
TRANSFORM(4096, 4096, 1, 8)
TRANSFORM(512, 512, 1, 1)

// grid (pairs): gate_up [pairs, 1024] bf16 -> silu(gate) * up -> q [pairs, 128], stats [pairs, 8]; block 32
extern "C" __global__ void __launch_bounds__(32)
    act_transform_512(const u16* gate_up, const float* signs, const float* small_q, uint2* q, float* stats) {
    const i64 pair = blockIdx.x;
    transform_body<512, 1, 1, true, true>(gate_up + pair * 1024, signs, small_q, q + pair * 128, stats + pair * 8, nullptr);
}

// grid (rows): gate_up [rows, 1024] bf16 -> rotated silu(gate) * up [rows, 512] bf16; block 32
extern "C" __global__ void __launch_bounds__(32)
    act_rotate_512(const u16* gate_up, const float* signs, const float* small_q, u16* rotated) {
    const i64 row = blockIdx.x;
    transform_body<512, 1, 1, true, false>(gate_up + row * 1024, signs, small_q, nullptr, nullptr, rotated + row * 512);
}

// ---------------------------------------------------------------------------------------------------------------
// Routed experts, <= 64 tokens: the (token, expert) pairs grouped by expert. moe_route builds the groups on the device;
// moe_gemv decodes each chunk of an expert's 32-row group once and dots it with up to PAIRS of the expert's pairs.

// moe_route: one CTA of 1024 threads, ids [count] (vLLM's topk_ids flattened, count <= 1024). order [count]: the pair
// indices with each expert's contiguous (-1 slots, vLLM's "no expert", left out); group_expert [count] / group_start
// [count + 1]: the d-th group's expert and first index into order (group_start[d + 1] is its end); group_expert[d] = -1
// past the last group. The order of pairs within a group does not matter: every pair writes its own output row.
extern "C" __global__ void __launch_bounds__(1024)
    moe_route(const int* __restrict__ ids, int count, int* __restrict__ order, int* __restrict__ group_expert,
              int* __restrict__ group_start) {
    __shared__ int hist[512], cursor[512], warp_sums[16][2];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid < 512) hist[tid] = cursor[tid] = 0;
    if (tid < count) group_expert[tid] = -1;
    __syncthreads();
    const int expert = tid < count ? ids[tid] : -1;
    if (expert >= 0) atomicAdd(&hist[expert], 1);
    __syncthreads();
    const int pairs = tid < 512 ? hist[tid] : 0, present = pairs > 0;  // thread e < 512 owns expert e
    int pairs_scan = pairs, present_scan = present;  // inclusive scans within the warp
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, pairs_scan, offset), b = __shfl_up_sync(0xffffffffu, present_scan, offset);
        if (lane >= offset) {
            pairs_scan += a;
            present_scan += b;
        }
    }
    if (lane == 31 && warp < 16) {
        warp_sums[warp][0] = pairs_scan;
        warp_sums[warp][1] = present_scan;
    }
    __syncthreads();
    if (tid < 512) {
        int first = pairs_scan - pairs, group = present_scan - present;  // exclusive scans over all experts
        for (int w = 0; w < warp; ++w) {
            first += warp_sums[w][0];
            group += warp_sums[w][1];
        }
        cursor[tid] = first;
        if (present) {
            group_expert[group] = tid;
            group_start[group] = first;
        }
        if (tid == 511) group_start[group + present] = first + pairs;  // the end of the last group
    }
    __syncthreads();
    if (expert >= 0) order[atomicAdd(&cursor[expert], 1)] = tid;
}

// moe_gemv: grid (groups, count): CTA (g, d) takes 32-row group g of group d's expert (its own bits, word offset and
// scales). Pair p of the group reads input row p / input_div of q / stats and writes row p of y [pairs, rows] (bf16):
// gate_up reads its token p / topk (input_div = topk), down its own pair's row (1). Exact sums: a pair's output does not
// depend on which pairs share its group.
template <int T, int WARPS, int PAIRS>
__device__ __forceinline__ void moe_gemv_body(const u32* __restrict__ words, const float* __restrict__ scales, int rows,
                                              int cols, const int* __restrict__ order, int first, int end, int input_div,
                                              const uint2* __restrict__ q, const float* __restrict__ stats,
                                              u16* __restrict__ y, int (*partial)[PAIRS][WARPS][32],
                                              int* s_pair, const uint2** s_x) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, chunks = cols / 64, row = blockIdx.x * 32 + lane;
    const u32* lane_words = words + static_cast<i64>(blockIdx.x) * row_words(cols, T) * 32 + lane;
    for (int batch = first; batch < end; batch += PAIRS) {
        const int n = min(PAIRS, end - batch);
        if (tid < PAIRS) {
            const int p = order[batch + min(tid, n - 1)];
            s_pair[tid] = p;
            s_x[tid] = q + static_cast<i64>(p / input_div) * (cols / 4);
        }
        __syncthreads();
        int coarse[PAIRS] = {}, fine[PAIRS] = {};
        for (int chunk = warp; chunk < chunks; chunk += WARPS) {
            u32 w[T + 1];
            load_chunk<T>(lane_words, chunk, w);
            decode_chunk<T>(w, [&](u32 levels, int g) {
#pragma unroll
                for (int b = 0; b < PAIRS; ++b) {
                    if (b >= n) break;
                    const uint2 value = __ldg(s_x[b] + chunk * 16 + g);
                    coarse[b] = dp4a_us(levels, value.x, coarse[b]);
                    fine[b] = dp4a_us(levels, value.y, fine[b]);
                }
            });
        }
#pragma unroll
        for (int b = 0; b < PAIRS; ++b) {
            if (b >= n) break;
            partial[0][b][warp][lane] = coarse[b];
            partial[1][b][warp][lane] = fine[b];
        }
        __syncthreads();
        if (warp == 0)
#pragma unroll
            for (int b = 0; b < PAIRS; ++b) {
                if (b >= n) break;
                int c = 0, f = 0;
#pragma unroll
                for (int w = 0; w < WARPS; ++w) {
                    c += partial[0][b][w][lane];
                    f += partial[1][b][w][lane];
                }
                const int p = s_pair[b];
                const float* token = stats + static_cast<i64>(p / input_div) * 8;
                y[static_cast<i64>(p) * rows + row] = float_to_bf16(output_float(c, f, token, scales[row]));
            }
        __syncthreads();  // partial / s_pair / s_x are reused by the next batch
    }
}

// _p1: one token (each group is one pair); _p4/_p8: up to 4/8 pairs per chunk decode, with GB10-tuned WARPS
// (4 warps for gate_up, 2/4 warps for down) and smem pair metadata for zero register spills.
#define MOE_GEMV(NAME, ROWS, COLS, WARPS, PAIRS)                                                                     \
    extern "C" __global__ void __launch_bounds__(32 * WARPS)                                                          \
        NAME(const u32* words, const i64* word_offset, const u8* expert_bits, const float* scales,                    \
             const int* group_expert, const int* group_start, const int* order, int input_div, const uint2* q,        \
             const float* stats, u16* y) {                                                                            \
        __shared__ int partial[2][PAIRS][WARPS][32];                                                                  \
        __shared__ int s_pair[PAIRS];                                                                                 \
        __shared__ const uint2* s_x[PAIRS];                                                                           \
        const int expert = group_expert[blockIdx.y];                                                                  \
        if (expert < 0) return;                                                                                       \
        SWITCH_BITS(expert_bits[expert],                                                                              \
                    moe_gemv_body<T, WARPS, PAIRS>(words + word_offset[expert],                                       \
                                                   scales + static_cast<i64>(expert) * ROWS, ROWS, COLS, order,       \
                                                   group_start[blockIdx.y], group_start[blockIdx.y + 1], input_div,   \
                                                   q, stats, y, partial, s_pair, s_x))                                \
    }
MOE_GEMV(moe_gemv_gate_up_p1, 1024, 2048, 8, 1)
MOE_GEMV(moe_gemv_gate_up_p4, 1024, 2048, 4, 4)
MOE_GEMV(moe_gemv_gate_up_p8, 1024, 2048, 4, 8)
MOE_GEMV(moe_gemv_down_p1, 2048, 512, 4, 1)
MOE_GEMV(moe_gemv_down_p4, 2048, 512, 4, 4)
MOE_GEMV(moe_gemv_down_p8, 2048, 512, 2, 8)

// moe_combine: grid (tokens, hidden / 256), out[m] = sum over slots k with an expert of weights[m, k] * y[m * topk + k]
// (fp32 sum in slot order, then bf16).
extern "C" __global__ void __launch_bounds__(256)
    moe_combine(const u16* __restrict__ y, const float* __restrict__ weights, const int* __restrict__ expert_ids,
                int topk, int hidden, u16* __restrict__ out) {
    const i64 token = blockIdx.x;
    const int h = blockIdx.y * 256 + threadIdx.x;
    float acc = 0.0f;
    for (int k = 0; k < topk; ++k) {
        const i64 slot = token * topk + k;
        if (expert_ids[slot] >= 0) acc += weights[slot] * bf16_to_float(y[slot * hidden + h]);
    }
    out[token * hidden + h] = float_to_bf16(acc);
}

// ---------------------------------------------------------------------------------------------------------------
// Resident matrices (the backbone linears and the head): `levels` decodes a stored matrix once at load to level + 54
// bytes [rows][cols] (all in 0..109, so also valid int8). One token then runs levels_gemv (memory-bound dp4a), 2-8
// tokens levels_mma (int8 tensor cores), longer inputs one cuBLAS int8 GEMM against both activation planes finished by
// prefill_output. Every path ends in the same exact int32 dot products and output_float, so a token's output does not
// depend on its batch.

template <int T>
__device__ __forceinline__ void levels_body(const u32* __restrict__ words, int cols, u32* __restrict__ out) {
    const int lane = threadIdx.x & 31, chunks = cols / 64, w_row = row_words(cols, T);
    const i64 group = blockIdx.x, row = group * 32 + lane;
    const u32* lane_words = words + group * w_row * 32 + lane;
    for (int chunk = threadIdx.x >> 5; chunk < chunks; chunk += blockDim.x >> 5) {
        u32 w[T + 1];
        load_chunk<T>(lane_words, chunk, w);
        uint4* dst = reinterpret_cast<uint4*>(out + row * (cols / 4) + chunk * 16);
        u32 quad[4];
        decode_chunk<T>(w, [&](u32 levels, int g) {
            quad[g % 4] = levels;
            if (g % 4 == 3) dst[g / 4] = make_uint4(quad[0], quad[1], quad[2], quad[3]);
        });
    }
}

// grid (groups): out [rows (padded to 32), cols] bytes
extern "C" __global__ void levels(const u32* words, int bits, int cols, u32* out) {
    SWITCH_BITS(bits, levels_body<T>(words, cols, out))
}

// levels_gemv: grid (rows / 32, split), block 256: one token. A warp takes 4 rows, its lanes 16 columns each per step;
// CTA (b, s) covers column slice s. q: [cols / 8] uint4 (the transform's plane words); y [rows]. With split > 1 the slices
// add their exact sums into acc [2][rows] (int32, zero between calls) and the last slice of a row block (counter, zero
// between calls) writes the outputs and zeroes its acc and counter again: the result does not depend on split.
template <typename Out>
__device__ __forceinline__ void levels_gemv_body(const uint4* __restrict__ levels, int cols,
                                                 const float* __restrict__ rowscale, const uint4* __restrict__ q,
                                                 const float* __restrict__ stats, Out* __restrict__ y,
                                                 int* __restrict__ acc, int* __restrict__ counter) {
    constexpr int R = 4;
    const int lane = threadIdx.x & 31, steps = cols / 16, rows = gridDim.x * 8 * R, split = gridDim.y;
    const int first = (blockIdx.x * 8 + (threadIdx.x >> 5)) * R;
    const int begin = blockIdx.y * steps / split, end = (blockIdx.y + 1) * steps / split;
    const uint4* w = levels + static_cast<i64>(first) * steps;
    int coarse[R] = {}, fine[R] = {};
#pragma unroll 2
    for (int i = begin + lane; i < end; i += 32) {
        uint4 l[R];  // columns 16 i .. 16 i + 15 of the 4 rows
#pragma unroll
        for (int r = 0; r < R; ++r) l[r] = __ldg(w + r * steps + i);
        const uint4 a = __ldg(q + 2 * i), b = __ldg(q + 2 * i + 1);  // their 4 plane-word pairs
#pragma unroll
        for (int r = 0; r < R; ++r) {
            coarse[r] = dp4a_us(l[r].x, a.x, coarse[r]);
            fine[r] = dp4a_us(l[r].x, a.y, fine[r]);
            coarse[r] = dp4a_us(l[r].y, a.z, coarse[r]);
            fine[r] = dp4a_us(l[r].y, a.w, fine[r]);
            coarse[r] = dp4a_us(l[r].z, b.x, coarse[r]);
            fine[r] = dp4a_us(l[r].z, b.y, fine[r]);
            coarse[r] = dp4a_us(l[r].w, b.z, coarse[r]);
            fine[r] = dp4a_us(l[r].w, b.w, fine[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
        for (int offset = 16; offset > 0; offset >>= 1) {
            coarse[r] += __shfl_xor_sync(0xffffffffu, coarse[r], offset);
            fine[r] += __shfl_xor_sync(0xffffffffu, fine[r], offset);
        }
    if (split > 1) {
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (lane == r) {
                atomicAdd(acc + first + r, coarse[r]);
                atomicAdd(acc + rows + first + r, fine[r]);
            }
        __threadfence();
        __syncthreads();
        __shared__ int last;
        if (threadIdx.x == 0) last = atomicAdd(counter + blockIdx.x, 1) == split - 1;
        __syncthreads();
        if (!last) return;
        __threadfence();
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (lane == r) {
                coarse[r] = atomicExch(acc + first + r, 0);
                fine[r] = atomicExch(acc + rows + first + r, 0);
            }
        if (threadIdx.x == 0) counter[blockIdx.x] = 0;
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
        if (lane == r) store<Out>(y, first + r, output_float(coarse[r], fine[r], stats, rowscale[first + r]));
}

#define LEVELS_GEMV(OUT, SUFFIX)                                                                                      \
    extern "C" __global__ void __launch_bounds__(256)                                                                 \
        levels_gemv_##SUFFIX(const uint4* levels, int cols, const float* rowscale, const uint4* q, const float* stats,  \
                             OUT* y, int* acc, int* counter) {                                                        \
        levels_gemv_body<OUT>(levels, cols, rowscale, q, stats, y, acc, counter);                                     \
    }
LEVELS_GEMV(u16, bf16)
LEVELS_GEMV(float, f32)

// levels_mma: grid (rows / 16, split), block 256: up to 8 tokens on int8 tensor cores (mma m16n8k32, u8 x s8). A CTA
// takes 16 rows, its 8 warps stride over 64-column spans; CTA (b, s) covers span slice s. A dot product does not depend
// on the order of its terms, so lane l reads 16 contiguous bytes (columns 16 (l % 4) .. + 15 of the span) of rows l / 4
// and l / 4 + 8 and of token l / 4's two planes, and hands them to the MMAs as fragments as they are: the MMA's k index
// is then a permutation of the column, the same one on both operands. Lanes
// of absent tokens reread the last token; their outputs are not stored. split > 1: as levels_gemv (acc [8][2][rows],
// counter [rows / 16]).
__device__ __forceinline__ void mma_u8s8(int (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <typename Out>
__device__ __forceinline__ void levels_mma_body(const uint4* __restrict__ levels, int cols,
                                                const float* __restrict__ rowscale, const uint4* __restrict__ q,
                                                int tokens, const float* __restrict__ stats, Out* __restrict__ y,
                                                int* __restrict__ acc, int* __restrict__ counter) {
    __shared__ int partial[8][2][4][32];  // [warp][plane][C fragment register][lane]
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, group = lane >> 2, quad = lane & 3;
    const int rows = gridDim.x * 16, split = gridDim.y, spans = cols / 64, first = blockIdx.x * 16;
    const int begin = blockIdx.y * spans / split, end = (blockIdx.y + 1) * spans / split;
    const uint4* top = levels + static_cast<i64>(first + group) * (cols / 16) + quad;  // row group, bytes 16 quad of a span
    const uint4* bottom = top + 8 * (cols / 16);                                         // row group + 8
    const uint4* x = q + static_cast<i64>(min(group, tokens - 1)) * (cols / 8) + 2 * quad;  // token group's plane words
    int plane0[4] = {}, plane1[4] = {};
#pragma unroll 4
    for (int s = begin + warp; s < end; s += 8) {
        const uint4 a = __ldg(top + 4 * s), b = __ldg(bottom + 4 * s);
        const uint4 lo = __ldg(x + 8 * s), hi = __ldg(x + 8 * s + 1);  // (p0, p1) words of columns +0..3, +4..7 | +8..15
        mma_u8s8(plane0, a.x, b.x, a.y, b.y, lo.x, lo.z);
        mma_u8s8(plane1, a.x, b.x, a.y, b.y, lo.y, lo.w);
        mma_u8s8(plane0, a.z, b.z, a.w, b.w, hi.x, hi.z);
        mma_u8s8(plane1, a.z, b.z, a.w, b.w, hi.y, hi.w);
    }
#pragma unroll
    for (int f = 0; f < 4; ++f) {
        partial[warp][0][f][lane] = plane0[f];
        partial[warp][1][f][lane] = plane1[f];
    }
    __syncthreads();
    // thread t < 128 owns C register f = t / 32 of lane t % 32: row group (+ 8 for f >= 2), token 2 (lane % 4) + f % 2
    const int f = threadIdx.x >> 5, owner = threadIdx.x & 31;
    const int row = first + (owner >> 2) + 8 * (f >> 1), token = 2 * (owner & 3) + (f & 1);
    int coarse = 0, fine = 0;
    if (threadIdx.x < 128)
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            coarse += partial[w][0][f][owner];
            fine += partial[w][1][f][owner];
        }
    const bool mine = threadIdx.x < 128 && token < tokens;
    if (split > 1) {
        if (mine) {
            atomicAdd(acc + (2 * token) * rows + row, coarse);
            atomicAdd(acc + (2 * token + 1) * rows + row, fine);
        }
        __threadfence();
        __syncthreads();
        __shared__ int last;
        if (threadIdx.x == 0) last = atomicAdd(counter + blockIdx.x, 1) == split - 1;
        __syncthreads();
        if (!last) return;
        __threadfence();
        if (mine) {
            coarse = atomicExch(acc + (2 * token) * rows + row, 0);
            fine = atomicExch(acc + (2 * token + 1) * rows + row, 0);
        }
        if (threadIdx.x == 0) counter[blockIdx.x] = 0;
    }
    if (mine)
        store<Out>(y, static_cast<i64>(token) * rows + row, output_float(coarse, fine, stats + token * 8, rowscale[row]));
}

#define LEVELS_MMA(OUT, SUFFIX)                                                                                       \
    extern "C" __global__ void __launch_bounds__(256)                                                                 \
        levels_mma_##SUFFIX(const uint4* levels, int cols, const float* rowscale, const uint4* q, int tokens,         \
                            const float* stats, OUT* y, int* acc, int* counter) {                                     \
        levels_mma_body<OUT>(levels, cols, rowscale, q, tokens, stats, y, acc, counter);                              \
    }
LEVELS_MMA(u16, bf16)
LEVELS_MMA(float, f32)

// On-the-fly trellis dense matmul (tokens <= 8): decodes T-bit trellis words straight into dp4a_us accumulators in
// registers without expanding dense weights to 8-bit level bytes. On GB10 (4.9 GB/s per SM), decoding T=10 (5.0 bpw)
// or T=9 (4.5 bpw) on the fly stays strictly memory-bandwidth-bound while cutting dense DRAM reads by 37.5-43.8%.
// Computes the exact same int32 dot products and output_float as levels_gemv/levels_mma (bit-exact).
template <int T, typename Out, int WARPS, int M, bool DYNAMIC_M>
__device__ __forceinline__ void trellis_dense_body(const u32* __restrict__ words, int cols,
                                                   const float* __restrict__ rowscale, const uint2* __restrict__ q,
                                                   int tokens, const float* __restrict__ stats, Out* __restrict__ y,
                                                   int* __restrict__ acc, int* __restrict__ counter,
                                                   int (*partial)[M][WARPS][32], int* last_flag) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int chunks = cols / 64, rows = gridDim.x * 32, split = gridDim.y;
    const int row = blockIdx.x * 32 + lane;
    const int begin = blockIdx.y * chunks / split, end = (blockIdx.y + 1) * chunks / split;
    const u32* lane_words = words + static_cast<i64>(blockIdx.x) * row_words(cols, T) * 32 + lane;
    const int stride_q = cols / 4;
    int coarse[M] = {}, fine[M] = {};
    for (int chunk = begin + warp; chunk < end; chunk += WARPS) {
        u32 w[T + 1];
        load_chunk<T>(lane_words, chunk, w);
        decode_chunk<T>(w, [&](u32 levels, int g) {
            const int q_off = chunk * 16 + g;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                if constexpr (DYNAMIC_M) {
                    if (m >= tokens) continue;
                }
                const uint2 value = __ldg(q + static_cast<i64>(m) * stride_q + q_off);
                coarse[m] = dp4a_us(levels, value.x, coarse[m]);
                fine[m] = dp4a_us(levels, value.y, fine[m]);
            }
        });
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        partial[0][m][warp][lane] = coarse[m];
        partial[1][m][warp][lane] = fine[m];
    }
    __syncthreads();
    int c[M] = {}, f[M] = {};
    if (warp == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if constexpr (DYNAMIC_M) {
                if (m >= tokens) continue;
            }
#pragma unroll
            for (int w_idx = 0; w_idx < WARPS; ++w_idx) {
                c[m] += partial[0][m][w_idx][lane];
                f[m] += partial[1][m][w_idx][lane];
            }
        }
    }
    if (split > 1) {
        if (warp == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                if constexpr (DYNAMIC_M) {
                    if (m >= tokens) continue;
                }
                atomicAdd(acc + (2 * m) * rows + row, c[m]);
                atomicAdd(acc + (2 * m + 1) * rows + row, f[m]);
            }
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) *last_flag = atomicAdd(counter + blockIdx.x, 1) == split - 1;
        __syncthreads();
        if (!*last_flag) return;
        __threadfence();
        if (warp == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                if constexpr (DYNAMIC_M) {
                    if (m >= tokens) continue;
                }
                c[m] = atomicExch(acc + (2 * m) * rows + row, 0);
                f[m] = atomicExch(acc + (2 * m + 1) * rows + row, 0);
            }
        }
        if (threadIdx.x == 0) counter[blockIdx.x] = 0;
    }
    if (warp == 0) {
        const float scale = rowscale[row];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if constexpr (DYNAMIC_M) {
                if (m >= tokens) continue;
            }
            store<Out>(y, static_cast<i64>(m) * rows + row, output_float(c[m], f[m], stats + m * 8, scale));
        }
    }
}

#define SWITCH_DENSE_BITS(bits, ...)                          \
    switch (bits) {                                           \
        case 9: { constexpr int T = 9; __VA_ARGS__; break; }  \
        case 10: { constexpr int T = 10; __VA_ARGS__; break; }\
        case 8: { constexpr int T = 8; __VA_ARGS__; break; }  \
        default: __trap();                                    \
    }

#define TRELLIS_DENSE(OUT, SUFFIX, M, DYN)                                                                            \
    extern "C" __global__ void __launch_bounds__(256)                                                                 \
        trellis_dense_##SUFFIX##_m##M(const u32* words, int bits, int cols, const float* rowscale, const uint2* q,    \
                                      int tokens, const float* stats, OUT* y, int* acc, int* counter) {               \
        __shared__ int partial[2][M][8][32];                                                                          \
        __shared__ int last_flag;                                                                                     \
        SWITCH_DENSE_BITS(bits, trellis_dense_body<T, OUT, 8, M, DYN>(words, cols, rowscale, q, tokens, stats, y,     \
                                                                      acc, counter, partial, &last_flag))             \
    }
TRELLIS_DENSE(u16, bf16, 1, false)
TRELLIS_DENSE(u16, bf16, 2, false)
TRELLIS_DENSE(u16, bf16, 3, false)
TRELLIS_DENSE(u16, bf16, 4, false)
TRELLIS_DENSE(u16, bf16, 8, true)
TRELLIS_DENSE(float, f32, 1, false)
TRELLIS_DENSE(float, f32, 2, false)
TRELLIS_DENSE(float, f32, 3, false)
TRELLIS_DENSE(float, f32, 4, false)
TRELLIS_DENSE(float, f32, 8, true)

// Fused on-the-fly trellis decode + int8 tensor core MMA (m16n8k32) for 2..8 tokens.
// Decodes 32 rows x 64 cols per warp into 9 KB bank-conflict-free staging smem, then issues 8 mma_u8s8 instructions
// (two 16-row tiles x 2 halves x 2 activation planes) — 32x fewer math ops than scalar dp4a at M=8, 100% bit-exact.
union TrellisMmaShared {
    u32 stage[8][32][9];
    int partial[8][2][2][4][32];
};

template <int T, typename Out>
__device__ __forceinline__ void trellis_dense_mma_body(const u32* __restrict__ words, int cols,
                                                       const float* __restrict__ rowscale, const uint2* __restrict__ q,
                                                       int tokens, const float* __restrict__ stats, Out* __restrict__ y,
                                                       int* __restrict__ acc, int* __restrict__ counter,
                                                       TrellisMmaShared& sh, int* last_flag) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, group = lane >> 2, quad = lane & 3;
    const int chunks = cols / 64, rows = gridDim.x * 32, split = gridDim.y, first = blockIdx.x * 32;
    const int begin = blockIdx.y * chunks / split, end = (blockIdx.y + 1) * chunks / split;
    const u32* lane_words = words + static_cast<i64>(blockIdx.x) * row_words(cols, T) * 32 + lane;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(q) + static_cast<i64>(min(group, tokens - 1)) * (cols / 8) + quad;
    int top_p0[4] = {}, top_p1[4] = {}, bot_p0[4] = {}, bot_p1[4] = {};
    for (int chunk = begin + warp; chunk < end; chunk += 8) {
        u32 w[T + 1];
        load_chunk<T>(lane_words, chunk, w);
        decode_chunk<T>(w, [&](u32 levels, int g) {
            sh.stage[warp][lane][g & 7] = levels;
            if ((g & 7) == 7) {
                __syncwarp();
                const u32 a0 = sh.stage[warp][group][2 * quad];
                const u32 a1 = sh.stage[warp][group + 8][2 * quad];
                const u32 a2 = sh.stage[warp][group][2 * quad + 1];
                const u32 a3 = sh.stage[warp][group + 8][2 * quad + 1];
                const u32 c0 = sh.stage[warp][group + 16][2 * quad];
                const u32 c1 = sh.stage[warp][group + 24][2 * quad];
                const u32 c2 = sh.stage[warp][group + 16][2 * quad + 1];
                const u32 c3 = sh.stage[warp][group + 24][2 * quad + 1];
                const uint4 xv = __ldg(x_u4 + chunk * 8 + (g >> 3) * 4);
                mma_u8s8(top_p0, a0, a1, a2, a3, xv.x, xv.z);
                mma_u8s8(top_p1, a0, a1, a2, a3, xv.y, xv.w);
                mma_u8s8(bot_p0, c0, c1, c2, c3, xv.x, xv.z);
                mma_u8s8(bot_p1, c0, c1, c2, c3, xv.y, xv.w);
                __syncwarp();
            }
        });
    }
    __syncthreads();
#pragma unroll
    for (int f = 0; f < 4; ++f) {
        sh.partial[warp][0][0][f][lane] = top_p0[f];
        sh.partial[warp][0][1][f][lane] = top_p1[f];
        sh.partial[warp][1][0][f][lane] = bot_p0[f];
        sh.partial[warp][1][1][f][lane] = bot_p1[f];
    }
    __syncthreads();
    const int half = threadIdx.x >> 7, t128 = threadIdx.x & 127;
    const int f = t128 >> 5, owner = t128 & 31;
    const int row = first + 16 * half + (owner >> 2) + 8 * (f >> 1);
    const int token = 2 * (owner & 3) + (f & 1);
    int coarse = 0, fine = 0;
#pragma unroll
    for (int w_idx = 0; w_idx < 8; ++w_idx) {
        coarse += sh.partial[w_idx][half][0][f][owner];
        fine += sh.partial[w_idx][half][1][f][owner];
    }
    const bool mine = token < tokens;
    if (split > 1) {
        if (mine) {
            atomicAdd(acc + (2 * token) * rows + row, coarse);
            atomicAdd(acc + (2 * token + 1) * rows + row, fine);
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) *last_flag = atomicAdd(counter + blockIdx.x, 1) == split - 1;
        __syncthreads();
        if (!*last_flag) return;
        __threadfence();
        if (mine) {
            coarse = atomicExch(acc + (2 * token) * rows + row, 0);
            fine = atomicExch(acc + (2 * token + 1) * rows + row, 0);
        }
        if (threadIdx.x == 0) counter[blockIdx.x] = 0;
    }
    if (mine)
        store<Out>(y, static_cast<i64>(token) * rows + row, output_float(coarse, fine, stats + token * 8, rowscale[row]));
}

#define TRELLIS_DENSE_MMA(OUT, SUFFIX)                                                                                \
    extern "C" __global__ void __launch_bounds__(256)                                                                 \
        trellis_dense_mma_##SUFFIX(const u32* words, int bits, int cols, const float* rowscale, const uint2* q,       \
                                   int tokens, const float* stats, OUT* y, int* acc, int* counter) {                  \
        __shared__ TrellisMmaShared sh;                                                                               \
        __shared__ int last_flag;                                                                                     \
        SWITCH_DENSE_BITS(bits, trellis_dense_mma_body<T, OUT>(words, cols, rowscale, q, tokens, stats, y, acc,       \
                                                               counter, sh, &last_flag))                              \
    }
TRELLIS_DENSE_MMA(u16, bf16)
TRELLIS_DENSE_MMA(float, f32)

// ---------------------------------------------------------------------------------------------------------------
// Optional per-row symmetric W8A16 (INT8 weights, BF16 activations, FP32 accumulation) HyperConnection kernels
// (enabled only via QWEN4S_HC_INT8=1, quality-gated). Cuts HC weight traffic by 50% (0.686 GB -> 0.343 GB/step).

template <int M, bool DYNAMIC_M>
__device__ __forceinline__ void hc_down_silu_int8_body(const u16* __restrict__ xn, const u8* __restrict__ w_q,
                                                       const float* __restrict__ scales, int cols, int rank,
                                                       int hc_count, int tokens, u16* __restrict__ out_low,
                                                       u16* __restrict__ out_inj) {
    __shared__ float smem[M][8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row = blockIdx.x;
    const int n_vecs = cols / 8;
    const uint2* w_row = reinterpret_cast<const uint2*>(w_q + static_cast<i64>(row) * cols);
    float acc[M] = {};
    for (int v = tid; v < n_vecs; v += 256) {
        const uint2 w8 = __ldg(w_row + v);
        float wf[8];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            wf[b] = static_cast<float>(static_cast<s8>((w8.x >> (8 * b)) & 0xFFu));
            wf[4 + b] = static_cast<float>(static_cast<s8>((w8.y >> (8 * b)) & 0xFFu));
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if constexpr (DYNAMIC_M) {
                if (m >= tokens) continue;
            }
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xn + static_cast<i64>(m) * cols) + v);
            const u32 words[4] = {xv.x, xv.y, xv.z, xv.w};
            float sum = acc[m];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sum = fmaf(bf16_to_float(static_cast<u16>(words[i])), wf[2 * i], sum);
                sum = fmaf(bf16_to_float(static_cast<u16>(words[i] >> 16)), wf[2 * i + 1], sum);
            }
            acc[m] = sum;
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        if constexpr (DYNAMIC_M) {
            if (m >= tokens) continue;
        }
        float v = acc[m];
        for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
        if (lane == 0) smem[m][warp] = v;
    }
    __syncthreads();
    if (tid == 0) {
        const float sc = scales[row];
        const float inv_hc = 1.0f / static_cast<float>(hc_count);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if constexpr (DYNAMIC_M) {
                if (m >= tokens) continue;
            }
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) total += smem[m][w];
            float val = total * sc;
            if (row < rank) {
                val = bf16_to_float(float_to_bf16(val)) * inv_hc;
                val = val / (1.0f + __expf(-val));
                out_low[static_cast<i64>(m) * rank + row] = float_to_bf16(val);
            } else {
                out_inj[static_cast<i64>(m) * hc_count + (row - rank)] = float_to_bf16(val);
            }
        }
    }
}

#define HC_DOWN_INT8(M, DYN)                                                                                          \
    extern "C" __global__ void __launch_bounds__(256)                                                                 \
        hc_down_silu_int8_m##M(const u16* xn, const u8* w_q, const float* scales, int cols, int rank, int hc_count,   \
                               int tokens, u16* out_low, u16* out_inj) {                                              \
        hc_down_silu_int8_body<M, DYN>(xn, w_q, scales, cols, rank, hc_count, tokens, out_low, out_inj);              \
    }
HC_DOWN_INT8(1, false)
HC_DOWN_INT8(2, false)
HC_DOWN_INT8(3, false)
HC_DOWN_INT8(4, false)
HC_DOWN_INT8(8, true)

__device__ __forceinline__ void mma_bf16_m16n8k16(float (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ u32 s8_pair_to_bf16x2(s8 lo, s8 hi) {
    return static_cast<u32>(float_to_bf16(static_cast<float>(lo))) |
           (static_cast<u32>(float_to_bf16(static_cast<float>(hi))) << 16);
}

// Tensor-core W8A16 HC up + sigmoid + 4-stream gated mean (1..8 tokens, hc_count=4, rank=256).
// Each CTA handles 16 hidden columns across all 4 streams (4 warps, 1 warp/stream), decoding int8 -> bf16 in registers
// and issuing mma.m16n8k16 directly — half the weight bandwidth of BF16 hc_up_gate_mix_small_m with full TC throughput.
extern "C" __global__ void __launch_bounds__(128)
    hc_up_gate_mix_int8_mma(const u16* __restrict__ low, const u16* __restrict__ xn, const u8* __restrict__ w_q,
                            const float* __restrict__ scales, int hidden, int tokens, u16* __restrict__ out) {
    __shared__ u32 s_low[8][128];       // [token][128 bf16x2 pairs = 256 cols] (4 KB)
    __shared__ float s_gated[4][8][16]; // [stream][token][16 hidden cols] (2 KB)
    const int tid = threadIdx.x, lane = tid & 31, stream = tid >> 5;
    const int group = lane >> 2, quad = lane & 3;
    const int h_base = blockIdx.x * 16;
    for (int m = 0; m < tokens; ++m) {
        s_low[m][tid] = __ldg(reinterpret_cast<const u32*>(low + static_cast<i64>(m) * 256) + tid);
    }
    __syncthreads();
    const int r0 = stream * hidden + h_base + group;
    const int r1 = r0 + 8;
    const uint4* w0 = reinterpret_cast<const uint4*>(w_q + static_cast<i64>(r0) * 256) + quad;
    const uint4* w1 = reinterpret_cast<const uint4*>(w_q + static_cast<i64>(r1) * 256) + quad;
    const int tok_b = min(group, tokens - 1);
    float acc[4] = {};
    // 4 blocks of 64 cols = 256 cols; each uint4 load gives 16 int8 cols (8 cols per mma k16 half-step).
    // Permuted column order within each 64-col block matches both A (w_q) and B (s_low) identically!
#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        const uint4 v0 = __ldg(w0 + blk * 4);
        const uint4 v1 = __ldg(w1 + blk * 4);
        const u32 w0w[4] = {v0.x, v0.y, v0.z, v0.w};
        const u32 w1w[4] = {v1.x, v1.y, v1.z, v1.w};
        const int col_base = blk * 32 + quad * 8; // in bf16x2 units (= 64*blk + 16*quad cols)
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            // 4 int8s = 2 bf16x2 pairs -> a0, a2 for row r0 and a1, a3 for row r1
            const u32 x0 = w0w[p], x1 = w1w[p];
            const u32 a0 = s8_pair_to_bf16x2(static_cast<s8>(x0 & 0xFFu), static_cast<s8>((x0 >> 8) & 0xFFu));
            const u32 a2 = s8_pair_to_bf16x2(static_cast<s8>((x0 >> 16) & 0xFFu), static_cast<s8>((x0 >> 24) & 0xFFu));
            const u32 a1 = s8_pair_to_bf16x2(static_cast<s8>(x1 & 0xFFu), static_cast<s8>((x1 >> 8) & 0xFFu));
            const u32 a3 = s8_pair_to_bf16x2(static_cast<s8>((x1 >> 16) & 0xFFu), static_cast<s8>((x1 >> 24) & 0xFFu));
            const u32 b0 = s_low[tok_b][col_base + 2 * p];
            const u32 b1 = s_low[tok_b][col_base + 2 * p + 1];
            mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
        }
    }
    const float sc0 = scales[r0], sc1 = scales[r1];
    const int t0 = 2 * quad, t1 = 2 * quad + 1;
    if (t0 < tokens) {
        const float g0 = 1.0f / (1.0f + __expf(-(acc[0] * sc0)));
        const float g2 = 1.0f / (1.0f + __expf(-(acc[2] * sc1)));
        s_gated[stream][t0][group] = g0 * bf16_to_float(xn[static_cast<i64>(t0) * (4 * hidden) + r0]);
        s_gated[stream][t0][group + 8] = g2 * bf16_to_float(xn[static_cast<i64>(t0) * (4 * hidden) + r1]);
    }
    if (t1 < tokens) {
        const float g1 = 1.0f / (1.0f + __expf(-(acc[1] * sc0)));
        const float g3 = 1.0f / (1.0f + __expf(-(acc[3] * sc1)));
        s_gated[stream][t1][group] = g1 * bf16_to_float(xn[static_cast<i64>(t1) * (4 * hidden) + r0]);
        s_gated[stream][t1][group + 8] = g3 * bf16_to_float(xn[static_cast<i64>(t1) * (4 * hidden) + r1]);
    }
    __syncthreads();
    const int total_elems = tokens * 16;
    for (int idx = tid; idx < total_elems; idx += 128) {
        const int m = idx >> 4, c = idx & 15;
        const float sum = ((s_gated[0][m][c] + s_gated[1][m][c]) + s_gated[2][m][c]) + s_gated[3][m][c];
        out[static_cast<i64>(m) * hidden + h_base + c] = float_to_bf16(sum * 0.25f);
    }
}

// products: [2 * tokens][rows] int32, plane 0 of every token first, then plane 1. Grid (rows / 256, tokens).
template <typename Out>
__device__ __forceinline__ void prefill_output_body(const int* __restrict__ products, int tokens, int rows,
                                                    const float* __restrict__ rowscale, const float* __restrict__ stats,
                                                    Out* __restrict__ y) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x, token = blockIdx.y;
    if (row >= rows) return;
    const i64 index = static_cast<i64>(token) * rows + row;
    store<Out>(y, index,
               output_float(products[index], products[static_cast<i64>(tokens) * rows + index], stats + token * 8,
                            rowscale[row]));
}
extern "C" __global__ void prefill_output_bf16(const int* products, int tokens, int rows, const float* rowscale,
                                               const float* stats, u16* y) {
    prefill_output_body<u16>(products, tokens, rows, rowscale, stats, y);
}
extern "C" __global__ void prefill_output_f32(const int* products, int tokens, int rows, const float* rowscale,
                                              const float* stats, float* y) {
    prefill_output_body<float>(products, tokens, rows, rowscale, stats, y);
}

// Routed experts, long inputs: every expert decoded to bf16 for torch._grouped_mm.
// grid (experts, groups), block 256: bf16 rotated weights into out [experts, rows, cols]. A warp decodes a 64-column
// chunk of its 32 rows (lane = row) into shared memory, then writes it out row by row (lane = column pair), so every
// store is one coalesced 128-byte row segment.
extern "C" __global__ void __launch_bounds__(256)
    expert_dequant(const u32* words, const i64* word_offset, const u8* expert_bits, const float* scales, int rows, int cols,
                   u16* out) {
    constexpr float c = 1.0f / RMS, d0 = -MEAN0 / RMS, d1 = -MEAN1 / RMS;
    __shared__ u32 tile[8][32][33];  // per warp: 32 rows x 32 words of 2 bf16 (+1 word of padding: no bank conflicts)
    const int expert = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, chunks = cols / 64;
    const i64 group = blockIdx.y;
    const float scale = scales[static_cast<i64>(expert) * rows + group * 32 + lane];
    u16* group_out = out + (static_cast<i64>(expert) * rows + group * 32) * cols;
    SWITCH_BITS(expert_bits[expert], {
        const u32* lane_words = words + word_offset[expert] + group * row_words(cols, T) * 32 + lane;
        for (int chunk = warp; chunk < chunks; chunk += 8) {
            u32 w[T + 1];
            load_chunk<T>(lane_words, chunk, w);
            decode_chunk<T>(w, [&](u32 lv, int g) {
                u32 pair[2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {  // level + 54 = (2^23 + byte as a float) - 2^23: no int-to-float conversion
                    const float la = __int_as_float(0x4B000000u | ((lv >> (16 * h)) & 255u)) - 8388662.0f;
                    const float lb = __int_as_float(0x4B000000u | ((lv >> (16 * h + 8)) & 255u)) - 8388662.0f;
                    const u32 high = float_to_bf16(scale * (c * lb + d1));
                    pair[h] = float_to_bf16(scale * (c * la + d0)) | (high << 16);
                }
                tile[warp][lane][2 * g] = pair[0];
                tile[warp][lane][2 * g + 1] = pair[1];
            });
            __syncwarp();
#pragma unroll 4
            for (int r = 0; r < 32; ++r)
                reinterpret_cast<u32*>(group_out + static_cast<i64>(r) * cols + chunk * 64)[lane] = tile[warp][r][lane];
            __syncwarp();
        }
    })
}

// ---------------------------------------------------------------------------------------------------------------
// Embedding: out[m] = (w_rot[ids[m]] @ R) * signs as bf16, R = H_2048 (x) Q_1 (so @ R applies H and Q^T over the
// factors). One CTA per token: decode the row's 1024 states into shared memory, Q^T, Walsh-Hadamard, signs.

extern "C" __global__ void __launch_bounds__(256)
    embed_rows(const int* __restrict__ ids, const u8* __restrict__ tapes, int row_bytes, int bits,
               const float* __restrict__ scales, const float* __restrict__ signs, const float* __restrict__ small_q,
               u16* __restrict__ out) {
    constexpr int WIDTH = 2048, ORDER = 1, N = WIDTH * ORDER;
    __shared__ float v[N];
    const int tid = threadIdx.x;
    const i64 id = ids[blockIdx.x];
    const u8* row = tapes + id * row_bytes;
    const float scale = scales[id];
    for (int t = tid; t < N / 2; t += 256) {
        const int bit = t * bits, byte = bit >> 3, shift = bit & 7;
        const u32 window = (static_cast<u32>(row[byte]) << 16) | (static_cast<u32>(row[byte + 1]) << 8) |
                           (byte + 2 < row_bytes ? static_cast<u32>(row[byte + 2]) : 0u);
        const u32 h = fmix_hash((window >> (8 - shift)) & 0xFFFFu);
        v[2 * t] = ((static_cast<float>(byte_level(h & 255u)) - MEAN0) / RMS) * scale;
        v[2 * t + 1] = ((static_cast<float>(byte_level((h >> 8) & 255u)) - MEAN1) / RMS) * scale;
    }
    __syncthreads();
    for (int i = tid; i < WIDTH; i += 256) {  // (w_rot @ (I (x) Q))[i*ORDER + c] = sum_o w_rot[i*ORDER + o] Q[o][c]
        float in[ORDER];
#pragma unroll
        for (int o = 0; o < ORDER; ++o) in[o] = v[i * ORDER + o];
#pragma unroll
        for (int c = 0; c < ORDER; ++c) {
            float acc = 0.0f;
#pragma unroll
            for (int o = 0; o < ORDER; ++o) acc += in[o] * small_q[o * ORDER + c];
            v[i * ORDER + c] = acc;
        }
    }
    __syncthreads();
    for (int stride = 1; stride < WIDTH; stride <<= 1) {
        for (int p = tid; p < (WIDTH / 2) * ORDER; p += 256) {
            const int o = p % ORDER, k = p / ORDER;
            const int low = (k / stride) * 2 * stride + k % stride, high = low + stride;
            const float a = v[low * ORDER + o], b = v[high * ORDER + o];
            v[low * ORDER + o] = a + b;
            v[high * ORDER + o] = a - b;
        }
        __syncthreads();
    }
    const float normalization = rsqrtf(static_cast<float>(WIDTH));
    for (int i = tid; i < N; i += 256) out[static_cast<i64>(blockIdx.x) * N + i] = float_to_bf16(v[i] * normalization * signs[i]);
}

// ngram_int4_rows: grid (count), block 16: rows ids[i] of an int4 n-gram table (FORMAT.md; pinned host memory, read
// through UVA) as 128 bf16 values. Byte j of a row holds codes 2j (low nibble) and 2j + 1; value = scale * (code - 7.5).
extern "C" __global__ void ngram_int4_rows(const u32* __restrict__ codes, const u16* __restrict__ scales,
                                           const i64* __restrict__ ids, uint4* __restrict__ out) {
    const i64 row = ids[blockIdx.x];
    const u32 word = codes[row * 16 + threadIdx.x];
    const float scale = bf16_to_float(scales[row]);
    u32 pairs[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const u32 byte = (word >> (8 * b)) & 255u;
        const u32 high = float_to_bf16(scale * (static_cast<float>(byte >> 4) - 7.5f));
        pairs[b] = float_to_bf16(scale * (static_cast<float>(byte & 15u) - 7.5f)) | (high << 16);
    }
    out[static_cast<i64>(blockIdx.x) * 16 + threadIdx.x] = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
}

// decode_rows: rotated float32 rows of one matrix from its byte tapes (slow reference path and tests).
extern "C" __global__ void decode_rows(const u8* __restrict__ tapes, int row_bytes, int rows, int steps, int bits,
                                       const float* __restrict__ scales, float* __restrict__ out) {
    const i64 index = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= static_cast<i64>(rows) * steps) return;
    const int r = static_cast<int>(index / steps), t = static_cast<int>(index % steps);
    const u8* row = tapes + static_cast<i64>(r) * row_bytes;
    const int bit = t * bits, byte = bit >> 3, shift = bit & 7;
    const u32 window = (static_cast<u32>(row[byte]) << 16) | (static_cast<u32>(row[byte + 1]) << 8) |
                       (byte + 2 < row_bytes ? static_cast<u32>(row[byte + 2]) : 0u);
    const u32 h = fmix_hash((window >> (8 - shift)) & 0xFFFFu);
    const float scale = scales[r];
    out[static_cast<i64>(r) * 2 * steps + 2 * t] = ((static_cast<float>(byte_level(h & 255u)) - MEAN0) / RMS) * scale;
    out[static_cast<i64>(r) * 2 * steps + 2 * t + 1] =
        ((static_cast<float>(byte_level((h >> 8) & 255u)) - MEAN1) / RMS) * scale;
}
