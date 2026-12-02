/* Metal backend for the Whittle engine — see whittle_engine_metal.h for design.
 *
 * MSL is compiled at runtime (newLibraryWithSource) so plain CommandLineTools
 * builds work, and the iOS app uses the same source. Three libraries: the shared
 * kernels (norms, attention, DeltaNet), the ternary-grouped ones (kWhittleTgMSL:
 * the activation coders, the bit-plane GEMV and GEMM, the embedding, the MTP
 * drafter's head) and, on Apple10 GPUs (M5, A19), the matrix-unit prefill GEMM
 * and flash attention (kWhittleTgMmMSL).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <mach/vm_page_size.h>
#include <TargetConditionals.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif
#include <string.h>

#include "whittle_engine_metal.h"
#include "whittle_metal4.h"

#define WM_M_MAX 8 /* batched-prefill chunk: tokens per fused GEMM pass */

/* Batched prefill (whittle_metal_prefill): the matrix-unit tiling's widest chunk. */
#define WM_PF_M 128
/* Rows the prefill's buffers hold: WM_PF_M, or more where ternary-grouped takes deeper
 * chunks (its GEMM has no WM_PF_M-shaped tiles; see whittle_metal_prefill). */
#ifndef WM_PF_CHUNK
#define WM_PF_CHUNK 512
#endif
#define WM_PF_GM 64
/* Rows of the prefill's split-attention partials (pf_part, pf_ml): wm_pf_attn runs the split
 * tokens this many at a time. At least WM_VERIFY_MAX, so a verify is one group. */
#define WM_PF_PART_ROWS 32
/* Rows of one MTP verify (whittle_metal_verify): the drafts plus the token before them. */
#define WM_VERIFY_MAX 16
_Static_assert(WM_PF_PART_ROWS >= WM_VERIFY_MAX, "WM_PF_PART_ROWS: a verify in one group");
_Static_assert(WM_PF_GM % 8 == 0, "WM_PF_GM: the GEMM token tiles are 8 wide");
_Static_assert(WM_PF_GM <= WM_PF_M && WM_PF_M % 2 == 0, "WM_PF_M: chunk depth");
/* The matrix-unit GEMM's token tile comes in WM_PF_MM_TQ steps up to WM_PF_M,
 * and a chunk runs the smallest that covers it: a short final chunk computes
 * no padding columns past the next step. Its four instantiations are written
 * out in kWhittlePfMmMSL. */
#define WM_PF_MM_TQ 32
#define WM_PF_MM_NTM (WM_PF_M / WM_PF_MM_TQ)
_Static_assert(WM_PF_MM_NTM == 4 && WM_PF_M % WM_PF_MM_TQ == 0, "WM_PF_MM_TQ");

/* Threads one eng_f32_gemv_w threadgroup puts on a single output row. Prepended onto the
 * shader source, so the host's threadsPerThreadgroup, the kernel's grid-stride and the size of
 * its cross-simdgroup reduction array (WM_F32_THREADS / 32 entries) are one number. The host
 * clamps DOWN to the pipeline's maxTotalThreadsPerThreadgroup, never up. */
#define WM_F32_THREADS 64

/* Independent state loads one eng_dn_head recurrence thread keeps in flight. */
#define WM_DN_U 16

/* Key and value dim eng_dn_head_m is written for: its state column is a
 * register array and its staging arrays threadgroup arrays of this size.
 * Prepended onto the shader source like WM_DN_U; wm_pf_supported refuses a
 * model whose lin_k_dim or lin_v_dim differs. */
#define WM_DN_DK 128

/* Lanes eng_pf_dn_rec puts on one state column, each holding WM_DN_DK /
 * WM_PF_DN_P of its rows; their partial sums meet through simd shuffles, so it
 * must divide 32. Prepended onto the shader source like WM_DN_DK; the host's
 * grid is n_v x dv x WM_PF_DN_P threads. */
#define WM_PF_DN_P 4
_Static_assert(32 % WM_PF_DN_P == 0 && WM_DN_DK % (4 * WM_PF_DN_P) == 0, "WM_PF_DN_P");

static NSString *const kWhittleMSL = @R"MSL(
#include <metal_stdlib>
using namespace metal;

/* Online-softmax attention (eng_attn / eng_attn_gqa) tiling.
 * WM_ATTN_TILE — KV positions per tile. Multiple of the simdgroup width (32);
 *   large enough to amortise the per-tile rescale + reductions, small enough to
 *   keep threadgroup memory low. 128 measured best on M5; sweep on new silicon.
 * WM_ATTN_HEAD_MAX — the accumulator is threadgroup-resident and so needs a
 *   compile-time bound; head_dim is checked against it at session create.
 * Together 128·4 + 256·4 = 1.5 KiB, against the 8 KiB the old scores[2048] took. */
#define WM_ATTN_TILE 128
#define WM_ATTN_HEAD_MAX 256

/* WM_ATTN_PV_UNROLL — independent accumulators in the PV pass of
 * eng_attn_gqa (only; eng_attn spells its own out as a0..a3). See the comment
 * on that loop: the pass is bound by
 * dependent-load latency, not by bandwidth, and the accumulator count is what
 * sets how many V loads a thread can have in flight. 8 measured best on M5
 * (U=1/4/8/12/16 -> 188.3 / 204.3 / 208.1 / 207.0 / 207.8 tok/s); sweep on new
 * silicon. Must stay >= 1; any value is numerically valid. */
#define WM_ATTN_PV_UNROLL 8

/* Flash-decoding (split-K) knobs for eng_attn_gqa_split + eng_attn_merge.
 * WM_ATTN_SPLIT_THREADS — threads per split threadgroup. The kernel reads its
 *   own stride back from [[threads_per_threadgroup]], so this is the bound the
 *   host clamps to, not a width the kernel assumes.
 * WM_ATTN_SPLIT_SG_MAX — the simdgroup count that bound implies, which is what
 *   `red` is sized for. The host clamps the launch to a whole number of
 *   simdgroups no wider than this and the kernel folds over
 *   [[simdgroups_per_threadgroup]], so the two cannot disagree.
 * WM_ATTN_SPLIT_MAX — KV slices per head, i.e. what the partial buffers are
 *   allocated for. Mirrored host-side.
 * WM_ATTN_SPLIT_AXIS — 0: grid.x = slice, grid.y = head, so co-resident
 *   threadgroups are one head over disjoint KV. 1: swapped, so they are
 *   different heads over the same KV tiles — which under GQA (n_rep = 4) is
 *   literally the same K/V bytes for four of them. Swept. */
#define WM_ATTN_SPLIT_THREADS 128
#define WM_ATTN_SPLIT_SG_MAX  (WM_ATTN_SPLIT_THREADS / 32)
#define WM_ATTN_SPLIT_MAX     32
#define WM_ATTN_SPLIT_AXIS    0

/* WM_ATTN_GROUP - query heads per KV head that eng_attn_gqa_split_g folds into
 * ONE threadgroup. Under GQA every query head in a group reads the SAME K and
 * V rows; dispatching them as separate threadgroups issues every KV byte
 * n_rep times over. On this checkpoint n_rep is 4, so eng_attn_gqa_split
 * issues 4x the layer's distinct KV - ~771 GB/s of requests against a 614 GB/s
 * machine, which is why only ~193 GB/s of distinct bytes lands. */
#define WM_ATTN_GROUP       4
#define WM_ATTN_GPV_UNROLL  4

/* Gated-DeltaNet causal-conv width bound — keep in step with the host-side
 * WM_DN_CONV_MAX in whittle_engine_metal.h, which is what refuses a wider model. */
#define WM_DN_CONV_MAX 8

/* Touch one byte per page across the weights mmap — faults every page
 * at full SSD bandwidth instead of the forward pass's access order.
 * The compare + atomic exist only to defeat dead-code elimination. */
kernel void eng_touch(device const uchar *w    [[buffer(0)]],
                      device atomic_uint *sink [[buffer(1)]],
                      constant ulong     &len  [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
    const ulong off = (ulong)i * 4096ul;
    if (off < len && w[off] == 0xA5u)
        atomic_fetch_add_explicit(sink, 1u, memory_order_relaxed);
}

/* Whole-model RMS norm. One threadgroup, because the reduction is global over
 * d and a second dispatch to combine per-threadgroup partials costs more than
 * it saves at d == 4096. */
kernel void eng_rms(device const float *x   [[buffer(0)]],
                    device const float *w   [[buffer(1)]],
                    device float       *y   [[buffer(2)]],
                    constant int       &d   [[buffer(3)]],
                    constant float     &eps [[buffer(4)]],
                    uint tid   [[thread_position_in_threadgroup]],
                    uint ntg   [[threads_per_threadgroup]],
                    uint tiisg [[thread_index_in_simdgroup]],
                    uint sgitg [[simdgroup_index_in_threadgroup]],
                    uint nsg   [[simdgroups_per_threadgroup]]) {
    threadgroup float shared[32]; /* 1024 threads / 32 = the most we can launch */
    float ss = 0.0f;
    for (uint i = tid; i < (uint)d; i += ntg) ss += x[i] * x[i];
    ss = simd_sum(ss);
    if (tiisg == 0u) shared[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u) {
        float total = (tiisg < nsg) ? shared[tiisg] : 0.0f;
        total = simd_sum(total);
        if (tiisg == 0u) shared[0] = rsqrt(total / (float)d + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = shared[0];
    for (uint i = tid; i < (uint)d; i += ntg) y[i] = x[i] * inv * w[i];
}

/* Fused per-head QK-norm + partial RoPE + KV store, for the GQA path. */
/* The KV cache's element type and reader. WM_KV_Q8 (WHITTLE_KV=q8) stores each
 * row as llama.cpp's q8_0 blocks (34 bytes per 32 values); e is an element index
 * from a row-aligned base, so its block is e / 32. */
#if WM_KV_Q8
typedef uchar kv_t;
static inline float kv_ld(device const uchar *p, ulong e) {
    device const uchar *b = p + (e >> 5) * 34ul;
    return (float)as_type<char>(b[2ul + (e & 31ul)]) * (float)(*(device const half *)b);
}
/* Four values e .. e + 3 (e % 4 == 0, so one block): one scale, one 4-byte load. A block's
 * values start 2 bytes in, hence the packed (1-aligned) type. */
static inline float4 kv_ld4(device const uchar *p, ulong e) {
    device const uchar *b = p + (e >> 5) * 34ul;
    return float4(*(device const packed_char4 *)(b + 2ul + (e & 31ul))) *
           (float)(*(device const half *)b);
}
#else
typedef half kv_t;
static inline float kv_ld(device const half *p, ulong e) { return (float)p[e]; }
#endif

static inline void qknorm_rope_kv_body(device float *q, device float *k, device const float *v,
                                       device kv_t *kc, device kv_t *vc, device const float *qw,
                                       device const float *kw, int pos, int n_head, int n_kv,
                                       int head_dim, float eps, float theta, int rotary_dim,
                                       int kv_dim, device const int *rp, int4 mr, uint hd,
                                       uint tiisg, uint sgw) {
    const int total = n_head + n_kv;
    /* threadgroup-uniform, so no lane can desert the simd_sum below */
    if ((int)hd >= total) return;
    const bool is_q = (int)hd < n_head;
    const int  head = is_q ? (int)hd : (int)hd - n_head;
    device float *vec = (is_q ? q : k) + (ulong)head * (ulong)head_dim;
    device const float *w = is_q ? qw : kw;
    const int stride = (int)sgw;

    /* --- stage 1: per-head RMS norm (was eng_qk_norm) --- */
    float ss = 0.0f;
    for (int i = (int)tiisg; i < head_dim; i += stride) ss += vec[i] * vec[i];
    ss = simd_sum(ss);
    const float inv = 1.0f / sqrt(ss / (float)head_dim + eps);
    for (int i = (int)tiisg; i < head_dim; i += stride)
        vec[i] = vec[i] * inv * w[i];

    /* A pair (i, i + rotary_dim/2) lands in two different lanes as soon as
     * rotary_dim/2 is not a multiple of the simd width, so stage 1's stores
     * must be visible across the simdgroup before stage 2 loads them. */
    simdgroup_barrier(mem_flags::mem_device);

    /* --- stage 2: partial RoPE (was eng_rope_partial) --- */
    /* Multimodal RoPE (mr.x, after an image): frequency i turns by the slot's temporal, row or
     * column position, rp[pos][0..2], interleaved as Qwen3.5's mrope_section: i % 3 == 1 for
     * i < 3 * mr.y the row, i % 3 == 2 for i < 3 * mr.z the column, the rest temporal. A text
     * slot holds the same position three times. Off, the angle is the slot's own position. */
    const int half_r = rotary_dim / 2;
    for (int i = (int)tiisg; i < half_r; i += stride) {
        const float freq = pow(theta, -(float)(2 * i) / (float)rotary_dim);
        int ap = pos;
        if (mr.x) {
            const int j3 = i % 3;
            ap = rp[(ulong)pos * 3ul + (ulong)((j3 == 1 && i < 3 * mr.y) ? 1 : (j3 == 2 && i < 3 * mr.z) ? 2 : 0)];
        }
        const float a = (float)ap * freq;
        const float c = cos(a), sn = sin(a);
        const float x1 = vec[i], x2 = vec[i + half_r];
        vec[i]          = x1 * c - x2 * sn;
        vec[i + half_r] = x2 * c + x1 * sn;
    }
    if (is_q) return;

    /* --- stage 3: KV store, kv heads only (was eng_kv_store) --- */
    /* Stage 2's element->lane map differs from stage 3's, so the same
     * reasoning as above applies to its stores. */
    simdgroup_barrier(mem_flags::mem_device);
    const ulong row = (ulong)pos * (ulong)kv_dim + (ulong)head * (ulong)head_dim;
    device const float *vvec = v + (ulong)head * (ulong)head_dim;
#if WM_KV_Q8
    /* q8_0 (llama.cpp's block_q8_0: an fp16 scale, then 32 int8), quantised as its
     * kernel_cpy_f32_q8_0 does: d = amax / 127, q = round(x / d). One block is one
     * pass of the simdgroup, so the host requires 32 lanes and head_dim % 32 == 0;
     * row and head_dim are multiples of 32, so blocks never straddle a head. */
    for (int i0 = 0; i0 < head_dim; i0 += 32) {
        const int i = i0 + (int)tiisg;
        const float kx = vec[i], vx = vvec[i];
        const float kd = simd_max(fabs(kx)) / 127.0f, vd = simd_max(fabs(vx)) / 127.0f;
        const float kid = kd != 0.0f ? 1.0f / kd : 0.0f, vid = vd != 0.0f ? 1.0f / vd : 0.0f;
        const ulong blk = ((row + (ulong)i0) >> 5) * 34ul;
        if (tiisg == 0u) {
            *(device half *)(kc + blk) = (half)kd;
            *(device half *)(vc + blk) = (half)vd;
        }
        kc[blk + 2ul + tiisg] = as_type<uchar>((char)round(kx * kid));
        vc[blk + 2ul + tiisg] = as_type<uchar>((char)round(vx * vid));
    }
#else
    for (int i = (int)tiisg; i < head_dim; i += stride) {
        kc[row + (ulong)i] = (half)vec[i];
        vc[row + (ulong)i] = (half)vvec[i];
    }
#endif
}

#define WM_QKNORM_ROPE_KV_ARGS                                                         \
    device float *q [[buffer(0)]], device float *k [[buffer(1)]],                     \
        device const float *v [[buffer(2)]], device kv_t *kc [[buffer(3)]],          \
        device kv_t *vc [[buffer(4)]], device const float *qw [[buffer(5)]],          \
        device const float *kw [[buffer(6)]], constant int &pos [[buffer(7)]],        \
        constant int &n_head [[buffer(8)]], constant int &n_kv [[buffer(9)]],         \
        constant int &head_dim [[buffer(10)]], constant float &eps [[buffer(11)]],     \
        constant float &theta [[buffer(12)]], constant int &rotary_dim [[buffer(13)]], \
        constant int &kv_dim [[buffer(14)]], device const int *rp [[buffer(17)]],           \
        constant int4 &mr [[buffer(18)]]

kernel void eng_qknorm_rope_kv(WM_QKNORM_ROPE_KV_ARGS,
                               uint hd    [[threadgroup_position_in_grid]],
                               uint tiisg [[thread_index_in_simdgroup]],
                               uint sgw   [[threads_per_simdgroup]]) {
    qknorm_rope_kv_body(q, k, v, kc, vc, qw, kw, pos, n_head, n_kv, head_dim, eps, theta,
                        rotary_dim, kv_dim, rp, mr, hd, tiisg, sgw);
}

/* eng_qknorm_rope_kv over a prefill chunk's m tokens in one dispatch: threadgroup (hd, t)
 * is the per-token kernel's threadgroup hd for token t, at position pos + t, its q / k / v
 * rows q_rs / kv_rs floats apart. The same arithmetic per token, so the same results. */
kernel void eng_qknorm_rope_kv_m(WM_QKNORM_ROPE_KV_ARGS, constant uint &q_rs [[buffer(15)]],
                                 constant uint &kv_rs [[buffer(16)]],
                                 uint2 tg   [[threadgroup_position_in_grid]],
                                 uint tiisg [[thread_index_in_simdgroup]],
                                 uint sgw   [[threads_per_simdgroup]]) {
    const ulong t = tg.y;
    qknorm_rope_kv_body(q + t * q_rs, k + t * kv_rs, v + t * kv_rs, kc, vc, qw, kw,
                        pos + (int)t, n_head, n_kv, head_dim, eps, theta, rotary_dim, kv_dim,
                        rp, mr, tg.x, tiisg, sgw);
}

/* GQA attention: query head h reads kv head h / (n_head / n_kv), and the cache
 * rows are kv_dim-strided rather than n_embd-strided. Otherwise identical to
 * eng_attn, which stays the n_head == n_kv path untouched. */
kernel void eng_attn_gqa(device const float *q       [[buffer(0)]],
                         device const kv_t  *kc      [[buffer(1)]],
                         device const kv_t  *vc      [[buffer(2)]],
                         device float       *ctx_out [[buffer(3)]],
                         constant int       &len     [[buffer(4)]],
                         constant int       &head_dim [[buffer(5)]],
                         constant int       &kv_dim  [[buffer(6)]],
                         constant float     &scale   [[buffer(7)]],
                         constant int       &n_rep   [[buffer(8)]],
                         uint head  [[threadgroup_position_in_grid]],
                         uint tid   [[thread_position_in_threadgroup]],
                         uint tiisg [[thread_index_in_simdgroup]],
                         uint sgitg [[simdgroup_index_in_threadgroup]]) {
    /* Online (flash-attention) softmax: the score vector is never materialised,
     * so threadgroup memory is O(tile) instead of O(len) and context is bounded
     * only by KV-cache memory. `scores[2048]` was both a hard 2048-token cap and
     * 8 KiB of occupancy pressure.
     *
     * Tiling also fixes the access pattern: the old kernel walked this head's
     * whole kc to build the scores and only then walked its whole vc — megabytes
     * apart at long context, so a position's K and V were touched as far apart in
     * time as the algorithm allows. Here each tile's K and V are consumed
     * together. */
    threadgroup float sc[WM_ATTN_TILE];
    threadgroup float red[4];
    threadgroup float acc[WM_ATTN_HEAD_MAX];
    const ulong qoff = (ulong)head * (ulong)head_dim;
    const ulong kvoff = (ulong)(head / (uint)n_rep) * (ulong)head_dim;
    device const float *qh = q + qoff;

    for (uint i = tid; i < (uint)head_dim; i += 128u) acc[i] = 0.0f;
    float m = -INFINITY; /* running max, uniform across the threadgroup */
    float l = 0.0f;      /* running denominator, likewise */
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int base = 0; base < len; base += WM_ATTN_TILE) {
        const int tile = min((int)WM_ATTN_TILE, len - base);

        float local_max = -INFINITY;
        for (uint j = tid; j < (uint)tile; j += 128u) {
            const ulong kr = (ulong)(base + (int)j) * (ulong)kv_dim + kvoff;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            int i = 0;
            for (; i + 4 <= head_dim; i += 4) {
#if WM_KV_Q8
                const float4 k4 = kv_ld4(kc, kr + (ulong)i);
                s0 += qh[i + 0] * k4.x;
                s1 += qh[i + 1] * k4.y;
                s2 += qh[i + 2] * k4.z;
                s3 += qh[i + 3] * k4.w;
#else
                s0 += qh[i + 0] * kv_ld(kc, kr + (ulong)(i + 0));
                s1 += qh[i + 1] * kv_ld(kc, kr + (ulong)(i + 1));
                s2 += qh[i + 2] * kv_ld(kc, kr + (ulong)(i + 2));
                s3 += qh[i + 3] * kv_ld(kc, kr + (ulong)(i + 3));
#endif
            }
            for (; i < head_dim; ++i) s0 += qh[i] * kv_ld(kc, kr + (ulong)(i));
            const float s = (s0 + s1 + s2 + s3) * scale;
            sc[j] = s;
            local_max = max(local_max, s);
        }
        local_max = simd_max(local_max);
        if (tiisg == 0u) red[sgitg] = local_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tile_max = max(max(red[0], red[1]), max(red[2], red[3]));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Renormalise everything carried so far to the new max, then fold the
         * tile in. corr == 1 whenever the tile did not raise the max. */
        const float m_new = max(m, tile_max);
        const float corr = (m == -INFINITY) ? 0.0f : exp(m - m_new);

        float local_sum = 0.0f;
        for (uint j = tid; j < (uint)tile; j += 128u) {
            const float e = exp(sc[j] - m_new);
            sc[j] = e;
            local_sum += e;
        }
        local_sum = simd_sum(local_sum);
        if (tiisg == 0u) red[sgitg] = local_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tile_sum = red[0] + red[1] + red[2] + red[3];

        /* PV pass. One accumulator per thread makes this a serial chain of `tile`
         * fp32 adds, and because fp add is not reassociable the compiler cannot
         * split it — so it also cannot get more than one V load in flight per
         * thread, and each iteration pays full load latency. That is where the
         * kernel's time went: measured by diagnostic twins, the PV pass cost
         * 0.599 ms/token against 0.081 ms for the whole QK pass, on the same
         * ~9 MB of half reads. 15 GB/s effective — latency, not bandwidth.
         *
         * Rationale, measurements and the invariants this relies on:
         * the design notes. */
        for (uint i = tid; i < (uint)head_dim; i += 128u) {
            const ulong vo = (ulong)base * (ulong)kv_dim + kvoff + i;
            float av[WM_ATTN_PV_UNROLL];
            for (int u = 0; u < WM_ATTN_PV_UNROLL; u++) av[u] = 0.0f;
            int j = 0;
            for (; j + WM_ATTN_PV_UNROLL <= tile; j += WM_ATTN_PV_UNROLL)
                for (int u = 0; u < WM_ATTN_PV_UNROLL; u++)
                    av[u] += sc[j + u]
                             * kv_ld(vc, vo + (ulong)(j + u) * (ulong)kv_dim);
            for (; j < tile; ++j)
                av[0] += sc[j] * kv_ld(vc, vo + (ulong)j * (ulong)kv_dim);
            float a = 0.0f;
            for (int u = 0; u < WM_ATTN_PV_UNROLL; u++) a += av[u];
            acc[i] = acc[i] * corr + a;
        }
        l = l * corr + tile_sum;
        m = m_new;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv = 1.0f / l;
    for (uint i = tid; i < (uint)head_dim; i += 128u) ctx_out[qoff + i] = acc[i] * inv;
}

/* Flash-decoding (split-K) attention. The same online softmax as eng_attn_gqa,
 * with the KV range split across several threadgroups per head: each one walks
 * only its own slice and emits an UNNORMALISED partial — that slice's running
 * max `m`, its denominator `l`, and `acc` scaled to that `m`. eng_attn_merge
 * puts the slices back on a common exponent and folds them. */
kernel void eng_attn_gqa_split(device const float  *q        [[buffer(0)]],
                               device const kv_t   *kc       [[buffer(1)]],
                               device const kv_t   *vc       [[buffer(2)]],
                               device float        *part_o   [[buffer(3)]],
                               device float2       *part_ml  [[buffer(4)]],
                               constant int        &len      [[buffer(5)]],
                               constant int        &head_dim [[buffer(6)]],
                               constant int        &kv_dim   [[buffer(7)]],
                               constant float      &scale    [[buffer(8)]],
                               constant int        &n_rep    [[buffer(9)]],
                               constant int        &nsplit   [[buffer(10)]],
                               constant int        &n_head   [[buffer(11)]],
                               uint gid   [[threadgroup_position_in_grid]],
                               uint tid   [[thread_position_in_threadgroup]],
                               uint nt    [[threads_per_threadgroup]],
                               uint tiisg [[thread_index_in_simdgroup]],
                               uint sgitg [[simdgroup_index_in_threadgroup]],
                               uint nsg   [[simdgroups_per_threadgroup]]) {
    /* The grid is linear (MSL requires every thread-position attribute to have
     * the same vector width, and tid/tiisg/sgitg are scalars), so the head and
     * the slice come out of one index and WM_ATTN_SPLIT_AXIS is purely how it
     * is divided — the host dispatch is the same either way. */
#if WM_ATTN_SPLIT_AXIS
    const uint sp = gid / (uint)n_head, head = gid % (uint)n_head;
#else
    const uint head = gid / (uint)nsplit, sp = gid % (uint)nsplit;
#endif
    threadgroup float sc[WM_ATTN_TILE];
    threadgroup float red[WM_ATTN_SPLIT_SG_MAX];
    threadgroup float acc[WM_ATTN_HEAD_MAX];
    const ulong kvoff = (ulong)(head / (uint)n_rep) * (ulong)head_dim;
    device const float *qh = q + (ulong)head * (ulong)head_dim;
    const ulong pbase = (ulong)head * (ulong)nsplit + (ulong)sp;

    /* Sliced in tiles, not positions, so a slice boundary is always
     * tile-aligned and the inner loop stays eng_attn_gqa's unchanged. The
     * remainder goes one tile per slice rather than piling onto the last,
     * which is what keeps the grid balanced when n_tiles is not a multiple of
     * nsplit. */
    const int n_tiles = (len + WM_ATTN_TILE - 1) / WM_ATTN_TILE;
    const int per = n_tiles / nsplit, rem = n_tiles % nsplit;
    const int t0 = (int)sp * per + min((int)sp, rem);
    const int t1 = t0 + per + ((int)sp < rem ? 1 : 0);
    const int start = t0 * WM_ATTN_TILE;
    const int stop = min(len, t1 * WM_ATTN_TILE);

    /* An empty slice cannot happen while the host keeps nsplit <= n_tiles, but
     * the kernel does not rely on that: it publishes the identity partial.
     * m = -INFINITY makes exp(m - M) == 0 in the merge, so such a slice adds
     * nothing to either the numerator or the denominator. The branch is
     * threadgroup-uniform (start/stop depend only on gid, nsplit and len), so
     * returning early here cannot strand a barrier. */
    if (start >= stop) {
        for (uint i = tid; i < (uint)head_dim; i += nt)
            part_o[pbase * (ulong)head_dim + i] = 0.0f;
        if (tid == 0u) part_ml[pbase] = float2(-INFINITY, 0.0f);
        return;
    }

    for (uint i = tid; i < (uint)head_dim; i += nt) acc[i] = 0.0f;
    float m = -INFINITY; /* running max, uniform across the threadgroup */
    float l = 0.0f;      /* running denominator, likewise */
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int base = start; base < stop; base += WM_ATTN_TILE) {
        const int tile = min((int)WM_ATTN_TILE, stop - base);

        float local_max = -INFINITY;
        for (uint j = tid; j < (uint)tile; j += nt) {
            const ulong kr = (ulong)(base + (int)j) * (ulong)kv_dim + kvoff;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            int i = 0;
            for (; i + 4 <= head_dim; i += 4) {
#if WM_KV_Q8
                const float4 k4 = kv_ld4(kc, kr + (ulong)i);
                s0 += qh[i + 0] * k4.x;
                s1 += qh[i + 1] * k4.y;
                s2 += qh[i + 2] * k4.z;
                s3 += qh[i + 3] * k4.w;
#else
                s0 += qh[i + 0] * kv_ld(kc, kr + (ulong)(i + 0));
                s1 += qh[i + 1] * kv_ld(kc, kr + (ulong)(i + 1));
                s2 += qh[i + 2] * kv_ld(kc, kr + (ulong)(i + 2));
                s3 += qh[i + 3] * kv_ld(kc, kr + (ulong)(i + 3));
#endif
            }
            for (; i < head_dim; ++i) s0 += qh[i] * kv_ld(kc, kr + (ulong)(i));
            const float s = (s0 + s1 + s2 + s3) * scale;
            sc[j] = s;
            local_max = max(local_max, s);
        }
        local_max = simd_max(local_max);
        if (tiisg == 0u) red[sgitg] = local_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tile_max = red[0];
        for (uint g = 1u; g < nsg; g++) tile_max = max(tile_max, red[g]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Renormalise everything carried so far to the new max, then fold the
         * tile in. corr == 1 whenever the tile did not raise the max. */
        const float m_new = max(m, tile_max);
        const float corr = (m == -INFINITY) ? 0.0f : exp(m - m_new);

        float local_sum = 0.0f;
        for (uint j = tid; j < (uint)tile; j += nt) {
            const float e = exp(sc[j] - m_new);
            sc[j] = e;
            local_sum += e;
        }
        local_sum = simd_sum(local_sum);
        if (tiisg == 0u) red[sgitg] = local_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tile_sum = 0.0f;
        for (uint g = 0u; g < nsg; g++) tile_sum += red[g];

        /* PV pass — WM_ATTN_PV_UNROLL independent accumulators, for the reason
         * spelled out at length on eng_attn_gqa's copy of this loop. */
        for (uint i = tid; i < (uint)head_dim; i += nt) {
            const ulong vo = (ulong)base * (ulong)kv_dim + kvoff + i;
            float av[WM_ATTN_PV_UNROLL];
            for (int u = 0; u < WM_ATTN_PV_UNROLL; u++) av[u] = 0.0f;
            int j = 0;
            for (; j + WM_ATTN_PV_UNROLL <= tile; j += WM_ATTN_PV_UNROLL)
                for (int u = 0; u < WM_ATTN_PV_UNROLL; u++)
                    av[u] += sc[j + u]
                             * kv_ld(vc, vo + (ulong)(j + u) * (ulong)kv_dim);
            for (; j < tile; ++j)
                av[0] += sc[j] * kv_ld(vc, vo + (ulong)j * (ulong)kv_dim);
            float a = 0.0f;
            for (int u = 0; u < WM_ATTN_PV_UNROLL; u++) a += av[u];
            acc[i] = acc[i] * corr + a;
        }
        l = l * corr + tile_sum;
        m = m_new;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Unnormalised: 1/l belongs to the whole head, not to this slice. Thread i
     * stores exactly the acc[i] it wrote in the loop above — same `tid`-strided
     * mapping — so this needs no barrier of its own. */
    for (uint i = tid; i < (uint)head_dim; i += nt)
        part_o[pbase * (ulong)head_dim + i] = acc[i];
    if (tid == 0u) part_ml[pbase] = float2(m, l);
}

/* Grouped flash-decoding (split-K) attention: eng_attn_gqa_split with the
 * n_rep query heads of one KV group folded into a single threadgroup. */
kernel void eng_attn_gqa_split_g(device const float  *q        [[buffer(0)]],
                                 device const kv_t   *kc       [[buffer(1)]],
                                 device const kv_t   *vc       [[buffer(2)]],
                                 device float        *part_o   [[buffer(3)]],
                                 device float2       *part_ml  [[buffer(4)]],
                                 constant int        &len      [[buffer(5)]],
                                 constant int        &head_dim [[buffer(6)]],
                                 constant int        &kv_dim   [[buffer(7)]],
                                 constant float      &scale    [[buffer(8)]],
                                 constant int        &nsplit   [[buffer(9)]],
                                 uint gid   [[threadgroup_position_in_grid]],
                                 uint tid   [[thread_position_in_threadgroup]],
                                 uint nt    [[threads_per_threadgroup]],
                                 uint tiisg [[thread_index_in_simdgroup]],
                                 uint sgitg [[simdgroup_index_in_threadgroup]],
                                 uint nsg   [[simdgroups_per_threadgroup]]) {
    const uint kvh = gid / (uint)nsplit, sp = gid % (uint)nsplit;

    threadgroup float sc[WM_ATTN_GROUP][WM_ATTN_TILE];
    threadgroup float red[WM_ATTN_GROUP][WM_ATTN_SPLIT_SG_MAX];
    threadgroup float acc[WM_ATTN_GROUP][WM_ATTN_HEAD_MAX];

    const ulong kvoff = (ulong)kvh * (ulong)head_dim;
    /* Query heads kvh*WM_ATTN_GROUP .. +WM_ATTN_GROUP-1 share this KV head,
     * because eng_attn_gqa_split derives its KV head as head / n_rep. */
    device const float *qg = q + (ulong)kvh * (ulong)WM_ATTN_GROUP * (ulong)head_dim;

    /* Sliced in tiles, not positions - eng_attn_gqa_split's arithmetic
     * verbatim, so a boundary is always tile-aligned and the remainder is
     * spread one tile per slice instead of piling onto the last. The host
     * recomputes n_tiles the same way to choose nsplit; keep them in step. */
    const int n_tiles = (len + WM_ATTN_TILE - 1) / WM_ATTN_TILE;
    const int per = n_tiles / nsplit, rem = n_tiles % nsplit;
    const int t0 = (int)sp * per + min((int)sp, rem);
    const int t1 = t0 + per + ((int)sp < rem ? 1 : 0);
    const int start = t0 * WM_ATTN_TILE;
    const int stop = min(len, t1 * WM_ATTN_TILE);

    /* Identity partial for an empty slice: m = -INFINITY makes exp(m - M) == 0
     * in the merge, so it adds nothing to numerator or denominator. The branch
     * is threadgroup-uniform (start/stop depend only on gid, nsplit and len),
     * so returning here cannot strand a barrier. */
    if (start >= stop) {
        for (int h = 0; h < WM_ATTN_GROUP; h++) {
            const ulong pb = ((ulong)(kvh * (uint)WM_ATTN_GROUP + (uint)h)
                              * (ulong)nsplit + (ulong)sp);
            for (uint i = tid; i < (uint)head_dim; i += nt)
                part_o[pb * (ulong)head_dim + i] = 0.0f;
            if (tid == 0u) part_ml[pb] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    for (int h = 0; h < WM_ATTN_GROUP; h++)
        for (uint i = tid; i < (uint)head_dim; i += nt) acc[h][i] = 0.0f;
    float m[WM_ATTN_GROUP], l[WM_ATTN_GROUP];
    for (int h = 0; h < WM_ATTN_GROUP; h++) { m[h] = -INFINITY; l[h] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int base = start; base < stop; base += WM_ATTN_TILE) {
        const int tile = min((int)WM_ATTN_TILE, stop - base);

        float local_max[WM_ATTN_GROUP];
        for (int h = 0; h < WM_ATTN_GROUP; h++) local_max[h] = -INFINITY;

        for (uint j = tid; j < (uint)tile; j += nt) {
            const ulong kr = (ulong)(base + (int)j) * (ulong)kv_dim + kvoff;
            /* One K row, WM_ATTN_GROUP dot products. The four-way split over
             * i mod 4 and the (s0+s1)+(s2+s3) fold are eng_attn_gqa's, so each
             * head's score keeps that kernel's summation order exactly. */
            float s[WM_ATTN_GROUP][4];
            for (int h = 0; h < WM_ATTN_GROUP; h++)
                for (int u = 0; u < 4; u++) s[h][u] = 0.0f;
            int i = 0;
            for (; i + 4 <= head_dim; i += 4) {
#if WM_KV_Q8
                const float4 k4 = kv_ld4(kc, kr + (ulong)i);
                const float k0 = k4.x, k1 = k4.y, k2 = k4.z, k3 = k4.w;
#else
                const float k0 = kv_ld(kc, kr + (ulong)(i + 0)), k1 = kv_ld(kc, kr + (ulong)(i + 1));
                const float k2 = kv_ld(kc, kr + (ulong)(i + 2)), k3 = kv_ld(kc, kr + (ulong)(i + 3));
#endif
                for (int h = 0; h < WM_ATTN_GROUP; h++) {
                    device const float *qh = qg + (ulong)h * (ulong)head_dim;
                    s[h][0] += qh[i + 0] * k0;
                    s[h][1] += qh[i + 1] * k1;
                    s[h][2] += qh[i + 2] * k2;
                    s[h][3] += qh[i + 3] * k3;
                }
            }
            for (; i < head_dim; ++i) {
                const float k0 = kv_ld(kc, kr + (ulong)(i));
                for (int h = 0; h < WM_ATTN_GROUP; h++)
                    s[h][0] += qg[(ulong)h * (ulong)head_dim + i] * k0;
            }
            for (int h = 0; h < WM_ATTN_GROUP; h++) {
                const float sv = (s[h][0] + s[h][1] + s[h][2] + s[h][3]) * scale;
                sc[h][j] = sv;
                local_max[h] = max(local_max[h], sv);
            }
        }
        /* One reduction ROUND for all WM_ATTN_GROUP heads, not one round each:
         * `red` is widened instead, so the barrier count per tile is the
         * ungrouped kernel's. */
        for (int h = 0; h < WM_ATTN_GROUP; h++) {
            const float lm = simd_max(local_max[h]);
            if (tiisg == 0u) red[h][sgitg] = lm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tile_max[WM_ATTN_GROUP];
        for (int h = 0; h < WM_ATTN_GROUP; h++) {
            float tm = red[h][0];
            for (uint g = 1u; g < nsg; g++) tm = max(tm, red[h][g]);
            tile_max[h] = tm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_new[WM_ATTN_GROUP], corr[WM_ATTN_GROUP];
        for (int h = 0; h < WM_ATTN_GROUP; h++) {
            m_new[h] = max(m[h], tile_max[h]);
            corr[h] = (m[h] == -INFINITY) ? 0.0f : exp(m[h] - m_new[h]);
        }

        float local_sum[WM_ATTN_GROUP];
        for (int h = 0; h < WM_ATTN_GROUP; h++) local_sum[h] = 0.0f;
        for (uint j = tid; j < (uint)tile; j += nt) {
            for (int h = 0; h < WM_ATTN_GROUP; h++) {
                const float e = exp(sc[h][j] - m_new[h]);
                sc[h][j] = e;
                local_sum[h] += e;
            }
        }
        for (int h = 0; h < WM_ATTN_GROUP; h++) {
            const float ls = simd_sum(local_sum[h]);
            if (tiisg == 0u) red[h][sgitg] = ls;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tile_sum[WM_ATTN_GROUP];
        for (int h = 0; h < WM_ATTN_GROUP; h++) {
            float ts = 0.0f;
            for (uint g = 0u; g < nsg; g++) ts += red[h][g];
            tile_sum[h] = ts;
        }

        /* PV pass. One V element, WM_ATTN_GROUP accumulator chains - which is
         * where the n_rep-fold saving on the V stream is realised. */
#if WM_KV_Q8
        /* q8: a thread takes two adjacent elements (one block scale, one 2-byte load per
         * key, not two of each); each element's operations and their order are the
         * general loop's, so the results are too. The final store reads acc after the
         * tile loop's closing barrier, so the changed thread mapping needs none. */
        if ((uint)head_dim == 2u * nt) {
            const uint i = 2u * tid;
            const ulong vo = (ulong)base * (ulong)kv_dim + kvoff + i;
            float av0[WM_ATTN_GROUP][WM_ATTN_GPV_UNROLL], av1[WM_ATTN_GROUP][WM_ATTN_GPV_UNROLL];
            for (int h = 0; h < WM_ATTN_GROUP; h++)
                for (int u = 0; u < WM_ATTN_GPV_UNROLL; u++) { av0[h][u] = 0.0f; av1[h][u] = 0.0f; }
            int j = 0;
            for (; j + WM_ATTN_GPV_UNROLL <= tile; j += WM_ATTN_GPV_UNROLL) {
                float v0[WM_ATTN_GPV_UNROLL], v1[WM_ATTN_GPV_UNROLL];
                for (int u = 0; u < WM_ATTN_GPV_UNROLL; u++) {
                    const ulong e = vo + (ulong)(j + u) * (ulong)kv_dim;
                    device const uchar *b = vc + (e >> 5) * 34ul;
                    const float d = (float)(*(device const half *)b);
                    const char2 qv = *(device const packed_char2 *)(b + 2ul + (e & 31ul));
                    v0[u] = (float)qv.x * d;
                    v1[u] = (float)qv.y * d;
                }
                for (int h = 0; h < WM_ATTN_GROUP; h++)
                    for (int u = 0; u < WM_ATTN_GPV_UNROLL; u++) {
                        av0[h][u] += sc[h][j + u] * v0[u];
                        av1[h][u] += sc[h][j + u] * v1[u];
                    }
            }
            for (; j < tile; ++j) {
                const ulong e = vo + (ulong)j * (ulong)kv_dim;
                device const uchar *b = vc + (e >> 5) * 34ul;
                const float d = (float)(*(device const half *)b);
                const char2 qv = *(device const packed_char2 *)(b + 2ul + (e & 31ul));
                const float w0 = (float)qv.x * d, w1 = (float)qv.y * d;
                for (int h = 0; h < WM_ATTN_GROUP; h++) {
                    av0[h][0] += sc[h][j] * w0;
                    av1[h][0] += sc[h][j] * w1;
                }
            }
            for (int h = 0; h < WM_ATTN_GROUP; h++) {
                float a0 = 0.0f, a1 = 0.0f;
                for (int u = 0; u < WM_ATTN_GPV_UNROLL; u++) { a0 += av0[h][u]; a1 += av1[h][u]; }
                acc[h][i] = acc[h][i] * corr[h] + a0;
                acc[h][i + 1] = acc[h][i + 1] * corr[h] + a1;
            }
        } else
#endif
        for (uint i = tid; i < (uint)head_dim; i += nt) {
            const ulong vo = (ulong)base * (ulong)kv_dim + kvoff + i;
            float av[WM_ATTN_GROUP][WM_ATTN_GPV_UNROLL];
            for (int h = 0; h < WM_ATTN_GROUP; h++)
                for (int u = 0; u < WM_ATTN_GPV_UNROLL; u++) av[h][u] = 0.0f;
            int j = 0;
            for (; j + WM_ATTN_GPV_UNROLL <= tile; j += WM_ATTN_GPV_UNROLL) {
                float vv[WM_ATTN_GPV_UNROLL];
                for (int u = 0; u < WM_ATTN_GPV_UNROLL; u++)
                    vv[u] = kv_ld(vc, vo + (ulong)(j + u) * (ulong)kv_dim);
                for (int h = 0; h < WM_ATTN_GROUP; h++)
                    for (int u = 0; u < WM_ATTN_GPV_UNROLL; u++)
                        av[h][u] += sc[h][j + u] * vv[u];
            }
            for (; j < tile; ++j) {
                const float vv = kv_ld(vc, vo + (ulong)j * (ulong)kv_dim);
                for (int h = 0; h < WM_ATTN_GROUP; h++) av[h][0] += sc[h][j] * vv;
            }
            for (int h = 0; h < WM_ATTN_GROUP; h++) {
                float a = 0.0f;
                for (int u = 0; u < WM_ATTN_GPV_UNROLL; u++) a += av[h][u];
                acc[h][i] = acc[h][i] * corr[h] + a;
            }
        }
        for (int h = 0; h < WM_ATTN_GROUP; h++) {
            l[h] = l[h] * corr[h] + tile_sum[h];
            m[h] = m_new[h];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Unnormalised, in eng_attn_gqa_split's layout so eng_attn_merge is
     * unchanged. Thread i stores exactly the acc[h][i] it wrote above - same
     * tid-strided mapping - so this needs no barrier of its own. */
    for (int h = 0; h < WM_ATTN_GROUP; h++) {
        const ulong pb = ((ulong)(kvh * (uint)WM_ATTN_GROUP + (uint)h)
                          * (ulong)nsplit + (ulong)sp);
        for (uint i = tid; i < (uint)head_dim; i += nt)
            part_o[pb * (ulong)head_dim + i] = acc[h][i];
        if (tid == 0u) part_ml[pb] = float2(m[h], l[h]);
    }
}

/* Folds eng_attn_gqa_split's slices. Slice s carries (m_s, l_s) and an acc
 * scaled to m_s; rescaling each by exp(m_s - M) against the global max M puts
 * them all on one exponent, after which numerator and denominator are plain
 * sums.
 *
 * Serial over nsplit in every thread rather than a tree reduction: nsplit is
 * <= WM_ATTN_SPLIT_MAX, the (m, l) loads are threadgroup-uniform so they
 * broadcast, and a tree would need threadgroup memory plus two barriers to
 * save a few dozen FLOPs in a kernel whose entire job is n_head * head_dim
 * elements. Carrying no threadgroup memory also means this kernel's launch
 * width is genuinely free — there is nothing sized against it. */
kernel void eng_attn_merge(device const float  *part_o   [[buffer(0)]],
                           device const float2 *part_ml  [[buffer(1)]],
                           device float        *ctx_out  [[buffer(2)]],
                           constant int        &head_dim [[buffer(3)]],
                           constant int        &nsplit   [[buffer(4)]],
                           uint head [[threadgroup_position_in_grid]],
                           uint tid  [[thread_position_in_threadgroup]],
                           uint nt   [[threads_per_threadgroup]]) {
    const ulong mb = (ulong)head * (ulong)nsplit;
    float M = -INFINITY;
    for (int s = 0; s < nsplit; s++) M = max(M, part_ml[mb + (ulong)s].x);
    float L = 0.0f;
    for (int s = 0; s < nsplit; s++) {
        const float2 ml = part_ml[mb + (ulong)s];
        L += exp(ml.x - M) * ml.y;
    }
    const float inv = 1.0f / L;
    const ulong ob = (ulong)head * (ulong)head_dim;
    for (uint i = tid; i < (uint)head_dim; i += nt) {
        float o = 0.0f;
        for (int s = 0; s < nsplit; s++)
            o += exp(part_ml[mb + (ulong)s].x - M)
                 * part_o[(mb + (ulong)s) * (ulong)head_dim + i];
        ctx_out[ob + i] = o * inv;
    }
}

/* Split Qwen3.5's fused q_proj output into query and gate.
 *
 * q_proj emits (n_head, 2*head_dim) — query then gate per head — so query rows
 * are no longer contiguous at head_dim stride, which every downstream kernel
 * (QK-norm, RoPE, attention) assumes. De-interleave once here rather than teach
 * each of them a stride. */
kernel void eng_split_qgate(device const float *qkv      [[buffer(0)]],
                            device float       *query    [[buffer(1)]],
                            device float       *gate     [[buffer(2)]],
                            constant int       &n_head   [[buffer(3)]],
                            constant int       &head_dim [[buffer(4)]],
                            uint gid [[thread_position_in_grid]]) {
    if ((int)gid >= n_head * head_dim) return;
    const int h = (int)gid / head_dim;
    const int i = (int)gid % head_dim;
    device const float *src = qkv + (ulong)h * (ulong)(2 * head_dim);
    query[gid] = src[i];
    gate[gid] = src[head_dim + i];
}

/* eng_split_qgate over a prefill chunk: gid.y is the token (rows contiguous). */
kernel void eng_split_qgate_m(device const float *qkv      [[buffer(0)]],
                              device float       *query    [[buffer(1)]],
                              device float       *gate     [[buffer(2)]],
                              constant int       &n_head   [[buffer(3)]],
                              constant int       &head_dim [[buffer(4)]],
                              uint2 g [[thread_position_in_grid]]) {
    const int n = n_head * head_dim;
    if ((int)g.x >= n) return;
    const ulong t = g.y;
    const int h = (int)g.x / head_dim;
    const int i = (int)g.x % head_dim;
    device const float *src = qkv + t * (ulong)(2 * n) + (ulong)h * (ulong)(2 * head_dim);
    query[t * (ulong)n + g.x] = src[i];
    gate[t * (ulong)n + g.x] = src[head_dim + i];
}

/* ---- Gated-DeltaNet (Qwen3.5 `linear_attention` layers) -------------------
 *
 * Mirrors qwen_deltanet_step in whittle_engine.c. Every kernel here acts on tensors
 * two to three orders smaller than a projection; what is specific to the recurrence is
 * the *state*: S is read and written twice per token and must survive between command
 * buffers.
 */

/* Plain f32 GEMV, one simdgroup per output row.
 *
 * The DeltaNet decay/write gates (in_proj_a / in_proj_b) are the only linears
 * training leaves unquantised, and they are tiny — n_v rows, so 32 on the 9B
 * against a projection's thousands. No point in a tiled variant. */
kernel void eng_f32_gemv(device const float *x     [[buffer(0)]],
                         device const float *w     [[buffer(1)]],
                         device float       *y     [[buffer(2)]],
                         constant int       &in_f  [[buffer(3)]],
                         constant int       &out_f [[buffer(4)]],
                         uint row   [[threadgroup_position_in_grid]],
                         uint tiisg [[thread_index_in_simdgroup]]) {
    if ((int)row >= out_f) return;
    device const float *wr = w + (ulong)row * (ulong)in_f;
    float acc = 0.0f;
    for (int i = (int)tiisg; i < in_f; i += 32) acc += x[i] * wr[i];
    acc = simd_sum(acc);
    if (tiisg == 0u) y[row] = acc;
}

/* The same dot product, WM_F32_THREADS threads wide and loading float4. */
static inline float4 f32_w4(device const float4 *w, int i) { return w[i]; }
/* The high halves of f32 weights whose low halves are zero: exact. */
static inline float4 f32_w4(device const ushort4 *w, int i) {
    return as_type<float4>(uint4(w[i]) << 16);
}

#define WM_F32_GEMV_W_ARGS(W)                                                  \
    device const float4 *x [[buffer(0)]], device const W *w [[buffer(1)]],     \
        device float *y [[buffer(2)]], constant int &in_f [[buffer(3)]],        \
        constant int &out_f [[buffer(4)]],                                     \
        uint row [[threadgroup_position_in_grid]],                             \
        uint tid [[thread_position_in_threadgroup]],                           \
        uint nt [[threads_per_threadgroup]],                                   \
        uint sgid [[simdgroup_index_in_threadgroup]],                          \
        uint nsg [[simdgroups_per_threadgroup]],                               \
        uint tiisg [[thread_index_in_simdgroup]]

template <typename W>
static inline void f32_gemv_w(device const float4 *x, device const W *w, device float *y,
                              int in_f, int out_f, uint row, uint tid, uint nt,
                              uint sgid, uint nsg, uint tiisg,
                              threadgroup float *red) {
    /* Uniform over the threadgroup, so the barriers below are still reached by
     * every thread that did not take it. */
    if ((int)row >= out_f) return;

    const int n4 = in_f >> 2;
    device const W *wr = w + (ulong)row * (ulong)n4;
    float acc = 0.0f;
    for (int i = (int)tid; i < n4; i += (int)nt) {
        const float4 a = x[i], b = f32_w4(wr, i);
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    acc = simd_sum(acc);
    if (tiisg == 0u) red[sgid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t = 0.0f;
        for (uint s = 0u; s < nsg; s++) t += red[s];
        y[row] = t;
    }
}

kernel void eng_f32_gemv_w(WM_F32_GEMV_W_ARGS(float4)) {
    threadgroup float red[WM_F32_THREADS / 32];
    f32_gemv_w(x, w, y, in_f, out_f, row, tid, nt, sgid, nsg, tiisg, red);
}

/* The same matvec over bf16-exact weights stored as their high halves: the
 * products and their order are eng_f32_gemv_w's, at half the weight bytes. */
kernel void eng_bf16_gemv_w(WM_F32_GEMV_W_ARGS(ushort4)) {
    threadgroup float red[WM_F32_THREADS / 32];
    f32_gemv_w(x, w, y, in_f, out_f, row, tid, nt, sgid, nsg, tiisg, red);
}

/* Both over a prefill chunk: threadgroup (row, t) is the per-token kernel's row for token t,
 * whose x row is x_rs float4s on and y row y_rs floats on. */
#define WM_F32_GEMV_W_M_ARGS(W)                                                \
    device const float4 *x [[buffer(0)]], device const W *w [[buffer(1)]],     \
        device float *y [[buffer(2)]], constant int &in_f [[buffer(3)]],        \
        constant int &out_f [[buffer(4)]], constant uint &x_rs [[buffer(5)]],   \
        constant uint &y_rs [[buffer(6)]],                                     \
        uint2 tg [[threadgroup_position_in_grid]],                             \
        uint2 tid [[thread_position_in_threadgroup]],                          \
        uint2 nt [[threads_per_threadgroup]],                                  \
        uint sgid [[simdgroup_index_in_threadgroup]],                          \
        uint nsg [[simdgroups_per_threadgroup]],                               \
        uint tiisg [[thread_index_in_simdgroup]]

kernel void eng_f32_gemv_w_m(WM_F32_GEMV_W_M_ARGS(float4)) {
    threadgroup float red[WM_F32_THREADS / 32];
    f32_gemv_w(x + (ulong)tg.y * x_rs, w, y + (ulong)tg.y * y_rs, in_f, out_f, tg.x, tid.x,
               nt.x, sgid, nsg, tiisg, red);
}

kernel void eng_bf16_gemv_w_m(WM_F32_GEMV_W_M_ARGS(ushort4)) {
    threadgroup float red[WM_F32_THREADS / 32];
    f32_gemv_w(x + (ulong)tg.y * x_rs, w, y + (ulong)tg.y * y_rs, in_f, out_f, tg.x, tid.x,
               nt.x, sgid, nsg, tiisg, red);
}

/* Causal depthwise conv (width w) over [history … new column] + SiLU, then the
 * history shift, in one dispatch.
 *
 * One thread per channel, and a thread owns its channel in *every* history row —
 * so reading the window, writing the output and shifting the window are all
 * private to it and the shift needs no barrier against the read. The window
 * lives in registers, which is what bounds w at WM_DN_CONV_MAX. */
/* eng_dn_conv_silu over a prefill chunk: one thread per channel walks the
 * chunk's n_tok columns in order, carrying the window in registers and writing
 * the history back once. Per token the arithmetic is eng_dn_conv_silu's
 * exactly -- the window it reads is the one the per-token kernel would have
 * read back from `hist` -- so the outputs are bit-identical. */
kernel void eng_dn_conv_silu_m(device const float *mixed    [[buffer(0)]],
                               device float       *hist     [[buffer(1)]],
                               device const float *cw       [[buffer(2)]],
                               device float       *out      [[buffer(3)]],
                               constant int       &conv_dim [[buffer(4)]],
                               constant int       &w        [[buffer(5)]],
                               constant int       &n_tok    [[buffer(6)]],
                               uint gid [[thread_position_in_grid]]) {
    if ((int)gid >= conv_dim) return;
    float win[WM_DN_CONV_MAX];
    for (int jj = 0; jj < w - 1; jj++) win[jj] = hist[(ulong)jj * conv_dim + gid];
    device const float *crow = cw + (ulong)gid * (ulong)w;
    for (int t = 0; t < n_tok; t++) {
        const float m = mixed[(ulong)t * (ulong)conv_dim + gid];
        float acc = 0.0f;
        for (int jj = 0; jj < w - 1; jj++) acc += crow[jj] * win[jj];
        acc += crow[w - 1] * m;
        out[(ulong)t * (ulong)conv_dim + gid] = acc / (1.0f + exp(-acc));
        for (int jj = 0; jj < w - 2; jj++) win[jj] = win[jj + 1];
        if (w >= 2) win[w - 2] = m;
    }
    for (int jj = 0; jj < w - 1; jj++) hist[(ulong)jj * conv_dim + gid] = win[jj];
}

/* `ring`, when non-null, receives the history as it enters the step (the
 * rollback snapshot), in hist's layout. */
static inline void dn_conv_silu(device const float *mixed, device float *hist,
                                device const float *cw, device float *out,
                                const int conv_dim, const int w, device float *ring,
                                const uint gid) {
    if ((int)gid >= conv_dim) return;
    float win[WM_DN_CONV_MAX];
    for (int jj = 0; jj < w - 1; jj++) win[jj] = hist[(ulong)jj * conv_dim + gid];
    if (ring)
        for (int jj = 0; jj < w - 1; jj++) ring[(ulong)jj * conv_dim + gid] = win[jj];
    const float m = mixed[gid];

    device const float *crow = cw + (ulong)gid * (ulong)w;
    float acc = 0.0f;
    for (int jj = 0; jj < w - 1; jj++) acc += crow[jj] * win[jj];
    acc += crow[w - 1] * m;
    out[gid] = acc / (1.0f + exp(-acc));

    /* Drop the oldest column, append the new one. */
    for (int jj = 0; jj < w - 2; jj++) hist[(ulong)jj * conv_dim + gid] = win[jj + 1];
    if (w >= 2) hist[(ulong)(w - 2) * conv_dim + gid] = m;
}

kernel void eng_dn_conv_silu(device const float *mixed    [[buffer(0)]],
                             device float       *hist     [[buffer(1)]],
                             device const float *cw       [[buffer(2)]],
                             device float       *out      [[buffer(3)]],
                             constant int       &conv_dim [[buffer(4)]],
                             constant int       &w        [[buffer(5)]],
                             uint gid [[thread_position_in_grid]]) {
    dn_conv_silu(mixed, hist, cw, out, conv_dim, w, nullptr, gid);
}

kernel void eng_dn_conv_silu_s(device const float *mixed    [[buffer(0)]],
                               device float       *hist     [[buffer(1)]],
                               device const float *cw       [[buffer(2)]],
                               device float       *out      [[buffer(3)]],
                               constant int       &conv_dim [[buffer(4)]],
                               constant int       &w        [[buffer(5)]],
                               device float       *ring     [[buffer(6)]],
                               uint gid [[thread_position_in_grid]]) {
    dn_conv_silu(mixed, hist, cw, out, conv_dim, w, ring, gid);
}

/* Per-head gates, in place over in_proj_a / in_proj_b's outputs:
 *   g = −exp(A_log)·softplus(a + dt_bias),  β = sigmoid(b).
 *
 * The branch is the standard stable softplus, matching the C. MSL has no log1p,
 * so the inner term is log(1 + x): the branch already keeps x ≤ 1, and the case
 * log1p exists for — x so small that 1 + x rounds to 1 — is exactly the tail
 * where softplus → max(sp, 0) anyway, so the difference is below f32 epsilon on
 * the result rather than on the intermediate. */
kernel void eng_dn_gates(device float       *g       [[buffer(0)]],
                         device float       *beta    [[buffer(1)]],
                         device const float *A_log   [[buffer(2)]],
                         device const float *dt_bias [[buffer(3)]],
                         constant int       &n_v     [[buffer(4)]],
                         uint gid [[thread_position_in_grid]]) {
    if ((int)gid >= n_v) return;
    const float sp = g[gid] + dt_bias[gid];
    const float softplus = sp > 0.0f ? sp + log(1.0f + exp(-sp)) : log(1.0f + exp(sp));
    g[gid] = -exp(A_log[gid]) * softplus;
    beta[gid] = 1.0f / (1.0f + exp(-beta[gid]));
}

/* eng_dn_gates over a prefill chunk: gid.y is the token (rows n_v apart). */
kernel void eng_dn_gates_m(device float       *g       [[buffer(0)]],
                           device float       *beta    [[buffer(1)]],
                           device const float *A_log   [[buffer(2)]],
                           device const float *dt_bias [[buffer(3)]],
                           constant int       &n_v     [[buffer(4)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= n_v) return;
    const ulong e = gid.y * (ulong)n_v + gid.x;
    const float sp = g[e] + dt_bias[gid.x];
    const float softplus = sp > 0.0f ? sp + log(1.0f + exp(-sp)) : log(1.0f + exp(sp));
    g[e] = -exp(A_log[gid.x]) * softplus;
    beta[e] = 1.0f / (1.0f + exp(-beta[e]));
}

/* qk-norm, the delta rule on the carried state, and the gated RMSNorm, fused
 * into ONE dispatch of one threadgroup per value head. */
/* Loads issued ahead of eng_dn_head's two serial sums of squares (qk-norm,
 * gated RMSNorm); the adds keep their order. */
#define WM_DN_RB 32

#define WM_DN_HEAD_ARGS                                                         \
    device float *state [[buffer(0)]], device const float *conv [[buffer(1)]],     \
        device float *q [[buffer(2)]], device float *k [[buffer(3)]],              \
        device const float *gv [[buffer(4)]], device const float *betav [[buffer(5)]], \
        device float *core [[buffer(6)]], device const float *z [[buffer(7)]],     \
        device const float *nw [[buffer(8)]], constant int &rep [[buffer(9)]],     \
        constant int &dk [[buffer(10)]], constant int &dv [[buffer(11)]],          \
        constant int &key_dim [[buffer(12)]], constant float &qscale [[buffer(13)]], \
        constant float &eps [[buffer(14)]],                                        \
        uint hv [[threadgroup_position_in_grid]],                                  \
        uint tid [[thread_position_in_threadgroup]],                               \
        uint nthreads [[threads_per_threadgroup]]
#define WM_DN_HEAD_PASS                                                         \
    state, conv, q, k, gv, betav, core, z, nw, rep, dk, dv, key_dim, qscale, eps, hv, \
        tid, nthreads

/* `ring`, when non-null, receives each head's state as it enters the step (the
 * rollback snapshot), in state's layout. Stage 2's first pass loads every
 * element exactly once before changing it, so the copy rides on those loads. */
static inline void dn_head(device float *state, device const float *conv,
                           device float *q, device float *k, device const float *gv,
                           device const float *betav, device float *core,
                           device const float *z, device const float *nw,
                           const int rep, const int dk, const int dv,
                           const int key_dim, const float qscale, const float eps,
                           const uint hv, const uint tid, const uint nthreads,
                           threadgroup float *sh, device float *ring) {
    /* sh: [0] qinv, [1] kinv. Stage 3 deliberately broadcasts nothing -- see
     * its comment. */

    /* ---- stage 1: split q/k out of the conv output, repeat_interleave the
     * n_k key heads up to n_v value heads, L2-normalise, fold 1/sqrt(dk) into
     * q. Was eng_dn_qk; the two sums-of-squares run on two threads so each
     * keeps eng_dn_qk's serial accumulation order exactly. The j loop is
     * strided by nthreads so it stays correct for a threadgroup narrower than
     * the two reductions. */
    const int kh = (int)hv / rep;
    device const float *qs = conv + (ulong)kh * (ulong)dk;
    device const float *ks = conv + (ulong)key_dim + (ulong)kh * (ulong)dk;
    device float *qd = q + (ulong)hv * (ulong)dk;
    device float *kd = k + (ulong)hv * (ulong)dk;

    for (uint j = tid; j < 2u; j += nthreads) {
        device const float *src = (j == 0u) ? qs : ks;
        float n = 0.0f;
        int i = 0;
        for (; i + WM_DN_RB <= dk; i += WM_DN_RB) {
            float sv[WM_DN_RB];
            for (int u = 0; u < WM_DN_RB; u++) sv[u] = src[i + u];
            for (int u = 0; u < WM_DN_RB; u++) n += sv[u] * sv[u];
        }
        for (; i < dk; i++) n += src[i] * src[i];
        sh[j] = 1.0f / sqrt(n + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float qinv = sh[0], kinv = sh[1];
    for (int i = (int)tid; i < dk; i += (int)nthreads) {
        qd[i] = qs[i] * qinv * qscale;
        kd[i] = ks[i] * kinv;
    }
    /* q/k are device buffers, so the flag has to name device memory: stage 2
     * reads lanes of them that stage 1 wrote on a different thread. */
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    /* ---- stage 2: the delta rule on the carried fast-weight state. Was
     * eng_dn_recur, unchanged: S is (dk, dv) row-major per head and one thread
     * owns one dv column end to end -- decay, kᵀS, the rank-1 write and qᵀS all
     * touch only S[·, iv] -- so consecutive threads read consecutive addresses
     * and every access to the token's largest tensor is coalesced.
     *
     * Two passes rather than one because `dl` needs the complete kᵀS reduction
     * over dk before the write can start; holding the column in registers to
     * fuse them would cost dk registers per thread. Same arithmetic in the same
     * order as the C, and WM_DN_U's batching preserves that order exactly, so
     * the CPU-parity contract stays true. Both loops are blocked by WM_DN_U so
     * a thread has that many state loads in flight instead of one; see WM_DN_U
     * for why the interleaved store is what made the unblocked form pay full
     * load latency dk times. */
    device float *S = state + (ulong)hv * (ulong)dk * (ulong)dv;
    device float *R = ring ? ring + (ulong)hv * (ulong)dk * (ulong)dv : nullptr;
    const float gt = exp(gv[hv]);
    const float bt = betav[hv];
    device const float *kt = kd;
    device const float *qt = qd;
    device const float *vt = conv + 2 * (ulong)key_dim + (ulong)hv * (ulong)dv;
    device float *co = core + (ulong)hv * (ulong)dv;
    device const float *zt = z + (ulong)hv * (ulong)dv;

    for (int iv = (int)tid; iv < dv; iv += (int)nthreads) {
        float kvm = 0.0f;
        int ik = 0;
        for (; ik + WM_DN_U <= dk; ik += WM_DN_U) { /* decay, then kᵀ·S */
            float sr[WM_DN_U], kk[WM_DN_U];
            for (int u = 0; u < WM_DN_U; u++) sr[u] = S[(ulong)(ik + u) * dv + iv];
            if (R)
                for (int u = 0; u < WM_DN_U; u++) R[(ulong)(ik + u) * dv + iv] = sr[u];
            for (int u = 0; u < WM_DN_U; u++) kk[u] = kt[ik + u];
            for (int u = 0; u < WM_DN_U; u++) sr[u] *= gt;
            for (int u = 0; u < WM_DN_U; u++) S[(ulong)(ik + u) * dv + iv] = sr[u];
            for (int u = 0; u < WM_DN_U; u++) kvm += sr[u] * kk[u];
        }
        for (; ik < dk; ik++) { /* dk need not be a multiple of WM_DN_U */
            if (R) R[(ulong)ik * dv + iv] = S[(ulong)ik * dv + iv];
            const float sr = S[(ulong)ik * dv + iv] * gt;
            S[(ulong)ik * dv + iv] = sr;
            kvm += sr * kt[ik];
        }
        const float dl = (vt[iv] - kvm) * bt;
        float acc = 0.0f;
        ik = 0;
        for (; ik + WM_DN_U <= dk; ik += WM_DN_U) { /* rank-1 write, then qᵀ·S */
            float sr[WM_DN_U], kk[WM_DN_U], qq[WM_DN_U];
            for (int u = 0; u < WM_DN_U; u++) sr[u] = S[(ulong)(ik + u) * dv + iv];
            for (int u = 0; u < WM_DN_U; u++) kk[u] = kt[ik + u];
            for (int u = 0; u < WM_DN_U; u++) qq[u] = qt[ik + u];
            for (int u = 0; u < WM_DN_U; u++) sr[u] += kk[u] * dl;
            for (int u = 0; u < WM_DN_U; u++) S[(ulong)(ik + u) * dv + iv] = sr[u];
            for (int u = 0; u < WM_DN_U; u++) acc += sr[u] * qq[u];
        }
        for (; ik < dk; ik++) {
            const float sr = S[(ulong)ik * dv + iv] + kt[ik] * dl;
            S[(ulong)ik * dv + iv] = sr;
            acc += sr * qt[ik];
        }
        co[iv] = acc;
    }
    /* core is a device buffer and the sum of squares below reads every column,
     * including ones this thread did not write. */
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    /* ---- stage 3: gated RMSNorm over dv, in place: normed · weight · silu(z).
     * Was eng_dn_gnorm.
     *
     * Rationale, measurements and the invariants this relies on:
     * the design notes. */
    float ss = 0.0f;
    int jv = 0;
    for (; jv + WM_DN_RB <= dv; jv += WM_DN_RB) {
        float cv[WM_DN_RB];
        for (int u = 0; u < WM_DN_RB; u++) cv[u] = co[jv + u];
        for (int u = 0; u < WM_DN_RB; u++) ss += cv[u] * cv[u];
    }
    for (; jv < dv; jv++) ss += co[jv] * co[jv];
    const float inv = 1.0f / sqrt(ss / (float)dv + eps);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for (int iv = (int)tid; iv < dv; iv += (int)nthreads) {
        const float zz = zt[iv];
        co[iv] = co[iv] * inv * nw[iv] * (zz / (1.0f + exp(-zz)));
    }
}

kernel void eng_dn_head(WM_DN_HEAD_ARGS) {
    threadgroup float sh[2];
    dn_head(WM_DN_HEAD_PASS, sh, nullptr);
}

kernel void eng_dn_head_s(WM_DN_HEAD_ARGS, device float *ring [[buffer(15)]]) {
    threadgroup float sh[2];
    dn_head(WM_DN_HEAD_PASS, sh, ring);
}

/* eng_dn_head over a prefill chunk: one dispatch walks the chunk's n_tok
 * tokens in order. */
/* eng_dn_head_m's body, shared with eng_dn_head_ms below. SNAP is a statement
 * run at the top of each token, before that token touches the state column;
 * eng_dn_head_m passes nothing, so its text is exactly the kernel it always was. */
#define WM_DN_HEAD_M_BODY(SNAP) \
    threadgroup float sh[2];                                                             \
    threadgroup float qks[2 * WM_DN_DK]; /* raw q | k of this token */                   \
    threadgroup float qkn[2 * WM_DN_DK]; /* normalised q | k */                          \
    threadgroup float cor[WM_DN_DK];     /* stage 2's output row */                      \
    const ulong vstride = (ulong)n_v * (ulong)dv;                                        \
    const int iv = (int)tid;                                                             \
    device float *S = state + (ulong)hv * (ulong)dk * (ulong)dv;                         \
    float col[WM_DN_DK];                                                                 \
    for (int ik = 0; ik < WM_DN_DK; ik++) col[ik] = S[(ulong)ik * dv + iv];              \
    for (int t = 0; t < n_tok; t++) {                                                    \
    SNAP                                                                                 \
    device const float *conv  = conv0 + (ulong)t * (ulong)cstride;                       \
    device const float *gv    = gv0 + (ulong)t * (ulong)n_v;                             \
    device const float *betav = betav0 + (ulong)t * (ulong)n_v;                          \
    device float       *core  = core0 + (ulong)t * vstride;                              \
    device const float *z     = z0 + (ulong)t * vstride;                                 \
        const int kh = (int)hv / rep;                                                    \
        device const float *qs = conv + (ulong)kh * (ulong)dk;                           \
        device const float *ks = conv + (ulong)key_dim + (ulong)kh * (ulong)dk;          \
        device float *qd = q + (ulong)hv * (ulong)dk;                                    \
        device float *kd = k + (ulong)hv * (ulong)dk;                                    \
                                                                                         \
        qks[tid] = qs[tid];                                                              \
        qks[dk + tid] = ks[tid];                                                         \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                 \
        for (uint j = tid; j < 2u; j += nthreads) {                                      \
            threadgroup const float *src = qks + j * (uint)dk;                           \
            float n = 0.0f;                                                              \
            for (int i = 0; i < dk; i++) n += src[i] * src[i];                           \
            sh[j] = 1.0f / sqrt(n + 1e-6f);                                              \
        }                                                                                \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                 \
        const float qinv = sh[0], kinv = sh[1];                                          \
        for (int i = (int)tid; i < dk; i += (int)nthreads) {                             \
            qd[i] = qs[i] * qinv * qscale;                                               \
            kd[i] = ks[i] * kinv;                                                        \
            qkn[i] = qd[i];                                                              \
            qkn[dk + i] = kd[i];                                                         \
        }                                                                                \
        /* Stage 2 reads the normalised q/k from qkn. They also go to the q/k            \
         * scratch -- which nothing downstream reads -- because this is the              \
         * form measured bit-identical to eng_dn_head; seemingly neutral                 \
         * rewrites of this stage (computing qkn without the store, an `if`              \
         * for the two-thread loop) change the result's bits under fast math. */         \
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);         \
                                                                                         \
        /* ---- stage 2: the delta rule, eng_dn_head's two passes in its                 \
         * order, on this thread's register copy of its column. */                       \
        const float gt = exp(gv[hv]);                                                    \
        const float bt = betav[hv];                                                      \
        threadgroup const float *kt = qkn + dk;                                          \
        threadgroup const float *qt = qkn;                                               \
        device const float *vt = conv + 2 * (ulong)key_dim + (ulong)hv * (ulong)dv;      \
        device float *co = core + (ulong)hv * (ulong)dv;                                 \
        device const float *zt = z + (ulong)hv * (ulong)dv;                              \
                                                                                         \
        {                                                                                \
            float kvm = 0.0f;                                                            \
            for (int ik = 0; ik < WM_DN_DK; ik++) { /* decay, then kᵀ·S */               \
                const float sr = col[ik] * gt;                                           \
                col[ik] = sr;                                                            \
                kvm += sr * kt[ik];                                                      \
            }                                                                            \
            const float dl = (vt[iv] - kvm) * bt;                                        \
            float acc = 0.0f;                                                            \
            for (int ik = 0; ik < WM_DN_DK; ik++) { /* rank-1 write, then qᵀ·S */        \
                const float sr = col[ik] + kt[ik] * dl;                                  \
                col[ik] = sr;                                                            \
                acc += sr * qt[ik];                                                      \
            }                                                                            \
            co[iv] = acc;                                                                \
            cor[iv] = acc;                                                               \
        }                                                                                \
        /* Stage 3's sum of squares reads every column of cor, including ones            \
         * this thread did not write. */                                                 \
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);         \
                                                                                         \
        /* ---- stage 3: gated RMSNorm over dv, in place: normed · weight · silu(z).     \
         * Was eng_dn_gnorm.                                                             \
         *                                                                               \
         * Rationale, measurements and the invariants this relies on:                    \
         * the design notes. */ \
        float ss = 0.0f;                                                                 \
        for (int iv = 0; iv < dv; iv++) ss += cor[iv] * cor[iv];                         \
        const float inv = 1.0f / sqrt(ss / (float)dv + eps);                             \
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);         \
        for (int iv = (int)tid; iv < dv; iv += (int)nthreads) {                          \
            const float zz = zt[iv];                                                     \
            co[iv] = co[iv] * inv * nw[iv] * (zz / (1.0f + exp(-zz)));                   \
        }                                                                                \
    /* Token t+1 rewrites q/k, sh, qks, qkn and cor, which token t read. */              \
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);             \
    }                                                                                    \
    for (int ik = 0; ik < WM_DN_DK; ik++) S[(ulong)ik * dv + iv] = col[ik];              \

kernel void eng_dn_head_m(device float       *state   [[buffer(0)]],
                          device const float *conv0   [[buffer(1)]],
                          device float       *q       [[buffer(2)]],
                          device float       *k       [[buffer(3)]],
                          device const float *gv0     [[buffer(4)]],
                          device const float *betav0  [[buffer(5)]],
                          device float       *core0   [[buffer(6)]],
                          device const float *z0      [[buffer(7)]],
                          device const float *nw      [[buffer(8)]],
                          constant int       &rep     [[buffer(9)]],
                          constant int       &dk      [[buffer(10)]],
                          constant int       &dv      [[buffer(11)]],
                          constant int       &key_dim [[buffer(12)]],
                          constant float     &qscale  [[buffer(13)]],
                          constant float     &eps     [[buffer(14)]],
                          constant int       &n_tok   [[buffer(15)]],
                          constant int       &cstride [[buffer(16)]],
                          uint hv       [[threadgroup_position_in_grid]],
                          uint n_v      [[threadgroups_per_grid]],
                          uint tid      [[thread_position_in_threadgroup]],
                          uint nthreads [[threads_per_threadgroup]]) {
    WM_DN_HEAD_M_BODY()
}

/* eng_dn_head_m for the tail of a prefill whose positions can be rolled back
 * to: the same kernel, plus each token's entry state stored into the rollback
 * ring (whittle_metal_prefill's exact tail). */
/* Ring slot (pos0 + t) % snap_cap of this head's state, as it stands at token
 * t's entry: whittle_session_set_pos's snapshot, taken on the GPU. */
#define WM_DN_SNAP_RING                                                          \
    {                                                                            \
        device float *R = ring + (ulong)((pos0 + t) % snap_cap) * (ulong)rstride \
                          + (ulong)hv * (ulong)dk * (ulong)dv;                   \
        for (int ik = 0; ik < WM_DN_DK; ik++) R[(ulong)ik * dv + iv] = col[ik];  \
    }
kernel void eng_dn_head_ms(device float       *state   [[buffer(0)]],
                          device const float *conv0   [[buffer(1)]],
                          device float       *q       [[buffer(2)]],
                          device float       *k       [[buffer(3)]],
                          device const float *gv0     [[buffer(4)]],
                          device const float *betav0  [[buffer(5)]],
                          device float       *core0   [[buffer(6)]],
                          device const float *z0      [[buffer(7)]],
                          device const float *nw      [[buffer(8)]],
                          constant int       &rep     [[buffer(9)]],
                          constant int       &dk      [[buffer(10)]],
                          constant int       &dv      [[buffer(11)]],
                          constant int       &key_dim [[buffer(12)]],
                          constant float     &qscale  [[buffer(13)]],
                          constant float     &eps     [[buffer(14)]],
                          constant int       &n_tok   [[buffer(15)]],
                          constant int       &cstride [[buffer(16)]],
                          device float       *ring    [[buffer(17)]],
                          constant int       &pos0    [[buffer(18)]],
                          constant int       &snap_cap [[buffer(19)]],
                          constant uint      &rstride [[buffer(20)]],
                          uint hv       [[threadgroup_position_in_grid]],
                          uint n_v      [[threadgroups_per_grid]],
                          uint tid      [[thread_position_in_threadgroup]],
                          uint nthreads [[threads_per_threadgroup]]) {
    WM_DN_HEAD_M_BODY(WM_DN_SNAP_RING)
}

/* The delta rule over the batched (never rolled back to) part of a prefill
 * chunk: eng_dn_head_m's stage 2, with everything that does not read the state
 * moved off the sequential walk. eng_dn_head_m pays five threadgroup barriers
 * and four serial 128-long sums per token on 32 threadgroups; here a thread
 * owns WM_DN_DK / WM_PF_DN_P rows of one state column and walks the chunk with
 * no barrier at all:
 *  - q/k normalisation is folded in as scalars: the thread's lanes (the
 *    WM_PF_DN_P adjacent lanes of its column) sum |q|^2, |k|^2 and q.k over the
 *    raw rows alongside the two state dot products, in one pass;
 *  - with S' = g S + k dl, the output q.S' = g (q.S) + dl (q.k), so both dot
 *    products read the state as it enters the token and the update is a plain
 *    fma sweep after them;
 *  - the gated RMSNorm over dv is token-parallel and runs after the walk
 *    (eng_pf_dn_gnorm), from the raw outputs this writes to core.
 * Same math as eng_dn_head_m, reassociated: the batched part's GEMMs already
 * drift at this level, and the exact tail keeps eng_dn_head_ms. */
kernel void eng_pf_dn_rec(device float       *state   [[buffer(0)]],
                          device const float *conv0   [[buffer(1)]],
                          device const float *gv0     [[buffer(2)]],
                          device const float *betav0  [[buffer(3)]],
                          device float       *core0   [[buffer(4)]],
                          constant int       &rep     [[buffer(5)]],
                          constant int       &n_v     [[buffer(6)]],
                          constant int       &key_dim [[buffer(7)]],
                          constant float     &qscale  [[buffer(8)]],
                          constant int       &n_tok   [[buffer(9)]],
                          constant int       &cstride [[buffer(10)]],
                          uint gid [[thread_position_in_grid]]) {
    constexpr int D = WM_DN_DK, P = WM_PF_DN_P, R = D / P;
    const int part = (int)(gid % (uint)P);
    const int cidx = (int)(gid / (uint)P);
    const int hv = cidx / D, iv = cidx % D;
    const int r0 = part * R;
    const ulong vstride = (ulong)n_v * (ulong)D;
    device float *S = state + (ulong)hv * (ulong)D * (ulong)D;
    float col[R];
    for (int i = 0; i < R; i++) col[i] = S[(ulong)(r0 + i) * D + iv];
    const ulong qo = (ulong)(hv / rep) * D + (ulong)r0;
    const ulong ko = (ulong)key_dim + qo;
    const ulong vo = 2 * (ulong)key_dim + (ulong)hv * D + (ulong)iv;
    for (int t = 0; t < n_tok; t++) {
        device const float *conv = conv0 + (ulong)t * (ulong)cstride;
        device const float4 *qs = (device const float4 *)(conv + qo);
        device const float4 *ks = (device const float4 *)(conv + ko);
        float4 aqq = 0.0f, akk = 0.0f, aqk = 0.0f, ask = 0.0f, asq = 0.0f;
        for (int j = 0; j < R / 4; j++) {
            const float4 qv = qs[j], kv = ks[j];
            const float4 c = float4(col[4 * j], col[4 * j + 1], col[4 * j + 2], col[4 * j + 3]);
            aqq = fma(qv, qv, aqq);
            akk = fma(kv, kv, akk);
            aqk = fma(qv, kv, aqk);
            ask = fma(c, kv, ask);
            asq = fma(c, qv, asq);
        }
        float qq = (aqq.x + aqq.y) + (aqq.z + aqq.w);
        float kk = (akk.x + akk.y) + (akk.z + akk.w);
        float qk = (aqk.x + aqk.y) + (aqk.z + aqk.w);
        float sk = (ask.x + ask.y) + (ask.z + ask.w);
        float sq = (asq.x + asq.y) + (asq.z + asq.w);
        for (ushort o = 1; o < (ushort)P; o <<= 1) {
            qq += simd_shuffle_xor(qq, o);
            kk += simd_shuffle_xor(kk, o);
            qk += simd_shuffle_xor(qk, o);
            sk += simd_shuffle_xor(sk, o);
            sq += simd_shuffle_xor(sq, o);
        }
        const float qinv = 1.0f / sqrt(qq + 1e-6f) * qscale;
        const float kinv = 1.0f / sqrt(kk + 1e-6f);
        const float gt = exp(gv0[(ulong)t * (ulong)n_v + (ulong)hv]);
        const float bt = betav0[(ulong)t * (ulong)n_v + (ulong)hv];
        const float dl = (conv[vo] - gt * kinv * sk) * bt;
        const float dk = dl * kinv;
        for (int j = 0; j < R / 4; j++) {
            const float4 kv = ks[j];
            for (int e = 0; e < 4; e++) col[4 * j + e] = fma(col[4 * j + e], gt, kv[e] * dk);
        }
        if (part == 0)
            core0[(ulong)t * vstride + (ulong)hv * D + (ulong)iv] =
                qinv * (gt * sq + dk * qk);
    }
    for (int i = 0; i < R; i++) S[(ulong)(r0 + i) * D + iv] = col[i];
}

/* eng_dn_head's stage 3 over a batched chunk, one simdgroup per (head, token),
 * in place on eng_pf_dn_rec's raw outputs: normed * weight * silu(z). */
kernel void eng_pf_dn_gnorm(device float       *core0 [[buffer(0)]],
                            device const float *z0    [[buffer(1)]],
                            device const float *nw    [[buffer(2)]],
                            constant float     &eps   [[buffer(3)]],
                            uint2 tg   [[threadgroup_position_in_grid]],
                            uint2 ntg  [[threadgroups_per_grid]],
                            uint  lane [[thread_index_in_simdgroup]]) {
    constexpr int D = WM_DN_DK;
    const ulong o = ((ulong)tg.y * (ulong)ntg.x + (ulong)tg.x) * D;
    device float *co = core0 + o;
    device const float *z = z0 + o;
    float v[D / 32];
    float ss = 0.0f;
    for (int i = 0; i < D / 32; i++) {
        v[i] = co[lane + 32 * i];
        ss = fma(v[i], v[i], ss);
    }
    ss = simd_sum(ss);
    const float inv = 1.0f / sqrt(ss / (float)D + eps);
    for (int i = 0; i < D / 32; i++) {
        const int iv = (int)lane + 32 * i;
        const float zz = z[iv];
        co[iv] = v[i] * inv * nw[iv] * (zz / (1.0f + exp(-zz)));
    }
}

/* The conv history as it stands at token t's entry -- ring slot
 * (pos0 + t) % snap_cap, row jj of w - 1 -- gathered rather than stepped: row jj
 * is input t + jj of the sequence (hist rows, then the chunk's mixed rows).
 * Two passes, since hist is overwritten by the conv kernel that reads mixed:
 * from_hist = 1 runs before it, from_hist = 0 beside it. */
kernel void eng_pf_conv_snap(device const float *hist     [[buffer(0)]],
                             device const float *mixed    [[buffer(1)]],
                             device float       *ring     [[buffer(2)]],
                             constant int       &conv_dim [[buffer(3)]],
                             constant int       &w        [[buffer(4)]],
                             constant int       &pos0     [[buffer(5)]],
                             constant int       &snap_cap [[buffer(6)]],
                             constant uint      &rstride  [[buffer(7)]],
                             constant int       &from_hist [[buffer(8)]],
                             uint3 gid [[thread_position_in_grid]]) {
    const int ch = (int)gid.x, jj = (int)gid.y, t = (int)gid.z;
    if (ch >= conv_dim) return;
    const int src = t + jj;
    const int in_hist = src < w - 1;
    if (in_hist != from_hist) return;
    ring[(ulong)((pos0 + t) % snap_cap) * (ulong)rstride + (ulong)jj * (ulong)conv_dim + ch] =
        in_hist ? hist[(ulong)src * (ulong)conv_dim + ch]
                : mixed[(ulong)(src - (w - 1)) * (ulong)conv_dim + ch];
}

)MSL";

/* Mirrors the MSL #define of the same name above — the shader's accumulator is
 * threadgroup-resident and so compile-time bounded, and the host has to reject
 * a head_dim the shader cannot hold. Keep the two in step. */
#define WM_ATTN_HEAD_MAX 256

/* Mirrors of the MSL #defines of the same name — the host sizes the partial
 * buffers and picks the slice count, the shader indexes them, and the two have
 * to agree. Keep in step.
 *
 * WM_ATTN_SPLIT_TGS is the only one that is a tuning choice rather than a
 * bound: it is how many threadgroups the split dispatch aims to put in flight,
 * which on a 40-core GPU wants to be several per core. nsplit is derived from
 * it and n_head, then capped so no slice is thinner than
 * WM_ATTN_SPLIT_MIN_TILES KV tiles — below that the slice stops covering its
 * own dispatch and the merge, and short-context callers should just run
 * eng_attn_gqa. That cap is also what keeps short-context decode (which never
 * reach two tiles at a 1-token prompt) structurally on the unsplit path. */
#define WM_ATTN_TILE 128
#define WM_ATTN_SPLIT_THREADS 128
#define WM_ATTN_SPLIT_MAX 32
#define WM_ATTN_SPLIT_TGS 256
#define WM_ATTN_SPLIT_MIN_TILES 2

/* Mirrors of the grouped kernel's MSL #defines. WM_ATTN_GROUP is a hard
 * contract, not a tuning knob: the shader dimensions `sc`, `red` and `acc` by
 * it and derives its query heads as kvh * WM_ATTN_GROUP + h, so the host must
 * select eng_attn_gqa_split_g only when n_rep matches it exactly. */
#define WM_ATTN_GROUP 4
#define WM_ATTN_SPLIT_MIN_TILES_G 1
#define WM_ATTN_SPLIT_MIN_TOTAL_TILES 4

/* Command buffers the decode step's dispatches are split across. */
#define WM_STEP_CBS 6

/* Threads in the single eng_rms threadgroup; the kernel reads this back from
 * [[threads_per_threadgroup]], so it is the only place the width is stated. */
#define WM_RMS_TG 1024

/* Per-encoder binding cache — skip setBuffer calls that would rebind the
 * already-bound (buffer, offset) at an index. Reset at every encoder
 * start. */
typedef struct {
    __unsafe_unretained id<MTLBuffer> buf[16];
    NSUInteger off[16];
} wm_bindcache;

typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLBuffer> weights; /* the whole .whittlebin, no-copy when possible */
    /* la_in_a / la_in_b of every DeltaNet layer as bf16 (high halves), in
     * DeltaNet slot order, a then b; nil unless every value is bf16-exact. */
    id<MTLBuffer> gates_bf16;
    id<MTLComputePipelineState> p_rms, p_touch,
        p_attn_gqa, p_attn_gqa_split, p_attn_merge, /* decode attention, and its split */
        p_attn_gqa_split_g, /* ... with the n_rep query heads folded per threadgroup */
        p_split_qgate, p_qknorm_rope_kv, /* gated q_proj; qk_norm + partial RoPE + KV store */
        p_f32_gemv_w_m, p_bf16_gemv_w_m, p_dn_gates_m, p_split_qgate_m, p_qknorm_rope_kv_m,
        p_f32_gemv, p_f32_gemv_w, p_bf16_gemv_w, p_dn_conv, p_dn_conv_s, p_dn_gates,
        p_dn_head, p_dn_head_s, /* Gated-DeltaNet */
        p_dn_conv_m, p_dn_head_m, /* ... the same two, looped over a prefill chunk */
        p_dn_head_ms, p_pf_conv_snap, /* ... and the rollback snapshots of its exact tail */
        p_pf_dn_rec, p_pf_dn_gnorm, /* the batched part's recurrence (nil: eng_dn_head_m) */
        /* the activation coders: the norm, SiLU·up, the output gate, a plain copy */
        p_rms_q8, p_silu_q8, p_gate_mul_q8, p_q8_cvt;
    int tg_gemm_fast; /* wm_pf_linear's bulk rows: eng_tg_gemm_bulk */
    /* wm_pf_linear's rows on the matrix units (eng_tg_mm, Apple10), where built; tg_mm_on
     * is set only around wm_pf_linear's call, whose codes carry the int8 copy */
    id<MTLComputePipelineState> p_tg_mm;
    int tg_mm_on;
    /* wm_tg_fa on the matrix units (eng_fa_mm, for this context's KV type; 4 query heads per
     * KV head, D 256), where built; WHITTLE_FA_MM=0 keeps llama.cpp's simdgroup kernel */
    id<MTLComputePipelineState> p_fa_mm, p_fa_qpack;
    /* the integer GEMV, the head plane, the prefill GEMMs, the flash attention and the
     * ternary embedding */
    id<MTLComputePipelineState> p_tg_gemv[4], p_tg_plane[4], p_tg_gemm, p_tg_gemm_fast,
        p_tg_copy, p_tg_fa, p_tg_fa_blk, p_tg_fa_mask, p_tg_draft[2], p_embed_tg, p_embed_img;
    wm_config cfg;
    wm_block *blocks;
    wm_bindcache bc; /* valid for the encoder being built (single-threaded) */
    int kv_q8; /* WHITTLE_KV=q8: the KV cache as q8_0 blocks */
    int tg_r1, tg_ch1, tg_rv, tg_chv; /* tg_gemv's rows x chunks per lane: one activation row; several */
    /* WHITTLE_DENSE (1: the one-row GEMVs, 2: every GEMV pass): tg_gemv_dense on a dense-trit
     * copy of each ternary linear, made at load (wm_dense_buf), keyed by the linear's bits_off.
     * The masks stay for the prefill GEMMs, so both copies are in memory. 0 = off. */
    int dense_on;
    id<MTLComputePipelineState> p_tg_dense[10]; /* tg_gemv_dense: the 4 gemv, 4 plane, 2 draft */
    NSMutableDictionary<NSNumber *, id<MTLBuffer>> *dense_bufs;
    /* A trit_pack file: the matrix-unit GEMM reads the dense trits in place (p_tg_mm_t). The
     * other GEMMs read masks: eng_tg_trits_unpack turns one linear's trits back into masks in
     * trit_scratch before its GEMM, the scratch made at first use, trit_scratch_max bytes (the
     * largest linear a GEMM reads). */
    id<MTLComputePipelineState> p_tg_unpack, p_tg_mm_t;
    id<MTLBuffer> trit_scratch;
    NSUInteger trit_scratch_max;
    /* Set when a GEMM over more than 20 rows of a trit_pack file found no scratch (its
     * allocation failed): the GEMV passes read bit-planes, which such rows are not coded as, so
     * the pass is skipped and the call that encoded it fails instead of returning wrong logits. */
    int trit_scratch_failed;
} wm_ctx;

/* tg_gemv's shape: rows per simdgroup x consecutive 32-input chunks per lane per step, for one
 * activation row (decode, the drafter's heads) and for several (a verify). 1 x 4 and 2 x 1 by
 * default; the M5 decodes with 2 x 4 and the M5 Max with 4 x 1 (wm_tg_shape).
 * WHITTLE_TG_GEMV=R1xCH1,RVxCHV overrides both (each 1-4) for sweeping a new GPU. Any shape
 * gives the same logits: the integer sums are exact in any order. */
/* Seconds on the uptime clock, for WHITTLE_TG_TIMING. */
static inline double wm_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_UPTIME_RAW, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void wm_tg_shape(wm_ctx *ctx) {
    ctx->tg_r1 = 1; ctx->tg_ch1 = 4; ctx->tg_rv = 2; ctx->tg_chv = 1;
    /* Per-GPU one-row (decode) shape where a search over shapes found a better one: the same speed within about 1%
     * for about 15% less CPU + GPU energy per token over a 1,024-token decode (macmon, mains, the
     * release file). The several-row (verify) shape stays 2 x 1 everywhere: no other was better with
     * drafting. GPUs not listed keep 1 x 4. */
    NSString *gpu = ctx->device.name ?: @"";
    if ([gpu isEqualToString:@"Apple M5 Max"]) {
        ctx->tg_r1 = 4; ctx->tg_ch1 = 1;
    } else if ([gpu isEqualToString:@"Apple M5"]) {
        ctx->tg_r1 = 2; ctx->tg_ch1 = 4;
    }
    /* WHITTLE_TG_GEMV: unset or "auto" keeps the above; "speed" is 1 x 4 and 2 x 1 on every GPU (the
     * fastest plain decode, about 1% faster on the M5 and M5 Max for about 15% more energy a token);
     * R1xCH1,RVxCHV sets both shapes. */
    const char *e = getenv("WHITTLE_TG_GEMV");
    if (e && (!strcmp(e, "auto") || !*e)) e = NULL;
    if (e && !strcmp(e, "speed")) {
        ctx->tg_r1 = 1; ctx->tg_ch1 = 4; ctx->tg_rv = 2; ctx->tg_chv = 1;
        fprintf(stderr, "[whittle-metal] tg_gemv 1x4 one row, 2x1 several (WHITTLE_TG_GEMV=speed)\n");
        return;
    }
    int a, b, c, d;
    if (e && sscanf(e, "%dx%d,%dx%d", &a, &b, &c, &d) == 4 && a >= 1 && a <= 4 && b >= 1 && b <= 4 &&
        c >= 1 && c <= 4 && d >= 1 && d <= 4) {
        ctx->tg_r1 = a; ctx->tg_ch1 = b; ctx->tg_rv = c; ctx->tg_chv = d;
        fprintf(stderr, "[whittle-metal] tg_gemv %dx%d one row, %dx%d several (WHITTLE_TG_GEMV)\n", a, b, c, d);
    } else if (e) {
        fprintf(stderr, "[whittle-metal] WHITTLE_TG_GEMV=%s ignored: want auto, speed or R1xCH1,RVxCHV, each 1-4\n", e);
    }
}

/* Bytes of one KV-cache row (kv_dim values): f16, or q8_0's 34 bytes per 32. */
static inline NSUInteger wm_kv_row_bytes(const wm_ctx *ctx, int kv_dim) {
    return ctx->kv_q8 ? (NSUInteger)(kv_dim / 32) * 34u : (NSUInteger)kv_dim * 2u;
}

/* KV cache slot of a layer. Only full-attention layers (and the MTP head, at
 * layer == n_layer) have a cache; Gated-DeltaNet layers carry a recurrent state
 * instead. Indexing by attention layer cuts the cache by n_layer / n_attn: 4x on
 * the Qwen3.5 hybrid (8 of 32), ~1.6 GB at 16k context. With no DeltaNet layers
 * the slot is the layer index, as before. */
static inline NSUInteger wm_kv_slot(const wm_ctx *ctx, int layer) {
    int slot = 0;
    for (int l = 0; l < layer && l < ctx->cfg.n_layer; l++)
        slot += ctx->blocks[l].kind != WM_LINEAR_ATTN;
    return (NSUInteger)slot;
}

typedef struct {
    int max_ctx;
    id<MTLBuffer> kc, vc; /* (n_layer, max_ctx, d) half each */
    id<MTLBuffer> x, h, q, k, v, ctxv, outv, gate, up, logits;
    id<MTLBuffer> qkv;    /* (3, d) float — fused q/k/v output */
    /* Flash-decoding partials: (n_head, WM_ATTN_SPLIT_MAX, head_dim) float of
     * unnormalised per-slice output, and the (m, l) that says what exponent
     * each slice is on. Scratch — written and consumed inside one layer's pair
     * of dispatches, then reused by the next. */
    id<MTLBuffer> attn_part, attn_ml;
    /* Gated-DeltaNet. dn_state and dn_conv are the only GPU buffers that carry
     * meaning ACROSS command buffers — everything else above is scratch reset
     * each token. Shared storage so the host can snapshot/roll them back at a
     * step boundary (see whittle_metal_session_deltanet_state). nil when the model
     * has no linear-attention layer. */
    id<MTLBuffer> dn_state; /* (lin_layers, n_v, dk, dv) float — fast weights */
    id<MTLBuffer> dn_conv;  /* (lin_layers, w-1, conv_dim) float — conv history */
    /* Per-token DeltaNet scratch, reused across layers. */
    id<MTLBuffer> dn_mixed, dn_cv, dn_q, dn_k, dn_g, dn_beta, dn_z, dn_core;
    /* the activation codes the linears read; q/k/v read slot 0 together */
    id<MTLBuffer> sc;
    /* Batched prefill (whittle_metal_prefill): the per-token scratch above,
     * WM_PF_CHUNK tokens deep, allocated on first use. Token t of a buffer sits
     * at t x (that buffer's per-token width); pf_sc is (3 slots, WM_PF_CHUNK,
     * max_in) so each slot is one strided activation matrix. */
    id<MTLBuffer> pf_x, pf_h, pf_sc, pf_qkv, pf_q, pf_k, pf_v, pf_gate, pf_up,
        pf_ctxv, pf_part, pf_ml, pf_mixed, pf_cv, pf_g, pf_beta, pf_z, pf_core;
    /* The exact tail (see whittle_metal_prefill): while pf_exact is set, the
     * chunk encoder runs decode's own per-token GEMVs and stores each token's
     * DeltaNet entry state into the host's rollback ring, wrapped no-copy in
     * pf_ring_state / pf_ring_conv (pf_ring_host is what they wrap). */
    int pf_exact, pf_snap_cap;
    id<MTLBuffer> pf_ring_state, pf_ring_conv;
    const void *pf_ring_host;
    /* >= 0 while wm_step_qwen also stores the DeltaNet entry state into ring
     * slot step_snap % pf_snap_cap, i.e. the position being stepped. */
    int step_snap;
    /* MTP (cfg.has_mtp): the trunk's final-normed hidden rows of the last chunk
     * (pf_hn), the head's input pairs (pf_cat, 2·n_embd per row), every row's logits
     * of a verify (pf_logits), and the head's own last normed output and draft logits.
     * pf_rows_out: the chunk encoder also norms every row into pf_hn, and with
     * pf_logits_all writes every row's logits. */
    id<MTLBuffer> pf_hn, pf_cat, pf_logits, mtp_hn, draft;
    int mtp_follow, pf_rows_out, pf_logits_all;
    int pf_m_last; /* rows in the last chunk, whose hidden rows pf_hn holds */
    int pf_kv_only; /* wm_pf_attn stops once the K/V rows are stored (last layer, see wm_pf_chunk) */
    id<MTLBuffer> fa_mask, fa_blk; /* eng_tg_fa's causal mask and its per-block summary */
    id<MTLBuffer> fa_qh; /* eng_fa_mm's queries: half, grouped by KV head, pre-scaled */
    /* Images (whittle_metal_set_rope, whittle_metal_set_image): once mrope is set, every RoPE
     * reads its slot's (t, h, w) positions from rope3 (int, 3 a slot, max_ctx slots), with the
     * mrope_section counts mr_h, mr_w; and while mm_n > 0 the slots mm_pos0 .. mm_pos0 + mm_n - 1
     * take their input rows from mm_embd instead of the token embedding. */
    id<MTLBuffer> rope3, mm_embd;
    int mrope, mr_h, mr_w, mm_pos0, mm_n;
} wm_sess;

/* NOTE: a (buffer, offset) skip-cache here is a trap — setBytes calls
 * share the argument-index space and silently invalidate slots the
 * cache believes are bound (measured: corrupted k4 decode). Encode is
 * 0.23 ms/token; the redundant rebinds Xcode flags are not worth it. */
static inline void wm_bind(wm_ctx *ctx, id<MTLComputeCommandEncoder> enc,
                           id<MTLBuffer> buf, NSUInteger off, NSUInteger idx) {
    (void)ctx;
    [enc setBuffer:buf offset:off atIndex:idx];
}

/* One ternary embedding row (cfg.embed_tg) into x at x_off: eng_embed_tg, a threadgroup of 512
 * a block. Leaves its own pipeline set, so a caller interleaving it re-sets its own. */
static void wm_embed_tg(wm_ctx *ctx, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                        NSUInteger x_off, int32_t token) {
    const wm_config *c = &ctx->cfg;
    const int d = c->n_embd;
    const float rc = 1.0f / sqrtf(512.0f);
    [enc setComputePipelineState:ctx->p_embed_tg];
    wm_bind(ctx, enc, ctx->weights, c->embed_pn_off, 0);
    wm_bind(ctx, enc, x, x_off, 1);
    [enc setBytes:&token length:4 atIndex:2];
    [enc setBytes:&d length:4 atIndex:3];
    wm_bind(ctx, enc, ctx->weights, c->embed_gscale_off, 4);
    wm_bind(ctx, enc, ctx->weights, c->tg_signs_off, 5);
    [enc setBytes:&rc length:4 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)d / 512, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
}

/* Bind the RoPE's position table (buffers 17 and 18 of eng_qknorm_rope_kv and _m): the
 * session's rope3 once an image set it, else any buffer, unread. */
static void wm_bind_rope(wm_ctx *ctx, wm_sess *s, id<MTLComputeCommandEncoder> enc) {
    const int mr[4] = {s->mrope && s->rope3 ? 1 : 0, s->mr_h, s->mr_w, 0};
    wm_bind(ctx, enc, s->rope3 ? s->rope3 : s->x, 0, 17);
    [enc setBytes:mr length:sizeof mr atIndex:18];
}

/* The input row of slot `slot` into x at x_off: an image's row (whittle_metal_set_image) where
 * one is set, else token's embedding. */
static void wm_embed_slot(wm_ctx *ctx, wm_sess *s, id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> x, NSUInteger x_off, int32_t token, int slot) {
    if (s->mm_n > 0 && slot >= s->mm_pos0 && slot < s->mm_pos0 + s->mm_n) {
        const int d = ctx->cfg.n_embd;
        [enc setComputePipelineState:ctx->p_embed_img];
        wm_bind(ctx, enc, s->mm_embd, (NSUInteger)(slot - s->mm_pos0) * (NSUInteger)d * 4, 0);
        wm_bind(ctx, enc, x, x_off, 1);
        [enc dispatchThreads:MTLSizeMake((NSUInteger)d, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    wm_embed_tg(ctx, enc, x, x_off, token);
}

static inline void wm_bind_reset(wm_ctx *ctx) {
    memset(&ctx->bc, 0, sizeof ctx->bc);
}

#define WM_SPLIT_MAX 16

static void wm_err(char *err, size_t err_len, const char *msg) {
    if (err && err_len) snprintf(err, err_len, "%s", msg);
}

/* Widest activation vector any GEMV on this model consumes, and so the width
 * every per-activation scratch buffer is sized and strided by.
 *
 * n_ff or n_embd covers a transformer block. DeltaNet's la_out consumes
 * value_dim, which is neither — it happens to equal n_embd on an earlier checkpoint, but that
 * is a property of that model's head shape and not something to rely on.
 * The allocation in whittle_metal_session_create and the slot strides below must
 * agree exactly (a slot offset past the end of the buffer is a silent
 * out-of-bounds read), which is why they share this rather than each computing
 * their own max. */
static size_t wm_max_act_width(const wm_config *c) {
    size_t m = (size_t)(c->n_ff > c->n_embd ? c->n_ff : c->n_embd);
    if (c->lin_layers > 0) {
        const size_t value_dim = (size_t)c->lin_n_v_heads * (size_t)c->lin_v_dim;
        if (value_dim > m) m = value_dim;
    }
    return m;
}

/* la_in_a / la_in_b are f32 tensors, but the checkpoints hold bf16 values in
 * them (low 16 bits zero), so their high halves carry the same numbers at half
 * the bytes every decode step streams. Packed only when that holds for every
 * value of every layer; otherwise gates_bf16 stays nil and the f32 tensors are
 * read. */
static void wm_pack_gates(wm_ctx *ctx, const uint8_t *map) {
    const wm_config *c = &ctx->cfg;
    if (c->lin_layers <= 0 || c->n_embd % 4) return;
    const size_t n = (size_t)c->lin_n_v_heads * (size_t)c->n_embd;
    /* Pass 0 checks every value, pass 1 packs. */
    for (int pass = 0; pass < 2; pass++) {
        id<MTLBuffer> buf = nil;
        if (pass) {
            buf = [ctx->device newBufferWithLength:2 * (size_t)c->lin_layers * n * 2
                                           options:MTLResourceStorageModeShared];
            if (!buf) return;
        }
        uint16_t *dst = buf ? (uint16_t *)buf.contents : NULL;
        for (int L = 0; L < c->n_layer; L++) {
            const wm_block *b = &ctx->blocks[L];
            if (b->kind != WM_LINEAR_ATTN) continue;
            for (int which = 0; which < 2; which++) {
                const uint64_t off = which ? b->la_in_b_off : b->la_in_a_off;
                if (off & 3ull) return;
                const uint32_t *src = (const uint32_t *)(map + off);
                if (!dst) {
                    for (size_t i = 0; i < n; i++)
                        if (src[i] & 0xffffu) return;
                } else {
                    for (size_t i = 0; i < n; i++) dst[i] = (uint16_t)(src[i] >> 16);
                    dst += n;
                }
            }
        }
        ctx->gates_bf16 = buf;
    }
}

/* Binds gate projection `which` (0: la_in_a, 1: la_in_b) of DeltaNet slot
 * `slot` at buffer 1 and returns the pipeline that reads it. f32_vec is the
 * callers' float4 predicate; the bf16 copy is only read under it. */
static id<MTLComputePipelineState> wm_gate_bind(wm_ctx *ctx, id<MTLComputeCommandEncoder> enc,
                                                const wm_block *b, int slot, int which,
                                                int f32_vec) {
    const wm_config *c = &ctx->cfg;
    if (f32_vec && ctx->gates_bf16) {
        const NSUInteger n = (NSUInteger)c->lin_n_v_heads * (NSUInteger)c->n_embd * 2;
        wm_bind(ctx, enc, ctx->gates_bf16, (2 * (NSUInteger)slot + (NSUInteger)which) * n, 1);
        return ctx->p_bf16_gemv_w;
    }
    wm_bind(ctx, enc, ctx->weights, which == 0 ? b->la_in_a_off : b->la_in_b_off, 1);
    return f32_vec ? ctx->p_f32_gemv_w : ctx->p_f32_gemv;
}

static int wm_pf_supported(const wm_ctx *ctx);

/* Whether this model's shape fits the coded-activation path: every linear and the head on
 * 128-input groups, and each code fitting an sc slot. */
static int wm_act8_ok(const wm_ctx *ctx) {
    const wm_config *c = &ctx->cfg;
    if (!c->attn_output_gate || c->lin_layers <= 0)
        return 0;
    const int w = (int)wm_max_act_width(c);
    const wm_lin *hd = &c->lm_head_lin;
    if (hd->group_size != 128 || hd->in_f != c->n_embd || (c->n_embd & 127)) return 0;
    for (int L = 0; L < c->n_layer; L++) {
        const wm_block *b = &ctx->blocks[L];
        const int dn = b->kind == WM_LINEAR_ATTN;
        const wm_lin *l[7] = {dn ? &b->la_in_qkv : &b->attn_q, dn ? &b->la_in_z : &b->attn_k,
                              dn ? &b->la_out : &b->attn_v, dn ? NULL : &b->attn_output,
                              &b->ffn_gate, &b->ffn_up, &b->ffn_down};
        for (int i = 0; i < 7; i++)
            if (l[i] && (l[i]->group_size != 128 || (l[i]->in_f & 127) || l[i]->in_f > w))
                return 0;
    }
    return 1;
}

#include "whittle_tg_fa_src.h" /* whittle_tg_fa.metal: llama.cpp's flash attention */

/* Defined with the other Metal 4 source below. */
static NSString *const kWhittleTgMmMSL;

static NSString *const kWhittleTgMSL = @R"MSL(
/* ---- Ternary-grouped (quant 4): the trainer's rotated int8 activation code and the exact
 * integer GEMV against the ternary weights.
 *
 * Every linear's input x goes through the same model-wide rotation, so one coded
 * vector serves every linear that reads x and the act8 plumbing carries it: each
 * producer writes the code into sc slot 0 instead of q8, and every GEMV reads it.
 *   xr = bf16(c * FWHT_512(signs * bf16(x)))   per 512-input block
 *   s  = 6 * sqrt(sum xr^2 / K) / 127,  q = clamp(rint(xr / s), +-127)
 *   y  = bf16(f32(sum_g L_g * sum_{k in g} q_k T_k) * s * wscale)
 * The code is laid out as [s, 3 pad][per 32 inputs: S (q < 0), M_0..M_6 (bits of |q|)]
 * [q as half, K of them]: the bit-planes make the GEMV's dot a handful of popcounts per
 * 32 inputs, and the halves feed the prefill GEMM's matrix units.
 *
 * Compiled apart from kWhittleMSL with fast math off: the code is rint(x / s) and has
 * to land on the CPU's (whittle_engine.c tg_code_row) integer. */
#include <metal_stdlib>
using namespace metal;

#define TG_BLOCK 512
#define TG_UNROLL _Pragma("clang loop unroll(full)")
/* TG_XA (the host sets it on a trit_pack file): the planes after the sign are A_i = S ^ M_i, the
 * words tg_gemv_dense's dot takes, rather than the magnitude bits M_i; only the dense GEMVs
 * read planes on such a file. */
#ifndef TG_XA
#define TG_XA 0
#endif

static inline ushort tg_tobf(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}
static inline float tg_bf(ushort h) { return as_type<float>(uint(h) << 16); }
static inline float tg_rbf(float f) { return tg_bf(tg_tobf(f)); }

/* xs (bf16, k of them) -> the code at q. 512 threads. A simdgroup takes a whole 512-block
 * (lane l holds elements l + 32 i, i < 16), so the butterfly's strides below 32 are lane
 * shuffles and the rest are in registers: no barrier, and the blocks run side by side.
 * Every element sees the same additions in the same order as a one-thread-per-element
 * butterfly, so the rotation is bit-identical to it. */
/* Sums over a 512-position block structure in one fixed order whatever the threadgroup's
 * width nt (512 or 128): position p accumulates over the blocks in order (acc), the 32
 * positions of each of the 16 lane groups meet in a simd_sum, and the 16 partials add in
 * order. A thread holds positions t, t + nt, ...; red has 16 floats. */
#define TG_SUM16(red, t, nt, ACC_EXPR, OUT)                                         \
    {                                                                              \
        for (uint pi_ = 0; pi_ < TG_BLOCK / (nt); pi_++) {                         \
            const uint p_ = (t) + (nt) * pi_;                                      \
            float acc = 0.0f;                                                      \
            ACC_EXPR                                                               \
            acc = simd_sum(acc);                                                   \
            if ((p_ & 31u) == 0u) (red)[p_ / 32u] = acc;                           \
        }                                                                          \
        threadgroup_barrier(mem_flags::mem_threadgroup);                           \
        OUT = 0.0f;                                                                \
        for (int j_ = 0; j_ < TG_BLOCK / 32; j_++) OUT += (red)[j_];               \
        threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    }

static void tg_code(device ushort *xs, int k, device uchar *q, device const float *signs,
                    float c, uint t, uint nt, threadgroup float *red, bool planes) {
    threadgroup_barrier(mem_flags::mem_device);
    const uint sgi = t / 32u, ln32 = t & 31u;
    float sgn[16];
    TG_UNROLL
    for (int i = 0; i < 16; i++) sgn[i] = signs[ln32 + 32 * i];
    for (int b = (int)sgi; b < k / TG_BLOCK; b += (int)(nt / 32u)) {
        device ushort *xb = xs + b * TG_BLOCK + ln32;
        float v[16];
        TG_UNROLL
        for (int i = 0; i < 16; i++) v[i] = tg_bf(xb[32 * i]) * sgn[i];
        TG_UNROLL
        for (ushort h = 1; h < 32; h <<= 1)
            TG_UNROLL
            for (int i = 0; i < 16; i++) {
                const float o = simd_shuffle_xor(v[i], h);
                v[i] = (ln32 & h) ? (o - v[i]) : (v[i] + o);
            }
        TG_UNROLL
        for (int hh = 1; hh < 16; hh <<= 1) /* stride 32 hh: element pairs (i, i | hh) */
            TG_UNROLL
            for (int i = 0; i < 16; i++)
                if (!(i & hh)) {
                    const float x0 = v[i], x1 = v[i | hh];
                    v[i] = x0 + x1;
                    v[i | hh] = x0 - x1;
                }
        TG_UNROLL
        for (int i = 0; i < 16; i++) xb[32 * i] = tg_tobf(v[i] * c);
    }
    threadgroup_barrier(mem_flags::mem_device);
    float ss;
    TG_SUM16(red, t, nt,
             for (int b = 0; b < k / TG_BLOCK; b++) {
                 const float rv = tg_bf(xs[b * TG_BLOCK + (int)p_]);
                 acc = fma(rv, rv, acc);
             }, ss)
    const float s = ss > 0.0f ? (6.0f * sqrt(ss / (float)k)) / 127.0f : 1.0f;
    device uint *pl = (device uint *)(q + 16);
    device half *qh = (device half *)(q + 16 + k);
    const uint ln = t & 31u;
    for (int i = (int)t; i < k; i += (int)nt) { /* a simdgroup holds 32 consecutive codes */
        const int qv = (int)clamp(rint(tg_bf(xs[i]) / s), -127.0f, 127.0f);
        qh[i] = (half)qv;
        /* no planes (a prefill chunk's rows): their bytes take the int8 codes, which
         * eng_tg_mm reads */
        if (!planes) { ((device char *)(q + 16))[i] = (char)qv; continue; }
        const uint mag = (uint)abs(qv);
        uint word[8];
        word[0] = (uint)(ulong)simd_ballot(qv < 0);
        for (int b = 0; b < 7; b++)
            word[1 + b] = (uint)(ulong)simd_ballot((((mag >> b) & 1u) != 0u) != (TG_XA && qv < 0));
        if (ln < 8u) pl[(ulong)(i / 32) * 8 + ln] = word[ln];
    }
    if (t == 0) *(device float *)q = s;
}

/* The coders stage the vector (bf16) in the code's own half-codes region, q + 16 + k: each
 * element's code later lands where its value sat, written by the thread that reads it.
 * Staging it in threadgroup memory took 24 KB on an M2 and 53 KB (over the 32 KB limit)
 * on an M5, which hung the GPU. */
#define TG_CODE_SCRATCH(q, k)                                \
    device ushort *xs = (device ushort *)((q) + 16 + (k));   \
    threadgroup float red[TG_BLOCK / 32]

/* eng_rms_q8's bindings: the norm into y (f32, for the DeltaNet gates) and its code. */
/* The coders run one 512-thread threadgroup per row; rs gives the rows' strides (x floats,
 * second operand floats, q bytes, y floats), all 0 for a single row. */
#define TG_ROW_ARGS constant uint4 &rs [[buffer(9)]], constant int &planes [[buffer(10)]], \
                    uint row [[threadgroup_position_in_grid]], uint nt [[threads_per_threadgroup]]

kernel void eng_tg_rms(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                       device float *y [[buffer(2)]], constant int &d [[buffer(3)]],
                       constant float &eps [[buffer(4)]], device uchar *q [[buffer(5)]],
                       device const float *signs [[buffer(6)]], constant float &c [[buffer(7)]],
                       uint t [[thread_position_in_threadgroup]], TG_ROW_ARGS) {
    x += row * rs.x; q += row * rs.z; y += row * rs.w;
    TG_CODE_SCRATCH(q, d);
    float tot;
    TG_SUM16(red, t, nt, for (int i = (int)p_; i < d; i += TG_BLOCK) acc += x[i] * x[i];, tot)
    const float inv = rsqrt(tot / (float)d + eps);
    for (int i = (int)t; i < d; i += (int)nt) {
        const float v = x[i] * inv * w[i];
        y[i] = v;
        xs[i] = tg_tobf(v);
    }
    tg_code(xs, d, q, signs, c, t, nt, red, planes != 0);
}

/* eng_silu_q8's bindings: silu(gate) * up, coded. */
kernel void eng_tg_silu(device const float *gate [[buffer(0)]], device const float *up [[buffer(1)]],
                        constant int &n [[buffer(2)]], device uchar *q [[buffer(3)]],
                        device const float *signs [[buffer(6)]], constant float &c [[buffer(7)]],
                        uint t [[thread_position_in_threadgroup]], TG_ROW_ARGS) {
    gate += row * rs.x; up += row * rs.y; q += row * rs.z;
    TG_CODE_SCRATCH(q, n);
    for (int i = (int)t; i < n; i += (int)nt) {
        const float g = gate[i];
        xs[i] = tg_tobf((g / (1.0f + exp(-g))) * up[i]);
    }
    tg_code(xs, n, q, signs, c, t, nt, red, planes != 0);
}

/* eng_gate_mul_q8's bindings: attn * sigmoid(gate), coded. */
kernel void eng_tg_gate_mul(device const float *attn [[buffer(0)]],
                            device const float *gate [[buffer(1)]], constant int &n [[buffer(2)]],
                            device uchar *q [[buffer(3)]], device const float *signs [[buffer(6)]],
                            constant float &c [[buffer(7)]], uint t [[thread_position_in_threadgroup]],
                            TG_ROW_ARGS) {
    attn += row * rs.x; gate += row * rs.y; q += row * rs.z;
    TG_CODE_SCRATCH(q, n);
    for (int i = (int)t; i < n; i += (int)nt)
        xs[i] = tg_tobf(attn[i] * (1.0f / (1.0f + exp(-gate[i]))));
    tg_code(xs, n, q, signs, c, t, nt, red, planes != 0);
}

/* eng_q8_cvt's bindings: x, coded. */
kernel void eng_tg_cvt(device const float *x [[buffer(0)]], device uchar *q [[buffer(1)]],
                       constant int &n [[buffer(2)]], device const float *signs [[buffer(6)]],
                       constant float &c [[buffer(7)]], uint t [[thread_position_in_threadgroup]],
                       TG_ROW_ARGS) {
    x += row * rs.x; q += row * rs.z;
    TG_CODE_SCRATCH(q, n);
    for (int i = (int)t; i < n; i += (int)nt) xs[i] = tg_tobf(x[i]);
    tg_code(xs, n, q, signs, c, t, nt, red, planes != 0);
}

/* The integer GEMV. Weights are (P, N) masks per 32 inputs; with P', N' swapped where
 * q < 0 a 32-input dot is sum_b 2^b (popc(P' & M_b) - popc(N' & M_b)). Lane l takes
 * chunks l, l + 32, ...; each chunk's dot is scaled by its group's level in int32, so
 * the simdgroup's sum is exact in any order and equals the CPU's. TG_R rows per
 * simdgroup share each code load.
 * PLANE: the head plane, row j landing on logits row rows[j] as the trainer's
 * bf16 index_add, rbf(y + rbf(plane)). */
#define TG_NSG 8

struct TgArgs {
    int in_f, out_f, m, accumulate;
    uint q_stride; /* bytes between activation rows' codes */
    uint y_stride; /* floats between output rows */
};

static inline int tg_chunk(uint P0, uint N0, uint4 a, uint4 b) {
    const uint S = a.x;
    const uint P = (P0 & ~S) | (N0 & S), N = (N0 & ~S) | (P0 & S);
    const uint M[7] = {a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    int d = 0;
    for (int i = 0; i < 7; i++) d += ((int)popcount(P & M[i]) - (int)popcount(N & M[i])) << i;
    return d;
}

/* tg_chunk with one popcount per plane, for several activation rows, where the GEMV is bound by
 * its arithmetic. P and N are disjoint, so pc(P & M) - pc(N & M) = pc((P & M) | (N & ~M)) - pc(N),
 * and (P & M) | (N & ~M) = N ^ (D & M) with D = P ^ N. The sign swap leaves D as it is, so D is
 * the weights' alone; N's term is the same for every plane and comes out once, times 127 (the
 * planes' weights summed). With A[i] = S ^ M_i, shared by the rows of a simdgroup:
 *   N ^ (D & M_i) = N0 ^ (D & A[i]),  N = N0 ^ (D & S)
 * The same integer as tg_chunk. */
static inline int tg_chunk_sel(uint N0, uint D, uint S, thread const uint *A) {
    int d = -127 * (int)popcount(N0 ^ (D & S));
    for (int i = 0; i < 7; i++) d += (int)popcount(N0 ^ (D & A[i])) << i;
    return d;
}

/* MR activation rows share every weight load; R output rows per simdgroup keep R loads
 * in flight per lane (2 measured best for every MR on an M2 Pro: 10.3 ms for all the
 * trunk's GEMVs at one row, 13.2 at two, against 11.5 and 17.1 with 8). A row's result does not depend on MR, so a verify or prefill
 * row equals the decode row bit for bit. MODE: 0 y[n] = v (or += v); 1 the trunk's head
 * plane, onto logits row rows[n] as the trainer's bf16 index_add, rbf(y + v); 2 the
 * drafter's head, weight row rows[n] into y[n]; 3 the drafter's plane, y[n] = rbf(y + v). */
/* Rows per simdgroup and consecutive 32-input chunks a lane loads per step, by MR. One row (a
 * decode step): 1 row x 4 chunks streams 135-144 GB/s on an M5 against 123-134 for 2 x 1 (cold
 * weights, every trunk shape and the head): decode +6%. Several rows (a verify): 2 x 1, which
 * shares each activation load between two weight rows (1 x 4 there cost MTP 2 5.5%). Bit-identical
 * either way: the integer sums are exact in any order. The host's rows per threadgroup follow. */
/* The host passes the four as preprocessor macros (wm_tg_shape: per-GPU defaults, WHITTLE_TG_GEMV
 * to sweep); the values below are the M5's. */
#ifndef TG_R1
#define TG_R1 1
#endif
#ifndef TG_CH1
#define TG_CH1 4
#endif
#ifndef TG_RV
#define TG_RV 2
#endif
#ifndef TG_CHV
#define TG_CHV 1
#endif
#define TG_R_FOR(MR) ((MR) == 1 ? TG_R1 : TG_RV)
#define TG_CH_FOR(MR) ((MR) == 1 ? TG_CH1 : TG_CHV)
template <int MR, int MODE>
static void tg_gemv(device const uchar *xq, device const uint2 *pn, device const uchar *levels,
                    device float *y, constant TgArgs &a, device const float *wscale,
                    device const float *rows, uint tgp, uint sg, uint lane) {
    constexpr int R = TG_R_FOR(MR), CH = TG_CH_FOR(MR);
    const int n0 = (int)(tgp * TG_NSG + sg) * R;
    if (n0 >= a.out_f) return;
    const int kc = a.in_f / 32, groups = a.in_f / 128;
    int acc[R][MR];
    int nr[R];
    for (int r = 0; r < R; r++) {
        nr[r] = min(n0 + r, a.out_f - 1);
        if (MODE == 2) nr[r] = (int)rows[nr[r]];
        for (int m = 0; m < MR; m++) acc[r][m] = 0;
    }
    for (int c0 = (int)lane * CH; c0 < kc; c0 += 32 * CH) {
        uint2 w[R][CH];
        int L[R][CH];
        for (int r = 0; r < R; r++)
            for (int j = 0; j < CH; j++) {
                const int ch = min(c0 + j, kc - 1);
                w[r][j] = pn[(ulong)nr[r] * (ulong)kc + (ulong)ch];
                L[r][j] = (int)levels[(ulong)nr[r] * (ulong)groups + (ulong)(ch >> 2)];
            }
        for (int j = 0; j < CH; j++) {
            const int ch = c0 + j;
            if (ch >= kc) break;
            for (int m = 0; m < MR; m++) {
                if (m >= a.m) break;
                device const uint4 *pl = (device const uint4 *)(xq + (ulong)m * a.q_stride + 16);
                const uint4 p0 = pl[ch * 2], p1 = pl[ch * 2 + 1];
                if (MR == 1) { /* a decode step streams the weights: the arithmetic is hidden */
                    for (int r = 0; r < R; r++) acc[r][m] += L[r][j] * tg_chunk(w[r][j].x, w[r][j].y, p0, p1);
                    continue;
                }
                const uint S = p0.x, A[7] = {S ^ p0.y, S ^ p0.z, S ^ p0.w, S ^ p1.x, S ^ p1.y, S ^ p1.z, S ^ p1.w};
                for (int r = 0; r < R; r++)
                    acc[r][m] += L[r][j] * tg_chunk_sel(w[r][j].y, w[r][j].x ^ w[r][j].y, S, A);
            }
        }
    }
    for (int r = 0; r < R; r++) {
        const int n = n0 + r;
        for (int m = 0; m < MR; m++) {
            if (m >= a.m) break;
            const int tot = simd_sum(acc[r][m]);
            if (lane == 0 && n < a.out_f) {
                const float s = *(device const float *)(xq + (ulong)m * a.q_stride);
                const float v = tg_rbf((float)tot * s * wscale[MODE == 2 ? nr[r] : n]);
                device float *yr = y + (ulong)m * a.y_stride;
                if (MODE == 1) {
                    const int row = (int)rows[n];
                    yr[row] = tg_rbf(yr[row] + v);
                } else if (MODE == 3) {
                    yr[n] = tg_rbf(yr[n] + v);
                } else {
                    yr[n] = a.accumulate ? yr[n] + v : v;
                }
            }
        }
    }
}

#define TG_GEMV(NAME, MR, MODE)                                                              \
    kernel void NAME(device const uchar *xq [[buffer(0)]], device const uint2 *pn [[buffer(1)]], \
                     device const uchar *levels [[buffer(2)]], device float *y [[buffer(3)]],    \
                     constant TgArgs &a [[buffer(4)]], device const float *wscale [[buffer(5)]], \
                     device const float *rows [[buffer(8)]],                                     \
                     uint tgp [[threadgroup_position_in_grid]],                                  \
                     uint sg [[simdgroup_index_in_threadgroup]],                                 \
                     uint lane [[thread_index_in_simdgroup]]) {                                  \
        tg_gemv<MR, MODE>(xq, pn, levels, y, a, wscale, rows, tgp, sg, lane);                    \
    }
TG_GEMV(eng_tg_gemv_m1, 1, 0)
TG_GEMV(eng_tg_gemv_m2, 2, 0)
TG_GEMV(eng_tg_gemv_m4, 4, 0)
TG_GEMV(eng_tg_gemv_m8, 8, 0)
TG_GEMV(eng_tg_plane_m1, 1, 1)
TG_GEMV(eng_tg_plane_m2, 2, 1)
TG_GEMV(eng_tg_plane_m4, 4, 1)
TG_GEMV(eng_tg_plane_m8, 8, 1)
TG_GEMV(eng_tg_draft_head, 1, 2)
TG_GEMV(eng_tg_draft_plane, 1, 3)

/* tg_gemv on dense trits (a trit_pack file, or WHITTLE_DENSE's wm_dense_buf): a 128-input group
 * is 26 bytes, byte j holding trits 5j..5j+4 base 3 (digit 1 = +1, 2 = -1), its level in the same
 * levels array. 1.6875 bits a weight against the masks' 2.0625: 18% fewer bytes to stream.
 *
 * A lane takes a whole group of R weight rows. tg_trit_lut turns a byte into its 5 nonzero bits
 * D and 5 minus bits N (D | N << 16); the pieces land in eight 16-bit halves holding D low and N
 * high, so one shift and one or place both, and the halves pair up into each chunk's D and N
 * words. The dot is tg_chunk_sel's, d = -127 pc(N ^ (D & S)) + sum_i 2^i pc(N ^ (D & A_i)),
 * with each plane's popcounts summed over the group's 4 chunks before its weight, which saves a
 * shift and an add a plane a chunk. Same integers as tg_gemv, so y is its bit for bit.
 *
 * A verify (several activation rows) is bound by this arithmetic, not by the bytes. On an M5,
 * 3 rows: a 256-entry table in threadgroup memory instead of constant memory cost 7%, A_i = S ^ M_i
 * computed here instead of by the coder (TG_XA) 4%, and one row a simdgroup instead of 2 13%. */
#define TG_TL(i, k) ((((i) / (k)) % 3u) != 0u ? 1u : 0u)
#define TG_TM(i, k) ((((i) / (k)) % 3u) == 2u ? 1u : 0u)
#define TG_T(i)                                                                            \
    (TG_TL(i, 1u) | TG_TL(i, 3u) << 1 | TG_TL(i, 9u) << 2 | TG_TL(i, 27u) << 3 |          \
     TG_TL(i, 81u) << 4 | (TG_TM(i, 1u) | TG_TM(i, 3u) << 1 | TG_TM(i, 9u) << 2 |          \
                           TG_TM(i, 27u) << 3 | TG_TM(i, 81u) << 4) << 16)
#define TG_T4(i) TG_T(i), TG_T(i + 1u), TG_T(i + 2u), TG_T(i + 3u)
#define TG_T16(i) TG_T4(i), TG_T4(i + 4u), TG_T4(i + 8u), TG_T4(i + 12u)
#define TG_T64(i) TG_T16(i), TG_T16(i + 16u), TG_T16(i + 32u), TG_T16(i + 48u)
/* bytes 243-255 never occur */
constant uint tg_trit_lut[256] = {TG_T64(0u), TG_T64(64u), TG_T64(128u), TG_T64(192u)};

/* One group's 26 bytes to its 4 chunks' D (nonzero) and N (minus) masks. */
static inline void tg_trits_group(device const uchar *src, thread uint *D, thread uint *N) {
    device const ushort *s16 = (device const ushort *)src;
    uint u[13];
    TG_UNROLL
    for (int i = 0; i < 13; i++) u[i] = s16[i];
    uint H[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    TG_UNROLL
    for (int j = 0; j < 26; j++) {
        const uint e = tg_trit_lut[(u[j >> 1] >> (8 * (j & 1))) & 255u];
        const int b = 5 * j, h = b >> 4, off = b & 15;
        if (off <= 11) {
            H[h] |= e << off;
        } else { /* the piece spills into the next half: D's top bits and N's bottom ones move */
            const uint spill = (1u << (off - 11)) - 1u;
            H[h] |= (e << off) & ~(spill << 16);
            if (h + 1 < 8) H[h + 1] |= (e >> (16 - off)) & ~(((1u << (16 - off)) - 1u) << off);
        }
    }
    TG_UNROLL
    for (int c = 0; c < 4; c++) {
        D[c] = (H[2 * c] & 0xffffu) | (H[2 * c + 1] << 16);
        N[c] = (H[2 * c] >> 16) | (H[2 * c + 1] & 0xffff0000u);
    }
}

/* R weight rows a simdgroup: 2 (each activation load shared by two rows), 1 at 8 activation
 * rows (registers). */
#define TG_DENSE_R_FOR(MR) ((MR) == 8 ? 1 : 2)
template <int MR, int MODE>
static void tg_gemv_dense(device const uchar *xq, device const uchar *dt, device const uchar *levels,
                          device float *y, constant TgArgs &a, device const float *wscale,
                          device const float *rows, uint tgp, uint sg, uint lane) {
    constexpr int R = TG_DENSE_R_FOR(MR);
    const int n0 = (int)(tgp * TG_NSG + sg) * R;
    if (n0 >= a.out_f) return;
    const int groups = a.in_f / 128;
    int acc[R][MR], nr[R];
    TG_UNROLL
    for (int r = 0; r < R; r++) {
        nr[r] = min(n0 + r, a.out_f - 1);
        if (MODE == 2) nr[r] = (int)rows[nr[r]];
        TG_UNROLL
        for (int m = 0; m < MR; m++) acc[r][m] = 0;
    }
    for (int g = (int)lane; g < groups; g += 32) {
        uint D[R][4], N[R][4];
        int L[R];
        TG_UNROLL
        for (int r = 0; r < R; r++) {
            const ulong gi = (ulong)nr[r] * (ulong)groups + (ulong)g;
            tg_trits_group(dt + gi * 26, D[r], N[r]);
            L[r] = (int)levels[gi];
        }
        TG_UNROLL
        for (int m = 0; m < MR; m++) {
            if (MR > 1 && m >= a.m) break;
            device const uint4 *pl = (device const uint4 *)(xq + (ulong)m * a.q_stride + 16) + g * 8;
            int s[R][8];
            TG_UNROLL
            for (int r = 0; r < R; r++)
                TG_UNROLL
                for (int i = 0; i < 8; i++) s[r][i] = 0;
            TG_UNROLL
            for (int c = 0; c < 4; c++) {
                const uint4 p0 = pl[c * 2], p1 = pl[c * 2 + 1];
#if TG_XA
                const uint W[8] = {p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w, p0.x};
#else
                const uint S = p0.x;
                const uint W[8] = {S ^ p0.y, S ^ p0.z, S ^ p0.w, S ^ p1.x, S ^ p1.y, S ^ p1.z, S ^ p1.w, S};
#endif
                TG_UNROLL
                for (int r = 0; r < R; r++)
                    TG_UNROLL
                    for (int i = 0; i < 8; i++) s[r][i] += (int)popcount(N[r][c] ^ (D[r][c] & W[i]));
            }
            TG_UNROLL
            for (int r = 0; r < R; r++) {
                int d = -127 * s[r][7];
                TG_UNROLL
                for (int i = 0; i < 7; i++) d += s[r][i] << i;
                acc[r][m] += L[r] * d;
            }
        }
    }
    for (int r = 0; r < R; r++) {
        const int n = n0 + r;
        for (int m = 0; m < MR; m++) {
            if (m >= a.m) break;
            const int tot = simd_sum(acc[r][m]);
            if (lane == 0 && n < a.out_f) {
                const float s = *(device const float *)(xq + (ulong)m * a.q_stride);
                const float v = tg_rbf((float)tot * s * wscale[MODE == 2 ? nr[r] : n]);
                device float *yr = y + (ulong)m * a.y_stride;
                if (MODE == 1) {
                    const int row = (int)rows[n];
                    yr[row] = tg_rbf(yr[row] + v);
                } else if (MODE == 3) {
                    yr[n] = tg_rbf(yr[n] + v);
                } else {
                    yr[n] = a.accumulate ? yr[n] + v : v;
                }
            }
        }
    }
}

#define TG_GEMV_DENSE(NAME, MR, MODE)                                                        \
    kernel void NAME(device const uchar *xq [[buffer(0)]], device const uchar *dt [[buffer(1)]], \
                     device const uchar *levels [[buffer(2)]], device float *y [[buffer(3)]],    \
                     constant TgArgs &a [[buffer(4)]], device const float *wscale [[buffer(5)]], \
                     device const float *rows [[buffer(8)]],                                     \
                     uint tgp [[threadgroup_position_in_grid]],                                  \
                     uint sg [[simdgroup_index_in_threadgroup]],                                 \
                     uint lane [[thread_index_in_simdgroup]]) {                                  \
        tg_gemv_dense<MR, MODE>(xq, dt, levels, y, a, wscale, rows, tgp, sg, lane);              \
    }
TG_GEMV_DENSE(eng_tg_dense_m1, 1, 0)
TG_GEMV_DENSE(eng_tg_dense_m2, 2, 0)
TG_GEMV_DENSE(eng_tg_dense_m4, 4, 0)
TG_GEMV_DENSE(eng_tg_dense_m8, 8, 0)
TG_GEMV_DENSE(eng_tg_dense_plane_m1, 1, 1)
TG_GEMV_DENSE(eng_tg_dense_plane_m2, 2, 1)
TG_GEMV_DENSE(eng_tg_dense_plane_m4, 4, 1)
TG_GEMV_DENSE(eng_tg_dense_plane_m8, 8, 1)
TG_GEMV_DENSE(eng_tg_dense_draft_head, 1, 2)
TG_GEMV_DENSE(eng_tg_dense_draft_plane, 1, 3)

/* Dense trits back to (P, N) masks, for the prefill GEMMs on a trit_pack file: one thread a
 * 128-input group (group gi = row * groups + g), its 26 bytes to the 4 mask pairs at gi * 4,
 * the layout tg_gemv and the GEMMs read. */
kernel void eng_tg_trits_unpack(device const uchar *dt [[buffer(0)]], device uint2 *pn [[buffer(1)]],
                                constant uint &n_groups [[buffer(2)]],
                                uint gi [[thread_position_in_grid]]) {
    if (gi >= n_groups) return;
    device const uchar *src = dt + (ulong)gi * 26;
    uint P[4] = {0, 0, 0, 0}, N[4] = {0, 0, 0, 0};
    TG_UNROLL
    for (int j = 0; j < 26; j++) {
        uint v = src[j];
        TG_UNROLL
        for (int k = 0; k < 5; k++, v /= 3) {
            const int i = 5 * j + k;
            if (i < 128) {
                const uint d = v % 3;
                P[i >> 5] |= (d == 1u ? 1u : 0u) << (i & 31);
                N[i >> 5] |= (d == 2u ? 1u : 0u) << (i & 31);
            }
        }
    }
    device uint2 *o = pn + (ulong)gi * 4;
    TG_UNROLL
    for (int c = 0; c < 4; c++) o[c] = uint2(P[c], N[c]);
}

/* The prefill GEMM on the matrix units, exact. Tiling after llama.cpp's kernel_mul_mm
 * (ggml-metal mul_mm.metal, MIT): 64 output rows x 32 activation rows per threadgroup, K
 * steps of 32, four simdgroups of 32 x 16, operands staged in 8 x 8 blocks, every loop
 * fully unrolled, the weights decoded (by select) into registers before the barrier, and
 * threadgroup memory set by the host as llama.cpp does. On an M2 Pro, 4096 x 12288 at 128
 * rows: 2.35 TMAC/s against 1.74 for the first version. W = T * L (|W| <= 127) and q (|q| <= 127) are exact in half and a product
 * is at most 16129, so any partial sum over 1024 inputs is an integer below 2^24: the
 * float accumulators are exact in whatever order the hardware adds, and every 1024
 * inputs (and at the end) they are folded into int32, through the operand tiles so the
 * kernel stays at 6 KB. The result is tg_gemv's bit for bit. */
kernel void eng_tg_gemm(device const uchar *xq [[buffer(0)]], device const uint2 *pn [[buffer(1)]],
                        device const uchar *levels [[buffer(2)]], device float *y [[buffer(3)]],
                        constant TgArgs &a [[buffer(4)]], device const float *wscale [[buffer(5)]],
                        uint2 tgp [[threadgroup_position_in_grid]],
                        ushort tid [[thread_index_in_threadgroup]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]],
                        threadgroup char *shm [[threadgroup(0)]]) {
    constexpr int NR0 = 64, NR1 = 32, NK = 32;
    threadgroup half *sa = (threadgroup half *)shm, *sb = sa + NR0 * NK; /* 6 KB, set by the host */
    const int r0 = (int)tgp.y * NR0, r1 = (int)tgp.x * NR1;
    const int kc = a.in_f / 32, groups = a.in_f / 128;
    const short lr0 = (short)(tid / 2), il0 = (short)(tid % 2);
    const int n_ld = min(r0 + lr0, a.out_f - 1);
    device const uint2 *prow = pn + (ulong)n_ld * (ulong)kc;
    device const uchar *lrow = levels + (ulong)n_ld * (ulong)groups;
    const short lr1 = (short)(tid / 4), iy = (short)(8 * (tid % 4));
    const int m_ld = min(r1 + lr1, a.m - 1);
    device const half *qrow = (device const half *)(xq + (ulong)m_ld * a.q_stride + 16 + (ulong)a.in_f);
    simdgroup_half8x8 ma[4], mb[2];
    simdgroup_float8x8 mc[8];
    TG_UNROLL
    for (short i = 0; i < 8; i++) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    int iacc[16];
    TG_UNROLL
    for (short e = 0; e < 16; e++) iacc[e] = 0;
    threadgroup float *fs = (threadgroup float *)sa + (sg % 2) * 512;
    for (int k0 = 0; k0 < a.in_f; k0 += NK) {
        const uint2 w = prow[k0 / 32];
        const half hl = (half)(int)lrow[k0 / 128];
        const uint P = w.x >> (16 * il0), N = w.y >> (16 * il0);
        half wv[16]; /* decode into registers first, as llama.cpp's dequantize does */
        TG_UNROLL
        for (short i = 0; i < 16; i++)
            wv[i] = select(select(0.0h, -hl, bool((N >> i) & 1u)), hl, bool((P >> i) & 1u));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        TG_UNROLL
        for (short i = 0; i < 16; i++) {
            const short ib = 8 * (2 * il0 + i / 8) + lr0 / 8;
            sa[64 * ib + 8 * (i % 8) + lr0 % 8] = wv[i];
        }
        {
            const short ib = 4 * (tid % 4) + lr1 / 8;
            device const half4 *src = (device const half4 *)(qrow + k0 + iy);
            threadgroup half4 *dst = (threadgroup half4 *)(sb + 64 * ib + 8 * (lr1 % 8));
            dst[0] = src[0];
            dst[1] = src[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa + 4 * 64 * (sg % 2);
        threadgroup const half *lsmb = sb + 2 * 64 * (sg / 2);
        TG_UNROLL
        for (short ik = 0; ik < NK / 8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            TG_UNROLL
            for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            TG_UNROLL
            for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            TG_UNROLL
            for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
        if (((k0 + NK) & 1023) == 0 || k0 + NK >= a.in_f) {
            TG_UNROLL
            for (short pass = 0; pass < 2; pass++) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg / 2 == pass) {
                    TG_UNROLL
                    for (short i = 0; i < 8; i++) {
                        simdgroup_store(mc[i], fs + 8 * (i % 4) + 8 * 32 * (i / 4), 32, 0, false);
                        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    TG_UNROLL
                    for (short e = 0; e < 16; e++) iacc[e] += (int)fs[32 * e + lane];
                }
            }
        }
    }
    const int n = r0 + 32 * (sg % 2) + lane;
    if (n >= a.out_f) return;
    const float g = wscale[n];
    for (short e = 0; e < 16; e++) {
        const int mrow = r1 + 16 * (sg / 2) + e;
        if (mrow >= a.m) break;
        const float sx = *(device const float *)(xq + (ulong)mrow * a.q_stride);
        const float v = tg_rbf((float)iacc[e] * sx * g);
        device float *yr = y + (ulong)mrow * a.y_stride;
        yr[n] = a.accumulate ? yr[n] + v : v;
    }
}

/* The prefill GEMM for a prompt's bulk rows, which no rollback reaches and which differ
 * from stepping already (chunked DeltaNet): float accumulators, no int32 fold, so the
 * registers the fold took go to 64 x 64 tiles (four simdgroups of 32 x 32), each weight
 * unpacked once per 64 tokens. In practice its sums stay below 2^24 and the logits match
 * eng_tg_gemm's bit for bit. TTFT 512: 1.57 -> 1.53 s on an M2 Pro. */
kernel void eng_tg_gemm_bulk(device const uchar *xq [[buffer(0)]], device const uint2 *pn [[buffer(1)]],
                          device const uchar *levels [[buffer(2)]], device float *y [[buffer(3)]],
                          constant TgArgs &a [[buffer(4)]], device const float *wscale [[buffer(5)]],
                          uint2 tgp [[threadgroup_position_in_grid]],
                          ushort tid [[thread_index_in_threadgroup]],
                          ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]],
                          threadgroup char *shm [[threadgroup(0)]]) {
    constexpr int NR0 = 64, NR1 = 64, NK = 32;
    threadgroup half *sa = (threadgroup half *)shm, *sb = sa + NR0 * NK;
    const int r0 = (int)tgp.y * NR0, r1 = (int)tgp.x * NR1;
    const int kc = a.in_f / 32, groups = a.in_f / 128;
    const short lr0 = (short)(tid / 2), il0 = (short)(tid % 2);
    const int n_ld = min(r0 + lr0, a.out_f - 1);
    device const uint2 *prow = pn + (ulong)n_ld * (ulong)kc;
    device const uchar *lrow = levels + (ulong)n_ld * (ulong)groups;
    const short lr1 = (short)(tid / 2), iy = (short)(16 * (tid % 2));
    const int m_ld = min(r1 + lr1, a.m - 1);
    device const half *qrow = (device const half *)(xq + (ulong)m_ld * a.q_stride + 16 + (ulong)a.in_f);
    simdgroup_half8x8 ma[4], mb[4];
    simdgroup_float8x8 mc[16];
    TG_UNROLL
    for (short i = 0; i < 16; i++) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (int k0 = 0; k0 < a.in_f; k0 += NK) {
        const uint2 w = prow[k0 / 32];
        const half hl = (half)(int)lrow[k0 / 128];
        const uint P = w.x >> (16 * il0), N = w.y >> (16 * il0);
        half wv[16];
        TG_UNROLL
        for (short i = 0; i < 16; i++)
            wv[i] = select(select(0.0h, -hl, bool((N >> i) & 1u)), hl, bool((P >> i) & 1u));
        device const half4 *src = (device const half4 *)(qrow + k0 + iy);
        const half4 x0 = src[0], x1 = src[1], x2 = src[2], x3 = src[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        TG_UNROLL
        for (short i = 0; i < 16; i++) {
            const short ib = 8 * (2 * il0 + i / 8) + lr0 / 8;
            sa[64 * ib + 8 * (i % 8) + lr0 % 8] = wv[i];
        }
        { /* 16 inputs = k blocks 2 il0 and 2 il0 + 1 of this row; blocks [k][m], 8 m-blocks per k */
            const short kb = 2 * (tid % 2);
            *(threadgroup half4 *)(sb + 64 * (8 * kb + lr1 / 8) + 8 * (lr1 % 8)) = x0;
            *(threadgroup half4 *)(sb + 64 * (8 * kb + lr1 / 8) + 8 * (lr1 % 8) + 4) = x1;
            *(threadgroup half4 *)(sb + 64 * (8 * (kb + 1) + lr1 / 8) + 8 * (lr1 % 8)) = x2;
            *(threadgroup half4 *)(sb + 64 * (8 * (kb + 1) + lr1 / 8) + 8 * (lr1 % 8) + 4) = x3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa + 4 * 64 * (sg % 2);
        threadgroup const half *lsmb = sb + 4 * 64 * (sg / 2);
        TG_UNROLL
        for (short ik = 0; ik < NK / 8; ik++) {
            TG_UNROLL
            for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            TG_UNROLL
            for (short i = 0; i < 4; i++) simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            TG_UNROLL
            for (short i = 0; i < 16; i++) simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            lsma += 8 * 64;
            lsmb += 8 * 64;
        }
    }
    threadgroup float *fs = (threadgroup float *)sa + (sg % 2) * 1024;
    const int n = r0 + 32 * (sg % 2) + lane;
    const float g = wscale[min(n, a.out_f - 1)];
    for (short pass = 0; pass < 2; pass++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg / 2 != pass) continue;
        TG_UNROLL
        for (short i = 0; i < 16; i++) simdgroup_store(mc[i], fs + 8 * (i % 4) + 8 * 32 * (i / 4), 32, 0, false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (n >= a.out_f) continue;
        for (short e = 0; e < 32; e++) {
            const int mrow = r1 + 32 * (sg / 2) + e;
            if (mrow >= a.m) break;
            const float sx = *(device const float *)(xq + (ulong)mrow * a.q_stride);
            const float v = tg_rbf(fs[32 * e + lane] * sx * g);
            device float *yr = y + (ulong)mrow * a.y_stride;
            yr[n] = a.accumulate ? yr[n] + v : v;
        }
    }
}

/* The causal mask eng_tg_fa reads: row i (query pos0 + i, i < m) sees keys [0, pos0 + i];
 * rows past m see nothing. half, n_kv columns. */
kernel void eng_tg_fa_mask(device half *mask [[buffer(0)]], constant int4 &a [[buffer(1)]],
                           uint2 g [[thread_position_in_grid]]) {
    /* a: (m, pos0, n_kv, rows) */
    if ((int)g.x >= a.z || (int)g.y >= a.w) return;
    mask[(ulong)g.y * (ulong)a.z + g.x] =
        ((int)g.y < a.x && (int)g.x <= a.y + (int)g.y) ? 0.0h : -INFINITY;
}

kernel void eng_tg_copy(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                        constant int &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if ((int)i < n) dst[i] = src[i];
}

/* A ternary embedding row (token_embd.pn, .gscale): y = g ⊙ T in the rotated basis, each
 * 512-block rotated back, x = s ⊙ H y · c, rounded to bf16 as the dense table was. One
 * threadgroup of 512 a block; the butterfly does the CPU embed_row's additions in its order. */
kernel void eng_embed_tg(device const uint *pn [[buffer(0)]], device float *x [[buffer(1)]],
                         constant int &token [[buffer(2)]], constant int &d [[buffer(3)]],
                         device const float *gscale [[buffer(4)]],
                         device const float *signs [[buffer(5)]], constant float &c [[buffer(6)]],
                         uint i [[thread_position_in_grid]],
                         uint l [[thread_position_in_threadgroup]]) {
    threadgroup float buf[512];
    const ulong row = (ulong)token;
    device const uint *rp = pn + row * (ulong)(d / 16) + 2u * (i >> 5);
    const uint j = i & 31u;
    buf[l] = (float)((int)((rp[0] >> j) & 1u) - (int)((rp[1] >> j) & 1u)) *
             gscale[row * (ulong)(d / 128) + (i >> 7)];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    /* Output l of the block: a sequential fma over k, as the CPU path and the trainer's unrotate. */
    const float cs = c * signs[l];
    float acc = 0.0f;
    for (uint k = 0; k < 512u; k++)
        acc = fma(buf[k], (popcount(l & k) & 1u) ? -cs : cs, acc);
    x[i] = tg_rbf(acc);
}

/* An image's input row (whittle_metal_set_image) into x: already bf16-valued floats, copied. */
kernel void eng_embed_img(device const float *src [[buffer(0)]], device float *x [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    x[i] = src[i];
}
)MSL";

/* A ternary linear's (P, N) masks as dense trits for tg_gemv_dense, made once (cached by
 * bits_off): per 128-input group, byte j = sum_k 3^k t(5j + k), t = 0, 1 (+1) or 2 (-1), the
 * last byte's two missing trits 0. Lossless: tg_gemv_dense rebuilds the same masks. */
static id<MTLBuffer> wm_dense_buf(wm_ctx *ctx, const wm_lin *lin) {
    NSNumber *key = @(lin->bits_off);
    id<MTLBuffer> b = ctx->dense_bufs[key];
    if (b) return b;
    const int groups = lin->in_f / 128, kc = lin->in_f / 32;
    b = [ctx->device newBufferWithLength:(NSUInteger)lin->out_f * (NSUInteger)groups * 26
                                 options:MTLResourceStorageModeShared];
    if (!b) return nil;
    const uint32_t *pn = (const uint32_t *)((const uint8_t *)ctx->weights.contents + lin->bits_off);
    uint8_t *dt = b.contents;
    dispatch_apply((size_t)lin->out_f, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t row) {
        uint8_t t[130];
        for (int g = 0; g < groups; g++) {
            const uint32_t *w = pn + ((size_t)row * (size_t)kc + (size_t)g * 4) * 2;
            for (int i = 0; i < 128; i++) {
                const uint32_t P = w[(i >> 5) * 2], N = w[(i >> 5) * 2 + 1];
                t[i] = (uint8_t)(((P >> (i & 31)) & 1u) | (((N >> (i & 31)) & 1u) << 1));
            }
            t[128] = t[129] = 0;
            uint8_t *o = dt + ((size_t)row * (size_t)groups + (size_t)g) * 26;
            for (int j = 0; j < 26; j++) {
                const uint8_t *e = t + 5 * j;
                o[j] = (uint8_t)(e[0] + 3 * (e[1] + 3 * (e[2] + 3 * (e[3] + 3 * e[4]))));
            }
        }
    });
    ctx->dense_bufs[key] = b;
    return b;
}

void *whittle_metal_create(const void *map_base, size_t map_size,
                        const wm_config *cfg, const wm_block *blocks,
                        char *err, size_t err_len) {
    @autoreleasepool {
        wm_ctx *ctx = calloc(1, sizeof *ctx);
        if (!ctx) {
            wm_err(err, err_len, "out of memory");
            return NULL;
        }
        ctx->device = MTLCreateSystemDefaultDevice();
        if (!ctx->device) {
            wm_err(err, err_len, "no Metal device");
            free(ctx);
            return NULL;
        }
        ctx->queue = [ctx->device newCommandQueue];

        NSError *nserr = nil;
        /* The KV cache is 8-bit by default (llama.cpp's q8_0), on the ternary-grouped Qwen
         * path, whose writer, decode attention and prefill flash attention all read it; every
         * other path keeps f16. WHITTLE_KV=f16 keeps a 16-bit cache. On the release weights
         * the 8-bit cache moves the next-token distribution by a mean KL of 0.0004-0.0016
         * nats at 8k-64k of context (top-1 the same 97-99.6% of the time), and decodes 1%
         * slower at a new chat but faster from 4k on (M5 Max: +10% at 32k, +15% at 128k,
         * +19% at 256k), at half the cache's memory. */
        int kv_q8 = cfg->head_dim % 32 == 0;
        {
            const char *kv = getenv("WHITTLE_KV");
            if (kv && !strcmp(kv, "f16")) {
                kv_q8 = 0;
            } else if (kv && !strcmp(kv, "q8")) {
                if (!kv_q8)
                    fprintf(stderr, "[whittle-metal] WHITTLE_KV=q8 needs head_dim %% 32 == 0; "
                                    "KV stays f16\n");
            } else if (kv) {
                fprintf(stderr, "[whittle-metal] WHITTLE_KV=%s: unknown (q8 | f16); KV stays %s\n", kv,
                        kv_q8 ? "q8" : "f16");
            }
        }
        ctx->kv_q8 = kv_q8;
        NSString *msl = [[NSString stringWithFormat:
                             @"#define WM_DN_U %d\n#define WM_F32_THREADS %d\n"
                             @"#define WM_DN_DK %d\n#define WM_PF_DN_P %d\n#define WM_KV_Q8 %d\n",
                             WM_DN_U, WM_F32_THREADS, WM_DN_DK, WM_PF_DN_P, kv_q8]
                            stringByAppendingString:kWhittleMSL];
        id<MTLLibrary> lib = [ctx->device newLibraryWithSource:msl
                                                       options:nil
                                                         error:&nserr];
        if (!lib) {
            wm_err(err, err_len,
                   nserr ? nserr.localizedDescription.UTF8String : "MSL compile failed");
            free(ctx);
            return NULL;
        }
#define WM_PIPE(field, name)                                                  \
    do {                                                                      \
        id<MTLFunction> fn = [lib newFunctionWithName:@name];                 \
        ctx->field =                                                          \
            fn ? [ctx->device newComputePipelineStateWithFunction:fn          \
                                                            error:&nserr]     \
               : nil;                                                         \
        if (!ctx->field) {                                                    \
            wm_err(err, err_len, "pipeline " name " failed");                 \
            free(ctx);                                                        \
            return NULL;                                                      \
        }                                                                     \
    } while (0)
        WM_PIPE(p_touch, "eng_touch");
        WM_PIPE(p_rms, "eng_rms");
        {
            WM_PIPE(p_attn_gqa, "eng_attn_gqa");
            WM_PIPE(p_attn_gqa_split, "eng_attn_gqa_split");
            WM_PIPE(p_attn_gqa_split_g, "eng_attn_gqa_split_g");
            WM_PIPE(p_attn_merge, "eng_attn_merge");
            WM_PIPE(p_qknorm_rope_kv, "eng_qknorm_rope_kv");
            WM_PIPE(p_qknorm_rope_kv_m, "eng_qknorm_rope_kv_m");
            if (cfg->attn_output_gate) { /* Qwen3.5's fused q_proj + output gate */
                WM_PIPE(p_split_qgate, "eng_split_qgate");
                WM_PIPE(p_split_qgate_m, "eng_split_qgate_m");
            }
            if (cfg->lin_layers > 0) { /* Qwen3.5 hybrid: Gated-DeltaNet blocks */
                WM_PIPE(p_f32_gemv, "eng_f32_gemv");
                WM_PIPE(p_f32_gemv_w, "eng_f32_gemv_w");
                WM_PIPE(p_bf16_gemv_w, "eng_bf16_gemv_w");
                WM_PIPE(p_f32_gemv_w_m, "eng_f32_gemv_w_m");
                WM_PIPE(p_bf16_gemv_w_m, "eng_bf16_gemv_w_m");
                WM_PIPE(p_dn_conv, "eng_dn_conv_silu");
                WM_PIPE(p_dn_conv_s, "eng_dn_conv_silu_s");
                WM_PIPE(p_dn_gates, "eng_dn_gates");
                WM_PIPE(p_dn_gates_m, "eng_dn_gates_m");
                WM_PIPE(p_dn_head, "eng_dn_head");
                WM_PIPE(p_dn_head_s, "eng_dn_head_s");
                WM_PIPE(p_dn_conv_m, "eng_dn_conv_silu_m");
                WM_PIPE(p_dn_head_m, "eng_dn_head_m");
                WM_PIPE(p_dn_head_ms, "eng_dn_head_ms");
                WM_PIPE(p_pf_conv_snap, "eng_pf_conv_snap");
                /* Optional: without both, the batched part keeps eng_dn_head_m. */
                id<MTLFunction> frec = [lib newFunctionWithName:@"eng_pf_dn_rec"];
                id<MTLFunction> fgn = [lib newFunctionWithName:@"eng_pf_dn_gnorm"];
                ctx->p_pf_dn_rec = frec ? [ctx->device newComputePipelineStateWithFunction:frec
                                                                                      error:nil]
                                        : nil;
                ctx->p_pf_dn_gnorm = fgn ? [ctx->device newComputePipelineStateWithFunction:fgn
                                                                                       error:nil]
                                         : nil;
                /* Both lean on 32-wide simdgroups (shuffles, simd_sum). */
                if (ctx->p_pf_dn_rec.threadExecutionWidth != 32 ||
                    ctx->p_pf_dn_gnorm.threadExecutionWidth != 32)
                    ctx->p_pf_dn_rec = nil;
            }
        }
#undef WM_PIPE

        /* Zero-copy wrap of the mmap'd file — the iOS-critical pattern:
         * weights remain clean file-backed pages. Length must be
         * page-aligned; mmap reserves whole pages so rounding up is safe. */
        const size_t page = (size_t)vm_page_size;
        const size_t rounded = (map_size + page - 1) / page * page;
        ctx->weights = [ctx->device newBufferWithBytesNoCopy:(void *)map_base
                                                      length:rounded
                                                     options:MTLResourceStorageModeShared
                                                 deallocator:nil];
        if (!ctx->weights) {
            /* Fallback: copy into a shared buffer (costs RAM; never needed
             * on Apple silicon in practice — flagged loudly). */
            fprintf(stderr, "[whittle-metal] no-copy wrap failed; copying %.2f GB\n",
                    (double)map_size / 1e9);
            ctx->weights = [ctx->device newBufferWithBytes:map_base
                                                    length:map_size
                                                   options:MTLResourceStorageModeShared];
        }
        if (!ctx->weights) {
            wm_err(err, err_len, "weight buffer creation failed");
            free(ctx);
            return NULL;
        }

        ctx->cfg = *cfg;
        const size_t blocks_bytes =
            (size_t)(cfg->n_layer + (cfg->has_mtp ? 1 : 0)) * sizeof(wm_block);
        ctx->blocks = malloc(blocks_bytes);
        if (!ctx->blocks) {
            wm_err(err, err_len, "out of memory");
            free(ctx);
            return NULL;
        }
        memcpy(ctx->blocks, blocks, blocks_bytes);
        wm_pack_gates(ctx, map_base);

        {
            /* Ternary-grouped always codes its activations: it rides the act8 plumbing
             * with the rotated-code writers. Its own library, fast math off. */
            int ok = wm_act8_ok(ctx) && wm_max_act_width(cfg) <= 12288;
            MTLCompileOptions *o = [MTLCompileOptions new];
            if (@available(macOS 15.0, iOS 18.0, *)) {
                o.mathMode = MTLMathModeSafe;
            } else { /* the iOS library targets iOS 17; this is mathMode's predecessor */
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                o.fastMathEnabled = NO;
#pragma clang diagnostic pop
            }
            wm_tg_shape(ctx);
            o.preprocessorMacros = @{@"TG_R1": @(ctx->tg_r1), @"TG_CH1": @(ctx->tg_ch1),
                                     @"TG_RV": @(ctx->tg_rv), @"TG_CHV": @(ctx->tg_chv),
                                     @"TG_XA": @(cfg->trit_pack ? 1 : 0)};
            id<MTLLibrary> tl = ok ? [ctx->device newLibraryWithSource:kWhittleTgMSL options:o
                                                                  error:&nserr]
                                   : nil;
            NSString *names[19] = {@"eng_tg_copy", @"eng_tg_draft_head", @"eng_tg_draft_plane",
                                   @"eng_tg_gemm", @"eng_tg_rms", @"eng_tg_silu",
                                   @"eng_tg_gate_mul", @"eng_tg_cvt",
                                   @"eng_tg_gemv_m1", @"eng_tg_gemv_m2", @"eng_tg_gemv_m4",
                                   @"eng_tg_gemv_m8", @"eng_tg_plane_m1", @"eng_tg_plane_m2",
                                   @"eng_tg_plane_m4", @"eng_tg_plane_m8", @"eng_tg_gemm_bulk",
                                   @"eng_embed_tg", @"eng_embed_img"};
            id<MTLComputePipelineState> __strong *pipes[19] = {
                &ctx->p_tg_copy, &ctx->p_tg_draft[0], &ctx->p_tg_draft[1], &ctx->p_tg_gemm, &ctx->p_rms_q8,
                &ctx->p_silu_q8, &ctx->p_gate_mul_q8, &ctx->p_q8_cvt};
            for (int i = 0; i < 4; i++) {
                pipes[8 + i] = &ctx->p_tg_gemv[i];
                pipes[12 + i] = &ctx->p_tg_plane[i];
            }
            pipes[16] = &ctx->p_tg_gemm_fast;
            pipes[17] = &ctx->p_embed_tg;
            pipes[18] = &ctx->p_embed_img;
            for (int i = 0; i < 19 && tl; i++) {
                id<MTLFunction> fn = [tl newFunctionWithName:names[i]];
                *pipes[i] = fn ? [ctx->device newComputePipelineStateWithFunction:fn error:&nserr]
                               : nil;
                if (!*pipes[i]) tl = nil;
            }
            /* A kernel whose static threadgroup memory exceeds this device's limit runs as
             * undefined behaviour (a hang on an M5) rather than failing to build: refuse it. */
            for (int i = 0; i < 19 && tl; i++)
                if (*pipes[i] && (*pipes[i]).staticThreadgroupMemoryLength >
                                     ctx->device.maxThreadgroupMemoryLength) {
                    fprintf(stderr, "[whittle-metal] %s needs %lu B of threadgroup memory, over this "
                                    "device's %lu\n", names[i].UTF8String,
                            (unsigned long)(*pipes[i]).staticThreadgroupMemoryLength,
                            (unsigned long)ctx->device.maxThreadgroupMemoryLength);
                    tl = nil;
                }
            if (tl && ctx->p_embed_tg.maxTotalThreadsPerThreadgroup < 512) {
                fprintf(stderr, "[whittle-metal] eng_embed_tg needs 512 threads a threadgroup, this "
                                "device gives %lu\n",
                        (unsigned long)ctx->p_embed_tg.maxTotalThreadsPerThreadgroup);
                tl = nil;
            }
            if (!tl) {
                wm_err(err, err_len, nserr ? nserr.localizedDescription.UTF8String
                                           : "ternary-grouped: model shape not supported on Metal");
                free(ctx);
                return NULL;
            }
            /* WHITTLE_DENSE: tg_gemv_dense's pipelines; the weights are repacked at the end. A
             * trit_pack file needs them, and the unpack, and has nothing to repack. */
            const char *dv = getenv("WHITTLE_DENSE");
            ctx->dense_on = dv && atoi(dv) > 0 ? (atoi(dv) > 1 ? 2 : 1) : 0;
            if (cfg->trit_pack) {
                if (ctx->dense_on)
                    fprintf(stderr, "[whittle-metal] WHITTLE_DENSE: the file is dense trits already, "
                                    "ignored\n");
                ctx->dense_on = 0;
                NSString *dn[11] = {@"eng_tg_dense_m1", @"eng_tg_dense_m2", @"eng_tg_dense_m4",
                                    @"eng_tg_dense_m8", @"eng_tg_dense_plane_m1", @"eng_tg_dense_plane_m2",
                                    @"eng_tg_dense_plane_m4", @"eng_tg_dense_plane_m8",
                                    @"eng_tg_dense_draft_head", @"eng_tg_dense_draft_plane",
                                    @"eng_tg_trits_unpack"};
                for (int i = 0; i < 11; i++) {
                    id<MTLFunction> fn = [tl newFunctionWithName:dn[i]];
                    id<MTLComputePipelineState> p =
                        fn ? [ctx->device newComputePipelineStateWithFunction:fn error:&nserr] : nil;
                    if (!p) {
                        wm_err(err, err_len, nserr ? nserr.localizedDescription.UTF8String
                                                   : "dense-trit kernels unavailable");
                        free(ctx);
                        return NULL;
                    }
                    if (i < 10) ctx->p_tg_dense[i] = p;
                    else ctx->p_tg_unpack = p;
                }
                /* The scratch for the prefill GEMMs: the largest trunk or MTP-head linear. The
                 * head and its plane reach the GEMM only past 20 rows, which neither a prefill
                 * (its last row) nor a verify (16 at most) gives; wm_tg_gemm keeps any linear
                 * larger than the scratch on the GEMV. */
                NSUInteger most = (NSUInteger)cfg->mtp_fc.out_f * (NSUInteger)cfg->mtp_fc.in_f / 4;
                for (int l = 0; l < cfg->n_layer + (cfg->has_mtp ? 1 : 0); l++) {
                    const wm_block *b = &blocks[l];
                    const wm_lin *ls[10] = {&b->attn_q, &b->attn_k, &b->attn_v, &b->attn_output,
                                            &b->ffn_gate, &b->ffn_up, &b->ffn_down, &b->la_in_qkv,
                                            &b->la_in_z, &b->la_out};
                    for (int i = 0; i < 10; i++) {
                        const NSUInteger n = (NSUInteger)ls[i]->out_f * (NSUInteger)ls[i]->in_f / 4;
                        if (n > most) most = n;
                    }
                }
                ctx->trit_scratch_max = most;
            }
            if (ctx->dense_on) {
                NSString *dn[10] = {@"eng_tg_dense_m1", @"eng_tg_dense_m2", @"eng_tg_dense_m4",
                                    @"eng_tg_dense_m8", @"eng_tg_dense_plane_m1", @"eng_tg_dense_plane_m2",
                                    @"eng_tg_dense_plane_m4", @"eng_tg_dense_plane_m8",
                                    @"eng_tg_dense_draft_head", @"eng_tg_dense_draft_plane"};
                for (int i = 0; i < 10 && ctx->dense_on; i++) {
                    id<MTLFunction> fn = [tl newFunctionWithName:dn[i]];
                    ctx->p_tg_dense[i] = fn ? [ctx->device newComputePipelineStateWithFunction:fn error:&nserr]
                                            : nil;
                    if (!ctx->p_tg_dense[i]) ctx->dense_on = 0;
                }
                if (!ctx->dense_on)
                    fprintf(stderr, "[whittle-metal] WHITTLE_DENSE: dense-trit GEMV unavailable (%s), "
                                    "ignored\n", nserr ? nserr.localizedDescription.UTF8String : "no function");
            }
            /* The prefill's flash attention (wm_tg_fa); optional: without it the prefill
             * attends one query at a time. */
            if (cfg->head_dim == 256) @autoreleasepool {
                NSError *fe = nil;
                id<MTLFunction> fm = [tl newFunctionWithName:@"eng_tg_fa_mask"];
                NSString *fsrc = [[NSString alloc] initWithBytes:whittle_tg_fa_src
                                                          length:whittle_tg_fa_src_len
                                                        encoding:NSUTF8StringEncoding];
                id<MTLLibrary> fl = [ctx->device newLibraryWithSource:fsrc
                                                              options:[MTLCompileOptions new]
                                                                error:&fe];
                MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
                const bool yes = true, no = false;
                const int32_t ns = cfg->n_head_kv * cfg->head_dim, nsg = 4, nq = 8, nc = 64;
                [fc setConstantValue:&yes type:MTLDataTypeBool atIndex:300]; /* has_mask */
                for (int i = 301; i <= 304; i++) [fc setConstantValue:&no type:MTLDataTypeBool atIndex:i];
                [fc setConstantValue:&no type:MTLDataTypeBool atIndex:310]; /* bc_mask: rows padded to 8 */
                [fc setConstantValue:&ns type:MTLDataTypeInt atIndex:320];
                [fc setConstantValue:&ns type:MTLDataTypeInt atIndex:321];
                [fc setConstantValue:&nsg type:MTLDataTypeInt atIndex:322];
                [fc setConstantValue:&nq type:MTLDataTypeInt atIndex:354];
                [fc setConstantValue:&nc type:MTLDataTypeInt atIndex:355];
                id<MTLFunction> ff = [fl newFunctionWithName:ctx->kv_q8
                                                                 ? @"kernel_flash_attn_ext_q8_0_dk256_dv256"
                                                                 : @"kernel_flash_attn_ext_f16_dk256_dv256"
                                              constantValues:fc error:&fe];
                id<MTLFunction> fb = [fl newFunctionWithName:@"kernel_flash_attn_ext_blk"
                                              constantValues:fc error:&fe];
                if (fm && ff && fb) {
                    ctx->p_tg_fa_mask = [ctx->device newComputePipelineStateWithFunction:fm error:&fe];
                    ctx->p_tg_fa = [ctx->device newComputePipelineStateWithFunction:ff error:&fe];
                    ctx->p_tg_fa_blk = [ctx->device newComputePipelineStateWithFunction:fb error:&fe];
                }
                if (!ctx->p_tg_fa || !ctx->p_tg_fa_blk || !ctx->p_tg_fa_mask) {
                    fprintf(stderr, "[whittle-metal] flash attention unavailable (%s); prefill "
                                    "attends per query\n",
                            fe ? fe.localizedDescription.UTF8String : "no function");
                    ctx->p_tg_fa = nil;
                }
            }
        }
        /* The prefill GEMM on the matrix units: optional (WHITTLE_TG_MM=0 keeps eng_tg_gemm*);
         * the same integers, so the same logits. */
        if (!(getenv("WHITTLE_TG_MM") && atoi(getenv("WHITTLE_TG_MM")) == 0)) {
            if (@available(macOS 26.0, iOS 26.0, *)) {
                if ([ctx->device supportsFamily:WHITTLE_GPU_FAMILY_APPLE10]) @autoreleasepool {
                    MTLCompileOptions *o = [MTLCompileOptions new];
                    o.languageVersion = WHITTLE_MSL_VERSION_4_0;
                    o.mathMode = MTLMathModeSafe;
                    NSError *me = nil;
                    id<MTLLibrary> ml = [ctx->device newLibraryWithSource:kWhittleTgMmMSL options:o error:&me];
                    id<MTLFunction> fn = [ml newFunctionWithName:@"eng_tg_mm_64_128_128_8"];
                    ctx->p_tg_mm = fn ? [ctx->device newComputePipelineStateWithFunction:fn error:&me] : nil;
                    if (ctx->p_tg_mm && ctx->p_tg_mm.maxTotalThreadsPerThreadgroup < 256) ctx->p_tg_mm = nil;
                    if (ctx->p_tg_mm && cfg->trit_pack) { /* without it, the masks one on the scratch */
                        id<MTLFunction> ft = [ml newFunctionWithName:@"eng_tg_mm_t_64_128_128_8"];
                        ctx->p_tg_mm_t = ft ? [ctx->device newComputePipelineStateWithFunction:ft error:&me] : nil;
                        if (ctx->p_tg_mm_t && ctx->p_tg_mm_t.maxTotalThreadsPerThreadgroup < 256) ctx->p_tg_mm_t = nil;
                    }
                    if (!ctx->p_tg_mm)
                        fprintf(stderr, "[whittle-metal] matrix-unit prefill GEMM unavailable (%s)\n",
                                me ? me.localizedDescription.UTF8String : "cannot launch 256 threads");
                    /* The prefill flash attention on the matrix units: 16 tokens x the 4 query
                     * heads of one KV head per threadgroup, 8 simdgroups; 64-key blocks read in
                     * place (f16 KV) or 32-key tiles dequantised (q8 KV). */
                    if (ml && cfg->head_dim == 256 && cfg->n_head_kv > 0 &&
                        cfg->n_head == 4 * cfg->n_head_kv &&
                        !(getenv("WHITTLE_FA_MM") && atoi(getenv("WHITTLE_FA_MM")) == 0)) {
                        /* q8_0 KV: 32-key tiles dequantised to threadgroup memory */
                        id<MTLFunction> ff = [ml newFunctionWithName:ctx->kv_q8 ? @"eng_fa_mm_q8_16_4_32_8"
                                                                                : @"eng_fa_mm_16_4_64_8"];
                        id<MTLFunction> fq = [ml newFunctionWithName:@"eng_fa_qpack"];
                        ctx->p_fa_mm = ff ? [ctx->device newComputePipelineStateWithFunction:ff error:&me] : nil;
                        ctx->p_fa_qpack = fq ? [ctx->device newComputePipelineStateWithFunction:fq error:&me] : nil;
                        if (!ctx->p_fa_mm || !ctx->p_fa_qpack || ctx->p_fa_mm.maxTotalThreadsPerThreadgroup < 256) {
                            fprintf(stderr, "[whittle-metal] matrix-unit flash attention unavailable (%s)\n",
                                    me ? me.localizedDescription.UTF8String : "cannot launch 256 threads");
                            ctx->p_fa_mm = ctx->p_fa_qpack = nil;
                        }
                    }
                }
            }
        }
        /* WHITTLE_DENSE: every ternary linear a GEMV may read, repacked now rather than in a
         * timed step */
        if (ctx->dense_on) {
            const double t0 = wm_now();
            __block NSUInteger bytes = 0, need = 0;
            __block int sizing = 1;
            void (^repack)(const wm_lin *) = ^(const wm_lin *lin) {
                if (!ctx->dense_on || lin->out_f <= 0 || lin->in_f % 128) return;
                if (sizing) {
                    need += (NSUInteger)lin->out_f * (NSUInteger)(lin->in_f / 128) * 26;
                    return;
                }
                id<MTLBuffer> d = wm_dense_buf(ctx, lin);
                if (!d) ctx->dense_on = 0;
                bytes += d.length;
            };
            void (^every)(void) = ^{
                for (int l = 0; l < cfg->n_layer + (cfg->has_mtp ? 1 : 0); l++) {
                    const wm_block *b = &ctx->blocks[l];
                    const wm_lin *ls[10] = {&b->attn_q, &b->attn_k, &b->attn_v, &b->attn_output,
                                            &b->ffn_gate, &b->ffn_up, &b->ffn_down, &b->la_in_qkv,
                                            &b->la_in_z, &b->la_out};
                    for (int i = 0; i < 10; i++) repack(ls[i]);
                }
                repack(&ctx->cfg.lm_head_lin);
                repack(&ctx->cfg.plane_lin);
                repack(&ctx->cfg.mtp_fc);
            };
            every();
#if TARGET_OS_IPHONE
            /* The repacked copy is allocated memory, which iOS counts against the app's limit
             * (the mapped file is not): repack only with room left for the KV cache, the vision
             * tower and a long context beside it, or an app near its limit is killed. */
            {
                const size_t avail = os_proc_available_memory();
                /* 2 GB by default: the app's measured peak with the vision tower and a 32k
                 * context. WHITTLE_DENSE_HEADROOM_GB lowers it for a short-context benchmark. */
                const char *hv = getenv("WHITTLE_DENSE_HEADROOM_GB");
                const size_t headroom = (size_t)((hv ? atof(hv) : 2.0) * 1e9);
                if (avail < need + headroom) {
                    fprintf(stderr, "[whittle-metal] WHITTLE_DENSE: the repack needs %.2f GB and "
                                    "%.2f GB is available (keeping %.1f GB free), ignored\n",
                            (double)need / 1e9, (double)avail / 1e9, (double)headroom / 1e9);
                    ctx->dense_on = 0;
                }
            }
#else
            (void)need; /* the mapped file and the copy share the Mac's memory */
#endif
            sizing = 0;
            if (ctx->dense_on) {
                ctx->dense_bufs = [NSMutableDictionary new];
                every();
            }
            if (ctx->dense_on)
                fprintf(stderr, "[whittle-metal] WHITTLE_DENSE=%d: %lu linears repacked to dense trits "
                                "(%.2f GB more) in %.1f s\n", ctx->dense_on,
                        (unsigned long)ctx->dense_bufs.count, (double)bytes / 1e9, wm_now() - t0);
            else if (ctx->dense_bufs) {
                fprintf(stderr, "[whittle-metal] WHITTLE_DENSE: out of memory for the repack, ignored\n");
                ctx->dense_bufs = nil;
            }
        }
        return ctx;
    }
}

void whittle_metal_destroy(void *ctx_) {
    wm_ctx *ctx = ctx_;
    if (!ctx) return;
    @autoreleasepool {
        ctx->weights = nil;
        ctx->gates_bf16 = nil;
        ctx->queue = nil;
        ctx->device = nil;
        ctx->p_tg_mm = nil;
        ctx->p_fa_mm = ctx->p_fa_qpack = nil;
        ctx->dense_bufs = nil;
        for (int i = 0; i < 10; i++) ctx->p_tg_dense[i] = nil;
        ctx->p_tg_unpack = ctx->p_tg_mm_t = nil;
        ctx->trit_scratch = nil;
    }
    free(ctx->blocks);
    free(ctx);
}

void *whittle_metal_session_create(void *ctx_, int max_ctx) {
    wm_ctx *ctx = ctx_;
    if (ctx->cfg.head_dim > WM_ATTN_HEAD_MAX) return NULL; /* threadgroup acc bound */
    @autoreleasepool {
        wm_sess *s = calloc(1, sizeof *s);
        if (!s) return NULL;
        s->max_ctx = max_ctx;
        s->step_snap = -1;
        const wm_config *c = &ctx->cfg;
        const size_t d = (size_t)c->n_embd;
        /* GQA caches kv_dim (n_head_kv * head_dim) per position. */
        const size_t kv_row = (size_t)c->n_head_kv * (size_t)c->head_dim;
        const size_t cache = ((size_t)wm_kv_slot(ctx, c->n_layer) + (c->has_mtp ? 1 : 0)) *
                             (size_t)max_ctx * wm_kv_row_bytes(ctx, (int)kv_row);
        const MTLResourceOptions opt = MTLResourceStorageModeShared;
#define WM_BUF(field, bytes)                                                  \
    do {                                                                      \
        s->field = [ctx->device newBufferWithLength:(bytes) options:opt];     \
        if (!s->field) {                                                      \
            whittle_metal_session_destroy(s);                                    \
            return NULL;                                                      \
        }                                                                     \
    } while (0)
        WM_BUF(kc, cache);
        WM_BUF(vc, cache);
        /* Per-token working buffers carry WM_M_MAX slices for batched
         * prefill; the single-token decode path uses slice 0 only. */
        WM_BUF(x, WM_M_MAX * d * 4);
        WM_BUF(h, d * 4);
        WM_BUF(q, WM_M_MAX * d * 4);
        WM_BUF(k, WM_M_MAX * d * 4);
        WM_BUF(v, WM_M_MAX * d * 4);
        WM_BUF(ctxv, WM_M_MAX * d * 4);
        WM_BUF(outv, WM_M_MAX * d * 4);
        WM_BUF(gate, WM_M_MAX * (size_t)c->n_ff * 4);
        WM_BUF(up, WM_M_MAX * (size_t)c->n_ff * 4);
        WM_BUF(logits, (size_t)c->n_vocab * 4);
        {
            const size_t max_in = wm_max_act_width(c);
            /* the activation codes the linears read */
            WM_BUF(sc, 3 * max_in * 4);
            WM_BUF(qkv, 3 * d * 4);
            /* Flash-decoding partials. 512 KB on the 9B (16 heads x 32 slices
             * x 256), and allocated whatever the model rather than behind a
             * has-full-attention test — the `sc` precedent above: a conditional
             * here has to stay in step with the dispatch site, and does not. */
            WM_BUF(attn_part, (size_t)c->n_head * WM_ATTN_SPLIT_MAX
                                  * (size_t)c->head_dim * 4);
            WM_BUF(attn_ml, (size_t)c->n_head * WM_ATTN_SPLIT_MAX * 8);
        }
        if (c->lin_layers > 0) {
            const size_t n_v = (size_t)c->lin_n_v_heads;
            const size_t dk = (size_t)c->lin_k_dim, dv = (size_t)c->lin_v_dim;
            const size_t key_dim = (size_t)c->lin_n_k_heads * dk;
            const size_t value_dim = n_v * dv;
            const size_t conv_dim = 2 * key_dim + value_dim;
            const size_t nl = (size_t)c->lin_layers;
            /* The carried state. 48 MiB on an earlier checkpoint (24 L-layers × 32 v-heads ×
             * 128 × 128 × 4 B); the conv history is three orders smaller.
             * newBufferWithLength zero-fills, which is the correct initial
             * recurrence — the host's reset path memsets it back to this. */
            const size_t conv_hist = nl * (size_t)(c->lin_conv - 1) * conv_dim * 4;
            WM_BUF(dn_state, nl * n_v * dk * dv * 4);
            /* w == 1 (no history) would ask for a zero-length buffer, which
             * Metal returns nil for and WM_BUF would read as failure. */
            WM_BUF(dn_conv, conv_hist ? conv_hist : 4);
            WM_BUF(dn_mixed, conv_dim * 4);
            WM_BUF(dn_cv, conv_dim * 4);
            /* q/k are repeat_interleaved from n_k heads up to n_v before the
             * L2-norm, so they are n_v·dk wide, not key_dim. */
            WM_BUF(dn_q, n_v * dk * 4);
            WM_BUF(dn_k, n_v * dk * 4);
            WM_BUF(dn_g, n_v * 4);
            WM_BUF(dn_beta, n_v * 4);
            WM_BUF(dn_z, value_dim * 4);
            WM_BUF(dn_core, value_dim * 4);
        }
#undef WM_BUF
        return s;
    }
}

void whittle_metal_session_destroy(void *sess_) {
    wm_sess *s = sess_;
    if (!s) return;
    @autoreleasepool {
        s->kc = nil; s->vc = nil; s->x = nil; s->h = nil; s->q = nil;
        s->rope3 = nil; s->mm_embd = nil;
        s->k = nil; s->v = nil; s->ctxv = nil; s->outv = nil;
        s->gate = nil; s->up = nil; s->logits = nil;
        s->qkv = nil;
        s->attn_part = nil; s->attn_ml = nil;
        s->dn_state = nil; s->dn_conv = nil; s->dn_mixed = nil; s->dn_cv = nil;
        s->dn_q = nil; s->dn_k = nil; s->dn_g = nil; s->dn_beta = nil;
        s->dn_z = nil; s->dn_core = nil; s->sc = nil;
        s->pf_x = nil; s->pf_h = nil; s->pf_sc = nil; s->pf_qkv = nil;
        s->pf_q = nil; s->pf_k = nil; s->pf_v = nil; s->pf_gate = nil;
        s->pf_up = nil; s->pf_ctxv = nil; s->pf_part = nil; s->pf_ml = nil;
        s->pf_mixed = nil; s->pf_cv = nil; s->pf_g = nil; s->pf_beta = nil;
        s->pf_z = nil; s->pf_core = nil;
    }
    free(s);
}

int whittle_metal_set_rope(void *sess_, int pos0, int n, const int32_t *pos3, int sec_h, int sec_w) {
    wm_sess *s = sess_;
    if (!s || pos0 < 0 || n < 0 || pos0 + n > s->max_ctx) return 1;
    if (!s->rope3) {
        s->rope3 = [MTLCreateSystemDefaultDevice() newBufferWithLength:(NSUInteger)s->max_ctx * 3 * 4
                                                               options:MTLResourceStorageModeShared];
        if (!s->rope3) return 1;
    }
    memcpy((int32_t *)s->rope3.contents + (size_t)pos0 * 3, pos3, (size_t)n * 3 * sizeof(int32_t));
    s->mrope = 1;
    s->mr_h = sec_h;
    s->mr_w = sec_w;
    return 0;
}

void whittle_metal_clear_rope(void *sess_) {
    wm_sess *s = sess_;
    if (s) s->mrope = 0;
}

int whittle_metal_set_image(void *sess_, int pos0, int n, const float *rows, int d) {
    wm_sess *s = sess_;
    if (!s || n < 0 || pos0 < 0 || pos0 + n > s->max_ctx) return 1;
    s->mm_n = 0;
    s->mm_embd = nil;
    if (n == 0) return 0;
    s->mm_embd = [MTLCreateSystemDefaultDevice() newBufferWithBytes:rows length:(NSUInteger)n * (NSUInteger)d * 4
                                                            options:MTLResourceStorageModeShared];
    if (!s->mm_embd) return 1;
    s->mm_pos0 = pos0;
    s->mm_n = n;
    return 0;
}

void whittle_metal_session_deltanet_state(void *sess_, float **state, float **conv) {
    wm_sess *s = sess_;
    *state = s->dn_state ? (float *)s->dn_state.contents : NULL;
    *conv = s->dn_conv ? (float *)s->dn_conv.contents : NULL;
}

/* Encoding helpers — one compute encoder, hazard tracking orders the
 * dependent dispatches. */

/* One activation-code slot of sc: max_in floats' worth of bytes. */
static NSUInteger wm_sc_slot(const wm_ctx *ctx) {
    return (NSUInteger)wm_max_act_width(&ctx->cfg) * 4;
}

/* WM_RMS_TG, clamped to what the compiled pipeline will actually accept.
 * Metal raises on a dispatch wider than maxTotalThreadsPerThreadgroup, and the
 * kernel reads its own width back, so clamping here is correct rather than
 * merely safe. */
static inline NSUInteger wm_rms_tg(id<MTLComputePipelineState> p) {
    const NSUInteger cap = p.maxTotalThreadsPerThreadgroup;
    return cap < (NSUInteger)WM_RMS_TG ? cap : (NSUInteger)WM_RMS_TG;
}

/* MTP drafts per step that decode fastest on this GPU: verifying 3 rows costs about one GEMV
 * pass more than 2, which the ALU-bound M2 Pro (Apple8) does not earn back. On Apple10 (M5) the
 * GEMV's bandwidth leaves room for it: 2 drafts measured 75-79 tok/s against 67-69 for 1, at
 * T 0, 0.6 and 1.0 alike. On an M4 (Apple9), served chat: 61.7 against 57.2 tok/s over 12
 * requests, 2 faster on code, arithmetic and copying, 1 on prose. M3, A17 Pro and A18 (also
 * Apple9) are not measured. Apple9 includes Apple10. On an M5 Max (23 Nov 2026, the release
 * weights, 12 copy-heavy and 24 everyday prompts, tok/s): greedy, 2 drafts 230.8 / 192.4 against
 * 3's 235.6 / 180.6 and 4's 214.6 / 157.4; sampled, 2 drafts 226.5 / 188.7 against 1's 201.5 /
 * 184.9 and 3's 229.9 / 174.5. On the iPhone 18 Pro, served chat: 2 drafts 68.9 against 1's 66.1.
 * So 2 stays the default on Apple9+, greedy and sampled alike (#18). */
int whittle_metal_mtp_drafts(void *ctx_) {
    wm_ctx *ctx = (wm_ctx *)ctx_;
    if (!ctx) return 1;
    if (@available(macOS 14.0, iOS 17.0, *))
        if ([ctx->device supportsFamily:MTLGPUFamilyApple9]) return 2;
    return 1;
}

/* Fault every weights page in one dispatch. Idempotent; call before the
 * first forward so prefill never pays page-in. */
int whittle_metal_warm(void *ctx_) {
    wm_ctx *ctx = ctx_;
    @autoreleasepool {
        id<MTLBuffer> sink = [ctx->device newBufferWithLength:4
                                                      options:MTLResourceStorageModeShared];
        if (!sink) return 1;
        const unsigned long long len = ctx->weights.length;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        wm_bind_reset(ctx);
        [enc setComputePipelineState:ctx->p_touch];
        [enc setBuffer:ctx->weights offset:0 atIndex:0];
        [enc setBuffer:sink offset:0 atIndex:1];
        [enc setBytes:&len length:8 atIndex:2];
        const NSUInteger pages = (NSUInteger)((len + 4095) / 4096);
        [enc dispatchThreadgroups:MTLSizeMake((pages + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return cb.status == MTLCommandBufferStatusError ? 2 : 0;
    }
}

/* Ternary-grouped GEMV over m activation rows: codes at (q, q_off), q_stride bytes
 * apart, into y rows y_stride floats apart; y = W x, or y += W x. mode is the kernel's
 * MODE (1-3: the head plane and the drafter's head, see tg_gemv). Each pass of up to
 * 8 rows reads the weights once. */
static void wm_tg_gemm(wm_ctx *ctx, id<MTLComputeCommandEncoder> enc, const wm_lin *lin,
                       id<MTLBuffer> q, NSUInteger q_off, NSUInteger q_stride, id<MTLBuffer> y,
                       NSUInteger y_off, NSUInteger y_stride, int m, int accumulate, int mode) {
    const int plane = mode != 0;
    /* Past 20 rows the matrix units' 32-row tile beats 8-row GEMV passes (all the trunk's
     * linears on an M2 Pro: 131 ms per tile against 134 ms for 24 rows). Same integers
     * either way, so the same result; a verify (at most 16 rows) stays on the GEMV. */
    /* A trit_pack file: the matrix-unit GEMM decodes the dense trits as it stages them
     * (p_tg_mm_t). The other GEMMs read masks, so the linear's trits are unpacked into
     * trit_scratch first, behind a barrier (the previous GEMM may still read the scratch) and
     * ahead of one (the GEMM reads what the unpack wrote); a linear larger than the scratch stays
     * on the GEMV passes below. No memory for the scratch fails the call (trit_scratch_failed):
     * the trunk's rows past 20 are coded for the GEMM, not as the GEMV's bit-planes. */
    const int direct = ctx->cfg.trit_pack && ctx->tg_mm_on && ctx->p_tg_mm && ctx->p_tg_mm_t;
    const NSUInteger pn_bytes = (NSUInteger)lin->out_f * (NSUInteger)lin->in_f / 4;
    if (m > 20 && !plane && ctx->cfg.trit_pack && !direct && !ctx->trit_scratch &&
        pn_bytes <= ctx->trit_scratch_max)
        ctx->trit_scratch = [ctx->device newBufferWithLength:ctx->trit_scratch_max
                                                     options:MTLResourceStorageModePrivate];
    if (m > 20 && !plane && ctx->cfg.trit_pack && !direct && !ctx->trit_scratch &&
        pn_bytes <= ctx->trit_scratch_max) {
        ctx->trit_scratch_failed = 1;
        return;
    }
    if (m > 20 && !plane &&
        (!ctx->cfg.trit_pack || direct || (ctx->trit_scratch && pn_bytes <= ctx->trit_scratch.length))) {
        const struct { int32_t in_f, out_f, m, accumulate; uint32_t q_stride, y_stride; } a = {
            lin->in_f, lin->out_f, m, accumulate, (uint32_t)q_stride, (uint32_t)y_stride};
        id<MTLBuffer> wb = ctx->weights;
        NSUInteger wo = lin->bits_off;
        if (ctx->cfg.trit_pack && !direct) {
            const uint32_t ng = (uint32_t)((NSUInteger)lin->out_f * (NSUInteger)(lin->in_f / 128));
            if (ctx->cfg.concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:ctx->p_tg_unpack];
            wm_bind(ctx, enc, ctx->weights, lin->bits_off, 0);
            wm_bind(ctx, enc, ctx->trit_scratch, 0, 1);
            [enc setBytes:&ng length:sizeof ng atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)ng + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (ctx->cfg.concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            wb = ctx->trit_scratch;
            wo = 0;
        }
        if (ctx->tg_mm_on && ctx->p_tg_mm) {
            [enc setComputePipelineState:direct ? ctx->p_tg_mm_t : ctx->p_tg_mm];
            wm_bind(ctx, enc, q, q_off, 0);
            wm_bind(ctx, enc, wb, wo, 1);
            wm_bind(ctx, enc, ctx->weights, lin->alpha_off, 2);
            wm_bind(ctx, enc, y, y_off, 3);
            [enc setBytes:&a length:sizeof a atIndex:4];
            wm_bind(ctx, enc, ctx->weights, lin->wscale_off, 5);
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)m + 127) / 128,
                                                  ((NSUInteger)lin->out_f + 63) / 64, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        if (ctx->tg_gemm_fast) {
            [enc setComputePipelineState:ctx->p_tg_gemm_fast];
            [enc setThreadgroupMemoryLength:(64 + 64) * 32 * 2 atIndex:0];
            wm_bind(ctx, enc, q, q_off, 0);
            wm_bind(ctx, enc, wb, wo, 1);
            wm_bind(ctx, enc, ctx->weights, lin->alpha_off, 2);
            wm_bind(ctx, enc, y, y_off, 3);
            [enc setBytes:&a length:sizeof a atIndex:4];
            wm_bind(ctx, enc, ctx->weights, lin->wscale_off, 5);
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)m + 63) / 64,
                                                  ((NSUInteger)lin->out_f + 63) / 64, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        [enc setComputePipelineState:ctx->p_tg_gemm];
        [enc setThreadgroupMemoryLength:(64 + 32) * 32 * 2 atIndex:0]; /* sa + sb, halves */
        wm_bind(ctx, enc, q, q_off, 0);
        wm_bind(ctx, enc, wb, wo, 1);
        wm_bind(ctx, enc, ctx->weights, lin->alpha_off, 2);
        wm_bind(ctx, enc, y, y_off, 3);
        [enc setBytes:&a length:sizeof a atIndex:4];
        wm_bind(ctx, enc, ctx->weights, lin->wscale_off, 5);
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)m + 31) / 32,
                                              ((NSUInteger)lin->out_f + 63) / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    /* The drafter's head (mode 2) runs the head's weights over only the plane's rows: its
     * output, and the rows table it maps through, are plane_lin.out_f long, not the head's. */
    const int out_f = mode == 2 ? ctx->cfg.plane_lin.out_f : lin->out_f;
    for (int r0 = 0; r0 < m; r0 += 8) {
        const int mm = m - r0 < 8 ? m - r0 : 8;
        const int mi = mm <= 1 ? 0 : mm <= 2 ? 1 : mm <= 4 ? 2 : 3;
        const struct { int32_t in_f, out_f, m, accumulate; uint32_t q_stride, y_stride; } a = {
            lin->in_f, out_f, mm, accumulate, (uint32_t)q_stride, (uint32_t)y_stride};
        /* WHITTLE_DENSE=1: the one-row passes (a decode step, the MTP head's block and the head
         * plane) on dense trits. The drafter's heads read rows scattered over the head, and a
         * verify's several rows are bound by arithmetic, so those stay on the masks unless
         * WHITTLE_DENSE=2. A trit_pack file has only the dense trits, read in place by every
         * pass. */
        id<MTLBuffer> dense = ctx->cfg.trit_pack ? ctx->weights
                              : ctx->dense_on && lin->in_f % 128 == 0 &&
                                      ((mm == 1 && mode <= 1) || ctx->dense_on > 1)
                                  ? ctx->dense_bufs[@(lin->bits_off)]
                                  : nil;
        const NSUInteger dense_off = ctx->cfg.trit_pack ? lin->bits_off : 0;
        if (dense)
            [enc setComputePipelineState:mode >= 2 ? ctx->p_tg_dense[8 + mode - 2]
                                                   : ctx->p_tg_dense[(plane ? 4 : 0) + mi]];
        else
            [enc setComputePipelineState:mode >= 2 ? ctx->p_tg_draft[mode - 2]
                                         : plane   ? ctx->p_tg_plane[mi]
                                                   : ctx->p_tg_gemv[mi]];
        wm_bind(ctx, enc, q, q_off + (NSUInteger)r0 * q_stride, 0);
        if (dense) wm_bind(ctx, enc, dense, dense_off, 1);
        else wm_bind(ctx, enc, ctx->weights, lin->bits_off, 1);
        wm_bind(ctx, enc, ctx->weights, lin->alpha_off, 2);
        wm_bind(ctx, enc, y, y_off + (NSUInteger)r0 * y_stride * 4, 3);
        [enc setBytes:&a length:sizeof a atIndex:4];
        wm_bind(ctx, enc, ctx->weights, lin->wscale_off, 5);
        wm_bind(ctx, enc, ctx->weights, plane ? ctx->cfg.plane_rows_off : lin->wscale_off, 8);
        const NSUInteger per_tg = 8 * (NSUInteger)(dense ? (mi == 3 ? 1 : 2)        /* TG_DENSE_R_FOR(MR) */
                                                         : mm <= 1 ? ctx->tg_r1 : ctx->tg_rv); /* TG_R_FOR(MR) */
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_f + per_tg - 1) / per_tg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

/* The head plane after the head GEMV over the same codes (behind a barrier). */
static void wm_tg_head_plane(wm_ctx *ctx, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> q,
                             NSUInteger q_off, NSUInteger q_stride, id<MTLBuffer> logits,
                             NSUInteger l_off, int m) {
    if (ctx->cfg.concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    wm_tg_gemm(ctx, enc, &ctx->cfg.plane_lin, q, q_off, q_stride, logits, l_off,
               (NSUInteger)ctx->cfg.n_vocab, m, 0, 1);
}

static void wm_group_gemv_at(wm_ctx *ctx, id<MTLComputeCommandEncoder> enc,
                             const wm_lin *lin, id<MTLBuffer> x, NSUInteger x_off,
                             id<MTLBuffer> y, NSUInteger y_off, int accumulate, int q8) {
    (void)q8; /* always coded: x is the act8 slot */
    wm_tg_gemm(ctx, enc, lin, x, x_off, 0, y, y_off, 0, 1, accumulate, 0);
}

static void wm_group_gemv(wm_ctx *ctx, id<MTLComputeCommandEncoder> enc,
                          const wm_lin *lin, id<MTLBuffer> x, NSUInteger x_off,
                          id<MTLBuffer> y, int accumulate, int q8) {
    wm_group_gemv_at(ctx, enc, lin, x, x_off, y, 0, accumulate, q8);
}

/* Launch of the q8 writers other than eng_rms_q8: one simdgroup per 128-group
 * of n elements. */

/* Ternary-grouped: the q8 writers are the eng_tg_* coders, which take the rotation
 * and run as one 512-thread threadgroup (the scale is global over the vector).
 * Binds those and dispatches; returns 0, doing nothing, on every other quant. */
/* planes < 0: write the GEMV's bit-planes only for rows <= 20 (past that wm_tg_gemm takes
 * the matrix units, which read the half codes); 1: always (a row the GEMV reads later). */
static int wm_tg_code_rows(wm_ctx *ctx, id<MTLComputeCommandEncoder> enc, int rows,
                           const uint32_t *rs, int planes) {
    static const uint32_t none[4] = {0, 0, 0, 0};
    wm_bind(ctx, enc, ctx->weights, ctx->cfg.tg_signs_off, 6);
    [enc setBytes:&ctx->cfg.tg_rot_c length:4 atIndex:7];
    [enc setBytes:rows > 1 ? rs : none length:16 atIndex:9];
    if (planes < 0) planes = rows <= 20;
    [enc setBytes:&planes length:4 atIndex:10];
    /* decode and a verify (<= 16 rows) are latency: 512 threads a row; a prefill chunk's rows
     * are throughput: 128 threads a row, so several share a core (the sums keep one order
     * either way) */
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(rows > 16 ? 128 : 512, 1, 1)];
    return 1;
}

static int wm_tg_code_args(wm_ctx *ctx, id<MTLComputeCommandEncoder> enc) {
    return wm_tg_code_rows(ctx, enc, 1, NULL, 1);
}

/* wm_rms on eng_rms_q8: also writes y as q8 at (q, q_off). */
static void wm_rms_q8(wm_ctx *ctx, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                      NSUInteger x_off, uint64_t w_off, id<MTLBuffer> y, NSUInteger y_off,
                      id<MTLBuffer> q, NSUInteger q_off) {
    [enc setComputePipelineState:ctx->p_rms_q8];
    wm_bind(ctx, enc, x, x_off, 0);
    wm_bind(ctx, enc, ctx->weights, w_off, 1);
    wm_bind(ctx, enc, y, y_off, 2);
    [enc setBytes:&ctx->cfg.n_embd length:4 atIndex:3];
    [enc setBytes:&ctx->cfg.rms_eps length:4 atIndex:4];
    wm_bind(ctx, enc, q, q_off, 5);
    wm_tg_code_args(ctx, enc);
}

/* x (n elements at x_off) to q8 at (q, q_off), with pipeline p: eng_q8_cvt, or
 * eng_silu_q8 / eng_gate_mul_q8 with their second operand at (b, b_off). */
static void wm_q8_write(wm_ctx *ctx, id<MTLComputeCommandEncoder> enc,
                        id<MTLComputePipelineState> p, id<MTLBuffer> x, NSUInteger x_off,
                        id<MTLBuffer> b, NSUInteger b_off, int n, id<MTLBuffer> q,
                        NSUInteger q_off) {
    [enc setComputePipelineState:p];
    wm_bind(ctx, enc, x, x_off, 0);
    if (b) {
        wm_bind(ctx, enc, b, b_off, 1);
        [enc setBytes:&n length:4 atIndex:2];
        wm_bind(ctx, enc, q, q_off, 3);
    } else {
        wm_bind(ctx, enc, q, q_off, 1);
        [enc setBytes:&n length:4 atIndex:2];
    }
    wm_tg_code_args(ctx, enc);
}

/* Ternary-grouped: wm_rms_q8 / wm_q8_write over m rows in one dispatch (the prefill's
 * per-token loops), rows x_rs / b_rs / y_rs bytes apart and their codes q_rs apart. */
static void wm_tg_rms_rows(wm_ctx *ctx, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                           NSUInteger x_rs, uint64_t w_off, id<MTLBuffer> y, NSUInteger y_rs,
                           id<MTLBuffer> q, NSUInteger q_off, NSUInteger q_rs, int m,
                           int planes) {
    [enc setComputePipelineState:ctx->p_rms_q8];
    wm_bind(ctx, enc, x, 0, 0);
    wm_bind(ctx, enc, ctx->weights, w_off, 1);
    wm_bind(ctx, enc, y, 0, 2);
    [enc setBytes:&ctx->cfg.n_embd length:4 atIndex:3];
    [enc setBytes:&ctx->cfg.rms_eps length:4 atIndex:4];
    wm_bind(ctx, enc, q, q_off, 5);
    const uint32_t rs[4] = {(uint32_t)(x_rs / 4), 0, (uint32_t)q_rs, (uint32_t)(y_rs / 4)};
    wm_tg_code_rows(ctx, enc, m, rs, planes);
}

static void wm_tg_write_rows(wm_ctx *ctx, id<MTLComputeCommandEncoder> enc,
                             id<MTLComputePipelineState> p, id<MTLBuffer> x, NSUInteger x_rs,
                             id<MTLBuffer> b, NSUInteger b_rs, int n, id<MTLBuffer> q,
                             NSUInteger q_off, NSUInteger q_rs, int m) {
    [enc setComputePipelineState:p];
    wm_bind(ctx, enc, x, 0, 0);
    if (b) {
        wm_bind(ctx, enc, b, 0, 1);
        [enc setBytes:&n length:4 atIndex:2];
        wm_bind(ctx, enc, q, q_off, 3);
    } else {
        wm_bind(ctx, enc, q, q_off, 1);
        [enc setBytes:&n length:4 atIndex:2];
    }
    const uint32_t rs[4] = {(uint32_t)(x_rs / 4), (uint32_t)(b_rs / 4), (uint32_t)q_rs, 0};
    wm_tg_code_rows(ctx, enc, m, rs, -1);
}

/* Norm `x` into `h` and its code into sc slot 0, and leave the encoder at the barrier the
 * linears reading it need. */
static void wm_rms_stage(wm_ctx *ctx, wm_sess *s, id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> x, uint64_t norm_off, id<MTLBuffer> h,
                         void (^barrier)(void)) {
    wm_rms_q8(ctx, enc, x, 0, norm_off, h, 0, s->sc, 0);
    barrier();
}

/* SiLU(gate)·up, written as the down projection's code into sc slot 0, then the barrier the
 * down GEMV needs. */
static void wm_silu_stage(wm_ctx *ctx, wm_sess *s, id<MTLComputeCommandEncoder> enc,
                          void (^barrier)(void)) {
    wm_q8_write(ctx, enc, ctx->p_silu_q8, s->gate, 0, s->up, 0, ctx->cfg.n_ff, s->sc, 0);
    barrier();
}

/* One linear. It reads its input's code from sc slot 0, where the input's producer wrote it,
 * so x and slot only name the input. `accumulate` adds into y instead of overwriting it. */
static void wm_qwen_gemv_acc(wm_ctx *ctx, wm_sess *s, int conc,
                             id<MTLComputeCommandEncoder> enc,
                             const wm_lin *lin, id<MTLBuffer> x, NSUInteger slot,
                             id<MTLBuffer> y, int accumulate) {
    (void)conc, (void)x, (void)slot;
    wm_group_gemv(ctx, enc, lin, s->sc, 0, y, accumulate, 1);
}

static void wm_qwen_gemv(wm_ctx *ctx, wm_sess *s, int conc, id<MTLComputeCommandEncoder> enc,
                         const wm_lin *lin, id<MTLBuffer> x, NSUInteger slot,
                         id<MTLBuffer> y) {
    wm_qwen_gemv_acc(ctx, s, conc, enc, lin, x, slot, y, 0);
}

/* One Gated-DeltaNet block on the GPU, encoded into the caller's encoder.
 *
 * Mirrors qwen_deltanet_step: la_in_qkv → causal conv1d + SiLU → L2-normed q/k,
 * decay/write gates from the FP projections, the delta rule against the carried
 * state, gated RMSNorm against la_in_z, la_out. Reads the pre-norm hidden state
 * from s->h and adds the block's contribution straight into s->x where the
 * GEMV can accumulate, and into s->outv for the caller to add where it cannot.
 *
 * `slot` is the block's index among linear-attention layers only — the state
 * buffers are packed over those, so a hybrid's layer 3 may be slot 3 while its
 * layer 4 (full attention) has none. */
static void wm_dn_block(wm_ctx *ctx, wm_sess *s, id<MTLComputeCommandEncoder> enc,
                        const wm_block *b, int slot, void (^barrier)(void)) {
    const wm_config *c = &ctx->cfg;
    const int n_k = c->lin_n_k_heads, n_v = c->lin_n_v_heads;
    const int dk = c->lin_k_dim, dv = c->lin_v_dim, w = c->lin_conv;
    const int key_dim = n_k * dk, value_dim = n_v * dv;
    const int conv_dim = 2 * key_dim + value_dim;
    const int rep = n_v / n_k;
    const float qscale = 1.0f / sqrtf((float)dk);
    const NSUInteger state_off = (NSUInteger)slot * (NSUInteger)n_v * (NSUInteger)dk *
                                 (NSUInteger)dv * 4;
    const NSUInteger conv_off = (NSUInteger)slot * (NSUInteger)(w - 1) *
                                (NSUInteger)conv_dim * 4;
#define WM_DN_GRID(pipe, n)                                                     \
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)(n) + 255) / 256, 1, 1)  \
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]

    wm_rms_stage(ctx, s, enc, s->x, b->attn_norm_off, s->h, barrier);
    wm_qwen_gemv(ctx, s, c->concurrent, enc, &b->la_in_qkv, s->h, 0, s->dn_mixed);
    /* The FP gate projections are independent of the qkv one and of each other;
     * they land in dn_g/dn_beta and are transformed in place below. */
    /* eng_f32_gemv_w's float4 loads need both weight pointers 16 B aligned and
     * in_f a multiple of 4. s->h is bound at offset 0, so only the weight
     * offsets are in question; they are READ here rather than argued from the
     * checkpoint, because a layout that broke the premise would corrupt the
     * gates with no crash. The two kernels have different launch shapes,
     * so the thread count is selected off the same predicate. */
    const int f32_vec = (((b->la_in_a_off | b->la_in_b_off) & 15ull) == 0ull) &&
                        (c->n_embd % 4) == 0;
    for (int which = 0; which < 2; which++) {
        [enc setComputePipelineState:wm_gate_bind(ctx, enc, b, slot, which, f32_vec)];
        wm_bind(ctx, enc, s->h, 0, 0);
        wm_bind(ctx, enc, which == 0 ? s->dn_g : s->dn_beta, 0, 2);
        [enc setBytes:&c->n_embd length:4 atIndex:3];
        [enc setBytes:&n_v length:4 atIndex:4];
        NSUInteger tgw = 32;
        if (f32_vec) {
            /* Clamp to the WIDE pipeline's own limit, rounded down to a whole
             * simdgroup: nsg then never exceeds the WM_F32_THREADS / 32 the
             * kernel's reduction array is sized for. */
            const NSUInteger cap = ctx->p_f32_gemv_w.maxTotalThreadsPerThreadgroup;
            tgw = WM_F32_THREADS;
            if (tgw > cap) tgw = (cap / 32) * 32;
            if (tgw < 32) tgw = 32;
        }
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_v, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tgw, 1, 1)];
    }
    wm_qwen_gemv(ctx, s, c->concurrent, enc, &b->la_in_z, s->h, 1, s->dn_z);
    barrier();

    /* Rollback snapshot of this step's entry state, stored by the two kernels
     * that already load it: ring slot (step_snap % snap_cap), this layer. */
    const int snap = s->step_snap >= 0;
    const NSUInteger slot_ofs = snap ? (NSUInteger)(s->step_snap % s->pf_snap_cap) : 0;
    [enc setComputePipelineState:snap ? ctx->p_dn_conv_s : ctx->p_dn_conv];
    wm_bind(ctx, enc, s->dn_mixed, 0, 0);
    wm_bind(ctx, enc, s->dn_conv, conv_off, 1);
    wm_bind(ctx, enc, ctx->weights, b->la_conv_off, 2);
    wm_bind(ctx, enc, s->dn_cv, 0, 3);
    [enc setBytes:&conv_dim length:4 atIndex:4];
    [enc setBytes:&w length:4 atIndex:5];
    if (snap)
        wm_bind(ctx, enc, s->pf_ring_conv,
                slot_ofs * (NSUInteger)c->lin_layers * (NSUInteger)(w - 1) *
                        (NSUInteger)conv_dim * 4 + conv_off, 6);
    WM_DN_GRID(p_dn_conv, conv_dim);

    [enc setComputePipelineState:ctx->p_dn_gates];
    wm_bind(ctx, enc, s->dn_g, 0, 0);
    wm_bind(ctx, enc, s->dn_beta, 0, 1);
    wm_bind(ctx, enc, ctx->weights, b->la_A_log_off, 2);
    wm_bind(ctx, enc, ctx->weights, b->la_dt_bias_off, 3);
    [enc setBytes:&n_v length:4 atIndex:4];
    WM_DN_GRID(p_dn_gates, n_v);
    barrier();

    /* qk-norm + the recurrence + the gated RMSNorm in one dispatch. The two
     * barriers this used to need only ordered a head against itself, and
     * eng_dn_head's threadgroup_barriers do that: 4 global barriers per
     * delta-net layer become 2. One threadgroup per value head, one thread per
     * dv column; the clamp reads the FUSED pipeline's own limit, which its
     * register pressure can lower below eng_dn_recur's. */
    [enc setComputePipelineState:snap ? ctx->p_dn_head_s : ctx->p_dn_head];
    wm_bind(ctx, enc, s->dn_state, state_off, 0);
    wm_bind(ctx, enc, s->dn_cv, 0, 1);
    wm_bind(ctx, enc, s->dn_q, 0, 2);
    wm_bind(ctx, enc, s->dn_k, 0, 3);
    wm_bind(ctx, enc, s->dn_g, 0, 4);
    wm_bind(ctx, enc, s->dn_beta, 0, 5);
    wm_bind(ctx, enc, s->dn_core, 0, 6);
    wm_bind(ctx, enc, s->dn_z, 0, 7);
    wm_bind(ctx, enc, ctx->weights, b->la_norm_off, 8);
    [enc setBytes:&rep length:4 atIndex:9];
    [enc setBytes:&dk length:4 atIndex:10];
    [enc setBytes:&dv length:4 atIndex:11];
    [enc setBytes:&key_dim length:4 atIndex:12];
    [enc setBytes:&qscale length:4 atIndex:13];
    [enc setBytes:&c->rms_eps length:4 atIndex:14];
    if (snap)
        wm_bind(ctx, enc, s->pf_ring_state,
                slot_ofs * (NSUInteger)c->lin_layers * (NSUInteger)n_v * (NSUInteger)dk *
                        (NSUInteger)dv * 4 + state_off, 15);
    {
        NSUInteger tg = (NSUInteger)dv;
        const NSUInteger cap = (snap ? ctx->p_dn_head_s : ctx->p_dn_head)
                                   .maxTotalThreadsPerThreadgroup;
        if (tg > cap) tg = cap;
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_v, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
    barrier();
    wm_q8_write(ctx, enc, ctx->p_q8_cvt, s->dn_core, 0, nil, 0, value_dim, s->sc, 0);
    barrier();

    /* la_out accumulates straight into x, as the full-attention branch's o_proj does. */
    wm_qwen_gemv_acc(ctx, s, c->concurrent, enc, &b->la_out, s->dn_core, 0, s->x, 1);
#undef WM_DN_GRID
}

/* One decode step through the hybrid layout: layers dispatch on block kind (Gated-DeltaNet or
 * full attention, with the fused query+gate q_proj and partial RoPE). */
static int wm_step_qwen(wm_ctx *ctx, wm_sess *s, int32_t token, int pos,
                        int want_logits, float *logits_out) {
    const wm_config *c = &ctx->cfg;
    @autoreleasepool {
        const int head_dim = c->head_dim;
        const int n_kv = c->n_head_kv;
        const int kv_dim = n_kv * head_dim;
        const int attn_dim = c->n_head * head_dim;
        const int n_rep = c->n_head / n_kv;
        const int len = pos + 1;
        const float scale = 1.0f / sqrtf((float)head_dim);
        const size_t layer_cache_bytes = (size_t)s->max_ctx * wm_kv_row_bytes(ctx, kv_dim);

        /* Committed-but-not-yet-final buffers, retained so their .error can be
         * checked after the last one completes (the queue is in-order, so by
         * then they all have). WM_STEP_CBS - 1 of them: the live `cb` is the
         * last. */
        id<MTLCommandBuffer> flushed[WM_STEP_CBS > 1 ? WM_STEP_CBS - 1 : 1];
        int n_flushed = 0;
        /* Buffer i spans 2^i layers, and the last takes whatever remains
         * (1/2/4/8/16 + a 5-layer tail at n_layer == 36). Only the *first*
         * buffer's encode and driver build sit on the critical path -- every
         * later one is built while the GPU is busy with its predecessor -- so
         * the first is deliberately one layer, to start the GPU ~1/36 of a
         * token in, and the rest widen to keep the transition count down.
         * Measured: this beat 4 equal spans of 9 layers in 5 of 5 interleaved
         * passes, +1.0%. */
        int cb_span = 1;
        int cb_next = cb_span;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        /* __block: dn_barrier below closes over `enc`, and a flush replaces
         * it. Without this the block would keep barriering a dead encoder. */
        __block id<MTLComputeCommandEncoder> enc =
            c->concurrent
                ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                : [cb computeCommandEncoder];
        wm_bind_reset(ctx);
        /* WHITTLE_TG_PROFILE=1: a command buffer per stage, cut where a barrier already stands,
         * and each stage's GPU time printed per step ([tg-prof]). The stages run one after another
         * as they do anyway (each ends at a barrier), so the split adds a buffer's start-up per
         * stage but measures the kernels as they run. Off, nothing changes. */
        /* WHITTLE_TG_PROFILE=2 also cuts at the FFN's coders (the norm, SiLU·up), to time them alone. */
        static int prof_on = -1;
        if (prof_on < 0) prof_on = getenv("WHITTLE_TG_PROFILE") ? atoi(getenv("WHITTLE_TG_PROFILE")) : 0;
        if (prof_on < 0) prof_on = 0;
        /* WHITTLE_TG_TIMING=1: each step's wall time (encode to completion) against the GPU's own span
         * over its buffers, and the host's time between steps, averaged every 64 steps ([tg-time]). */
        static int time_on = -1;
        if (time_on < 0) time_on = getenv("WHITTLE_TG_TIMING") && atoi(getenv("WHITTLE_TG_TIMING")) > 0;
        const double t_enter = time_on ? wm_now() : 0;
        enum { WM_TGP_MAX = 512 };
        id<MTLCommandBuffer> prof_cb[WM_TGP_MAX];
        const char *prof_lab[WM_TGP_MAX];
        int n_prof = 0;
        const char *prof_cur = "embed";
/* Close the current buffer, hand it to the driver, and open the next. Only
 * called where a WM_GB_BARRIER() already stood. */
#define WM_STEP_FLUSH()                                                        \
    do {                                                                       \
        [enc endEncoding];                                                     \
        [cb commit];                                                           \
        flushed[n_flushed++] = cb;                                             \
        cb = [ctx->queue commandBuffer];                                       \
        enc = c->concurrent                                                    \
                  ? [cb computeCommandEncoderWithDispatchType:              \
                         MTLDispatchTypeConcurrent]                            \
                  : [cb computeCommandEncoder];                                \
        wm_bind_reset(ctx);                                                    \
    } while (0)
#define WM_PROF_MARK(name)                                                     \
    do {                                                                       \
        if (prof_on && n_prof < WM_TGP_MAX - 1) {                              \
            [enc endEncoding];                                                 \
            [cb commit];                                                       \
            prof_cb[n_prof] = cb;                                              \
            prof_lab[n_prof++] = prof_cur;                                     \
            cb = [ctx->queue commandBuffer];                                   \
            enc = c->concurrent                                                \
                      ? [cb computeCommandEncoderWithDispatchType:          \
                             MTLDispatchTypeConcurrent]                        \
                      : [cb computeCommandEncoder];                            \
            wm_bind_reset(ctx);                                                \
        }                                                                      \
        prof_cur = (name);                                                     \
    } while (0)
#define WM_GB_BARRIER()                                                        \
    do {                                                                       \
        if (c->concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; \
    } while (0)

        wm_embed_slot(ctx, s, enc, s->x, 0, token, pos);
        WM_GB_BARRIER();

        /* wm_dn_block takes the barrier as a block because WM_GB_BARRIER closes
         * over the local `enc`, which a plain function cannot see. */
        void (^dn_barrier)(void) = ^{ WM_GB_BARRIER(); };
        int lin_slot = 0;

        for (int layer = 0; layer < c->n_layer; layer++) {
            const wm_block *b = &ctx->blocks[layer];
            const NSUInteger kv_off = wm_kv_slot(ctx, layer) * layer_cache_bytes;

            /* A layer boundary is a WM_GB_BARRIER() boundary (the body ends
             * with one after ffn_down's accumulating store), so cutting the
             * buffer here changes no ordering. n_flushed caps it so a
             * short-layer model cannot overrun `flushed`. */
            WM_PROF_MARK(b->kind == WM_LINEAR_ATTN ? "deltanet" : "attn_qkv");
            if (!prof_on && layer >= cb_next && n_flushed < WM_STEP_CBS - 1) {
                WM_STEP_FLUSH();
                cb_span *= 2;
                cb_next += cb_span;
            }

            /* The attention norm belongs to whichever branch consumes it. */
            if (b->kind == WM_LINEAR_ATTN) {
                /* Gated-DeltaNet: no KV cache, no RoPE, no per-head QK-norm —
                 * a carried recurrent state instead. Its la_out accumulates
                 * into s->x on the same terms the full-attention branch's
                 * o_proj does, so both rejoin without an eng_add. */
                wm_dn_block(ctx, s, enc, b, lin_slot++, dn_barrier);
            } else {
            /* q_proj emits query+gate interleaved per head, into a scratch buffer to be
             * de-interleaved. */
            wm_rms_stage(ctx, s, enc, s->x, b->attn_norm_off, s->h, dn_barrier);
            wm_qwen_gemv(ctx, s, c->concurrent, enc, &b->attn_q,
                         s->h, 0, c->attn_output_gate ? s->qkv : s->q);
            wm_qwen_gemv(ctx, s, c->concurrent, enc, &b->attn_k, s->h, 1, s->k);
            wm_qwen_gemv(ctx, s, c->concurrent, enc, &b->attn_v, s->h, 2, s->v);
            WM_GB_BARRIER();
            WM_PROF_MARK("attn_core");

            if (c->attn_output_gate) {
                [enc setComputePipelineState:ctx->p_split_qgate];
                wm_bind(ctx, enc, s->qkv, 0, 0);
                wm_bind(ctx, enc, s->q, 0, 1);
                wm_bind(ctx, enc, s->gate, 0, 2);
                [enc setBytes:&c->n_head length:4 atIndex:3];
                [enc setBytes:&head_dim length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(
                                              ((NSUInteger)attn_dim + 255) / 256, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                WM_GB_BARRIER();
            }

            /* Per-head QK-norm, partial RoPE over q (n_head) and k (n_kv), and
             * the KV-cache store — one dispatch. These were four dispatches
             * with two WM_GB_BARRIER()s between them, and every stage touched
             * only its own head's slice, so those barriers were buying an
             * ordering that eng_qknorm_rope_kv gets from a simdgroup_barrier.
             * See that kernel for why the result is bit-identical. */
            [enc setComputePipelineState:ctx->p_qknorm_rope_kv];
            wm_bind(ctx, enc, s->q, 0, 0);
            wm_bind(ctx, enc, s->k, 0, 1);
            wm_bind(ctx, enc, s->v, 0, 2);
            wm_bind(ctx, enc, s->kc, kv_off, 3);
            wm_bind(ctx, enc, s->vc, kv_off, 4);
            wm_bind(ctx, enc, ctx->weights, b->attn_q_norm_off, 5);
            wm_bind(ctx, enc, ctx->weights, b->attn_k_norm_off, 6);
            [enc setBytes:&pos length:4 atIndex:7];
            [enc setBytes:&c->n_head length:4 atIndex:8];
            [enc setBytes:&n_kv length:4 atIndex:9];
            [enc setBytes:&head_dim length:4 atIndex:10];
            [enc setBytes:&c->rms_eps length:4 atIndex:11];
            [enc setBytes:&c->rope_theta length:4 atIndex:12];
            [enc setBytes:&c->rotary_dim length:4 atIndex:13];
            [enc setBytes:&kv_dim length:4 atIndex:14];
            wm_bind_rope(ctx, s, enc);
            /* One simdgroup-wide threadgroup per head. The kernel reads its
             * element stride from [[threads_per_simdgroup]], so the launch
             * shape is stated once, here. */
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(c->n_head + n_kv), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            WM_GB_BARRIER();

            /* How many KV slices per head. eng_attn_gqa's grid is n_head — 16
             * threadgroups on a 40-core GPU, whatever the context — so the KV
             * range each one walks grows with the cache while the grid does
             * not. Aim for WM_ATTN_SPLIT_TGS threadgroups in flight, then cap
             * so no slice is thinner than WM_ATTN_SPLIT_MIN_TILES tiles. The
             * cap is what leaves short contexts (tg128 decode included,
             * which never reach two tiles) on the unsplit kernel. */
            const int n_tiles = (len + WM_ATTN_TILE - 1) / WM_ATTN_TILE;
            /* Grouped only when the shader's compile-time group size is exactly this model's
             * n_rep - it dimensions `sc`, `red` and `acc` by WM_ATTN_GROUP and derives its
             * query heads as kvh * WM_ATTN_GROUP + h, so any other ratio is silently wrong;
             * otherwise the ungrouped split kernel runs. The grid is n_head / n_rep KV heads,
             * which only covers every query head when it divides. */
            const int grouped = (n_rep == WM_ATTN_GROUP && c->n_head % n_rep == 0);
            /* Grouping divides the grid by n_rep, so the slice count has to
             * rise by the same factor to keep WM_ATTN_SPLIT_TGS threadgroups
             * in flight: the divisor is the number of KV heads, not n_head. */
            const int grid_heads = grouped ? c->n_head / n_rep : c->n_head;
            const int min_tiles = grouped ? WM_ATTN_SPLIT_MIN_TILES_G
                                          : WM_ATTN_SPLIT_MIN_TILES;
            int nsplit = (WM_ATTN_SPLIT_TGS + grid_heads - 1) / grid_heads;
            const int split_cap = n_tiles / min_tiles;
            if (nsplit > split_cap) nsplit = split_cap;
            if (nsplit > WM_ATTN_SPLIT_MAX) nsplit = WM_ATTN_SPLIT_MAX;
            /* Short ranges do not split at all, whatever the tile floor above
             * allows. This is what keeps every short-context caller - both
             * short-context decode included - on eng_attn_gqa, structurally rather
             * than measured, now that the grouped path relaxes that floor. */
            if (n_tiles < WM_ATTN_SPLIT_MIN_TOTAL_TILES) nsplit = 1;
            if (nsplit < 1) nsplit = 1;

            if (nsplit > 1) {
                /* Width read from the launch, not assumed: the kernel takes its
                 * element stride from [[threads_per_threadgroup]] and folds
                 * `red` over [[simdgroups_per_threadgroup]], and the clamp here
                 * keeps that simdgroup count <= WM_ATTN_SPLIT_SG_MAX, which is
                 * what `red` is sized for. Same contract as eng_f32_gemv_w. */
                id<MTLComputePipelineState> psplit =
                    grouped ? ctx->p_attn_gqa_split_g : ctx->p_attn_gqa_split;
                NSUInteger tgw = psplit.maxTotalThreadsPerThreadgroup;
                if (tgw > WM_ATTN_SPLIT_THREADS) tgw = WM_ATTN_SPLIT_THREADS;
                tgw = (tgw / 32) * 32;
                if (tgw < 32) tgw = 32;
                [enc setComputePipelineState:psplit];
                wm_bind(ctx, enc, s->q, 0, 0);
                wm_bind(ctx, enc, s->kc, kv_off, 1);
                wm_bind(ctx, enc, s->vc, kv_off, 2);
                wm_bind(ctx, enc, s->attn_part, 0, 3);
                wm_bind(ctx, enc, s->attn_ml, 0, 4);
                [enc setBytes:&len length:4 atIndex:5];
                [enc setBytes:&head_dim length:4 atIndex:6];
                [enc setBytes:&kv_dim length:4 atIndex:7];
                [enc setBytes:&scale length:4 atIndex:8];
                if (grouped) {
                    /* The grouped kernel derives its KV head from the grid and
                     * its query heads from WM_ATTN_GROUP, so it needs neither
                     * n_rep nor n_head - buffer 9 is nsplit. */
                    [enc setBytes:&nsplit length:4 atIndex:9];
                } else {
                    [enc setBytes:&n_rep length:4 atIndex:9];
                    [enc setBytes:&nsplit length:4 atIndex:10];
                    [enc setBytes:&c->n_head length:4 atIndex:11];
                }
                /* Linear grid; the ungrouped kernel splits the index into
                 * (head, slice) per WM_ATTN_SPLIT_AXIS, the grouped one into
                 * (kv head, slice) - which is why neither shows up here beyond
                 * the head count the grid is built from. */
                [enc dispatchThreadgroups:MTLSizeMake(
                                              (NSUInteger)grid_heads * (NSUInteger)nsplit, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(tgw, 1, 1)];
                WM_GB_BARRIER();

                /* The merge carries no threadgroup memory, so its width is a
                 * free parameter; one thread per output element, clamped. */
                NSUInteger mw = (NSUInteger)head_dim;
                const NSUInteger mcap = ctx->p_attn_merge.maxTotalThreadsPerThreadgroup;
                if (mw > mcap) mw = mcap;
                if (mw < 1) mw = 1;
                [enc setComputePipelineState:ctx->p_attn_merge];
                wm_bind(ctx, enc, s->attn_part, 0, 0);
                wm_bind(ctx, enc, s->attn_ml, 0, 1);
                wm_bind(ctx, enc, s->ctxv, 0, 2);
                [enc setBytes:&head_dim length:4 atIndex:3];
                [enc setBytes:&nsplit length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)c->n_head, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(mw, 1, 1)];
            } else {
                [enc setComputePipelineState:ctx->p_attn_gqa];
                wm_bind(ctx, enc, s->q, 0, 0);
                wm_bind(ctx, enc, s->kc, kv_off, 1);
                wm_bind(ctx, enc, s->vc, kv_off, 2);
                wm_bind(ctx, enc, s->ctxv, 0, 3);
                [enc setBytes:&len length:4 atIndex:4];
                [enc setBytes:&head_dim length:4 atIndex:5];
                [enc setBytes:&kv_dim length:4 atIndex:6];
                [enc setBytes:&scale length:4 atIndex:7];
                [enc setBytes:&n_rep length:4 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)c->n_head, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            WM_GB_BARRIER();

            /* attn ·= sigmoid(gate), written as o_proj's code */
            wm_q8_write(ctx, enc, ctx->p_gate_mul_q8, s->ctxv, 0, s->gate, 0, attn_dim, s->sc, 0);
            WM_GB_BARRIER();
            WM_PROF_MARK("attn_o");
            /* o_proj adds straight into x */
            wm_qwen_gemv_acc(ctx, s, c->concurrent, enc, &b->attn_output, s->ctxv, 0, s->x, 1);
            } /* end full-attention branch */
            WM_GB_BARRIER();

            WM_PROF_MARK("ffn_gate_up");
            wm_rms_stage(ctx, s, enc, s->x, b->ffn_norm_off, s->h, dn_barrier);
            if (prof_on >= 2) WM_PROF_MARK("ffn_gu_gemv"); /* cut at the barrier the norm ends with */
            wm_qwen_gemv(ctx, s, c->concurrent, enc, &b->ffn_gate, s->h, 0, s->gate);
            wm_qwen_gemv(ctx, s, c->concurrent, enc, &b->ffn_up, s->h, 1, s->up);
            WM_GB_BARRIER();
            WM_PROF_MARK("ffn_down");
            wm_silu_stage(ctx, s, enc, dn_barrier);
            if (prof_on >= 2) WM_PROF_MARK("ffn_down_gemv");
            wm_qwen_gemv_acc(ctx, s, c->concurrent, enc, &b->ffn_down, s->gate, 0, s->x, 1);
            WM_GB_BARRIER();
        }

        WM_PROF_MARK("head");
        if (want_logits) {
            wm_rms_stage(ctx, s, enc, s->x, c->output_norm_off, s->h, dn_barrier);
            wm_group_gemv(ctx, enc, &c->lm_head_lin, s->sc, 0, s->logits, 0, 1);
            wm_tg_head_plane(ctx, enc, s->sc, 0, 0, s->logits, 0, 1);
        }
        [enc endEncoding];
#undef WM_GB_BARRIER
#undef WM_STEP_FLUSH
#undef WM_PROF_MARK
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            fprintf(stderr, "[whittle-metal] %s\n", cb.error.localizedDescription.UTF8String);
            return 4;
        }
        if (prof_on) {
            prof_cb[n_prof] = cb;
            prof_lab[n_prof++] = prof_cur;
            const char *names[16];
            double ms[16] = {0};
            int nn = 0;
            for (int i = 0; i < n_prof; i++) {
                if (prof_cb[i].error) return 4;
                int k = 0;
                while (k < nn && strcmp(names[k], prof_lab[i])) k++;
                if (k == nn && nn < 16) names[nn++] = prof_lab[i];
                if (k < 16) ms[k] += (prof_cb[i].GPUEndTime - prof_cb[i].GPUStartTime) * 1e3;
            }
            double sum = 0;
            char line[512];
            int o = 0;
            for (int k = 0; k < nn; k++) {
                sum += ms[k];
                o += snprintf(line + o, sizeof line - (size_t)o, " %s %.3f", names[k], ms[k]);
            }
            fprintf(stderr, "[tg-prof] pos %d span %.3f sum %.3f buffers %d |%s\n", pos,
                    (cb.GPUEndTime - prof_cb[0].GPUStartTime) * 1e3, sum, n_prof, line);
        }
        /* In-order queue: the last buffer completing means these did too. */
        for (int i = 0; i < n_flushed; i++)
            if (flushed[i].error) return 4;
        if (time_on) {
            static double sum_wall, sum_gpu, sum_out, t_last_exit;
            static int n_steps;
            const double t_exit = wm_now();
            const double gpu0 = n_flushed ? flushed[0].GPUStartTime
                                          : (prof_on && n_prof ? prof_cb[0].GPUStartTime : cb.GPUStartTime);
            sum_wall += t_exit - t_enter;
            sum_gpu += cb.GPUEndTime - gpu0;
            if (t_last_exit > 0 && t_enter - t_last_exit < 0.5) sum_out += t_enter - t_last_exit;
            t_last_exit = t_exit;
            if (++n_steps % 64 == 0) {
                fprintf(stderr, "[tg-time] %d steps: wall %.3f ms, gpu span %.3f ms, in-step host %.3f ms, "
                                "between steps %.3f ms\n", n_steps, 1e3 * sum_wall / 64, 1e3 * sum_gpu / 64,
                        1e3 * (sum_wall - sum_gpu) / 64, 1e3 * sum_out / 64);
                sum_wall = sum_gpu = sum_out = 0;
            }
        }
        if (want_logits && logits_out)
            memcpy(logits_out, s->logits.contents, (size_t)c->n_vocab * sizeof(float));
    }
    return 0;
}

/* ---- Batched prefill for the hybrid Qwen3.5 hybrid ------------------------------
 *
 * wm_step_qwen streams every weight once per token, and on a 512-token prompt
 * also pays its fixed per-token cost -- encode, commit, waitUntilCompleted and
 * ~500 barrier drains -- 512 times. whittle_metal_prefill runs the prompt in
 * chunks of up to WM_PF_M tokens instead: one command buffer per chunk, and one
 * barrier per layer *stage* per chunk rather than per token. */

/* ---- Ternary-grouped prefill GEMM on the matrix units (Metal 4 tensor ops) ----
 * Its own library: Metal 4 language, fast math off like kWhittleTgMSL, whose bf16
 * rounding and TgArgs it repeats. */
static NSString *const kWhittleTgMmMSL = @R"MSL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#define TG_UNROLL _Pragma("clang loop unroll(full)")

static inline ushort tg_tobf(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}
static inline float tg_bf(ushort h) { return as_type<float>(uint(h) << 16); }
static inline float tg_rbf(float f) { return tg_bf(tg_tobf(f)); }
struct TgArgs {
    int in_f, out_f, m, accumulate;
    uint q_stride; /* bytes between activation rows' codes */
    uint y_stride; /* floats between output rows */
};

/* The prefill GEMM on the M5's matrix units (Metal 4 matmul2d), int8 x int8 -> int32.
 * W = T * L is int8 (|W| <= 127) and so are the activation codes, so every partial sum is
 * an exact int32 (|sum| <= 127 * 127 * 12288 < 2^31) whatever order the hardware adds in,
 * and the result is eng_tg_gemm's (and tg_gemv's) bit for bit.
 *
 * TN weight rows x TM tokens per threadgroup, NSG simdgroups; K in steps of KS. Each step
 * the threadgroup decodes its TN x KS weights to int8 in threadgroup memory (one 32-input
 * chunk per thread per pass); the next step's masks and levels are loaded before this
 * step's matmul runs, so their latency hides behind it. The activations' int8 codes are
 * read in place from device memory (row t at xq + t q_stride + 16). */
#define TGM_CAP(TM, TN, NSG) (2 * (TM) * (TN) / (32 * (NSG)))

static inline uint tgm_spread(uint nib) { return (nib * 0x00204081u) & 0x01010101u; }

/* A trit_pack file's dense trits (TRITS): kWhittleTgMSL's tg_trit_lut, a byte's 5 nonzero bits
 * and 5 minus bits (D | N << 16). */
#define TG_TL(i, k) ((((i) / (k)) % 3u) != 0u ? 1u : 0u)
#define TG_TM(i, k) ((((i) / (k)) % 3u) == 2u ? 1u : 0u)
#define TG_T(i)                                                                            \
    (TG_TL(i, 1u) | TG_TL(i, 3u) << 1 | TG_TL(i, 9u) << 2 | TG_TL(i, 27u) << 3 |          \
     TG_TL(i, 81u) << 4 | (TG_TM(i, 1u) | TG_TM(i, 3u) << 1 | TG_TM(i, 9u) << 2 |          \
                           TG_TM(i, 27u) << 3 | TG_TM(i, 81u) << 4) << 16)
#define TG_T4(i) TG_T(i), TG_T(i + 1u), TG_T(i + 2u), TG_T(i + 3u)
#define TG_T16(i) TG_T4(i), TG_T4(i + 4u), TG_T4(i + 8u), TG_T4(i + 12u)
#define TG_T64(i) TG_T16(i), TG_T16(i + 16u), TG_T16(i + 32u), TG_T16(i + 48u)
constant uint tg_trit_lut[256] = {TG_T64(0u), TG_T64(64u), TG_T64(128u), TG_T64(192u)};

/* Chunk c (32 inputs) of a dense-trit group from the group's bytes 6c..6c+7 (u, four ushorts):
 * byte 6c + i holds the chunk's trits from 5i - 2c on. Its (P, N) masks, as `.pn` holds them. */
static inline uint2 tgm_trits_chunk(thread const uint *u, int c) {
    uint d = 0, n = 0;
    TG_UNROLL
    for (int i = 0; i < 8; i++) {
        const uint e = tg_trit_lut[(u[i >> 1] >> (8 * (i & 1))) & 255u], d5 = e & 31u, n5 = e >> 16;
        const int sh = 5 * i - 2 * c;
        if (sh >= 32) continue;
        d |= sh >= 0 ? d5 << sh : d5 >> -sh;
        n |= sh >= 0 ? n5 << sh : n5 >> -sh;
    }
    return uint2(d ^ n, n);
}

#define TGM_ARGS                                                                               \
    device const uchar *xq [[buffer(0)]], device const uchar *wts [[buffer(1)]],                   \
        device const uchar *levels [[buffer(2)]], device float *y [[buffer(3)]],                   \
        constant TgArgs &a [[buffer(4)]], device const float *wscale [[buffer(5)]],                \
        uint2 tgp [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]

/* TRITS: the weights are a trit_pack file's dense trits, decoded per chunk as they are staged
 * (K steps of one 128-input group), in place of the masks: no unpacked copy. */
template <int TN, int TM, int KS, int NSG, int TRITS>
kernel void eng_tg_mm(TGM_ARGS) {
    constexpr int NT = 32 * NSG, CPR = KS / 32, CPT = TN * CPR / NT;
    static_assert(TN * CPR % NT == 0, "whole chunks per thread");
    static_assert(!TRITS || KS == 128, "a K step is one group");
    device const uint2 *pn = (device const uint2 *)wts;
    threadgroup uint A[TN * KS / 4];
    const int row0 = (int)tgp.y * TN, t0 = (int)tgp.x * TM;
    const int kc = a.in_f / 32, groups = a.in_f / 128;

    using XT = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
    XT X((device int8_t *)(xq + (ulong)t0 * a.q_stride + 16),
         dextents<int32_t, 2>(a.in_f, min(TM, a.m - t0)), array<int, 2>({1, (int)a.q_stride}));
    using WT = tensor<threadgroup int8_t, extents<int32_t, KS, TN>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(TM, TN, KS, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto cI = op.template get_destination_cooperative_tensor<XT, WT, int>();
    const uint16_t cap = cI.get_capacity();
    TG_UNROLL
    for (uint16_t i = 0; i < TGM_CAP(TM, TN, NSG); ++i)
        if (i < cap && cI.is_valid_element(i)) cI[i] = 0;

    /* This thread's chunks: j = tid + p NT -> row j / CPR, chunk j % CPR of the step. */
    device const uint2 *wp[CPT];
    device const ushort *tp[CPT]; /* TRITS: the chunk's bytes 6c.. of the row's first group */
    device const uchar *lp[CPT];
    TG_UNROLL
    for (int p = 0; p < CPT; p++) {
        const int j = (int)tid + p * NT, r = j / CPR, c = j % CPR;
        const int row = min(row0 + r, a.out_f - 1);
        wp[p] = pn + (ulong)row * (ulong)kc + (ulong)c;
        tp[p] = (device const ushort *)(wts + (ulong)row * (ulong)groups * 26 + (ulong)(6 * c));
        lp[p] = levels + (ulong)row * (ulong)groups + (ulong)(c / 4);
    }
    uint2 w[CPT];
    uint tb[CPT][4];
    uint L[CPT];
    TG_UNROLL
    for (int p = 0; p < CPT; p++) {
        if (TRITS) {
            TG_UNROLL
            for (int i = 0; i < 4; i++) tb[p][i] = tp[p][i];
        } else {
            w[p] = wp[p][0];
        }
        L[p] = lp[p][0];
    }

    for (int k0 = 0; k0 < a.in_f; k0 += KS) {
        TG_UNROLL
        for (int p = 0; p < CPT; p++) {
            const int j = (int)tid + p * NT;
            if (TRITS) w[p] = tgm_trits_chunk(tb[p], j % CPR);
            const uint lv = L[p], nl = (256u - lv) & 255u;
            threadgroup uint4 *dst = (threadgroup uint4 *)(A + j * 8);
            uint o[8];
            TG_UNROLL
            for (int q = 0; q < 8; q++)
                o[q] = tgm_spread((w[p].x >> (4 * q)) & 15u) * lv | tgm_spread((w[p].y >> (4 * q)) & 15u) * nl;
            dst[0] = uint4(o[0], o[1], o[2], o[3]);
            dst[1] = uint4(o[4], o[5], o[6], o[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + KS < a.in_f) {
            TG_UNROLL
            for (int p = 0; p < CPT; p++) {
                if (TRITS) {
                    TG_UNROLL
                    for (int i = 0; i < 4; i++) tb[p][i] = tp[p][(k0 + KS) / 128 * 13 + i];
                } else {
                    w[p] = wp[p][(k0 + KS) / 32];
                }
                L[p] = lp[p][(k0 + KS) / 128];
            }
        }
        WT wt((threadgroup int8_t *)A, extents<int32_t, KS, TN>());
        auto xs = X.slice(k0, 0);
        op.run(xs, wt, cI);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    TG_UNROLL
    for (uint16_t i = 0; i < TGM_CAP(TM, TN, NSG); ++i) {
        if (i >= cap || !cI.is_valid_element(i)) continue;
        const auto idx = cI.get_multidimensional_index(i);
        const int row = row0 + idx[0], t = t0 + idx[1];
        if (t < a.m && row < a.out_f) {
            const float sx = *(device const float *)(xq + (ulong)t * a.q_stride);
            const float v = tg_rbf((float)cI[i] * sx * wscale[row]);
            device float *yp = y + (ulong)t * a.y_stride + (ulong)row;
            *yp = a.accumulate ? *yp + v : v;
        }
    }
}

#define TGM_INST(TN, TM, KS, NSG)                                                              \
    template [[host_name("eng_tg_mm_" #TN "_" #TM "_" #KS "_" #NSG)]] kernel void              \
    eng_tg_mm<TN, TM, KS, NSG, 0>(TGM_ARGS);                                                    \
    template [[host_name("eng_tg_mm_t_" #TN "_" #TM "_" #KS "_" #NSG)]] kernel void            \
    eng_tg_mm<TN, TM, KS, NSG, 1>(TGM_ARGS);

/* 64 weight rows x 128 tokens, K steps of 128, 8 simdgroups: on an M5, 4096 x 12288 at
 * 512 tokens in 2.03 ms (12.7 TMAC/s) against eng_tg_gemm's 13.2 ms; 128 x 64 tiles,
 * 64 x 64 on 4 simdgroups and 256-wide K steps measured 2.1-2.3 ms. */
TGM_INST(64, 128, 128, 8)

/* ---- Prefill flash attention on the matrix units ---- */

/* Prefill flash attention on the M5's matrix units (Metal 4 matmul2d), f16 K/V.
 * One threadgroup: TQ tokens x the G query heads that share one KV head (GQA), as R = TQ G
 * rows. Per KB-key block: S = Q K^T (matrix units, K read in place from the cache), the
 * online softmax in threadgroup memory (float), P as half, O += P V (matrix units), O
 * rescaled per row first. Blocks wholly above the threadgroup's last query are skipped. */
typedef struct {
    int32_t m, pos0, n_head, kv_dim;
    uint32_t q_row;   /* floats per token row of q */
    float scale;
} FaArgs;

kernel void eng_fa_qpack(device const float *q [[buffer(0)]], device half *qh [[buffer(1)]],
                         constant FaArgs &a [[buffer(2)]], uint3 gid [[thread_position_in_grid]]) {
    /* qh[g][t][j][d] = q[t][g G + j][d] * scale, G = n_head / (kv_dim / 256) */
    const int G = a.n_head / (a.kv_dim / 256), t = (int)gid.y, h = (int)gid.z;
    if (t >= a.m) return;
    const float4 v = ((device const float4 *)(q + (ulong)t * a.q_row + (ulong)h * 256))[gid.x];
    const int g = h / G, j = h % G;
    ((device half4 *)(qh + (((ulong)g * a.m + t) * G + j) * 256))[gid.x] = half4(v * a.scale);
}

#define FA_ARGS                                                                                \
    device const half *qh [[buffer(0)]], device const half *kc [[buffer(1)]],                    \
        device const half *vc [[buffer(2)]], device float *o [[buffer(3)]],                      \
        constant FaArgs &a [[buffer(4)]], uint2 tgp [[threadgroup_position_in_grid]],             \
        ushort tid [[thread_index_in_threadgroup]]

template <int TQ, int G, int KB, int NSG>
kernel void eng_fa_mm(FA_ARGS) {
    constexpr int D = 256, R = TQ * G, NT = 32 * NSG, TPR = NT / R, CPT = KB / TPR;
    static_assert(NT % R == 0 && KB % TPR == 0 && TPR <= 32, "thread layout");
    threadgroup float S[R * KB];
    threadgroup half P[R * KB];
    threadgroup float AL[R];
    const int g = (int)tgp.y, t0 = (int)tgp.x * TQ;
    const int nt = min(TQ, a.m - t0), nr = nt * G, n_keys = a.pos0 + a.m;
    using DT = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    DT Q((device half *)(qh + ((ulong)g * a.m + t0) * G * D), dextents<int32_t, 2>(D, nr), array<int, 2>({1, D}));
    DT K((device half *)(kc + g * D), dextents<int32_t, 2>(D, n_keys), array<int, 2>({1, a.kv_dim}));
    DT V((device half *)(vc + g * D), dextents<int32_t, 2>(D, n_keys), array<int, 2>({1, a.kv_dim}));
    using PT = tensor<threadgroup half, extents<int32_t, KB, R>, tensor_inline>;
    PT Pt((threadgroup half *)P, extents<int32_t, KB, R>());
    constexpr auto dS = matmul2d_descriptor(R, KB, D, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(R, D, KB, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroups<NSG>> opS;
    matmul2d<dO, execution_simdgroups<NSG>> opO;
    auto cS = opS.template get_destination_cooperative_tensor<DT, DT, float>();
    auto cO = opO.template get_destination_cooperative_tensor<PT, DT, float>();
    constexpr int CAPS = 2 * R * KB / NT, CAPO = 2 * R * D / NT; /* the layout may hold more than an even share */
    const uint16_t capS = cS.get_capacity(), capO = cO.get_capacity();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < CAPO; ++i)
        if (i < capO && cO.is_valid_element(i)) cO[i] = 0.0f;

    const int row = tid / TPR, part = tid % TPR;
    const int qpos = a.pos0 + t0 + row / G;
    const bool live = row < nr;
    float mrow = -INFINITY, lrow = 0.0f;
    const int last = a.pos0 + t0 + nt - 1;
    for (int kb = 0; kb <= last; kb += KB) {
        auto ks = K.slice(0, kb);
        opS.run(Q, ks, cS);
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < CAPS; ++i) {
            if (i >= capS || !cS.is_valid_element(i)) continue;
            const auto idx = cS.get_multidimensional_index(i);
            S[idx[1] * KB + idx[0]] = cS[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sv[CPT], mx = -INFINITY;
#pragma clang loop unroll(full)
        for (int c = 0; c < CPT; c++) {
            const int col = part * CPT + c;
            const float v = (live && kb + col <= qpos) ? S[row * KB + col] : -INFINITY;
            sv[c] = v;
            mx = max(mx, v);
        }
#pragma clang loop unroll(full)
        for (int w = 1; w < TPR; w <<= 1) mx = max(mx, simd_shuffle_xor(mx, (ushort)w));
        const float mnew = max(mrow, mx);
        const float alpha = mnew == -INFINITY ? 1.0f : exp(mrow - mnew);
        float sum = 0.0f;
#pragma clang loop unroll(full)
        for (int c = 0; c < CPT; c++) {
            const float p = mnew == -INFINITY ? 0.0f : exp(sv[c] - mnew);
            P[row * KB + part * CPT + c] = (half)p;
            sum += p;
        }
#pragma clang loop unroll(full)
        for (int w = 1; w < TPR; w <<= 1) sum += simd_shuffle_xor(sum, (ushort)w);
        lrow = lrow * alpha + sum;
        mrow = mnew;
        if (part == 0) AL[row] = alpha;
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < CAPO; ++i) {
            if (i >= capO || !cO.is_valid_element(i)) continue;
            cO[i] *= AL[cO.get_multidimensional_index(i)[1]];
        }
        auto vs = V.slice(0, kb);
        opO.run(Pt, vs, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (part == 0) AL[row] = lrow;
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < CAPO; ++i) {
        if (i >= capO || !cO.is_valid_element(i)) continue;
        const auto idx = cO.get_multidimensional_index(i);
        const int r = idx[1];
        if (r >= nr) continue;
        const int t = t0 + r / G, h = g * G + r % G;
        o[((ulong)t * a.n_head + h) * D + idx[0]] = cO[i] / AL[r];
    }
}

#define FA_INST(TQ, G, KB, NSG)                                                                \
    template [[host_name("eng_fa_mm_" #TQ "_" #G "_" #KB "_" #NSG)]] kernel void               \
    eng_fa_mm<TQ, G, KB, NSG>(FA_ARGS);

/* The same over a q8_0 KV cache (34-byte blocks: half d, 32 int8): each KB-key tile of K, then
 * of V, is dequantised (q d, as llama.cpp's dequantize_q8_0, to half) into one threadgroup
 * buffer, one 32-value block per thread per pass, and the matrix units read it there. */
#define FA_ARGS_Q8                                                                             \
    device const half *qh [[buffer(0)]], device const uchar *kc [[buffer(1)]],                   \
        device const uchar *vc [[buffer(2)]], device float *o [[buffer(3)]],                     \
        constant FaArgs &a [[buffer(4)]], uint2 tgp [[threadgroup_position_in_grid]],             \
        ushort tid [[thread_index_in_threadgroup]]

template <int TQ, int G, int KB, int NSG>
kernel void eng_fa_mm_q8(FA_ARGS_Q8) {
    constexpr int D = 256, R = TQ * G, NT = 32 * NSG, TPR = NT / R, CPT = KB / TPR, BPR = D / 32;
    static_assert(NT % R == 0 && KB % TPR == 0 && TPR <= 32 && (KB * BPR) % NT == 0, "thread layout");
    threadgroup half KV[KB * D];
    threadgroup float S[R * KB];
    threadgroup half P[R * KB];
    threadgroup float AL[R];
    const int g = (int)tgp.y, t0 = (int)tgp.x * TQ;
    const int nt = min(TQ, a.m - t0), nr = nt * G, n_keys = a.pos0 + a.m;
    const ulong krow = (ulong)(a.kv_dim / 32) * 34;
    using DT = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    DT Q((device half *)(qh + ((ulong)g * a.m + t0) * G * D), dextents<int32_t, 2>(D, nr), array<int, 2>({1, D}));
    using TT = tensor<threadgroup half, extents<int32_t, D, KB>, tensor_inline>;
    TT KVt((threadgroup half *)KV, extents<int32_t, D, KB>());
    using PT = tensor<threadgroup half, extents<int32_t, KB, R>, tensor_inline>;
    PT Pt((threadgroup half *)P, extents<int32_t, KB, R>());
    constexpr auto dS = matmul2d_descriptor(R, KB, D, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(R, D, KB, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroups<NSG>> opS;
    matmul2d<dO, execution_simdgroups<NSG>> opO;
    auto cS = opS.template get_destination_cooperative_tensor<DT, TT, float>();
    auto cO = opO.template get_destination_cooperative_tensor<PT, TT, float>();
    constexpr int CAPS = 2 * R * KB / NT, CAPO = 2 * R * D / NT;
    const uint16_t capS = cS.get_capacity(), capO = cO.get_capacity();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < CAPO; ++i)
        if (i < capO && cO.is_valid_element(i)) cO[i] = 0.0f;
    const int row = tid / TPR, part = tid % TPR;
    const int qpos = a.pos0 + t0 + row / G;
    const bool live = row < nr;
    float mrow = -INFINITY, lrow = 0.0f;
    const int last = a.pos0 + t0 + nt - 1;
    auto stage = [&](device const uchar *base, int kb) {
#pragma clang loop unroll(full)
        for (int j = tid; j < KB * BPR; j += NT) {
            const int key = j / BPR, blk = j % BPR;
            threadgroup half *dst = KV + key * D + blk * 32;
            if (kb + key >= n_keys) {
#pragma clang loop unroll(full)
                for (int i = 0; i < 32; i++) dst[i] = 0.0h;
                continue;
            }
            device const uchar *b = base + (ulong)(kb + key) * krow + (ulong)(g * BPR + blk) * 34;
            const float d = (float)*(device const half *)b;
            device const char *qs = (device const char *)(b + 2);
#pragma clang loop unroll(full)
            for (int i = 0; i < 32; i++) dst[i] = (half)((float)qs[i] * d);
        }
    };
    for (int kb = 0; kb <= last; kb += KB) {
        stage(kc, kb);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        opS.run(Q, KVt, cS);
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < CAPS; ++i) {
            if (i >= capS || !cS.is_valid_element(i)) continue;
            const auto idx = cS.get_multidimensional_index(i);
            S[idx[1] * KB + idx[0]] = cS[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        stage(vc, kb);
        float sv[CPT], mx = -INFINITY;
#pragma clang loop unroll(full)
        for (int c = 0; c < CPT; c++) {
            const int col = part * CPT + c;
            const float v = (live && kb + col <= qpos) ? S[row * KB + col] : -INFINITY;
            sv[c] = v;
            mx = max(mx, v);
        }
#pragma clang loop unroll(full)
        for (int w = 1; w < TPR; w <<= 1) mx = max(mx, simd_shuffle_xor(mx, (ushort)w));
        const float mnew = max(mrow, mx);
        const float alpha = mnew == -INFINITY ? 1.0f : exp(mrow - mnew);
        float sum = 0.0f;
#pragma clang loop unroll(full)
        for (int c = 0; c < CPT; c++) {
            const float p = mnew == -INFINITY ? 0.0f : exp(sv[c] - mnew);
            P[row * KB + part * CPT + c] = (half)p;
            sum += p;
        }
#pragma clang loop unroll(full)
        for (int w = 1; w < TPR; w <<= 1) sum += simd_shuffle_xor(sum, (ushort)w);
        lrow = lrow * alpha + sum;
        mrow = mnew;
        if (part == 0) AL[row] = alpha;
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < CAPO; ++i) {
            if (i >= capO || !cO.is_valid_element(i)) continue;
            cO[i] *= AL[cO.get_multidimensional_index(i)[1]];
        }
        opO.run(Pt, KVt, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (part == 0) AL[row] = lrow;
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < CAPO; ++i) {
        if (i >= capO || !cO.is_valid_element(i)) continue;
        const auto idx = cO.get_multidimensional_index(i);
        const int r = idx[1];
        if (r >= nr) continue;
        const int t = t0 + r / G, h = g * G + r % G;
        o[((ulong)t * a.n_head + h) * D + idx[0]] = cO[i] / AL[r];
    }
}

#define FA_INST_Q8(TQ, G, KB, NSG)                                                             \
    template [[host_name("eng_fa_mm_q8_" #TQ "_" #G "_" #KB "_" #NSG)]] kernel void            \
    eng_fa_mm_q8<TQ, G, KB, NSG>(FA_ARGS_Q8);
FA_INST(16, 4, 64, 8)
FA_INST_Q8(16, 4, 32, 8)
)MSL";

/* The model shapes the chunk encoder below implements; anything else stays on the per-token
 * path. */
static int wm_pf_supported(const wm_ctx *ctx) {
    const wm_config *c = &ctx->cfg;
    if (c->lin_layers > 0 && ctx->p_dn_head_m == nil) return 0;
    if (c->lin_conv > WM_DN_CONV_MAX) return 0;
    if (c->lin_layers > 0 && (c->lin_k_dim != WM_DN_DK || c->lin_v_dim != WM_DN_DK ||
                              ctx->p_dn_head_m.maxTotalThreadsPerThreadgroup < WM_DN_DK))
        return 0;
    const int d = c->n_embd;
    for (int l = 0; l < c->n_layer; l++) {
        const wm_block *b = &ctx->blocks[l];
        if (b->ffn_gate.in_f != d || b->ffn_up.in_f != d || b->ffn_down.in_f != c->n_ff)
            return 0;
        if (b->kind == WM_LINEAR_ATTN) {
            if (b->la_in_qkv.in_f != d || b->la_in_z.in_f != d) return 0;
        } else if (b->attn_q.in_f != d || b->attn_k.in_f != d || b->attn_v.in_f != d) {
            return 0;
        }
    }
    return 1;
}

static int wm_pf_alloc(wm_ctx *ctx, wm_sess *s) {
    if (s->pf_x) return 0;
    const wm_config *c = &ctx->cfg;
    const size_t M = WM_PF_CHUNK, d = (size_t)c->n_embd, W = wm_max_act_width(c);
    const size_t attn_dim = (size_t)c->n_head * (size_t)c->head_dim;
    const size_t kv_dim = (size_t)c->n_head_kv * (size_t)c->head_dim;
    const size_t n_ff = (size_t)c->n_ff;
    const size_t n_v = (size_t)(c->lin_n_v_heads > 0 ? c->lin_n_v_heads : 1);
    const size_t key_dim = (size_t)c->lin_n_k_heads * (size_t)c->lin_k_dim;
    const size_t value_dim = n_v * (size_t)c->lin_v_dim;
    size_t conv_dim = 2 * key_dim + value_dim;
    if (conv_dim < 1) conv_dim = 1;
    const MTLResourceOptions opt = MTLResourceStorageModeShared;
#define WM_PF_BUF(field, floats)                                              \
    do {                                                                      \
        s->field = [ctx->device newBufferWithLength:(floats) * 4 options:opt]; \
        if (!s->field) return 1;                                              \
    } while (0)
    WM_PF_BUF(pf_x, M * d);
    WM_PF_BUF(pf_h, M * d);
    WM_PF_BUF(pf_sc, 3 * M * W);
    WM_PF_BUF(pf_qkv, M * 2 * attn_dim);
    WM_PF_BUF(pf_q, M * attn_dim);
    WM_PF_BUF(pf_k, M * kv_dim);
    WM_PF_BUF(pf_v, M * kv_dim);
    WM_PF_BUF(pf_gate, M * (n_ff > attn_dim ? n_ff : attn_dim));
    WM_PF_BUF(pf_up, M * n_ff);
    WM_PF_BUF(pf_ctxv, M * attn_dim);
    WM_PF_BUF(pf_part, WM_PF_PART_ROWS * (size_t)c->n_head * WM_ATTN_SPLIT_MAX * (size_t)c->head_dim);
    WM_PF_BUF(pf_ml, WM_PF_PART_ROWS * (size_t)c->n_head * WM_ATTN_SPLIT_MAX * 2);
    WM_PF_BUF(pf_mixed, M * conv_dim);
    WM_PF_BUF(pf_cv, M * conv_dim);
    WM_PF_BUF(pf_g, M * n_v);
    WM_PF_BUF(pf_beta, M * n_v);
    WM_PF_BUF(pf_z, M * value_dim);
    WM_PF_BUF(pf_core, M * value_dim);
    if (c->has_mtp) {
        WM_PF_BUF(pf_hn, M * d);
        WM_PF_BUF(pf_cat, M * 2 * d);
        WM_PF_BUF(pf_logits, (size_t)WM_VERIFY_MAX * (size_t)c->n_vocab);
        WM_PF_BUF(mtp_hn, d);
        WM_PF_BUF(draft, (size_t)c->plane_lin.out_f);
    }
#undef WM_PF_BUF
    return 0;
}

/* Byte offset of token t in slot `slot` of pf_sc. */
static inline NSUInteger wm_pf_sc(const wm_ctx *ctx, int slot, int t) {
    return ((NSUInteger)slot * WM_PF_CHUNK + (NSUInteger)t) * wm_sc_slot(ctx);
}

/* m tokens through one linear: X is wm_pf_src(slot) of the rows xr, xrs bytes
 * apart (m rows of in_f activations), Y is m rows of out_f outputs `ys` bytes
 * apart. */
static void wm_pf_linear(wm_ctx *ctx, wm_sess *s, id<MTLComputeCommandEncoder> enc,
                         const wm_lin *lin, int slot, id<MTLBuffer> xr, NSUInteger xrs,
                         id<MTLBuffer> y, NSUInteger y0, NSUInteger ys, int accumulate,
                         int m) {
    /* every token's code is in pf_sc slot 0: one weight pass */
    (void)slot, (void)xr, (void)xrs;
    ctx->tg_gemm_fast = !s->pf_exact;
    ctx->tg_mm_on = 1;
    wm_tg_gemm(ctx, enc, lin, s->pf_sc, wm_pf_sc(ctx, 0, 0), wm_sc_slot(ctx), y, y0, ys / 4,
               m, accumulate, 0);
    ctx->tg_gemm_fast = ctx->tg_mm_on = 0;
}

/* The norm of each of the chunk's m tokens (x and h rows from the pf buffers), and its code
 * into pf_sc slot 0 of that token. */
static void wm_pf_rms_stage(wm_ctx *ctx, wm_sess *s, id<MTLComputeCommandEncoder> enc,
                            uint64_t norm_off, int m) {
    const NSUInteger drow = (NSUInteger)ctx->cfg.n_embd * 4;
    wm_tg_rms_rows(ctx, enc, s->pf_x, drow, norm_off, s->pf_h, drow, s->pf_sc,
                   wm_pf_sc(ctx, 0, 0), wm_sc_slot(ctx), m, -1);
}

/* The FFN half of a layer, from its norm to ffn_down's accumulate into pf_x. */
static void wm_pf_ffn(wm_ctx *ctx, wm_sess *s, id<MTLComputeCommandEncoder> enc,
                      const wm_block *b, int m, void (^barrier)(void)) {
    const wm_config *c = &ctx->cfg;
    const NSUInteger ffrow = (NSUInteger)c->n_ff * 4;
    const NSUInteger drow = (NSUInteger)c->n_embd * 4;
    wm_pf_rms_stage(ctx, s, enc, b->ffn_norm_off, m);
    barrier();
    wm_pf_linear(ctx, s, enc, &b->ffn_gate, 0, s->pf_h, drow, s->pf_gate, 0, ffrow, 0, m);
    wm_pf_linear(ctx, s, enc, &b->ffn_up, 1, s->pf_h, drow, s->pf_up, 0, ffrow, 0, m);
    barrier();
    const int n = c->n_ff;
    wm_tg_write_rows(ctx, enc, ctx->p_silu_q8, s->pf_gate, ffrow, s->pf_up, ffrow, n,
                     s->pf_sc, wm_pf_sc(ctx, 0, 0), wm_sc_slot(ctx), m);
    barrier();
    wm_pf_linear(ctx, s, enc, &b->ffn_down, 0, s->pf_gate, ffrow, s->pf_x, 0, drow, 1, m);
    barrier();
}

/* One pass of eng_pf_conv_snap: the conv history each of the chunk's m tokens
 * enters with, into its ring slot, from hist (from_hist) or from mixed. Only
 * the first w - 1 tokens have hist rows. */
static void wm_pf_conv_snap(wm_ctx *ctx, wm_sess *s, id<MTLComputeCommandEncoder> enc,
                            NSUInteger conv_off, uint rstride, int conv_dim, int w,
                            int pos0, int m, int from_hist) {
    const int nt = from_hist && m > w - 1 ? w - 1 : m;
    [enc setComputePipelineState:ctx->p_pf_conv_snap];
    wm_bind(ctx, enc, s->dn_conv, conv_off, 0);
    wm_bind(ctx, enc, s->pf_mixed, 0, 1);
    wm_bind(ctx, enc, s->pf_ring_conv, conv_off, 2);
    [enc setBytes:&conv_dim length:4 atIndex:3];
    [enc setBytes:&w length:4 atIndex:4];
    [enc setBytes:&pos0 length:4 atIndex:5];
    [enc setBytes:&s->pf_snap_cap length:4 atIndex:6];
    [enc setBytes:&rstride length:4 atIndex:7];
    [enc setBytes:&from_hist length:4 atIndex:8];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)conv_dim, (NSUInteger)(w - 1), (NSUInteger)nt)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

/* wm_dn_block over the chunk. */
/* wm_pf_dn's recurrence on a batched chunk: eng_pf_dn_rec, then
 * eng_pf_dn_gnorm, in place of eng_dn_head_m. */
static void wm_pf_dn_rec(wm_ctx *ctx, wm_sess *s, id<MTLComputeCommandEncoder> enc,
                         const wm_block *b, NSUInteger state_off, int m,
                         void (^barrier)(void)) {
    const wm_config *c = &ctx->cfg;
    const int n_v = c->lin_n_v_heads, rep = n_v / c->lin_n_k_heads;
    const int key_dim = c->lin_n_k_heads * c->lin_k_dim;
    const int conv_dim = 2 * key_dim + n_v * c->lin_v_dim;
    const float qscale = 1.0f / sqrtf((float)c->lin_k_dim);
    [enc setComputePipelineState:ctx->p_pf_dn_rec];
    wm_bind(ctx, enc, s->dn_state, state_off, 0);
    wm_bind(ctx, enc, s->pf_cv, 0, 1);
    wm_bind(ctx, enc, s->pf_g, 0, 2);
    wm_bind(ctx, enc, s->pf_beta, 0, 3);
    wm_bind(ctx, enc, s->pf_core, 0, 4);
    [enc setBytes:&rep length:4 atIndex:5];
    [enc setBytes:&n_v length:4 atIndex:6];
    [enc setBytes:&key_dim length:4 atIndex:7];
    [enc setBytes:&qscale length:4 atIndex:8];
    [enc setBytes:&m length:4 atIndex:9];
    [enc setBytes:&conv_dim length:4 atIndex:10];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n_v * WM_DN_DK * WM_PF_DN_P, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    barrier();
    [enc setComputePipelineState:ctx->p_pf_dn_gnorm];
    wm_bind(ctx, enc, s->pf_core, 0, 0);
    wm_bind(ctx, enc, s->pf_z, 0, 1);
    wm_bind(ctx, enc, ctx->weights, b->la_norm_off, 2);
    [enc setBytes:&c->rms_eps length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_v, (NSUInteger)m, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

static void wm_pf_dn(wm_ctx *ctx, wm_sess *s, id<MTLComputeCommandEncoder> enc,
                     const wm_block *b, int slot, int pos0, int m,
                     void (^barrier)(void)) {
    const wm_config *c = &ctx->cfg;
    const int n_k = c->lin_n_k_heads, n_v = c->lin_n_v_heads;
    const int dk = c->lin_k_dim, dv = c->lin_v_dim, w = c->lin_conv;
    const int key_dim = n_k * dk, value_dim = n_v * dv;
    const int conv_dim = 2 * key_dim + value_dim;
    const int rep = n_v / n_k;
    const float qscale = 1.0f / sqrtf((float)dk);
    const NSUInteger state_off = (NSUInteger)slot * (NSUInteger)n_v * (NSUInteger)dk *
                                 (NSUInteger)dv * 4;
    const NSUInteger conv_off = (NSUInteger)slot * (NSUInteger)(w - 1) *
                                (NSUInteger)conv_dim * 4;
    const NSUInteger drow = (NSUInteger)c->n_embd * 4;
    const NSUInteger crow = (NSUInteger)conv_dim * 4, vrow = (NSUInteger)value_dim * 4;
    const NSUInteger grow = (NSUInteger)n_v * 4;
    /* Exact tail: ring slot strides, in floats, and this layer's place in one. */
    const uint rs_state = (uint)c->lin_layers * (uint)n_v * (uint)dk * (uint)dv;
    const uint rs_conv = (uint)c->lin_layers * (uint)(w - 1) * (uint)conv_dim;
    /* The conv history rows the chunk's first tokens enter with, gathered
     * before eng_dn_conv_silu_m overwrites them (two barriers from here). */
    if (s->pf_exact && w > 1) wm_pf_conv_snap(ctx, s, enc, conv_off, rs_conv, conv_dim, w,
                                            pos0, m, 1);

    wm_pf_rms_stage(ctx, s, enc, b->attn_norm_off, m);
    barrier();
    wm_pf_linear(ctx, s, enc, &b->la_in_qkv, 0, s->pf_h, drow, s->pf_mixed, 0, crow, 0, m);
    /* wm_dn_block's gate projections, pipeline and width chosen the same way. */
    const int f32_vec = (((b->la_in_a_off | b->la_in_b_off) & 15ull) == 0ull) &&
                        (c->n_embd % 4) == 0;
    NSUInteger tgw = 32;
    if (f32_vec) {
        const NSUInteger cap = ctx->p_f32_gemv_w.maxTotalThreadsPerThreadgroup;
        tgw = WM_F32_THREADS;
        if (tgw > cap) tgw = (cap / 32) * 32;
        if (tgw < 32) tgw = 32;
    }
    for (int which = 0; which < 2; which++) {
        id<MTLComputePipelineState> gp = wm_gate_bind(ctx, enc, b, slot, which, f32_vec);
        if (f32_vec) { /* the chunk's rows in one dispatch: (row, token) */
            [enc setComputePipelineState:gp == ctx->p_bf16_gemv_w ? ctx->p_bf16_gemv_w_m
                                                                   : ctx->p_f32_gemv_w_m];
            wm_bind(ctx, enc, s->pf_h, 0, 0);
            wm_bind(ctx, enc, which == 0 ? s->pf_g : s->pf_beta, 0, 2);
            [enc setBytes:&c->n_embd length:4 atIndex:3];
            [enc setBytes:&n_v length:4 atIndex:4];
            const uint32_t xrs = (uint32_t)(drow / 16), yrs = (uint32_t)n_v;
            [enc setBytes:&xrs length:4 atIndex:5];
            [enc setBytes:&yrs length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_v, (NSUInteger)m, 1)
                threadsPerThreadgroup:MTLSizeMake(tgw, 1, 1)];
            continue;
        }
        [enc setComputePipelineState:gp];
        [enc setBytes:&c->n_embd length:4 atIndex:3];
        [enc setBytes:&n_v length:4 atIndex:4];
        for (int t = 0; t < m; t++) {
            wm_bind(ctx, enc, s->pf_h, (NSUInteger)t * drow, 0);
            wm_bind(ctx, enc, which == 0 ? s->pf_g : s->pf_beta, (NSUInteger)t * grow, 2);
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_v, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tgw, 1, 1)];
        }
    }
    wm_pf_linear(ctx, s, enc, &b->la_in_z, 1, s->pf_h, drow, s->pf_z, 0, vrow, 0, m);
    barrier();

    [enc setComputePipelineState:ctx->p_dn_conv_m];
    wm_bind(ctx, enc, s->pf_mixed, 0, 0);
    wm_bind(ctx, enc, s->dn_conv, conv_off, 1);
    wm_bind(ctx, enc, ctx->weights, b->la_conv_off, 2);
    wm_bind(ctx, enc, s->pf_cv, 0, 3);
    [enc setBytes:&conv_dim length:4 atIndex:4];
    [enc setBytes:&w length:4 atIndex:5];
    [enc setBytes:&m length:4 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)conv_dim + 255) / 256, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    /* ... and the rest, from mixed, which the conv kernel only reads. */
    if (s->pf_exact && w > 1) wm_pf_conv_snap(ctx, s, enc, conv_off, rs_conv, conv_dim, w,
                                            pos0, m, 0);

    [enc setComputePipelineState:ctx->p_dn_gates_m];
    wm_bind(ctx, enc, ctx->weights, b->la_A_log_off, 2);
    wm_bind(ctx, enc, ctx->weights, b->la_dt_bias_off, 3);
    [enc setBytes:&n_v length:4 atIndex:4];
    wm_bind(ctx, enc, s->pf_g, 0, 0);
    wm_bind(ctx, enc, s->pf_beta, 0, 1);
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_v + 255) / 256, (NSUInteger)m, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    (void)grow;
    barrier();

    if (!s->pf_exact && ctx->p_pf_dn_rec != nil && ctx->p_pf_dn_gnorm != nil &&
        (key_dim & 3) == 0 && (conv_dim & 3) == 0) {
        wm_pf_dn_rec(ctx, s, enc, b, state_off, m, barrier);
    } else {
        [enc setComputePipelineState:s->pf_exact ? ctx->p_dn_head_ms : ctx->p_dn_head_m];
        wm_bind(ctx, enc, s->dn_state, state_off, 0);
        wm_bind(ctx, enc, s->pf_cv, 0, 1);
        wm_bind(ctx, enc, s->dn_q, 0, 2);
        wm_bind(ctx, enc, s->dn_k, 0, 3);
        wm_bind(ctx, enc, s->pf_g, 0, 4);
        wm_bind(ctx, enc, s->pf_beta, 0, 5);
        wm_bind(ctx, enc, s->pf_core, 0, 6);
        wm_bind(ctx, enc, s->pf_z, 0, 7);
        wm_bind(ctx, enc, ctx->weights, b->la_norm_off, 8);
        [enc setBytes:&rep length:4 atIndex:9];
        [enc setBytes:&dk length:4 atIndex:10];
        [enc setBytes:&dv length:4 atIndex:11];
        [enc setBytes:&key_dim length:4 atIndex:12];
        [enc setBytes:&qscale length:4 atIndex:13];
        [enc setBytes:&c->rms_eps length:4 atIndex:14];
        [enc setBytes:&m length:4 atIndex:15];
        [enc setBytes:&conv_dim length:4 atIndex:16];
        if (s->pf_exact) {
            wm_bind(ctx, enc, s->pf_ring_state, state_off, 17);
            [enc setBytes:&pos0 length:4 atIndex:18];
            [enc setBytes:&s->pf_snap_cap length:4 atIndex:19];
            [enc setBytes:&rs_state length:4 atIndex:20];
        }
        /* Exactly one thread per column -- wm_pf_supported checked the pipeline
         * can launch dv of them. */
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_v, 1, 1)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)dv, 1, 1)];
    }
    barrier();
    wm_tg_write_rows(ctx, enc, ctx->p_q8_cvt, s->pf_core, vrow, nil, 0, value_dim,
                     s->pf_sc, wm_pf_sc(ctx, 0, 0), wm_sc_slot(ctx), m);

    barrier();
    wm_pf_linear(ctx, s, enc, &b->la_out, 0, s->pf_core, vrow, s->pf_x, 0, drow, 1, m);
}

/* Prefill attention for the bulk of a prompt (ternary-grouped): llama.cpp's flash
 * attention (whittle_tg_fa.metal) over the chunk's m queries against the n_kv keys before
 * and in it, rounded up to its 64-key blocks (the extra keys masked off; the cache rows
 * there are finite). Not bit-identical to stepping, so never on the exact tail. Returns 0
 * without encoding anything when it cannot run here; the caller attends per query. */
static int wm_tg_fa(wm_ctx *ctx, wm_sess *s, id<MTLComputeCommandEncoder> enc, NSUInteger kv_off,
                    int pos0, int m, void (^barrier)(void)) {
    const wm_config *c = &ctx->cfg;
    const int n_kv = (pos0 + m + 63) / 64 * 64, rows = (m + 7) / 8 * 8;
    if (ctx->p_fa_mm && pos0 + m <= s->max_ctx) {
        /* eng_fa_mm: the queries to half (x 1/sqrt(D), a power of two for D = 256, so exact
         * bar underflow), grouped by KV head; then one threadgroup per 16 tokens x KV head. */
        const int D = c->head_dim, kv_dim = c->n_head_kv * D;
        if (!s->fa_qh) {
            s->fa_qh = [ctx->device newBufferWithLength:(NSUInteger)WM_PF_CHUNK * (NSUInteger)c->n_head *
                                                        (NSUInteger)D * 2
                                                options:MTLResourceStorageModePrivate];
            if (!s->fa_qh) goto simdgroup;
        }
        const struct { int32_t m, pos0, n_head, kv_dim; uint32_t q_row; float scale; } fa = {
            m, pos0, c->n_head, kv_dim, (uint32_t)(c->n_head * D), 1.0f / sqrtf((float)D)};
        [enc setComputePipelineState:ctx->p_fa_qpack];
        wm_bind(ctx, enc, s->pf_q, 0, 0);
        wm_bind(ctx, enc, s->fa_qh, 0, 1);
        [enc setBytes:&fa length:sizeof fa atIndex:2];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)D / 4, (NSUInteger)m, (NSUInteger)c->n_head)
            threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        barrier();
        [enc setComputePipelineState:ctx->p_fa_mm];
        wm_bind(ctx, enc, s->fa_qh, 0, 0);
        wm_bind(ctx, enc, s->kc, kv_off, 1);
        wm_bind(ctx, enc, s->vc, kv_off, 2);
        wm_bind(ctx, enc, s->pf_ctxv, 0, 3);
        [enc setBytes:&fa length:sizeof fa atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(m + 15) / 16, (NSUInteger)c->n_head_kv, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return 1;
    }
simdgroup:
    if (ctx->p_tg_fa == nil || n_kv > s->max_ctx) return 0;
    if (!s->fa_mask) {
        s->fa_mask = [ctx->device newBufferWithLength:(NSUInteger)WM_PF_CHUNK * (NSUInteger)s->max_ctx * 2
                                              options:MTLResourceStorageModeShared];
        s->fa_blk = [ctx->device newBufferWithLength:(NSUInteger)(WM_PF_CHUNK / 8) *
                                                     (NSUInteger)(s->max_ctx / 64 + 1)
                                             options:MTLResourceStorageModeShared];
        if (!s->fa_mask || !s->fa_blk) return 0;
    }
    const int32_t ma[4] = {m, pos0, n_kv, rows};
    [enc setComputePipelineState:ctx->p_tg_fa_mask];
    wm_bind(ctx, enc, s->fa_mask, 0, 0);
    [enc setBytes:ma length:sizeof ma atIndex:1];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n_kv, (NSUInteger)rows, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    barrier();
    const uint64_t nb31 = (uint64_t)n_kv * 2;
    const struct { int32_t ne01, ne30, ne31, ne32, ne33; uint64_t nb31, nb32, nb33; } ba = {
        m, n_kv, rows, 1, 1, nb31, nb31 * (uint64_t)rows, nb31 * (uint64_t)rows};
    [enc setComputePipelineState:ctx->p_tg_fa_blk];
    [enc setBytes:&ba length:sizeof ba atIndex:0];
    wm_bind(ctx, enc, s->fa_mask, 0, 1);
    wm_bind(ctx, enc, s->fa_blk, 0, 2);
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_kv / 64, (NSUInteger)rows / 8, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    barrier();
    const int D = c->head_dim, kv_dim = c->n_head_kv * D;
    const uint64_t qrow = (uint64_t)c->n_head * (uint64_t)D * 4, krow = wm_kv_row_bytes(ctx, kv_dim);
    const uint64_t khead = ctx->kv_q8 ? (uint64_t)(D / 32) * 34 : (uint64_t)D * 2;
    const struct {
        int32_t ne01, ne02, ne03; uint64_t nb01, nb02, nb03;
        int32_t ne11, ne_12_2, ne_12_3, ns10; uint64_t nb11, nb12, nb13;
        int32_t ns20; uint64_t nb21, nb22, nb23;
        int32_t ne31, ne32, ne33; uint64_t nb31, nb32, nb33;
        int32_t ne1, ne2, ne3; float scale, max_bias, m0, m1; int32_t n_head_log2;
        float logit_softcap;
    } a = {m, c->n_head, 1, qrow, (uint64_t)D * 4, qrow * (uint64_t)m,
           n_kv, c->n_head_kv, 1, kv_dim, krow, khead, krow * (uint64_t)n_kv,
           kv_dim, krow, khead, krow * (uint64_t)n_kv,
           rows, 1, 1, nb31, nb31 * (uint64_t)rows, nb31 * (uint64_t)rows,
           c->n_head, m, 1, 1.0f / sqrtf((float)D), 0.0f, 1.0f, 1.0f, c->n_head, 0.0f};
    [enc setComputePipelineState:ctx->p_tg_fa];
    [enc setBytes:&a length:sizeof a atIndex:0];
    wm_bind(ctx, enc, s->pf_q, 0, 1);
    wm_bind(ctx, enc, s->kc, kv_off, 2);
    wm_bind(ctx, enc, s->vc, kv_off, 3);
    wm_bind(ctx, enc, s->fa_mask, 0, 4);
    wm_bind(ctx, enc, s->pf_q, 0, 5); /* sinks: unused */
    wm_bind(ctx, enc, s->pf_q, 0, 6); /* pad: unused */
    wm_bind(ctx, enc, s->fa_blk, 0, 7);
    wm_bind(ctx, enc, s->pf_ctxv, 0, 8);
    /* llama.cpp's FATTN_SMEM (in halves): Q, O and S rows for the 8 queries, plus, for a
     * quantised K/V, each simdgroup's 16 x 32 dequant scratch (nsg = 4). */
    [enc setThreadgroupMemoryLength:(NSUInteger)((8 * (D + 2 * D + 4 * 64) +
                                                  (ctx->kv_q8 ? 16 * 32 * 4 : 0)) * 2)
                            atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(m + 7) / 8, (NSUInteger)c->n_head, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    return 1;
}

/* The full-attention half of a layer over the chunk (wm_step_qwen's branch). */
/* window > 0: each query attends over the last `window` positions only (the MTP
 * head's), by starting its KV rows that far back. */
static void wm_pf_attn(wm_ctx *ctx, wm_sess *s, id<MTLComputeCommandEncoder> enc,
                       const wm_block *b, int layer, int pos0, int m, int window,
                       void (^barrier)(void)) {
    const wm_config *c = &ctx->cfg;
    const int head_dim = c->head_dim, n_kv = c->n_head_kv;
    const int kv_dim = n_kv * head_dim, attn_dim = c->n_head * head_dim;
    const int n_rep = c->n_head / n_kv;
    const float scale = 1.0f / sqrtf((float)head_dim);
    const NSUInteger kv_off = wm_kv_slot(ctx, layer) * (NSUInteger)s->max_ctx *
                              wm_kv_row_bytes(ctx, kv_dim);
    const NSUInteger drow = (NSUInteger)c->n_embd * 4, arow = (NSUInteger)attn_dim * 4;
    const NSUInteger kvrow = (NSUInteger)kv_dim * 4;
    const NSUInteger part_row = (NSUInteger)c->n_head * WM_ATTN_SPLIT_MAX *
                                (NSUInteger)head_dim * 4;
    const NSUInteger ml_row = (NSUInteger)c->n_head * WM_ATTN_SPLIT_MAX * 8;

    wm_pf_rms_stage(ctx, s, enc, b->attn_norm_off, m);
    barrier();
    if (s->pf_kv_only) {
        /* no query: these rows only store their K and V */
    } else if (c->attn_output_gate)
        wm_pf_linear(ctx, s, enc, &b->attn_q, 0, s->pf_h, drow, s->pf_qkv, 0, 2 * arow, 0, m);
    else
        wm_pf_linear(ctx, s, enc, &b->attn_q, 0, s->pf_h, drow, s->pf_q, 0, arow, 0, m);
    wm_pf_linear(ctx, s, enc, &b->attn_k, 1, s->pf_h, drow, s->pf_k, 0, kvrow, 0, m);
    wm_pf_linear(ctx, s, enc, &b->attn_v, 2, s->pf_h, drow, s->pf_v, 0, kvrow, 0, m);
    barrier();

    if (c->attn_output_gate) {
        [enc setComputePipelineState:ctx->p_split_qgate_m];
        [enc setBytes:&c->n_head length:4 atIndex:3];
        [enc setBytes:&head_dim length:4 atIndex:4];
        wm_bind(ctx, enc, s->pf_qkv, 0, 0);
        wm_bind(ctx, enc, s->pf_q, 0, 1);
        wm_bind(ctx, enc, s->pf_gate, 0, 2);
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)attn_dim + 255) / 256, (NSUInteger)m, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    [enc setComputePipelineState:ctx->p_qknorm_rope_kv_m];
    wm_bind(ctx, enc, s->kc, kv_off, 3);
    wm_bind(ctx, enc, s->vc, kv_off, 4);
    wm_bind(ctx, enc, ctx->weights, b->attn_q_norm_off, 5);
    wm_bind(ctx, enc, ctx->weights, b->attn_k_norm_off, 6);
    [enc setBytes:&c->n_head length:4 atIndex:8];
    [enc setBytes:&n_kv length:4 atIndex:9];
    [enc setBytes:&head_dim length:4 atIndex:10];
    [enc setBytes:&c->rms_eps length:4 atIndex:11];
    [enc setBytes:&c->rope_theta length:4 atIndex:12];
    [enc setBytes:&c->rotary_dim length:4 atIndex:13];
    [enc setBytes:&kv_dim length:4 atIndex:14];
    wm_bind_rope(ctx, s, enc);
    {
        const uint32_t q_rs = (uint32_t)(arow / 4), kv_rs = (uint32_t)(kvrow / 4);
        wm_bind(ctx, enc, s->pf_q, 0, 0);
        wm_bind(ctx, enc, s->pf_k, 0, 1);
        wm_bind(ctx, enc, s->pf_v, 0, 2);
        [enc setBytes:&pos0 length:4 atIndex:7];
        [enc setBytes:&q_rs length:4 atIndex:15];
        [enc setBytes:&kv_rs length:4 atIndex:16];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(c->n_head + n_kv), (NSUInteger)m, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    /* Every query below reads KV rows the whole chunk wrote. */
    barrier();

    if (s->pf_kv_only) return;
    if (!s->pf_exact && window == 0 &&
        wm_tg_fa(ctx, s, enc, kv_off, pos0, m, barrier))
        goto attended;
    /* wm_step_qwen's split decision, per token at its own length, with its own
     * slice of the partials so the m queries can run side by side. */
    const int grouped = (n_rep == WM_ATTN_GROUP && c->n_head % n_rep == 0);
    const int grid_heads = grouped ? c->n_head / n_rep : c->n_head;
    const int min_tiles = grouped ? WM_ATTN_SPLIT_MIN_TILES_G : WM_ATTN_SPLIT_MIN_TILES;
    int nsplit_t[WM_PF_CHUNK];
    int any_split = 0;
    int kv0_t[WM_PF_CHUNK]; /* first KV row each query reads */
    for (int t = 0; t < m; t++) {
        kv0_t[t] = window > 0 && pos0 + t + 1 > window ? pos0 + t + 1 - window : 0;
        const int len = pos0 + t + 1 - kv0_t[t];
        const int n_tiles = (len + WM_ATTN_TILE - 1) / WM_ATTN_TILE;
        int nsplit = (WM_ATTN_SPLIT_TGS + grid_heads - 1) / grid_heads;
        const int split_cap = n_tiles / min_tiles;
        if (nsplit > split_cap) nsplit = split_cap;
        if (nsplit > WM_ATTN_SPLIT_MAX) nsplit = WM_ATTN_SPLIT_MAX;
        if (n_tiles < WM_ATTN_SPLIT_MIN_TOTAL_TILES) nsplit = 1;
        if (nsplit < 1) nsplit = 1;
        nsplit_t[t] = nsplit;
        any_split |= nsplit > 1;
    }
    /* Unsplit tokens need no merge, so they run first, beside the split groups below. */
    [enc setComputePipelineState:ctx->p_attn_gqa];
    wm_bind(ctx, enc, s->kc, kv_off, 1);
    wm_bind(ctx, enc, s->vc, kv_off, 2);
    [enc setBytes:&head_dim length:4 atIndex:5];
    [enc setBytes:&kv_dim length:4 atIndex:6];
    [enc setBytes:&scale length:4 atIndex:7];
    [enc setBytes:&n_rep length:4 atIndex:8];
    for (int t = 0; t < m; t++) {
        if (nsplit_t[t] > 1) continue;
        const int len = pos0 + t + 1 - kv0_t[t];
        const NSUInteger kv_t = kv_off + (NSUInteger)kv0_t[t] * wm_kv_row_bytes(ctx, kv_dim);
        wm_bind(ctx, enc, s->kc, kv_t, 1);
        wm_bind(ctx, enc, s->vc, kv_t, 2);
        wm_bind(ctx, enc, s->pf_q, (NSUInteger)t * arow, 0);
        wm_bind(ctx, enc, s->pf_ctxv, (NSUInteger)t * arow, 3);
        [enc setBytes:&len length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)c->n_head, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    /* Split tokens, WM_PF_PART_ROWS at a time: each group's split pass fills the partials,
     * its merge reads them, and the next group reuses them. Each token's kernels and order
     * are the same as in one pass, so the result is too; the partials stay 32 rows deep
     * (16 MB on the 9B) instead of a chunk's 512. */
    if (any_split) {
        id<MTLComputePipelineState> psplit =
            grouped ? ctx->p_attn_gqa_split_g : ctx->p_attn_gqa_split;
        NSUInteger tgw = psplit.maxTotalThreadsPerThreadgroup;
        if (tgw > WM_ATTN_SPLIT_THREADS) tgw = WM_ATTN_SPLIT_THREADS;
        tgw = (tgw / 32) * 32;
        if (tgw < 32) tgw = 32;
        NSUInteger mw = (NSUInteger)head_dim;
        const NSUInteger mcap = ctx->p_attn_merge.maxTotalThreadsPerThreadgroup;
        if (mw > mcap) mw = mcap;
        if (mw < 1) mw = 1;
        int first = 1;
        for (int g0 = 0; g0 < m; g0 += WM_PF_PART_ROWS) {
            const int g1 = g0 + WM_PF_PART_ROWS < m ? g0 + WM_PF_PART_ROWS : m;
            int n_split = 0;
            for (int t = g0; t < g1; t++) n_split += nsplit_t[t] > 1;
            if (n_split == 0) continue;
            if (!first) barrier(); /* the last group's merge has read the partials */
            first = 0;
            [enc setComputePipelineState:psplit];
            [enc setBytes:&head_dim length:4 atIndex:6];
            [enc setBytes:&kv_dim length:4 atIndex:7];
            [enc setBytes:&scale length:4 atIndex:8];
            for (int t = g0; t < g1; t++) {
                if (nsplit_t[t] <= 1) continue;
                const int len = pos0 + t + 1 - kv0_t[t];
                const NSUInteger kv_t = kv_off + (NSUInteger)kv0_t[t] * wm_kv_row_bytes(ctx, kv_dim);
                wm_bind(ctx, enc, s->kc, kv_t, 1);
                wm_bind(ctx, enc, s->vc, kv_t, 2);
                wm_bind(ctx, enc, s->pf_q, (NSUInteger)t * arow, 0);
                wm_bind(ctx, enc, s->pf_part, (NSUInteger)(t - g0) * part_row, 3);
                wm_bind(ctx, enc, s->pf_ml, (NSUInteger)(t - g0) * ml_row, 4);
                [enc setBytes:&len length:4 atIndex:5];
                if (grouped) {
                    [enc setBytes:&nsplit_t[t] length:4 atIndex:9];
                } else {
                    [enc setBytes:&n_rep length:4 atIndex:9];
                    [enc setBytes:&nsplit_t[t] length:4 atIndex:10];
                    [enc setBytes:&c->n_head length:4 atIndex:11];
                }
                [enc dispatchThreadgroups:MTLSizeMake(
                                              (NSUInteger)grid_heads * (NSUInteger)nsplit_t[t], 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(tgw, 1, 1)];
            }
            barrier();
            [enc setComputePipelineState:ctx->p_attn_merge];
            [enc setBytes:&head_dim length:4 atIndex:3];
            for (int t = g0; t < g1; t++) {
                if (nsplit_t[t] <= 1) continue;
                wm_bind(ctx, enc, s->pf_part, (NSUInteger)(t - g0) * part_row, 0);
                wm_bind(ctx, enc, s->pf_ml, (NSUInteger)(t - g0) * ml_row, 1);
                wm_bind(ctx, enc, s->pf_ctxv, (NSUInteger)t * arow, 2);
                [enc setBytes:&nsplit_t[t] length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)c->n_head, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(mw, 1, 1)];
            }
        }
    }
attended:
    barrier();

    wm_tg_write_rows(ctx, enc, ctx->p_gate_mul_q8, s->pf_ctxv, arow, s->pf_gate, arow,
                     attn_dim, s->pf_sc, wm_pf_sc(ctx, 0, 0), wm_sc_slot(ctx), m);
    barrier();
    barrier();
    wm_pf_linear(ctx, s, enc, &b->attn_output, 0, s->pf_ctxv, arow, s->pf_x, 0, drow, 1, m);
}

/* One chunk of m <= WM_PF_M tokens at positions pos0.., committed and NOT
 * waited on: the queue is in-order, so the next chunk (or the caller's next
 * step) sees its writes. want_logits adds the last token's lm_head into
 * s->logits, as wm_step_qwen encodes it. */
static void wm_mtp_rows(wm_ctx *ctx, wm_sess *s, id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> h, NSUInteger h_off, NSUInteger h_stride,
                        const int32_t *next, int m, int pos0, int want_draft,
                        void (^barrier)(void));

/* next_tok: the token after the chunk, or -1 when the call does not hold it; under
 * mtp_follow the head runs over every row whose next token is known. */
static id<MTLCommandBuffer> wm_pf_chunk(wm_ctx *ctx, wm_sess *s, const int32_t *tokens,
                                        int m, int pos0, int want_logits, int next_tok) {
    const wm_config *c = &ctx->cfg;
    const int d = c->n_embd;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc =
        c->concurrent ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                      : [cb computeCommandEncoder];
    wm_bind_reset(ctx);
    void (^barrier)(void) = ^{
        if (c->concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    };

    for (int t = 0; t < m; t++)
        wm_embed_slot(ctx, s, enc, s->pf_x, (NSUInteger)t * (NSUInteger)d * 4, tokens[t], pos0 + t);
    barrier();

    /* The last layer's output is read only for the logits row: every other row of it is
     * dead but for the K and V it stores (llama.cpp's inp_out_ids). So the chunk's rows
     * store K and V alone, and the logits row, copied to row 0, runs the layer whole:
     * ~3% of a prefill's multiplies. Not when every row's hidden is wanted (MTP, verify). */
    const int last_kv_only = !s->pf_rows_out &&
                             ctx->blocks[c->n_layer - 1].kind == WM_FULL_ATTN;
    int out_row = m - 1; /* the row the logits read */
    int lin_slot = 0;
    for (int layer = 0; layer < c->n_layer; layer++) {
        const wm_block *b = &ctx->blocks[layer];
        if (layer == c->n_layer - 1 && last_kv_only) {
            s->pf_kv_only = 1;
            wm_pf_attn(ctx, s, enc, b, layer, pos0, m, 0, barrier);
            s->pf_kv_only = 0;
            if (want_logits) {
                barrier();
                [enc setComputePipelineState:ctx->p_tg_copy];
                wm_bind(ctx, enc, s->pf_x, (NSUInteger)(m - 1) * (NSUInteger)d * 4, 0);
                wm_bind(ctx, enc, s->pf_x, 0, 1);
                [enc setBytes:&d length:4 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)d + 255) / 256, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
                wm_pf_attn(ctx, s, enc, b, layer, pos0 + m - 1, 1, 0, barrier);
                barrier();
                wm_pf_ffn(ctx, s, enc, b, 1, barrier);
                out_row = 0;
            }
            break;
        }
        if (b->kind == WM_LINEAR_ATTN)
            wm_pf_dn(ctx, s, enc, b, lin_slot++, pos0, m, barrier);
        else
            wm_pf_attn(ctx, s, enc, b, layer, pos0, m, 0, barrier);
        barrier();
        wm_pf_ffn(ctx, s, enc, b, m, barrier);
    }
    s->pf_m_last = m;
    if (s->pf_rows_out) {
        /* Every row's final norm into pf_hn (and its code into pf_sc), then the head over
         * every row (a verify) or the last (a prefill). */
        const NSUInteger drow = (NSUInteger)d * 4;
        /* the head reads these rows on the GEMV when it takes one (a prefill's last row) */
        wm_tg_rms_rows(ctx, enc, s->pf_x, drow, c->output_norm_off, s->pf_hn, drow, s->pf_sc,
                       wm_pf_sc(ctx, 0, 0), wm_sc_slot(ctx), m, 1);
        barrier();
        const int r0 = s->pf_logits_all ? 0 : m - 1, nr = s->pf_logits_all ? m : 1;
        id<MTLBuffer> lg = s->pf_logits_all ? s->pf_logits : s->logits;
        if (want_logits || s->pf_logits_all) {
            wm_tg_gemm(ctx, enc, &c->lm_head_lin, s->pf_sc, wm_pf_sc(ctx, 0, r0),
                       wm_sc_slot(ctx), lg, 0, (NSUInteger)c->n_vocab, nr, 0, 0);
            wm_tg_head_plane(ctx, enc, s->pf_sc, wm_pf_sc(ctx, 0, r0), wm_sc_slot(ctx), lg, 0,
                             nr);
        }
        if (s->mtp_follow) {
            int32_t nx[WM_PF_CHUNK];
            for (int t = 0; t + 1 < m; t++) nx[t] = tokens[t + 1];
            nx[m - 1] = next_tok;
            const int n_mtp = next_tok >= 0 ? m : m - 1;
            if (n_mtp > 0) {
                barrier();
                wm_mtp_rows(ctx, s, enc, s->pf_hn, 0, drow, nx, n_mtp, pos0, 0, barrier);
            }
        }
        [enc endEncoding];
        [cb commit];
        return cb;
    }
    if (want_logits) {
        /* wm_rms_stage(output_norm, no linears) + wm_group_gemv(lm_head), on
         * token m - 1's rows. */
        const NSUInteger row = (NSUInteger)out_row * (NSUInteger)d * 4;
        const NSUInteger q8row = wm_pf_sc(ctx, 0, out_row);
        wm_rms_q8(ctx, enc, s->pf_x, row, c->output_norm_off, s->pf_h, row, s->pf_sc, q8row);
        barrier();
        wm_group_gemv_at(ctx, enc, &c->lm_head_lin, s->pf_sc, q8row, s->logits, 0, 0, 1);
        wm_tg_head_plane(ctx, enc, s->pf_sc, q8row, 0, s->logits, 0, 1);
    }
    [enc endEncoding];
    [cb commit];
    return cb;
}

/* The host's rollback ring as no-copy buffers, (re)wrapped when the session's
 * ring moves. 0, or nonzero -- before any state is touched -- when it cannot be
 * wrapped (not page-aligned), and the caller steps the tail instead. */
static int wm_pf_wrap_ring(wm_ctx *ctx, wm_sess *s, float *state, float *conv,
                           int snap_cap) {
    if (s->pf_ring_host == state && s->pf_snap_cap == snap_cap && s->pf_ring_state) return 0;
    const wm_config *c = &ctx->cfg;
    const size_t page = (size_t)vm_page_size;
    const size_t cap = (size_t)snap_cap * (size_t)c->lin_layers;
    const size_t st = cap * (size_t)c->lin_n_v_heads * (size_t)c->lin_k_dim *
                      (size_t)c->lin_v_dim * 4;
    const size_t cv = cap * (size_t)(c->lin_conv - 1) *
                      (size_t)(2 * c->lin_n_k_heads * c->lin_k_dim +
                               c->lin_n_v_heads * c->lin_v_dim) * 4;
    if (((uintptr_t)state | (uintptr_t)conv) % page || !st || !cv) return 1;
    s->pf_ring_state = [ctx->device newBufferWithBytesNoCopy:state
                                                      length:(st + page - 1) / page * page
                                                     options:MTLResourceStorageModeShared
                                                 deallocator:nil];
    s->pf_ring_conv = [ctx->device newBufferWithBytesNoCopy:conv
                                                     length:(cv + page - 1) / page * page
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
    s->pf_ring_host = s->pf_ring_state && s->pf_ring_conv ? state : NULL;
    s->pf_snap_cap = snap_cap;
    return s->pf_ring_host ? 0 : 1;
}

/* Advance the session through n prompt tokens at positions pos0... The first
 * n - n_exact run through the chunk encoder's GEMMs with no snapshots. The last
 * n_exact are the positions a rollback can reach, so they run on decode's own
 * per-token GEMVs: every kernel and operand wm_step_qwen would use, in its
 * order, so each result is bit-identical to stepping the token. What changes is
 * only that they share one command buffer and one barrier per stage. Each of
 * them stores its DeltaNet entry state into the host's rollback ring
 * (snap_state / snap_conv, slot (pos0 + t) % snap_cap, page-aligned so they
 * wrap no-copy) -- deltanet_snapshot's copy, on the GPU -- and the last token's
 * logits go to logits_out when it is non-NULL. Returns 5 (before
 * touching any state) when this model or ring is not one the encoder
 * implements, so the caller can step it per token instead. */
int whittle_metal_prefill(void *ctx_, void *sess_, const int32_t *tokens, int n,
                          int pos0, int n_exact, float *snap_state, float *snap_conv,
                          int snap_cap, float *logits_out) {
    wm_ctx *ctx = ctx_;
    wm_sess *s = sess_;
    const wm_config *c = &ctx->cfg;
    if (!wm_pf_supported(ctx)) return 5;
    if (n <= 0) return 0;
    if (n_exact < 0 || n_exact > n || (n_exact > 0 && (c->lin_layers <= 0 || snap_cap < 1)))
        return 5;
    if (pos0 + n > s->max_ctx) return 1;
    for (int i = 0; i < n; i++)
        if (tokens[i] < 0 || tokens[i] >= c->n_vocab) return 2;
    @autoreleasepool {
        if (n_exact > 0 && wm_pf_wrap_ring(ctx, s, snap_state, snap_conv, snap_cap)) return 5;
        /* One rollback-reachable token is a decode step whose DeltaNet kernels
         * also store its entry state into the ring: the same kernels and order
         * as whittle_metal_step, without the host copying the whole state
         * before every token. */
        if (n == 1 && n_exact == 1 && !s->mtp_follow) {
            s->step_snap = pos0;
            const int rc = wm_step_qwen(ctx, s, tokens[0], pos0, 1, logits_out);
            s->step_snap = -1;
            return rc;
        }
        if (wm_pf_alloc(ctx, s)) return 3;
        s->pf_rows_out = s->mtp_follow;
        NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray array];
        const int nb = n - n_exact;
        for (int ofs = 0; ofs < n;) {
            /* Batched chunks never straddle the exact tail. */
            const int m_max = WM_PF_CHUNK;
            const int end = ofs < nb ? nb : n;
            const int m = end - ofs > m_max ? m_max : end - ofs;
            s->pf_exact = ofs >= nb;
            @autoreleasepool {
                [cbs addObject:wm_pf_chunk(ctx, s, tokens + ofs, m, pos0 + ofs,
                                           ofs + m == n && logits_out,
                                           ofs + m < n ? tokens[ofs + m] : -1)];
            }
            ofs += m;
        }
        s->pf_exact = 0;
        s->pf_rows_out = 0;
        /* In-order queue: the last buffer completing means they all have, and
         * the caller reads the ring and dn_state straight after. */
        [cbs.lastObject waitUntilCompleted];
        for (id<MTLCommandBuffer> cb in cbs)
            if (cb.error) {
                fprintf(stderr, "[whittle-metal] prefill: %s\n", cb.error.localizedDescription.UTF8String);
                return 4;
            }
        if (ctx->trit_scratch_failed) {
            ctx->trit_scratch_failed = 0;
            fprintf(stderr, "[whittle-metal] no memory for the dense-trit unpack scratch (%zu MB)\n",
                    (size_t)(ctx->trit_scratch_max >> 20));
            return 4;
        }
        if (logits_out)
            memcpy(logits_out, s->logits.contents, (size_t)c->n_vocab * sizeof(float));
    }
    return 0;
}

/* The MTP head (the trainer core/mtp.py MTPHead.draft) over m slots at positions pos0..: slot t
 * is (h row t of h, next[t]) -> cat(norm_e(embed[next]), norm_h(h)) -> fc -> its one
 * full-attention layer over the last mtp_window slots -> (want_draft, last slot) its norm
 * into mtp_hn and the draft head: head rows of the plane vocabulary plus the plane. The
 * head's residual stream reuses pf_x, so the caller has finished with the trunk's rows. */
static void wm_mtp_rows(wm_ctx *ctx, wm_sess *s, id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> h, NSUInteger h_off, NSUInteger h_stride,
                        const int32_t *next, int m, int pos0, int want_draft,
                        void (^barrier)(void)) {
    const wm_config *c = &ctx->cfg;
    const int d = c->n_embd, d2 = 2 * c->n_embd;
    const NSUInteger drow = (NSUInteger)d * 4, crow = (NSUInteger)d2 * 4;
    for (int t = 0; t < m; t++) wm_embed_slot(ctx, s, enc, s->pf_x, (NSUInteger)t * drow, next[t], pos0 + t + 1);
    barrier();
    [enc setComputePipelineState:ctx->p_rms];
    [enc setBytes:&d length:4 atIndex:3];
    [enc setBytes:&c->rms_eps length:4 atIndex:4];
    for (int t = 0; t < m; t++)
        for (int half = 0; half < 2; half++) {
            wm_bind(ctx, enc, half ? h : s->pf_x,
                    half ? h_off + (NSUInteger)t * h_stride : (NSUInteger)t * drow, 0);
            wm_bind(ctx, enc, ctx->weights, half ? c->mtp_norm_h_off : c->mtp_norm_e_off, 1);
            wm_bind(ctx, enc, s->pf_cat, (NSUInteger)t * crow + (NSUInteger)half * drow, 2);
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(wm_rms_tg(ctx->p_rms), 1, 1)];
        }
    barrier();
    wm_tg_write_rows(ctx, enc, ctx->p_q8_cvt, s->pf_cat, crow, nil, 0, d2, s->pf_sc,
                     wm_pf_sc(ctx, 0, 0), wm_sc_slot(ctx), m);
    barrier();
    wm_tg_gemm(ctx, enc, &c->mtp_fc, s->pf_sc, wm_pf_sc(ctx, 0, 0), wm_sc_slot(ctx), s->pf_x, 0,
               (NSUInteger)d, m, 0, 0);
    barrier();
    const wm_block *b = &ctx->blocks[c->n_layer];
    wm_pf_attn(ctx, s, enc, b, c->n_layer, pos0, m, c->mtp_window, barrier);
    barrier();
    wm_pf_ffn(ctx, s, enc, b, m, barrier);
    if (!want_draft) return;
    wm_rms_q8(ctx, enc, s->pf_x, (NSUInteger)(m - 1) * drow, c->mtp_norm_off, s->mtp_hn, 0, s->sc,
              0);
    barrier();
    wm_tg_gemm(ctx, enc, &c->lm_head_lin, s->sc, 0, 0, s->draft, 0, 0, 1, 0, 2);
    barrier();
    wm_tg_gemm(ctx, enc, &c->plane_lin, s->sc, 0, 0, s->draft, 0, 0, 1, 0, 3);
}

void whittle_metal_set_mtp_follow(void *sess, int on) { ((wm_sess *)sess)->mtp_follow = on; }

int whittle_metal_verify(void *ctx_, void *sess_, const int32_t *tokens, int n, int pos0,
                         float *snap_state, float *snap_conv, int snap_cap, float *logits) {
    wm_ctx *ctx = ctx_;
    wm_sess *s = sess_;
    const wm_config *c = &ctx->cfg;
    if (!c->has_mtp || !wm_pf_supported(ctx) || n < 1 || n > WM_VERIFY_MAX ||
        c->lin_layers <= 0 || snap_cap < n)
        return 5;
    if (pos0 + n > s->max_ctx) return 1;
    for (int i = 0; i < n; i++)
        if (tokens[i] < 0 || tokens[i] >= c->n_vocab) return 2;
    @autoreleasepool {
        if (wm_pf_wrap_ring(ctx, s, snap_state, snap_conv, snap_cap)) return 5;
        if (wm_pf_alloc(ctx, s)) return 3;
        s->pf_exact = 1;
        s->pf_rows_out = 1;
        s->pf_logits_all = 1;
        const int follow = s->mtp_follow;
        s->mtp_follow = 0;
        id<MTLCommandBuffer> cb = wm_pf_chunk(ctx, s, tokens, n, pos0, 0, -1);
        s->mtp_follow = follow;
        s->pf_exact = 0;
        s->pf_rows_out = 0;
        s->pf_logits_all = 0;
        [cb waitUntilCompleted];
        if (cb.error) {
            fprintf(stderr, "[whittle-metal] %s\n", cb.error.localizedDescription.UTF8String);
            return 4;
        }
        memcpy(logits, s->pf_logits.contents, (size_t)n * (size_t)c->n_vocab * sizeof(float));
    }
    return 0;
}

int whittle_metal_mtp(void *ctx_, void *sess_, int src, int row0, const int32_t *next, int n,
                      int pos0, float *draft_logits) {
    wm_ctx *ctx = ctx_;
    wm_sess *s = sess_;
    const wm_config *c = &ctx->cfg;
    if (row0 < 0) row0 += s->pf_m_last;
    if (!c->has_mtp || n < 1 || (src == 1 && n != 1) ||
        (src == 0 && (row0 < 0 || row0 + n > s->pf_m_last)))
        return 5;
    if (pos0 + n > s->max_ctx) return 1;
    for (int i = 0; i < n; i++)
        if (next[i] < 0 || next[i] >= c->n_vocab) return 2;
    @autoreleasepool {
        if (wm_pf_alloc(ctx, s)) return 3;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            c->concurrent ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                          : [cb computeCommandEncoder];
        wm_bind_reset(ctx);
        void (^barrier)(void) = ^{
            if (c->concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };
        const NSUInteger drow = (NSUInteger)c->n_embd * 4;
        if (src == 1) /* the chain reads mtp_hn, which this pass rewrites at its end */
            wm_mtp_rows(ctx, s, enc, s->mtp_hn, 0, drow, next, 1, pos0, 1, barrier);
        else
            wm_mtp_rows(ctx, s, enc, s->pf_hn, (NSUInteger)row0 * drow, drow, next, n, pos0, 1,
                        barrier);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            fprintf(stderr, "[whittle-metal] %s\n", cb.error.localizedDescription.UTF8String);
            return 4;
        }
        if (ctx->trit_scratch_failed) {
            ctx->trit_scratch_failed = 0;
            fprintf(stderr, "[whittle-metal] no memory for the dense-trit unpack scratch (%zu MB)\n",
                    (size_t)(ctx->trit_scratch_max >> 20));
            return 4;
        }
        memcpy(draft_logits, s->draft.contents, (size_t)c->plane_lin.out_f * sizeof(float));
    }
    return 0;
}

int whittle_metal_step(void *ctx_, void *sess_, int32_t token, int pos,
                    int want_logits, float *logits_out) {
    wm_ctx *ctx = ctx_;
    wm_sess *s = sess_;
    const wm_config *c = &ctx->cfg;
    if (pos >= s->max_ctx) return 1;
    if (token < 0 || token >= c->n_vocab) return 2;
    return wm_step_qwen(ctx, s, token, pos, want_logits, logits_out);
}

/* ---- The GPU's sustained read bandwidth (whittle_engine_read_bandwidth). A GPU-private buffer, filled once,
 * read by a grid-stride loop of 16-byte loads, four in flight per thread (adjacent threads read adjacent
 * addresses, so every pass is coalesced); each thread folds what it read into one word, so nothing is optimised away and the writes are
 * negligible. Timed on the GPU's own clock (GPUStartTime/GPUEndTime), fastest of reps after a warm-up. */
double wm_read_bandwidth(size_t bytes, int reps) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev || bytes < (1u << 20)) return -1;
        bytes &= ~(size_t)15;
        static NSString *const src =
            @"#include <metal_stdlib>\nusing namespace metal;\n"
             "kernel void wm_read(device const uint4 *a [[buffer(0)]], device uint *out [[buffer(1)]],\n"
             "                    constant ulong &n [[buffer(2)]], uint gid [[thread_position_in_grid]],\n"
             "                    uint gsz [[threads_per_grid]]) {\n"
             "    uint4 acc = 0;\n"
             "    ulong i = gid;\n"
             "    for (; i + 3 * (ulong)gsz < n; i += 4 * (ulong)gsz)\n"  /* four loads in flight per thread */
             "        acc ^= a[i] ^ a[i + gsz] ^ a[i + 2 * (ulong)gsz] ^ a[i + 3 * (ulong)gsz];\n"
             "    for (; i < n; i += gsz) acc ^= a[i];\n"
             "    out[gid] = acc.x ^ acc.y ^ acc.z ^ acc.w;\n"
             "}\n";
        NSError *e = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&e];
        id<MTLFunction> fn = [lib newFunctionWithName:@"wm_read"];
        id<MTLComputePipelineState> ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&e] : nil;
        id<MTLBuffer> a = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        const NSUInteger threads = 1u << 18, tg = 256;
        id<MTLBuffer> out = [dev newBufferWithLength:threads * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!ps || !a || !out || !q) return -1;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl fillBuffer:a range:NSMakeRange(0, bytes) value:0x5a];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        const uint64_t n = bytes / 16;
        double best = 0;
        for (int r = 0; r <= (reps > 0 ? reps : 1); r++) {
            cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ps];
            [enc setBuffer:a offset:0 atIndex:0];
            [enc setBuffer:out offset:0 atIndex:1];
            [enc setBytes:&n length:sizeof n atIndex:2];
            [enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const double s = cb.GPUEndTime - cb.GPUStartTime;
            if (r > 0 && s > 0 && (best == 0 || s < best)) best = s; /* r 0 warms up */
        }
        return best > 0 ? (double)bytes / best / 1e9 : -1;
    }
}
