/* Private interface between whittle_engine.c and the Metal backend.
 *
 * Design:
 * - The whole mmap'd .whittlebin is wrapped as ONE no-copy MTLBuffer — weights
 *   stay file-backed clean pages (jetsam-friendly on iOS); per-tensor access
 *   is by byte offset.
 * - One decode token = one command buffer (embedding → per layer: norm and
 *   activation code, the projections, DeltaNet or attention, the FFN → final
 *   norm → head and its plane) with a single wait. A prompt runs in chunks of
 *   tokens, each chunk one pass over the weights.
 */
#ifndef WHITTLE_ENGINE_METAL_H
#define WHITTLE_ENGINE_METAL_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint64_t bits_off; /* the (P, N) masks (`.pn`), or on a trit_pack file the dense trits (`.trits`) */
    int32_t in_f, out_f;
    /* the u8 level per 128-input group (`.levels`) */
    uint64_t alpha_off;
    int32_t group_size, n_groups;
    /* the f32 scale per output row (`.wscale`) */
    uint64_t wscale_off;
} wm_lin;

/* Block kind, mirroring whittle_engine.c's BB_FULL_ATTN / BB_LINEAR_ATTN. */
enum { WM_FULL_ATTN = 0, WM_LINEAR_ATTN = 1 };

/* Largest DeltaNet causal-conv width the shader can hold: eng_dn_conv_silu keeps
 * the whole (w-1)-column history for its channel in registers, so the bound is a
 * compile-time array size there. Qwen3.5 uses 4. Callers must refuse a wider
 * model rather than let the kernel read past the array. */
#define WM_DN_CONV_MAX 8

typedef struct {
    wm_lin attn_q, attn_k, attn_v, attn_output, ffn_gate, ffn_up, ffn_down;
    uint64_t attn_norm_off, ffn_norm_off;
    /* per-head QK-norm weights (head_dim each) */
    uint64_t attn_q_norm_off, attn_k_norm_off;
    /* Gated-DeltaNet (kind == WM_LINEAR_ATTN); the attn_* fields above are
     * unset for such a block and the la_* ones unset for a full-attention one.
     * la_in_a/b are FP (f32) gate projections that training keeps unquantised,
     * so they are plain weight offsets rather than wm_lin. */
    int32_t kind;
    wm_lin la_in_qkv, la_in_z, la_out;
    uint64_t la_in_a_off, la_in_b_off, la_conv_off;
    uint64_t la_A_log_off, la_dt_bias_off, la_norm_off;
} wm_block;

typedef struct {
    int32_t n_layer, n_embd, n_head, n_ff, n_vocab;
    int32_t n_head_kv, head_dim;
    /* Qwen3.5 attention */
    int32_t attn_output_gate; /* 1 = q_proj emits query+gate, attn·sigmoid(gate) */
    int32_t rotary_dim;       /* first rotary_dim of head_dim rotated; == head_dim for full */
    /* Gated-DeltaNet shape, shared by every WM_LINEAR_ATTN block. All zero
     * when the model has none, which is what makes the state buffers optional. */
    int32_t lin_layers; /* count of WM_LINEAR_ATTN blocks (0 ⇒ no recurrent state) */
    int32_t lin_n_k_heads, lin_n_v_heads, lin_k_dim, lin_v_dim, lin_conv;
    int32_t concurrent; /* 1 = concurrent dispatch + explicit barriers */
    /* 1 = a version 2 file (config.trit_pack "base3x5"): every wm_lin's bits_off is dense trits,
     * 26 bytes per 128-input group, which the GEMVs and the matrix-unit prefill GEMM read in
     * place (the other GEMMs unpack a linear at a time into a scratch of masks). The embedding
     * stays masks. */
    int32_t trit_pack;
    float rms_eps, rope_theta;
    uint64_t output_norm_off;
    wm_lin lm_head_lin; /* the head, `output` */
    /* Ternary-grouped: the 512-point block rotation (signs, scale) every linear's
     * input goes through, and the head plane added on plane_rows (f32 ids). */
    uint64_t tg_signs_off, plane_rows_off;
    float tg_rot_c;
    /* The embedding, ternary in the rotated basis (token_embd.pn, .gscale): eng_embed_tg
     * decodes a row and rotates it back. */
    uint64_t embed_pn_off, embed_gscale_off;
    wm_lin plane_lin; /* out_f = number of plane rows */
    /* The MTP head (ternary-grouped models that carry one): blocks[n_layer] is its
     * full-attention layer, with KV cache slot n_layer, attending over the last
     * mtp_window positions. */
    int32_t has_mtp, mtp_window;
    wm_lin mtp_fc; /* (2·n_embd → n_embd) over cat(norm_e(embed), norm_h(hidden)) */
    uint64_t mtp_norm_e_off, mtp_norm_h_off, mtp_norm_off;
} wm_config;

/* NULL + message in err when Metal is unavailable or compilation fails. */
void *whittle_metal_create(const void *map_base, size_t map_size,
                        const wm_config *cfg, const wm_block *blocks,
                        char *err, size_t err_len);
void whittle_metal_destroy(void *ctx);

void *whittle_metal_session_create(void *ctx, int max_ctx);
void whittle_metal_session_destroy(void *sess);

/* Gated-DeltaNet state, exposed so the caller's session can own the rollback
 * ring without a second copy of the state itself. The buffers are shared-storage
 * MTLBuffers, so on unified memory these ARE the bytes the shaders read: the
 * caller may memcpy them to snapshot and memcpy back to roll back, provided it
 * does so between steps (whittle_metal_step waits for completion, so a step
 * boundary is a coherency point). Both out-params are set to NULL when the
 * model has no linear-attention layer. */
void whittle_metal_session_deltanet_state(void *sess, float **state, float **conv);

/* One full token on the GPU. Returns 0 on success. */
int whittle_metal_step(void *ctx, void *sess, int32_t token, int pos,
                    int want_logits, float *logits_out);

/* Fault every weights page (touch kernel) so the first forward never
 * pays page-in trickle. Returns 0 on success. */
int whittle_metal_warm(void *ctx);
/* MTP drafts per step that decode fastest on this GPU (2 on Apple10, else 1). */
int whittle_metal_mtp_drafts(void *ctx);

/* Batched prefill for the hybrid (DeltaNet + attention) models: advance the
 * session through n prompt tokens at positions pos0... The first n - n_exact
 * run through the chunked GEMMs with no snapshots. The last n_exact run on
 * decode's own per-token kernels, bit-identical to stepping them; each stores
 * its DeltaNet entry state into the rollback ring at slot pos % snap_cap
 * (snap_state / snap_conv, page-aligned so they wrap without a copy), and the
 * final token's logits go to logits_out when it is non-NULL.
 *
 * Returns 0 on success. Returns 5 without touching any state when the model is
 * not one this encoder implements, or when n_exact > 0 and the ring cannot be
 * wrapped as a GPU buffer; in the second case a call with n_exact = 0 needs no
 * ring and can still batch the positions a rollback can never reach. Other
 * non-zero returns are errors. */
int whittle_metal_prefill(void *ctx, void *sess, const int32_t *tokens, int n,
                          int pos0, int n_exact, float *snap_state, float *snap_conv,
                          int snap_cap, float *logits_out);

/* Speculative decoding with the MTP head (cfg.has_mtp). MTP slot i reads the trunk's
 * final-normed hidden h_i and token i + 1, at position i, and predicts token i + 2.
 *
 * mtp_follow: while set, whittle_metal_prefill also runs the head over every prompt
 * slot whose next token the call holds, i.e. all but the last; the last row's hidden
 * stays on the GPU for whittle_metal_mtp(src 0). */
void whittle_metal_set_mtp_follow(void *sess, int on);

/* The trunk over n <= 16 tokens as whittle_metal_prefill's exact tail (every row
 * bit-identical to stepping it, each row's DeltaNet entry state into the ring), writing
 * every row's logits to logits (n x n_vocab) and keeping every row's hidden for
 * whittle_metal_mtp. Returns 5 when the model has no MTP head or the ring cannot be
 * wrapped. */
int whittle_metal_verify(void *ctx, void *sess, const int32_t *tokens, int n, int pos0,
                         float *snap_state, float *snap_conv, int snap_cap, float *logits);

/* The MTP head over n slots at positions pos0..: slot j reads hidden row row0 + j of the
 * last prefill chunk or verify (src 0; row0 < 0 counts from that chunk's end), or for n == 1 the head's own last output (src 1, the
 * chained draft), and token next[j]. Writes the last slot's draft logits over the head
 * plane's vocabulary (plane_lin.out_f of them, in plane_rows order) to draft_logits. */
int whittle_metal_mtp(void *ctx, void *sess, int src, int row0, const int32_t *next, int n,
                      int pos0, float *draft_logits);

/* Images. whittle_metal_set_rope: from now on every RoPE turns slot p by its (t, h, w) positions,
 * pos3[3 (p - pos0) ..], for the slots given (the caller fills every slot it evaluates, a text
 * slot with one position three times), interleaved as Qwen3.5's mrope_section (sec_h row and
 * sec_w column frequencies). whittle_metal_clear_rope returns to the slot's own position.
 * whittle_metal_set_image: until the next call, slots pos0 .. pos0 + n - 1 take their input
 * rows (n x d floats, bf16-valued) from rows instead of the token embedding. 0 on success. */
int whittle_metal_set_rope(void *sess, int pos0, int n, const int32_t *pos3, int sec_h, int sec_w);
void whittle_metal_clear_rope(void *sess);
int whittle_metal_set_image(void *sess, int pos0, int n, const float *rows, int d);

/* whittle_engine_read_bandwidth's Metal side: GB/s, or -1. */
double wm_read_bandwidth(size_t bytes, int reps);

#endif /* WHITTLE_ENGINE_METAL_H */
