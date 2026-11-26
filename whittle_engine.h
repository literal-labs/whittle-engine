/* Whittle engine: runs Whittle's ternary-grouped models (a ternary Qwen3.5-9B and its MTP head)
 * from one mmap'd .whittlebin file, on Apple GPUs through Metal and on the CPU.
 *
 * The weights stay in the file's pages: the GPU reads them in place, so a model costs its
 * file size in mapped memory plus a session's KV cache and working buffers. Every product
 * of a ternary weight and a coded activation is an exact integer sum, so the CPU, the GPU's
 * decode and its prefill give the same logits bit for bit, and greedy MTP emits exactly the
 * tokens plain greedy decoding does.
 */
#ifndef WHITTLE_ENGINE_H
#define WHITTLE_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct whittle_engine whittle_engine;

/* Engine configuration. Fill it with whittle_engine_options_init, then set what differs. */
typedef struct {
    int32_t backend;       /* 0 = CPU (default), 1 = Metal */
    int32_t n_threads;     /* 0 = auto (performance cores) */
    int32_t metal_concurrent; /* 1 = concurrent dispatch + explicit barriers (default), 0 = serial encoder */
    int32_t profile;       /* 1 = print per-token timing breakdown to stderr */
} whittle_engine_options;

/* Fill opts with defaults. */
void whittle_engine_options_init(whittle_engine_options *opts);

/* Open a whittle_bin file with explicit options. NULL opts = defaults.
 * Returns NULL on failure with a message in err. */
whittle_engine *whittle_engine_open_ex(const char *path,
                                 const whittle_engine_options *opts,
                                 char *err, size_t err_len);

void whittle_engine_free(whittle_engine *eng);

int whittle_engine_n_vocab(const whittle_engine *eng);
int whittle_engine_max_seq_len(const whittle_engine *eng);

/* 1 if id is a stop token: any of the model's generation_config eos ids
 * (the whittle_bin's "eos_ids"), or the tokeniser's eos when the file carries
 * none. The model may have several — this model ships two. */
int whittle_engine_is_eos(const whittle_engine *eng, int32_t id);

/* Decode session: token-at-a-time forward with an fp16 KV cache. */
typedef struct whittle_session whittle_session;

/* max_ctx is clamped to the model's max_seq_len. NULL on allocation
 * failure. */
whittle_session *whittle_session_new(whittle_engine *eng, int max_ctx);
/* As whittle_session_new, choosing how far back whittle_session_set_pos can
 * roll a model with DeltaNet (linear-attention) layers: any of the last
 * `rollback` positions. Each position held costs one copy of the recurrent
 * state (~50 MB on a 9B), stored as it is decoded, and keeps the last
 * `rollback` prompt tokens on decode's per-token kernels so a restore is
 * exact. 0 disables rollback on such models: no ring, no snapshot stores,
 * every prompt token but the last batched, and set_pos refuses any position
 * but the current one. whittle_session_new uses 32, or
 * WHITTLE_DELTANET_SNAP_CAP when set. Models without DeltaNet layers roll
 * back through the KV cache whatever the depth. */
whittle_session *whittle_session_new_rollback(whittle_engine *eng, int max_ctx,
                                              int rollback);
void whittle_session_free(whittle_session *s);
void whittle_session_reset(whittle_session *s);
int whittle_session_pos(const whittle_session *s);
/* The positions the session holds (max_ctx, after the model's own limit): pos stays below it. */
int whittle_session_max_ctx(const whittle_session *s);
whittle_engine *whittle_session_engine(const whittle_session *s);

/* 1 when this session decodes on the GPU, 0 on the CPU. Exists so a
 * GPU-vs-CPU parity test can assert the GPU actually ran — otherwise a
 * mis-wired dispatch makes such a test compare the CPU against itself and
 * pass. (That happened; see whittle_session_eval's metal_sess guard.) */
int whittle_session_uses_metal(const whittle_session *s);

/* Roll the KV write position back to `pos` (must be <= current). The cache
 * for positions [0, pos) stays valid; anything beyond is logically discarded
 * and overwritten on the next eval. This is the speculative-decode accept
 * step: a batched verify of gamma+1 tokens advances pos by gamma+1, then the
 * accepted prefix length is committed by rolling back. Returns 0 on success. */
int whittle_session_set_pos(whittle_session *s, int pos);

/* Prefix reuse: the recurrent (DeltaNet) state at the current position, saved to a caller's
 * buffer of whittle_session_state_bytes() bytes, and loaded back later at the position it was
 * saved at. The KV cache needs no copy: positions [0, pos) stay valid as long as every eval since
 * the save wrote at or after pos (the caller's to ensure). Load also drops rollback snapshots
 * beyond pos. Returns 0 on success. */
size_t whittle_session_state_bytes(const whittle_session *s);
int whittle_session_state_save(const whittle_session *s, void *buf);
int whittle_session_state_load(whittle_session *s, const void *buf, int pos);

/* How many of a multi-token eval's last tokens keep rollback snapshots (and run on decode's
 * exact per-token path), at most the session's rollback depth; < 0 restores that depth.
 * A caller that never rolls back into a prompt (whittle_generate) sets 0 for it: a
 * snapshot is the whole recurrence state, ~50 MB a token on a 9B. */
int whittle_session_set_prompt_rollback(whittle_session *s, int depth);
/* on = 0: single-token evals store no DeltaNet snapshot (rollback to them is refused); for a
 * plain decode loop, which never rolls back. Default 1. */
int whittle_session_set_decode_rollback(whittle_session *s, int on);

/* Append n_tokens to the context and write the LAST token's logits
 * (n_vocab floats) to logits_out. The lm_head matmul runs only for the
 * final token, so multi-token calls double as a cheap prefill. Returns
 * 0 on success; non-zero when the context would overflow or a token id
 * is out of range. */
int whittle_session_eval(whittle_session *s,
                      const int32_t *tokens,
                      int n_tokens,
                      float *logits_out);

/* ---- Images (Qwen3.5's vision tower: whittle_vision.h; Metal sessions only) ----
 * whittle_engine_set_mrope: the image token and multimodal RoPE of the model's vision file
 * (whittle_vision_text: image_token_id, mrope_section, mrope_interleaved); 0 on success.
 * whittle_session_eval_image: an image's embeddings (grid_h x grid_w merged patches, row-major,
 * n_embd floats each, as whittle_vision_encode writes them) into the context at the current
 * position, where the chat template's <|image_pad|> stands (the caller evals <|vision_start|>
 * before and <|vision_end|> after as text). The rows enter as bf16, as the served model holds
 * them; the patches take Qwen3.5's (t, h, w) positions and the text after the image continues
 * from max(grid_h, grid_w) past the image's start. logits_out (n_vocab) may be NULL. */
int whittle_engine_set_mrope(whittle_engine *eng, int image_token_id, const int section[3],
                             int interleaved);
int whittle_session_eval_image(whittle_session *s, const float *embd, int grid_h, int grid_w,
                               float *logits_out);

/* ---- Speculative decoding with the model's MTP head (Metal; models that carry one) ----
 * MTP slot i reads the trunk's final-normed hidden at position i and token i + 1, and
 * predicts token i + 2. Drafts are over the head's draft vocabulary. */
int whittle_engine_has_mtp(const whittle_engine *eng);
/* MTP drafts per step that decode fastest on this engine's device; 0 without MTP. */
int whittle_engine_mtp_default(const whittle_engine *eng);
/* The draft vocabulary: draft logit j is token ids[j]. Returns its size (fills <= cap). */
int whittle_engine_draft_vocab(const whittle_engine *eng, int32_t *ids, int cap);
/* While on, whittle_session_eval also runs the head over every prompt slot whose next
 * token the call holds (all but the last), and keeps the last row's hidden for
 * whittle_session_mtp(src 0, row0 -1). */
int whittle_session_mtp_follow(whittle_session *s, int on);
/* Append n tokens (n <= the rollback depth, 16 at most) and write every row's logits
 * (n x n_vocab); each row is bit-identical to stepping it. Roll back with
 * whittle_session_set_pos. */
int whittle_session_verify_logits(whittle_session *s, const int32_t *tokens, int n,
                                  float *logits);
/* The head over n slots at positions pos0..: slot j is (hidden row row0 + j of the last
 * eval chunk or verify, next[j]) for src 0 (row0 < 0 counts from the end), or for n == 1
 * (the head's own last output, next[0]) for src 1. Writes the last slot's draft logits. */
int whittle_session_mtp(whittle_session *s, int src, int row0, const int32_t *next, int n,
                        int pos0, float *draft_logits);

/* Fault every weights page up front (GPU touch kernel, or a stride read
 * on CPU) so the first forward never pays page-in trickle. Cold-start
 * prefill measured 6.8 tok/s vs 15.5 warm on the A16 purely from
 * page-in. Idempotent. */
int whittle_engine_warm(whittle_engine *eng);

/* The tokeniser's piece count; 0 when the file carries no tokeniser. */
int whittle_engine_n_pieces(const whittle_engine *eng);

/* UTF-8 text → token ids, by the model's byte-level BPE (Qwen3.5's pre-tokeniser and
 * merges). Returns the id count, or -1 on error (no tokenizer, buffer too small). */
int whittle_engine_tokenize(whittle_engine *eng,
                         const char *text,
                         int add_bos,
                         int32_t *out,
                         int out_cap);

/* The bytes of one piece (a piece may end inside a UTF-8 character; join pieces before
 * printing). Added tokens that are not special (<think>, <tool_call>) decode to their own
 * text, special ones to nothing. Returns bytes written, or -1 on a bad id. */
int whittle_engine_piece_text(const whittle_engine *eng,
                           int32_t id,
                           char *buf,
                           size_t cap);

/* The GPU's sustained read bandwidth on this device, in GB/s: a streaming read of a `bytes`-long GPU buffer
 * (far larger than any cache), timed on the GPU's clock, the fastest of `reps` after a warm-up. Decode reads
 * every weight once a token, so tokens per second times the weights' bytes, against this, says how close a
 * decode is to the memory's limit. -1 without Metal or if the buffer can't be allocated. */
double whittle_engine_read_bandwidth(size_t bytes, int reps);

#ifdef __cplusplus
}
#endif

#endif /* WHITTLE_ENGINE_H */
