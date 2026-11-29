/* Whittle engine: the loader, the CPU path and the session API. See whittle_engine.h.
 *
 * The CPU path is the reference: every linear is tg_linear (rotate, code, bit-plane dot, exact),
 * fanned out over the performance cores. The Metal backend (whittle_engine_metal.m) runs the
 * same arithmetic on the GPU and is what a session uses when the engine is opened with
 * whittle_engine_options.backend = 1 (tg_cli --metal). */

#include "whittle_engine.h"

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#if !defined(__APPLE__)
#include <pthread.h>
#endif

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#endif
/* The BPE tokeniser is platform-independent (whittle_bpe.c is compiled + linked
 * on every target), so its header must be too — the engine uses bb_bpe/bb_bpe_*
 * unconditionally, not only on the Metal path. */
#include "whittle_bpe.h"
#if defined(__APPLE__) && !defined(WHITTLE_NO_METAL)
#define WHITTLE_HAVE_METAL 1
#include "whittle_engine_metal.h"
#include <TargetConditionals.h>
#endif

double whittle_engine_read_bandwidth(size_t bytes, int reps) {
#ifdef WHITTLE_HAVE_METAL
    return wm_read_bandwidth(bytes, reps);
#else
    (void)bytes, (void)reps;
    return -1;
#endif
}

/* ---------------------------------------------------------------- f16 -- */

#if defined(__aarch64__)
typedef __fp16 f16_t;
static inline float f16_to_f32(f16_t v) { return (float)v; }
static inline f16_t f32_to_f16(float v) { return (f16_t)v; }
#else
typedef uint16_t f16_t;
static inline float f16_to_f32(f16_t h) {
    /* Generic IEEE 754 half → float (no NaN payload preservation needed —
     * weights are finite by construction). */
    uint32_t sign = (uint32_t)(h >> 15) & 1u;
    uint32_t exp = (uint32_t)(h >> 10) & 0x1fu;
    uint32_t frac = (uint32_t)h & 0x3ffu;
    uint32_t out;
    if (exp == 0) {
        if (frac == 0) {
            out = sign << 31;
        } else { /* subnormal */
            exp = 127 - 15 + 1;
            while ((frac & 0x400u) == 0) {
                frac <<= 1;
                exp--;
            }
            frac &= 0x3ffu;
            out = (sign << 31) | (exp << 23) | (frac << 13);
        }
    } else if (exp == 0x1fu) {
        out = (sign << 31) | (0xffu << 23) | (frac << 13);
    } else {
        out = (sign << 31) | ((exp - 15 + 127) << 23) | (frac << 13);
    }
    float f;
    memcpy(&f, &out, sizeof f);
    return f;
}
static inline f16_t f32_to_f16(float v) {
    /* Generic float → IEEE half, round-to-nearest-even, no NaN payloads. */
    uint32_t x;
    memcpy(&x, &v, sizeof x);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t frac = x & 0x7fffffu;
    if (exp >= 0x1f) return (f16_t)(sign | 0x7c00u); /* overflow → inf */
    if (exp <= 0) {
        if (exp < -10) return (f16_t)sign; /* underflow → zero */
        frac |= 0x800000u;
        const int shift = 14 - exp;
        uint32_t half = frac >> shift;
        if ((frac >> (shift - 1)) & 1u) half++; /* round */
        return (f16_t)(sign | half);
    }
    uint32_t half = (uint32_t)(exp << 10) | (frac >> 13);
    if ((frac >> 12) & 1u) half++; /* round */
    return (f16_t)(sign | half);
}
#endif

/* ------------------------------------------------------------- header -- */

#define BB_MAGIC "WHITLBIN"
#define BB_MAGIC_LEN 8
#define BB_NAME_MAX 96
#define BB_SHAPE_MAX 4

enum bb_dtype { BB_U8, BB_F16, BB_F32, BB_BF16 };

typedef struct {
    char name[BB_NAME_MAX];
    enum bb_dtype dtype;
    int ndim;
    int64_t shape[BB_SHAPE_MAX];
    uint64_t offset;
    uint64_t nbytes;
} bb_tensor;

/* Which tokeniser the vocab arrays describe. Stated in the config rather than
 * sniffed from which tensors are present: "none" is a legitimate export (a
 * checkpoint profiled without a tokeniser) and has to be distinguishable from
 * "should have had one". */
enum bb_tok_kind { BB_TOK_NONE = 0, BB_TOK_BPE = 2 };

/* Byte-level BPE splits the input with a Unicode-property regex before any
 * merging. The engine cannot evaluate one, so it hand-codes a splitter per
 * known pattern and the config names which. The two below differ only in
 * whether combining marks join letter runs — invisible on ASCII, wrong on
 * Devanagari — so there is no default. */
enum bb_pretok { BB_PRETOK_NONE = 0, BB_PRETOK_QWEN2, BB_PRETOK_QWEN3_5 };

typedef struct {
    int n_vocab, n_layer, n_embd, n_head, n_head_kv, n_ff;
    int max_seq_len;
    float rms_norm_eps, rope_theta;
    /* hybrid Qwen3.5 shape */
    int head_dim;           /* explicit (≠ n_embd/n_head); full-attn heads */
    int rotary_dim;         /* partial RoPE: first rotary_dim of head_dim rotated */
    int attn_output_gate;   /* gated attention: q_proj emits query + gate */
    int lin_n_k_heads, lin_n_v_heads, lin_k_dim, lin_v_dim, lin_conv; /* DeltaNet shape */
    int *layer_kinds;       /* n_layer entries (heap): 0=full_attention, 1=linear_attention */
    int n_layer_kinds;
    int *eos_ids;           /* stop tokens from the model's generation_config (heap) */
    int n_eos;
    enum bb_tok_kind tok_kind;
    enum bb_pretok pretok;
    /* config.trit_pack "base3x5" (a version 2 file, tools/whittlebin_dense.py): every ternary
     * linear is `<name>.trits`, dense trits, in place of `<name>.pn` */
    int trit_pack;
} bb_config;

enum { BB_FULL_ATTN = 0, BB_LINEAR_ATTN = 1 };

/* One ternary-grouped linear inside the mmap. */
typedef struct {
    const uint8_t *bits;
    int group_size, n_groups;
    int in_f, out_f;
    /* `bits` holds the (P, N) uint32 mask pairs, one per 32 rotated inputs, or with `trits` set
     * the dense trits, 26 bytes per 128-input group (byte j: trits 5j..5j+4 base 3, least
     * significant first, digit 1 = +1, 2 = -1); `levels` (out, n_groups) u8 and `wscale` (out)
     * f32. */
    int trits;
    const uint8_t *levels;
    const float *wscale;
} wl_lin;

typedef struct {
    int kind; /* BB_FULL_ATTN | BB_LINEAR_ATTN */
    wl_lin attn_q, attn_k, attn_v, attn_output;
    wl_lin ffn_gate, ffn_up, ffn_down;
    const float *attn_norm, *ffn_norm;
    /* full-attention per-head QK-norm weights; NULL on a DeltaNet block */
    const float *attn_q_norm, *attn_k_norm;
    /* hybrid Qwen3.5 Gated-DeltaNet (linear_attention) — set only when kind ==
     * BB_LINEAR_ATTN (NULL/zero otherwise). la_in_a/b are FP gate projections;
     * la_conv is the depthwise causal conv weight; la_norm the gated-RMSNorm weight. */
    wl_lin la_in_qkv, la_in_z, la_out;
    const float *la_in_a, *la_in_b, *la_conv, *la_A_log, *la_dt_bias, *la_norm;
} bb_block;

struct whittle_engine {
    void *map;
    size_t map_size;
    bb_config cfg;
    bb_tensor *tensors;
    int n_tensors;
    wl_lin lm_head_lin;     /* the head, `output` */
    const float *output_norm; /* (n_embd,) */
    /* ternary-grouped: the embedding as the trainer holds it, ternary in the rotated basis --
     * `token_embd.pn`, (P, N) masks as a linear's, and `token_embd.gscale`, f32 per 128-group --
     * in place of the dense bf16 table. A gather decodes the row and rotates it back. */
    const uint32_t *embed_pn;
    const float *embed_gscale;
    /* ternary-grouped: the head plane (a second ternary linear on n_plane vocabulary rows,
     * added to the head's logits in bf16) and the rows it adds to. */
    wl_lin plane_lin;
    /* The MTP head (ternary-grouped models that carry one; Metal only). */
    int has_mtp;
    bb_block mtp_blk;
    wl_lin mtp_fc;
    const float *mtp_norm_e, *mtp_norm_h, *mtp_norm;
    const float *plane_rows;
    int n_plane;
    /* tokenizer.special (optional): 1 = an added token that decodes to nothing; added
     * tokens without it (<think>, <tool_call>) decode to their own text. */
    const uint8_t *tok_special;
    const char *tok_blob, *tok_blob_end;
    bb_block *blocks;
    whittle_engine_options opts;
    int n_threads;    /* resolved from opts.n_threads (0 = auto) */
    void *metal;      /* opts.backend == 1 → GPU decode path */
    /* Images (whittle_engine_set_mrope): the image token and the multimodal RoPE's row and
     * column frequency counts, interleaved; mm_on once set. */
    int mm_on, mm_image_token, mm_sec_h, mm_sec_w;

    /* The byte-level BPE tokeniser (whittle_bpe.c); NULL when the file carries none. */
    int n_pieces;
    const uint8_t *piece_types; /* (n,) 1 normal 2 unk 3 control 6 byte */
    bb_bpe *bpe;
    int bos_id, eos_id, unk_id;
};

/* Vocab-table access, defined with the GEMVs below. */
static void embed_row(const whittle_engine *eng, int32_t token, float *out);
static void lm_head_gemv(const whittle_engine *eng, const float *h, float *logits);
static void tg_set_rotation(const float *signs, float c);
static void tg_trit_lut_init(void);

static void set_err(char *err, size_t err_len, const char *msg) {
    if (err && err_len) snprintf(err, err_len, "%s", msg);
}

/* --- restricted JSON parser ------------------------------------------- *
 * The header is machine-written by the exporter with a known
 * schema: strings never contain escapes, numbers are plain, nesting is
 * fixed. Anything outside that contract is a hard error — fail loudly. */

typedef struct {
    const char *p;
    const char *end;
} js;

static void js_ws(js *j) {
    while (j->p < j->end && (*j->p == ' ' || *j->p == '\t' || *j->p == '\n' || *j->p == ',')) j->p++;
}

static int js_expect(js *j, char c) {
    js_ws(j);
    if (j->p >= j->end || *j->p != c) return -1;
    j->p++;
    return 0;
}

static int js_string(js *j, char *out, size_t out_len) {
    js_ws(j);
    if (j->p >= j->end || *j->p != '"') return -1;
    j->p++;
    size_t n = 0;
    while (j->p < j->end && *j->p != '"') {
        if (*j->p == '\\') return -1; /* writer never emits escapes */
        if (n + 1 >= out_len) return -1;
        out[n++] = *j->p++;
    }
    if (j->p >= j->end) return -1;
    j->p++; /* closing quote */
    out[n] = '\0';
    return 0;
}

static int js_number(js *j, double *out) {
    js_ws(j);
    char *endp = NULL;
    *out = strtod(j->p, &endp);
    if (endp == j->p) return -1;
    j->p = endp;
    return 0;
}

static int js_bool(js *j, int *out) {
    js_ws(j);
    if (j->end - j->p >= 4 && strncmp(j->p, "true", 4) == 0) {
        *out = 1;
        j->p += 4;
        return 0;
    }
    if (j->end - j->p >= 5 && strncmp(j->p, "false", 5) == 0) {
        *out = 0;
        j->p += 5;
        return 0;
    }
    return -1;
}

static int js_peek(js *j) {
    js_ws(j);
    return j->p < j->end ? *j->p : -1;
}

static int parse_layer_types(js *j, bb_config *cfg, char *err, size_t err_len) {
    char sval[32];
    if (js_expect(j, '[')) return -1;
    int cap = 0, cnt = 0;
    int *kinds = NULL;
    while (js_peek(j) != ']') {
        if (js_string(j, sval, sizeof sval)) {
            free(kinds);
            return -1;
        }
        int kind;
        if (strcmp(sval, "full_attention") == 0) {
            kind = BB_FULL_ATTN;
        } else if (strcmp(sval, "linear_attention") == 0) {
            kind = BB_LINEAR_ATTN;
        } else {
            set_err(err, err_len, "unknown layer_type");
            free(kinds);
            return -1;
        }
        if (cnt == cap) {
            cap = cap ? cap * 2 : 8;
            int *nk = realloc(kinds, (size_t)cap * sizeof(int));
            if (!nk) {
                free(kinds);
                return -1;
            }
            kinds = nk;
        }
        kinds[cnt++] = kind;
    }
    j->p++; /* ']' */
    free(cfg->layer_kinds);
    cfg->layer_kinds = kinds;
    cfg->n_layer_kinds = cnt;
    return 0;
}

/* An int array — the model's generation_config eos_token_id(s). js_ws eats the
 * commas, same as parse_layer_types. */
static int parse_eos_ids(js *j, bb_config *cfg) {
    if (js_expect(j, '[')) return -1;
    int cap = 0, cnt = 0;
    int *ids = NULL;
    while (js_peek(j) != ']') {
        double num;
        if (js_number(j, &num)) {
            free(ids);
            return -1;
        }
        if (cnt == cap) {
            cap = cap ? cap * 2 : 4;
            int *ni = realloc(ids, (size_t)cap * sizeof(int));
            if (!ni) {
                free(ids);
                return -1;
            }
            ids = ni;
        }
        ids[cnt++] = (int)num;
    }
    j->p++; /* ']' */
    free(cfg->eos_ids);
    cfg->eos_ids = ids;
    cfg->n_eos = cnt;
    return 0;
}

static int parse_config(js *j, bb_config *cfg, char *err, size_t err_len) {
    char key[64], sval[64];
    int ival;
    double num;
    int seen_arch = 0;
    if (js_expect(j, '{')) return -1;
    while (js_peek(j) != '}') {
        if (js_string(j, key, sizeof key) || js_expect(j, ':')) return -1;
        if (strcmp(key, "bits_layout") == 0) {
            if (js_string(j, sval, sizeof sval)) return -1;
            if (strcmp(sval, "planes") != 0) {
                set_err(err, err_len, "unknown bits_layout");
                return -1;
            }
        } else if (strcmp(key, "quant") == 0) {
            if (js_string(j, sval, sizeof sval)) return -1;
            if (strcmp(sval, "ternary-grouped") != 0) {
                set_err(err, err_len, "config.quant is not ternary-grouped");
                return -1;
            }
        } else if (strcmp(key, "arch") == 0 || strcmp(key, "acts") == 0) {
            if (js_string(j, sval, sizeof sval)) return -1;
            if (strcmp(key, "arch") == 0) {
                /* the hybrid Qwen3.5 layout Whittle models use */
                if (strcmp(sval, "whittle-qwen3.5") != 0) {
                    set_err(err, err_len, "config.arch is not whittle-qwen3.5");
                    return -1;
                }
                seen_arch = 1;
            }
        } else if (strcmp(key, "trit_pack") == 0) {
            if (js_string(j, sval, sizeof sval)) return -1;
            if (strcmp(sval, "base3x5") != 0) {
                set_err(err, err_len, "unknown config.trit_pack");
                return -1;
            }
            cfg->trit_pack = 1;
        } else if (strcmp(key, "tokenizer_kind") == 0) {
            if (js_string(j, sval, sizeof sval)) return -1;
            if (strcmp(sval, "none") == 0) cfg->tok_kind = BB_TOK_NONE;
            else if (strcmp(sval, "bpe") == 0) cfg->tok_kind = BB_TOK_BPE;
            else {
                set_err(err, err_len, "config.tokenizer_kind is not none/bpe");
                return -1;
            }
        } else if (strcmp(key, "tokenizer_pretok") == 0) {
            if (js_string(j, sval, sizeof sval)) return -1;
            if (strcmp(sval, "qwen2") == 0) cfg->pretok = BB_PRETOK_QWEN2;
            else if (strcmp(sval, "qwen3.5") == 0) cfg->pretok = BB_PRETOK_QWEN3_5;
            else {
                /* Loud, because the alternative is tokenising with the wrong
                 * splitter and producing ids that are almost right. */
                set_err(err, err_len, "config.tokenizer_pretok is not qwen2/qwen3.5");
                return -1;
            }
        } else if (strcmp(key, "swap_embeddings") == 0) {
            if (js_bool(j, &ival)) return -1;
            if (ival) { /* the embedding is dense bf16 or token_embd.pn, never the packed table */
                set_err(err, err_len, "config.swap_embeddings is set");
                return -1;
            }
        } else if (strcmp(key, "swap_lm_head") == 0) {
            if (js_bool(j, &ival)) return -1;
            if (!ival) { /* the head is a ternary-grouped linear, `output` */
                set_err(err, err_len, "config.swap_lm_head is not set");
                return -1;
            }
        } else if (strcmp(key, "attn_output_gate") == 0) {
            if (js_bool(j, &ival)) return -1;
            cfg->attn_output_gate = ival;
        } else if (strcmp(key, "layer_types") == 0) {
            if (parse_layer_types(j, cfg, err, err_len)) return -1;
        } else if (strcmp(key, "eos_ids") == 0) {
            if (parse_eos_ids(j, cfg)) return -1;
        } else if (js_number(j, &num)) {
            return -1;
        } else if (strcmp(key, "n_vocab") == 0) {
            cfg->n_vocab = (int)num;
        } else if (strcmp(key, "n_layer") == 0) {
            cfg->n_layer = (int)num;
        } else if (strcmp(key, "n_embd") == 0) {
            cfg->n_embd = (int)num;
        } else if (strcmp(key, "n_head") == 0) {
            cfg->n_head = (int)num;
        } else if (strcmp(key, "n_head_kv") == 0) {
            cfg->n_head_kv = (int)num;
        } else if (strcmp(key, "n_ff") == 0) {
            cfg->n_ff = (int)num;
        } else if (strcmp(key, "num_kernels") == 0) {
            if ((int)num != 1) {
                set_err(err, err_len, "config.num_kernels is not 1");
                return -1;
            }
        } else if (strcmp(key, "group_size") == 0) {
            if ((int)num != 128) {
                set_err(err, err_len, "config.group_size is not 128");
                return -1;
            }
        } else if (strcmp(key, "max_seq_len") == 0) {
            cfg->max_seq_len = (int)num;
        } else if (strcmp(key, "rms_norm_eps") == 0) {
            cfg->rms_norm_eps = (float)num;
        } else if (strcmp(key, "rope_theta") == 0) {
            cfg->rope_theta = (float)num;
        } else if (strcmp(key, "head_dim") == 0) {
            cfg->head_dim = (int)num;
        } else if (strcmp(key, "rotary_dim") == 0) {
            cfg->rotary_dim = (int)num;
        } else if (strcmp(key, "linear_num_key_heads") == 0) {
            cfg->lin_n_k_heads = (int)num;
        } else if (strcmp(key, "linear_num_value_heads") == 0) {
            cfg->lin_n_v_heads = (int)num;
        } else if (strcmp(key, "linear_key_head_dim") == 0) {
            cfg->lin_k_dim = (int)num;
        } else if (strcmp(key, "linear_value_head_dim") == 0) {
            cfg->lin_v_dim = (int)num;
        } else if (strcmp(key, "linear_conv_kernel_dim") == 0) {
            cfg->lin_conv = (int)num;
        } else {
            set_err(err, err_len, "unknown config key — exporter/engine drift");
            return -1;
        }
    }
    j->p++; /* '}' */
    if (!seen_arch) {
        set_err(err, err_len, "config.arch missing");
        return -1;
    }
    return 0;
}

static int parse_tensor(js *j, bb_tensor *t) {
    char key[64], sval[16];
    double num;
    if (js_expect(j, '{')) return -1;
    while (js_peek(j) != '}') {
        if (js_string(j, key, sizeof key) || js_expect(j, ':')) return -1;
        if (strcmp(key, "name") == 0) {
            if (js_string(j, t->name, sizeof t->name)) return -1;
        } else if (strcmp(key, "dtype") == 0) {
            if (js_string(j, sval, sizeof sval)) return -1;
            if (strcmp(sval, "u8") == 0) t->dtype = BB_U8;
            else if (strcmp(sval, "f16") == 0) t->dtype = BB_F16;
            else if (strcmp(sval, "f32") == 0) t->dtype = BB_F32;
            else if (strcmp(sval, "bf16") == 0) t->dtype = BB_BF16;
            else return -1;
        } else if (strcmp(key, "shape") == 0) {
            if (js_expect(j, '[')) return -1;
            t->ndim = 0;
            while (js_peek(j) != ']') {
                if (t->ndim >= BB_SHAPE_MAX || js_number(j, &num)) return -1;
                t->shape[t->ndim++] = (int64_t)num;
            }
            j->p++; /* ']' */
        } else if (strcmp(key, "offset") == 0) {
            if (js_number(j, &num)) return -1;
            t->offset = (uint64_t)num;
        } else if (strcmp(key, "nbytes") == 0) {
            if (js_number(j, &num)) return -1;
            t->nbytes = (uint64_t)num;
        } else {
            return -1;
        }
    }
    j->p++; /* '}' */
    return 0;
}

static int parse_header(whittle_engine *eng, const char *json, size_t len,
                        char *err, size_t err_len) {
    js j = {json, json + len};
    double num;
    char key[64];
    int version = 0;
    if (js_expect(&j, '{')) goto fail;
    while (js_peek(&j) != '}') {
        if (js_string(&j, key, sizeof key) || js_expect(&j, ':')) goto fail;
        if (strcmp(key, "version") == 0) {
            /* 1: the linears as (P, N) masks (WTG2_0); 2: as dense trits (WTG1_0, config.trit_pack) */
            if (js_number(&j, &num) || ((int)num != 1 && (int)num != 2)) {
                set_err(err, err_len, "unsupported whittle_bin version");
                return -1;
            }
            version = (int)num;
        } else if (strcmp(key, "config") == 0) {
            if (parse_config(&j, &eng->cfg, err, err_len)) {
                if (err && !err[0]) set_err(err, err_len, "bad config block");
                return -1;
            }
        } else if (strcmp(key, "tensors") == 0) {
            if (js_expect(&j, '[')) goto fail;
            int cap = 64;
            eng->tensors = malloc((size_t)cap * sizeof(bb_tensor));
            if (!eng->tensors) goto fail;
            while (js_peek(&j) != ']') {
                if (eng->n_tensors == cap) {
                    cap *= 2;
                    bb_tensor *grown = realloc(eng->tensors, (size_t)cap * sizeof(bb_tensor));
                    if (!grown) goto fail;
                    eng->tensors = grown;
                }
                bb_tensor *t = &eng->tensors[eng->n_tensors];
                memset(t, 0, sizeof *t);
                if (parse_tensor(&j, t)) goto fail;
                eng->n_tensors++;
            }
            j.p++; /* ']' */
        } else {
            goto fail;
        }
    }
    if ((version == 2) != (eng->cfg.trit_pack != 0)) {
        set_err(err, err_len, version == 2 ? "whittle_bin version 2 without config.trit_pack"
                                           : "config.trit_pack needs whittle_bin version 2");
        return -1;
    }
    return 0;
fail:
    set_err(err, err_len, "malformed whittle_bin header JSON");
    return -1;
}

/* ------------------------------------------------------ tensor lookup -- */

static const bb_tensor *find_entry(const whittle_engine *eng, const char *name,
                                   enum bb_dtype dtype) {
    for (int i = 0; i < eng->n_tensors; i++) {
        const bb_tensor *t = &eng->tensors[i];
        if (strcmp(t->name, name) == 0) {
            if (t->dtype != dtype) return NULL;
            if (t->offset + t->nbytes > eng->map_size) return NULL;
            return t;
        }
    }
    return NULL;
}

static const void *find_tensor(const whittle_engine *eng, const char *name,
                               enum bb_dtype dtype) {
    const bb_tensor *t = find_entry(eng, name, dtype);
    return t ? (const uint8_t *)eng->map + t->offset : NULL;
}

/* find_tensor that also requires the tensor to be exactly `nbytes` long, for
 * tensors whose size the reader derives from other fields rather than its shape. */
static const void *find_sized(const whittle_engine *eng, const char *name,
                              enum bb_dtype dtype, uint64_t nbytes) {
    const bb_tensor *t = find_entry(eng, name, dtype);
    return t && t->nbytes == nbytes ? (const uint8_t *)eng->map + t->offset : NULL;
}

/* Ternary-grouped linear: `.pn` (P, N) masks, 2 bits per weight, or on a trit_pack file
 * `.trits`, 26 bytes per 128-input group; `.levels` u8 per 128-input group; `.wscale` f32 per
 * row. */
static int find_tg_lin(whittle_engine *eng, const char *prefix, int in_f, int out_f,
                       wl_lin *out) {
    char name[BB_NAME_MAX];
    memset(out, 0, sizeof *out);
    if (in_f <= 0 || out_f <= 0 || in_f % 512) return -1;
    const uint64_t rows = (uint64_t)out_f;
    out->trits = eng->cfg.trit_pack;
    snprintf(name, sizeof name, out->trits ? "%s.trits" : "%s.pn", prefix);
    out->bits = find_sized(eng, name, BB_U8,
                           out->trits ? rows * (uint64_t)(in_f / 128) * 26 : rows * (uint64_t)in_f / 4);
    snprintf(name, sizeof name, "%s.levels", prefix);
    out->levels = find_sized(eng, name, BB_U8, rows * (uint64_t)(in_f / 128));
    snprintf(name, sizeof name, "%s.wscale", prefix);
    out->wscale = find_sized(eng, name, BB_F32, rows * 4);
    out->in_f = in_f;
    out->out_f = out_f;
    out->group_size = 128;
    out->n_groups = in_f / 128;
    return out->bits && out->levels && out->wscale ? 0 : -1;
}

static int find_lin(whittle_engine *eng, const char *prefix, int in_f,
                     int out_f, wl_lin *out) {
    return find_tg_lin(eng, prefix, in_f, out_f, out);
}

/* One decoder block's tensors under `base` ("blk.N", or "mtp.blk.0" for the MTP head's
 * layer). 0 when every tensor the block's kind needs is present. */
static int load_block(whittle_engine *eng, bb_block *b, const char *base, int kind) {
    const bb_config *c = &eng->cfg;
    char prefix[BB_NAME_MAX], name[BB_NAME_MAX];
    int ok = 1;
    {
        b->kind = kind;
        if (b->kind == BB_FULL_ATTN) {
            const int hd = c->head_dim;
            const int q_out = c->attn_output_gate ? 2 * c->n_head * hd : c->n_head * hd;
            const int kv_out = c->n_head_kv * hd;
            const int attn_in = c->n_head * hd;
            snprintf(prefix, sizeof prefix, "%s.attn_q", base);
            ok &= find_lin(eng, prefix, c->n_embd, q_out, &b->attn_q) == 0;
            snprintf(prefix, sizeof prefix, "%s.attn_k", base);
            ok &= find_lin(eng, prefix, c->n_embd, kv_out, &b->attn_k) == 0;
            snprintf(prefix, sizeof prefix, "%s.attn_v", base);
            ok &= find_lin(eng, prefix, c->n_embd, kv_out, &b->attn_v) == 0;
            snprintf(prefix, sizeof prefix, "%s.attn_output", base);
            ok &= find_lin(eng, prefix, attn_in, c->n_embd, &b->attn_output) == 0;
            snprintf(name, sizeof name, "%s.attn_q_norm.weight", base);
            b->attn_q_norm = find_tensor(eng, name, BB_F32);
            snprintf(name, sizeof name, "%s.attn_k_norm.weight", base);
            b->attn_k_norm = find_tensor(eng, name, BB_F32);
            ok &= b->attn_q_norm != NULL && b->attn_k_norm != NULL;
        } else { /* BB_LINEAR_ATTN — Gated-DeltaNet */
            const int key_dim = c->lin_n_k_heads * c->lin_k_dim;
            const int value_dim = c->lin_n_v_heads * c->lin_v_dim;
            const int qkv_out = 2 * key_dim + value_dim;
            snprintf(prefix, sizeof prefix, "%s.la_in_qkv", base);
            ok &= find_lin(eng, prefix, c->n_embd, qkv_out, &b->la_in_qkv) == 0;
            snprintf(prefix, sizeof prefix, "%s.la_in_z", base);
            ok &= find_lin(eng, prefix, c->n_embd, value_dim, &b->la_in_z) == 0;
            snprintf(prefix, sizeof prefix, "%s.la_out", base);
            ok &= find_lin(eng, prefix, value_dim, c->n_embd, &b->la_out) == 0;
            snprintf(name, sizeof name, "%s.la_in_a.weight", base);
            b->la_in_a = find_tensor(eng, name, BB_F32);
            snprintf(name, sizeof name, "%s.la_in_b.weight", base);
            b->la_in_b = find_tensor(eng, name, BB_F32);
            snprintf(name, sizeof name, "%s.la_conv.weight", base);
            b->la_conv = find_tensor(eng, name, BB_F32);
            snprintf(name, sizeof name, "%s.la_A_log", base);
            b->la_A_log = find_tensor(eng, name, BB_F32);
            snprintf(name, sizeof name, "%s.la_dt_bias", base);
            b->la_dt_bias = find_tensor(eng, name, BB_F32);
            snprintf(name, sizeof name, "%s.la_norm.weight", base);
            b->la_norm = find_tensor(eng, name, BB_F32);
            ok &= b->la_in_a && b->la_in_b && b->la_conv && b->la_A_log &&
                  b->la_dt_bias && b->la_norm;
        }
    }
    snprintf(prefix, sizeof prefix, "%s.ffn_gate", base);
    ok &= find_lin(eng, prefix, c->n_embd, c->n_ff, &b->ffn_gate) == 0;
    snprintf(prefix, sizeof prefix, "%s.ffn_up", base);
    ok &= find_lin(eng, prefix, c->n_embd, c->n_ff, &b->ffn_up) == 0;
    snprintf(prefix, sizeof prefix, "%s.ffn_down", base);
    ok &= find_lin(eng, prefix, c->n_ff, c->n_embd, &b->ffn_down) == 0;
    snprintf(name, sizeof name, "%s.attn_norm.weight", base);
    b->attn_norm = find_tensor(eng, name, BB_F32);
    snprintf(name, sizeof name, "%s.ffn_norm.weight", base);
    b->ffn_norm = find_tensor(eng, name, BB_F32);
    return ok && b->attn_norm && b->ffn_norm ? 0 : -1;
}

/* --------------------------------------------------------------- open -- */

void whittle_engine_options_init(whittle_engine_options *opts) {
    memset(opts, 0, sizeof *opts);
    opts->metal_concurrent = 1;
}

whittle_engine *whittle_engine_open_ex(const char *path,
                                 const whittle_engine_options *opts,
                                 char *err, size_t err_len) {
    if (err && err_len) err[0] = '\0';
    whittle_engine *eng = calloc(1, sizeof *eng);
    if (!eng) {
        set_err(err, err_len, "out of memory");
        return NULL;
    }
    eng->bos_id = eng->eos_id = eng->unk_id = -1; /* -1 until a tokeniser sets them */

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        set_err(err, err_len, "cannot open file");
        goto fail;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < BB_MAGIC_LEN + 8) {
        set_err(err, err_len, "file too small for whittle_bin magic");
        close(fd);
        goto fail;
    }
    eng->map_size = (size_t)st.st_size;
    eng->map = mmap(NULL, eng->map_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (eng->map == MAP_FAILED) {
        eng->map = NULL;
        set_err(err, err_len, "mmap failed");
        goto fail;
    }

    const uint8_t *base = eng->map;
    if (memcmp(base, BB_MAGIC, BB_MAGIC_LEN) != 0) {
        set_err(err, err_len, "bad magic — not a whittle_bin file");
        goto fail;
    }
    uint64_t header_len = 0;
    memcpy(&header_len, base + BB_MAGIC_LEN, sizeof header_len);
    if (BB_MAGIC_LEN + 8 + header_len > eng->map_size) {
        set_err(err, err_len, "header length exceeds file size");
        goto fail;
    }
    if (parse_header(eng, (const char *)base + BB_MAGIC_LEN + 8,
                     (size_t)header_len, err, err_len)) {
        goto fail;
    }

    const bb_config *c = &eng->cfg;
    if (c->n_layer <= 0 || c->n_embd <= 0 || c->n_head <= 0 || c->n_vocab <= 0 ||
        c->n_ff <= 0 || c->max_seq_len <= 0) {
        set_err(err, err_len, "incomplete config");
        goto fail;
    }
    {
        if (c->head_dim <= 0 || c->rotary_dim <= 0 || c->rotary_dim % 2 != 0 ||
            c->n_head_kv <= 0 || c->n_head % c->n_head_kv != 0) {
            set_err(err, err_len, "invalid hybrid Qwen3.5 attention shape");
            goto fail;
        }
        if (c->n_layer_kinds != c->n_layer) {
            set_err(err, err_len, "layer_types count != n_layer");
            goto fail;
        }
        int has_linear = 0;
        for (int i = 0; i < c->n_layer; i++)
            if (c->layer_kinds[i] == BB_LINEAR_ATTN) has_linear = 1;
        if (has_linear && (c->lin_n_k_heads <= 0 || c->lin_n_v_heads <= 0 ||
                           c->lin_k_dim <= 0 || c->lin_v_dim <= 0 || c->lin_conv <= 0 ||
                           c->lin_n_v_heads % c->lin_n_k_heads != 0)) {
            set_err(err, err_len, "invalid hybrid Qwen3.5 DeltaNet shape");
            goto fail;
        }
    }

    if (c->trit_pack) tg_trit_lut_init();
    if (find_tg_lin(eng, "output", c->n_embd, c->n_vocab, &eng->lm_head_lin)) {
        set_err(err, err_len, "the head (output.pn or .trits, .levels, .wscale) is missing or mis-sized");
        goto fail;
    }
    {
        const uint64_t v = (uint64_t)c->n_vocab, d = (uint64_t)c->n_embd;
        eng->embed_pn = find_sized(eng, "token_embd.pn", BB_U8, v * d / 4);
        eng->embed_gscale = find_sized(eng, "token_embd.gscale", BB_F32, v * (d / 128) * 4);
        if (d % 512 || !eng->embed_pn || !eng->embed_gscale) {
            set_err(err, err_len,
                    "the ternary embedding (token_embd.pn, .gscale) is missing or mis-sized");
            goto fail;
        }
    }
    {
        const bb_tensor *rows = find_entry(eng, "output_plane.rows", BB_F32);
        const float *signs = find_sized(eng, "rot.signs", BB_F32, 512 * sizeof(float));
        const float *scale = find_sized(eng, "rot.scale", BB_F32, sizeof(float));
        if (!rows || !signs || !scale || rows->ndim != 1 ||
            rows->nbytes != rows->shape[0] * sizeof(float) ||
            find_tg_lin(eng, "output_plane", c->n_embd, (int)rows->shape[0], &eng->plane_lin)) {
            set_err(err, err_len, "ternary-grouped: missing head plane or rotation tensors");
            goto fail;
        }
        eng->plane_rows = (const float *)((const uint8_t *)eng->map + rows->offset);
        eng->n_plane = (int)rows->shape[0];
        for (int i = 0; i < eng->n_plane; i++)
            if (eng->plane_rows[i] < 0 || eng->plane_rows[i] >= (float)c->n_vocab) {
                set_err(err, err_len, "ternary-grouped: head plane row out of range");
                goto fail;
            }
        tg_set_rotation(signs, scale[0]);
    }
    eng->output_norm = find_tensor(eng, "output_norm.weight", BB_F32);
    if (!eng->output_norm) {
        set_err(err, err_len, "missing output_norm.weight");
        goto fail;
    }

    eng->blocks = calloc((size_t)c->n_layer, sizeof(bb_block));
    if (!eng->blocks) {
        set_err(err, err_len, "out of memory");
        goto fail;
    }
    for (int i = 0; i < c->n_layer; i++) {
        bb_block *b = &eng->blocks[i];
        char base[32];
        snprintf(base, sizeof base, "blk.%d", i);
        if (load_block(eng, b, base, c->layer_kinds[i])) {
            set_err(err, err_len, "missing block tensors");
            goto fail;
        }
    }

    if (find_entry(eng, c->trit_pack ? "mtp.fc.trits" : "mtp.fc.pn", BB_U8)) {
        eng->mtp_norm_e = find_tensor(eng, "mtp.pre_fc_norm_embedding.weight", BB_F32);
        eng->mtp_norm_h = find_tensor(eng, "mtp.pre_fc_norm_hidden.weight", BB_F32);
        eng->mtp_norm = find_tensor(eng, "mtp.norm.weight", BB_F32);
        if (find_tg_lin(eng, "mtp.fc", 2 * c->n_embd, c->n_embd, &eng->mtp_fc) ||
            load_block(eng, &eng->mtp_blk, "mtp.blk.0", BB_FULL_ATTN) || !eng->mtp_norm_e ||
            !eng->mtp_norm_h || !eng->mtp_norm) {
            set_err(err, err_len, "incomplete MTP head tensors");
            goto fail;
        }
        eng->has_mtp = 1;
    }

    if (opts) {
        eng->opts = *opts;
    } else {
        whittle_engine_options_init(&eng->opts);
    }

    eng->n_threads = 1;
#if defined(__APPLE__)
    {
        int ncpu = 0;
        size_t len = sizeof ncpu;
        /* Performance cores only — E-cores add latency jitter to the
         * barrier at GEMV sizes; revisit when chasing sustained-load wins. */
        if (sysctlbyname("hw.perflevel0.physicalcpu", &ncpu, &len, NULL, 0) != 0 ||
            ncpu <= 0) {
            ncpu = (int)sysconf(_SC_NPROCESSORS_ONLN);
        }
        if (ncpu > 0) eng->n_threads = ncpu;
    }
#else
    {
        /* Linux/x86: no perf/efficiency split to reason about — take every
         * online CPU. parallel_rows fans the row range across pthreads. */
        const long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        if (ncpu > 1) eng->n_threads = (int)ncpu;
    }
#endif
    if (eng->opts.n_threads > 0) eng->n_threads = eng->opts.n_threads;

    /* Two shapes the shaders cannot express, refused at open rather than computed wrong. */
#if defined(WHITTLE_HAVE_METAL)
    if (eng->opts.backend == 1) {
        /* head_dim·n_head == n_embd because the stepper's o_proj input and the
         * residual share the n_embd-sized buffers. */
        if (c->head_dim * c->n_head != c->n_embd) {
            set_err(err, err_len,
                    "metal backend needs head_dim*n_head == n_embd on hybrid Qwen3.5");
            goto fail;
        }
        /* The conv1d kernel holds the (w-1)-column history in registers, so the
         * width is a compile-time bound in the shader. Qwen3.5 uses 4. */
        if (c->lin_conv > WM_DN_CONV_MAX) {
            set_err(err, err_len,
                    "metal backend: DeltaNet conv width exceeds the shader's bound");
            goto fail;
        }
    }
#endif
    if (eng->opts.backend == 1) {
#if defined(WHITTLE_HAVE_METAL)
        const uint8_t *base = eng->map;
        wm_config mc = {
            .n_layer = c->n_layer,
            .n_embd = c->n_embd,
            .n_head = c->n_head,
            .n_ff = c->n_ff,
            .n_vocab = c->n_vocab,
            .n_head_kv = c->n_head_kv,
            .head_dim = c->head_dim,
            .attn_output_gate = c->attn_output_gate,
            .rotary_dim = c->rotary_dim,
            .lin_n_k_heads = c->lin_n_k_heads,
            .lin_n_v_heads = c->lin_n_v_heads,
            .lin_k_dim = c->lin_k_dim,
            .lin_v_dim = c->lin_v_dim,
            .lin_conv = c->lin_conv,
            .concurrent = eng->opts.metal_concurrent,
            .trit_pack = c->trit_pack,
            .rms_eps = c->rms_norm_eps,
            .rope_theta = c->rope_theta,
            .output_norm_off = (uint64_t)((const uint8_t *)eng->output_norm - base),
        };
        wm_block *mblocks = malloc((size_t)(c->n_layer + 1) * sizeof(wm_block));
        if (!mblocks) {
            set_err(err, err_len, "out of memory");
            goto fail;
        }
        /* A block's attention half is populated according to its kind: the
         * la_* linears exist only on BB_LINEAR_ATTN and attn_q/k/v/output only
         * on BB_FULL_ATTN, so mapping all eleven unconditionally would take
         * (NULL - base) for the absent ones. mblocks is malloc'd, hence the
         * explicit zeroing rather than relying on the unset half being clean. */
#define WM_MAP_LIN(dstp, srcp)                                                     \
    do {                                                                           \
        wm_lin *dl_ = (dstp);                                                      \
        const wl_lin *sl_ = (srcp);                                              \
        dl_->bits_off = (uint64_t)((const uint8_t *)sl_->bits - base);             \
        dl_->alpha_off = (uint64_t)((const uint8_t *)sl_->levels - base);          \
        dl_->wscale_off = (uint64_t)((const uint8_t *)sl_->wscale - base);         \
        dl_->in_f = sl_->in_f;                                                     \
        dl_->out_f = sl_->out_f;                                                   \
        dl_->group_size = sl_->group_size;                                         \
        dl_->n_groups = sl_->n_groups;                                             \
    } while (0)
#define WM_OFF(p) ((p) ? (uint64_t)((const uint8_t *)(p) - base) : 0)
        int n_lin_blocks = 0;
        for (int i = 0; i < c->n_layer; i++) {
            const bb_block *b = &eng->blocks[i];
            memset(&mblocks[i], 0, sizeof mblocks[i]);
            WM_MAP_LIN(&mblocks[i].ffn_gate, &b->ffn_gate);
            WM_MAP_LIN(&mblocks[i].ffn_up, &b->ffn_up);
            WM_MAP_LIN(&mblocks[i].ffn_down, &b->ffn_down);
            mblocks[i].attn_norm_off = WM_OFF(b->attn_norm);
            mblocks[i].ffn_norm_off = WM_OFF(b->ffn_norm);
            mblocks[i].kind = b->kind == BB_LINEAR_ATTN ? WM_LINEAR_ATTN : WM_FULL_ATTN;
            if (b->kind == BB_LINEAR_ATTN) {
                n_lin_blocks++;
                WM_MAP_LIN(&mblocks[i].la_in_qkv, &b->la_in_qkv);
                WM_MAP_LIN(&mblocks[i].la_in_z, &b->la_in_z);
                WM_MAP_LIN(&mblocks[i].la_out, &b->la_out);
                mblocks[i].la_in_a_off = WM_OFF(b->la_in_a);
                mblocks[i].la_in_b_off = WM_OFF(b->la_in_b);
                mblocks[i].la_conv_off = WM_OFF(b->la_conv);
                mblocks[i].la_A_log_off = WM_OFF(b->la_A_log);
                mblocks[i].la_dt_bias_off = WM_OFF(b->la_dt_bias);
                mblocks[i].la_norm_off = WM_OFF(b->la_norm);
            } else {
                WM_MAP_LIN(&mblocks[i].attn_q, &b->attn_q);
                WM_MAP_LIN(&mblocks[i].attn_k, &b->attn_k);
                WM_MAP_LIN(&mblocks[i].attn_v, &b->attn_v);
                WM_MAP_LIN(&mblocks[i].attn_output, &b->attn_output);
                mblocks[i].attn_q_norm_off = WM_OFF(b->attn_q_norm);
                mblocks[i].attn_k_norm_off = WM_OFF(b->attn_k_norm);
            }
        }
        mc.lin_layers = n_lin_blocks;
        WM_MAP_LIN(&mc.lm_head_lin, &eng->lm_head_lin);
        {
            WM_MAP_LIN(&mc.plane_lin, &eng->plane_lin);
            mc.plane_rows_off = WM_OFF(eng->plane_rows);
            mc.tg_signs_off = WM_OFF(find_tensor(eng, "rot.signs", BB_F32));
            mc.tg_rot_c = *(const float *)find_tensor(eng, "rot.scale", BB_F32);
            mc.embed_pn_off = WM_OFF(eng->embed_pn);
            mc.embed_gscale_off = WM_OFF(eng->embed_gscale);
        }
        if (eng->has_mtp) {
            /* The head's layer rides as blocks[n_layer], its KV cache slot n_layer. */
            wm_block *mb = &mblocks[c->n_layer];
            const bb_block *b = &eng->mtp_blk;
            memset(mb, 0, sizeof *mb);
            mb->kind = WM_FULL_ATTN;
            WM_MAP_LIN(&mb->attn_q, &b->attn_q);
            WM_MAP_LIN(&mb->attn_k, &b->attn_k);
            WM_MAP_LIN(&mb->attn_v, &b->attn_v);
            WM_MAP_LIN(&mb->attn_output, &b->attn_output);
            WM_MAP_LIN(&mb->ffn_gate, &b->ffn_gate);
            WM_MAP_LIN(&mb->ffn_up, &b->ffn_up);
            WM_MAP_LIN(&mb->ffn_down, &b->ffn_down);
            mb->attn_norm_off = WM_OFF(b->attn_norm);
            mb->ffn_norm_off = WM_OFF(b->ffn_norm);
            mb->attn_q_norm_off = WM_OFF(b->attn_q_norm);
            mb->attn_k_norm_off = WM_OFF(b->attn_k_norm);
            WM_MAP_LIN(&mc.mtp_fc, &eng->mtp_fc);
            mc.mtp_norm_e_off = WM_OFF(eng->mtp_norm_e);
            mc.mtp_norm_h_off = WM_OFF(eng->mtp_norm_h);
            mc.mtp_norm_off = WM_OFF(eng->mtp_norm);
            mc.has_mtp = 1;
            mc.mtp_window = 4096; /* the trainer's drafter window */
        }
#undef WM_MAP_LIN
#undef WM_OFF
        eng->metal = whittle_metal_create(eng->map, eng->map_size, &mc, mblocks,
                                       err, err_len);
        free(mblocks);
        if (!eng->metal) {
            if (err && !err[0]) set_err(err, err_len, "metal backend init failed");
            goto fail; /* explicit request — fail loud, no silent CPU fallback */
        }
#else
        set_err(err, err_len, "backend 1 (Metal) asked for, but built without Metal");
        goto fail;
#endif
    }

    /* The byte-level BPE tokeniser (whittle_bpe.c), when the file carries one. */
    if (c->tok_kind == BB_TOK_BPE) {
        const bb_tensor *types_t = find_entry(eng, "tokenizer.types", BB_U8);
        const bb_tensor *blob_t = find_entry(eng, "tokenizer.pieces", BB_U8);
        const bb_tensor *merges_t = find_entry(eng, "tokenizer.merges", BB_F32);
        const float *special = find_tensor(eng, "tokenizer.special_ids", BB_F32);
        if (!types_t || !blob_t || !merges_t || !special) {
            set_err(err, err_len,
                    "config says tokenizer_kind=bpe but the tokenizer arrays are incomplete");
            goto fail;
        }
        const int n = (int)types_t->shape[0];
        /* A tokeniser wider than the logit row would let a prompt encode to an
         * id past the embedding table's end. Fewer is normal — Qwen3.5 pads
         * 248320 rows over 248070 pieces. */
        if (n > c->n_vocab) {
            set_err(err, err_len, "tokenizer has more pieces than the model has vocabulary");
            goto fail;
        }
        eng->piece_types = (const uint8_t *)eng->map + types_t->offset;
        eng->bpe = bb_bpe_new((const uint8_t *)eng->map + blob_t->offset, blob_t->nbytes, n,
                              eng->piece_types,
                              (const float *)((const uint8_t *)eng->map + merges_t->offset),
                              (int)merges_t->shape[0], (int)c->pretok, err, err_len);
        if (!eng->bpe) {
            if (err && !err[0]) set_err(err, err_len, "bpe tokeniser init failed");
            goto fail;
        }
        eng->n_pieces = n;
        eng->bos_id = (int)special[0];
        eng->eos_id = (int)special[1];
        eng->unk_id = (int)special[2];
        const bb_tensor *sp_t = find_entry(eng, "tokenizer.special", BB_U8);
        if (sp_t && (int)sp_t->nbytes == n) {
            eng->tok_special = (const uint8_t *)eng->map + sp_t->offset;
            eng->tok_blob = (const char *)eng->map + blob_t->offset;
            eng->tok_blob_end = eng->tok_blob + blob_t->nbytes;
        }
        return eng;
    }

    return eng;

fail:
    whittle_engine_free(eng);
    return NULL;
}

void whittle_engine_free(whittle_engine *eng) {
    if (!eng) return;
#if defined(WHITTLE_HAVE_METAL)
    if (eng->metal) whittle_metal_destroy(eng->metal);
#endif
    if (eng->map) munmap(eng->map, eng->map_size);
    free(eng->tensors);
    free(eng->blocks);
    free(eng->cfg.layer_kinds);
    free(eng->cfg.eos_ids);
    bb_bpe_free(eng->bpe);
    free(eng);
}

int whittle_engine_n_vocab(const whittle_engine *eng) { return eng->cfg.n_vocab; }
int whittle_engine_max_seq_len(const whittle_engine *eng) { return eng->cfg.max_seq_len; }

int whittle_engine_is_eos(const whittle_engine *eng, int32_t id) {
    for (int i = 0; i < eng->cfg.n_eos; i++) {
        if (eng->cfg.eos_ids[i] == (int)id) return 1;
    }
    /* Fall back to the tokeniser's eos when the file carries no eos_ids
     * (older exports, or a non-generation checkpoint). */
    return eng->eos_id >= 0 && (int)id == eng->eos_id;
}

/* ------------------------------------------------------------ forward -- */

/* ---------------------------------------------- ternary-grouped (TG) -- *
 * The trainer's served linear: the input rounded to bf16 as the trainer's activations are, rotated a
 * 512-block at a time by the bf16 Hadamard bf16(c * FWHT(signs . x)), coded per row as
 * s = 6 sqrt(sum xr^2 / K) / 127, q = rint(xr / s) in [-127, 127]; then the exact integer dot
 * against T * L and y = bf16(f32(acc) * s * g). The dot runs on bit planes of q: with P, N the
 * weight's +1 / -1 masks over 32 inputs and P', N' swapped where q < 0, a 32-input dot is
 * sum_b 2^b (popc(P' & M_b) - popc(N' & M_b)), M_b bit b of |q|. */
static float g_tg_signs[512], g_tg_c;

static void tg_set_rotation(const float *signs, float c) {
    memcpy(g_tg_signs, signs, sizeof g_tg_signs);
    g_tg_c = c;
}

static inline float tg_rbf(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return x;
    u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    memcpy(&x, &u, 4);
    return x;
}

/* One row x[0..k) -> bit planes pl[k/32][8] (S, M_0..M_6) and the code's scale; xr is k
 * floats of scratch. */
static float tg_code_row(const float *x, int k, uint32_t *pl, float *xr) {
    float ss = 0.0f;
    for (int b0 = 0; b0 < k; b0 += 512) {
        float *buf = xr + b0;
        for (int i = 0; i < 512; i++) buf[i] = tg_rbf(x[b0 + i]) * g_tg_signs[i];
        for (int h = 1; h < 512; h <<= 1)
            for (int i = 0; i < 512; i += h << 1)
                for (int j = i; j < i + h; j++) {
                    const float a = buf[j], b = buf[j + h];
                    buf[j] = a + b;
                    buf[j + h] = a - b;
                }
        for (int i = 0; i < 512; i++) {
            buf[i] = tg_rbf(buf[i] * g_tg_c);
            ss += buf[i] * buf[i];
        }
    }
    const float s = ss > 0.0f ? (6.0f * sqrtf(ss / (float)k)) / 127.0f : 1.0f;
    for (int c0 = 0; c0 < k; c0 += 32) {
        uint32_t *w = pl + (size_t)(c0 / 32) * 8;
        memset(w, 0, 8 * sizeof *w);
        for (int j = 0; j < 32; j++) {
            float qv = rintf(xr[c0 + j] / s);
            qv = qv > 127.0f ? 127.0f : qv < -127.0f ? -127.0f : qv;
            const int q = (int)qv, a = q < 0 ? -q : q;
            if (q < 0) w[0] |= 1u << j;
            for (int bb = 0; bb < 7; bb++)
                if ((a >> bb) & 1) w[1 + bb] |= 1u << j;
        }
    }
    return s;
}

typedef struct {
    const wl_lin *lin;
    const uint32_t *pl; /* m rows of planes, k/32 * 8 words each */
    const float *s;
    int m;
    float *y; /* (m, out_f) */
} tg_job;

/* A dense-trit byte's five trits as 5 P bits and 5 N bits (P | N << 5), filled at load. */
/* 256 entries, as the GPU's tables: a byte 243-255 (never written by the converter) decodes as
 * its low five base-3 digits on both, so a malformed file never reads past the table. */
static uint16_t g_trit_lut[256];

static void tg_trit_lut_init(void) {
    for (int b = 0; b < 256; b++) {
        int v = b, p = 0, n = 0;
        for (int k = 0; k < 5; k++, v /= 3) {
            p |= (v % 3 == 1) << k;
            n |= (v % 3 == 2) << k;
        }
        g_trit_lut[b] = (uint16_t)(p | n << 5);
    }
}

/* A dense-trit row (wl_lin.trits) back to its (P, N) masks: kc = in_f / 32 pairs. */
static void tg_trits_row(const uint8_t *dt, int kc, uint32_t *w) {
    memset(w, 0, (size_t)kc * 2 * sizeof *w);
    for (int g = 0; g < kc / 4; g++) {
        uint32_t *wg = w + (size_t)g * 8;
        for (int jb = 0; jb < 26; jb++) {
            const uint32_t e = g_trit_lut[dt[(size_t)g * 26 + (size_t)jb]], p5 = e & 31u, n5 = e >> 5;
            const int bit = 5 * jb, c = bit >> 5, sh = bit & 31;
            if (c < 4) {
                wg[2 * c] |= p5 << sh;
                wg[2 * c + 1] |= n5 << sh;
            }
            if (sh > 27 && c + 1 < 4) {
                wg[2 * c + 2] |= p5 >> (32 - sh);
                wg[2 * c + 3] |= n5 >> (32 - sh);
            }
        }
    }
}

static void tg_job_run(const void *job_, int row0, int row1) {
    const tg_job *j = job_;
    const wl_lin *lin = j->lin;
    const int kc = lin->in_f / 32;
    uint32_t wd[lin->trits ? kc * 2 : 1]; /* a row's masks, a few KB */
    for (int n = row0; n < row1; n++) {
        const uint32_t *w = (const uint32_t *)lin->bits + (size_t)n * (size_t)kc * 2;
        if (lin->trits) {
            tg_trits_row(lin->bits + (size_t)n * (size_t)lin->n_groups * 26, kc, wd);
            w = wd;
        }
        const uint8_t *lv = lin->levels + (size_t)n * (size_t)lin->n_groups;
        for (int r = 0; r < j->m; r++) {
            const uint32_t *pl = j->pl + (size_t)r * (size_t)kc * 8;
            int32_t acc = 0;
            for (int c = 0; c < kc; c++) {
                const uint32_t S = pl[c * 8], P0 = w[2 * c], N0 = w[2 * c + 1];
                const uint32_t P = (P0 & ~S) | (N0 & S), N = (N0 & ~S) | (P0 & S);
                int32_t d = 0;
                for (int b = 0; b < 7; b++)
                    d += (__builtin_popcount(P & pl[c * 8 + 1 + b]) - __builtin_popcount(N & pl[c * 8 + 1 + b])) << b;
                acc += (int32_t)lv[c >> 2] * d;
            }
            j->y[(size_t)r * (size_t)lin->out_f + (size_t)n] = tg_rbf((float)acc * j->s[r] * lin->wscale[n]);
        }
    }
}

static void parallel_rows(const whittle_engine *eng, int n_rows, const void *job,
                          void (*run)(const void *, int, int));

/* y (m, out_f) = the TG linear of x (m, in_f); threaded when eng is given. */
static void tg_linear(const whittle_engine *eng, const wl_lin *lin, const float *x, int m,
                      float *y) {
    const int k = lin->in_f;
    uint32_t *pl = malloc((size_t)m * (size_t)(k / 4) * sizeof(uint32_t));
    float *s = malloc((size_t)m * sizeof(float)), *xr = malloc((size_t)k * sizeof(float));
    for (int r = 0; r < m; r++) s[r] = tg_code_row(x + (size_t)r * k, k, pl + (size_t)r * (size_t)(k / 4), xr);
    const tg_job job = {lin, pl, s, m, y};
    if (eng) parallel_rows(eng, lin->out_f, &job, tg_job_run);
    else tg_job_run(&job, 0, lin->out_f);
    free(pl);
    free(s);
    free(xr);
}

static void rms_norm(const float *x, const float *weight, int n, float eps,
                     float *out) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    const float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * weight[i];
}

/* Dense fp32 linear y = x · Wᵀ, W row-major (out_f, in_f) — the kept-FP path
 * (DeltaNet decay/write gates). Small out_f, so scalar is fine. */
static void fp_linear(const float *w, const float *x, int n_tokens, int in_f,
                      int out_f, float *y) {
    for (int t = 0; t < n_tokens; t++) {
        const float *xt = x + (size_t)t * in_f;
        float *yt = y + (size_t)t * out_f;
        for (int o = 0; o < out_f; o++) {
            const float *wr = w + (size_t)o * in_f;
            float acc = 0.0f;
            for (int i = 0; i < in_f; i++) acc += xt[i] * wr[i];
            yt[o] = acc;
        }
    }
}

/* Fan rows [0, n_rows) out over the engine's thread budget in 8-multiple
 * chunks. Serial when threads == 1 or off-Apple. */
typedef void (*whittle_rows_fn)(const void *job, int row0, int row1);

#if !defined(__APPLE__)
#define WHITTLE_MAX_ROW_THREADS 256
typedef struct {
    whittle_rows_fn fn;
    const void *job;
    int r0, r1;
} whittle_rows_task;

static void *whittle_rows_worker(void *p) {
    const whittle_rows_task *t = p;
    t->fn(t->job, t->r0, t->r1);
    return NULL;
}
#endif

static void parallel_rows(const whittle_engine *eng, int n_rows,
                          const void *job, whittle_rows_fn fn) {
    (void)eng;
#if defined(__APPLE__)
    if (eng->n_threads > 1 && n_rows >= 64) {
        /* 16 chunks per thread, not 4. n_threads is the P-core count (4 on an
         * M5), so ×4 gave 16 chunks over 4096 rows — coarse enough that one slow
         * chunk stalls the barrier, and too few for GCD to place work on the
         * E-cores at all. Finer chunks let it balance across all 10 cores.
         *
         * Measured on M5, decode: +11% on an earlier checkpoint (12.69 → 14.09 tok/s) and +13%
         * on an earlier checkpoint (6.61 → 7.46). Gains flatten past ~64 chunks — ×32 buys
         * another ~2% — so this is the knee, not the maximum. The old
         * "performance cores only, E-cores add barrier jitter" note was right
         * about the mechanism but the cure was granularity, not exclusion. */
        int n_chunks = eng->n_threads * 16;
        int rows_per = (n_rows + n_chunks - 1) / n_chunks;
        rows_per = (rows_per + 7) / 8 * 8;
        const int nch = (n_rows + rows_per - 1) / rows_per;
        const int rp = rows_per;
        dispatch_apply((size_t)nch, DISPATCH_APPLY_AUTO, ^(size_t c) {
            const int r0 = (int)c * rp;
            int r1 = r0 + rp;
            if (r1 > n_rows) r1 = n_rows;
            fn(job, r0, r1);
        });
        return;
    }
#else
    /* One contiguous chunk of rows per thread, 8-row aligned. Row ranges are disjoint, so the
     * shared job's y-writes never overlap. */
    if (eng->n_threads > 1 && n_rows >= 64) {
        int nch = eng->n_threads;
        if (nch > WHITTLE_MAX_ROW_THREADS) nch = WHITTLE_MAX_ROW_THREADS;
        int rows_per = (n_rows + nch - 1) / nch;
        rows_per = (rows_per + 7) / 8 * 8;
        nch = (n_rows + rows_per - 1) / rows_per;
        if (nch > 1) {
            pthread_t th[WHITTLE_MAX_ROW_THREADS];
            whittle_rows_task tasks[WHITTLE_MAX_ROW_THREADS];
            int nth = 0; /* number of successfully-spawned threads */
            for (int c = 0; c < nch; c++) {
                const int r0 = c * rows_per;
                int r1 = r0 + rows_per;
                if (r1 > n_rows) r1 = n_rows;
                tasks[nth] = (whittle_rows_task){fn, job, r0, r1};
                if (pthread_create(&th[nth], NULL, whittle_rows_worker, &tasks[nth]) == 0) {
                    nth++;
                } else {
                    fn(job, r0, r1); /* spawn failed — run this chunk inline */
                }
            }
            for (int c = 0; c < nth; c++) pthread_join(th[c], NULL);
            return;
        }
    }
#endif
    fn(job, 0, n_rows);
}

/* --------------------------------------------------------- vocab tables -- */

/* One embedding row → fp32 (n_embd). */
static void embed_row(const whittle_engine *eng, int32_t token, float *out) {
    const int d = eng->cfg.n_embd;
    {
        /* y = g ⊙ T in the rotated basis, then each 512-block rotated back, x_j = sum_k y_k R[j,k]
         * with R = diag(s) H / √512 at f32, as a sequential fma over k = 0..511 and rounded to
         * bf16: the arithmetic the trainer's unrotate renders the published table with, so the row equals
         * it bit for bit (a butterfly, though fewer roundings, lands on the other side of a bf16
         * tie at ~2e-4 of values). */
        const uint32_t *pn = eng->embed_pn + (size_t)token * (size_t)(d / 16);
        const float *g = eng->embed_gscale + (size_t)token * (size_t)(d / 128);
        float y[512], acc[512];
        const float c = 1.0f / sqrtf(512.0f);
        for (int b0 = 0; b0 < d; b0 += 512) {
            for (int w = 0; w < 16; w++) {
                const uint32_t p = pn[(b0 / 32 + w) * 2], n = pn[(b0 / 32 + w) * 2 + 1];
                const float gs = g[(b0 + 32 * w) / 128];
                for (int j = 0; j < 32; j++)
                    y[32 * w + j] = (float)((int)((p >> j) & 1u) - (int)((n >> j) & 1u)) * gs;
            }
            for (int j = 0; j < 512; j++) acc[j] = 0.0f;
            for (int k = 0; k < 512; k++) /* each output's sum in k order; vectorised across j */
                for (int j = 0; j < 512; j++)
                    acc[j] = fmaf(y[k], (__builtin_popcount((unsigned)(j & k)) & 1) ? -c * g_tg_signs[j]
                                                                                     : c * g_tg_signs[j], acc[j]);
            for (int j = 0; j < 512; j++) out[b0 + j] = tg_rbf(acc[j]);
        }
        return;
    }
}

/* logits (n_vocab) = the head and its plane over h, threaded. */
static void lm_head_gemv(const whittle_engine *eng, const float *h, float *logits) {
    /* the head, then its plane added on its rows in bf16, as the trainer's index_add */
    tg_linear(eng, &eng->lm_head_lin, h, 1, logits);
    float *p = malloc((size_t)eng->n_plane * sizeof(float));
    tg_linear(eng, &eng->plane_lin, h, 1, p);
    for (int j = 0; j < eng->n_plane; j++) {
        const int r = (int)eng->plane_rows[j];
        logits[r] = tg_rbf(logits[r] + p[j]);
    }
    free(p);
}

/* ------------------------------------------------------------ session -- */

struct whittle_session {
    whittle_engine *eng;
    int max_ctx;
    int pos;
    int kv_dim; /* n_head_kv * head_dim: the KV cache is (n_layer, max_ctx, kv_dim) */
    f16_t *k_cache;
    f16_t *v_cache;
    float *probs; /* (max_ctx) the CPU step's attention scores */
    void *metal_sess; /* present iff the engine runs the GPU decode path */

    /* Qwen Gated-DeltaNet decode state — NULL/0 unless the model has any
     * BB_LINEAR_ATTN layer. DeltaNet has no KV cache; instead a fixed-size
     * recurrent fast-weight state S and a causal-conv history are carried across
     * evals and advanced one token per step (its O(1)-per-token decode win).
     * State for the linear layers is packed compactly (full-attn layers skipped)
     * and indexed via lin_slot[layer]. See qwen_deltanet_step. */
    int lin_layers;          /* number of BB_LINEAR_ATTN layers (0 ⇒ no state) */
    int *lin_slot;           /* [n_layer] compact slot per layer, -1 for full-attn */
    size_t lin_state_stride; /* floats of S per linear layer = n_v·dk·dv */
    size_t lin_conv_stride;  /* floats of conv history per linear layer = (w−1)·conv_dim */
    float *lin_state;        /* [lin_layers·lin_state_stride] live recurrent state */
    float *lin_conv;         /* [lin_layers·lin_conv_stride] live conv history (oldest→newest) */
    /* 0 when lin_state/lin_conv alias the Metal session's shared buffers rather
     * than being ours to free — the GPU path keeps the state where the shaders
     * read it and lets this session snapshot it in place. */
    int lin_state_owned;
    /* Rollback ring: the delta recurrence isn't rewindable in place (unlike the
     * KV cache), so whittle_session_set_pos restores DeltaNet state from a snapshot
     * of the whole linear state taken at each step's entry, keyed by absolute
     * position. snap_cap bounds how far back a DeltaNet session can roll. */
    int snap_cap;            /* ring depth = rollback depth; 0 = no ring, no rollback */
    int prompt_rollback;     /* < 0: snap_cap; else how many of a multi-token eval's last
                              * tokens keep snapshots (whittle_session_set_prompt_rollback) */
    int decode_rollback;     /* 0: a single-token eval stores no snapshot (whittle_session_set_decode_rollback) */
    int *snap_pos;           /* [snap_cap] absolute pos each slot holds, -1 if empty */
    float *snap_state;       /* [snap_cap·lin_layers·lin_state_stride] */
    float *snap_conv;        /* [snap_cap·lin_layers·lin_conv_stride] */
    /* Multimodal RoPE, from the first image on (mrope): each slot's (t, h, w) rotary positions,
     * rope3[3·slot], and rope_delta, how far the next text slot's position runs ahead of the
     * slot (an image of gh x gw merged patches takes gh·gw slots but advances the position by
     * max(gh, gw)). Text slots hold their position three times. */
    int mrope, rope_delta;
    int32_t *rope3;
};

/* bytes rounded up to whole pages, page-aligned; free() releases it. */
static void *page_alloc(size_t bytes) {
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    void *p = NULL;
    return posix_memalign(&p, page, (bytes + page - 1) / page * page) ? NULL : p;
}

/* Rollback depth when the caller does not choose one. */
static int default_rollback(void) {
    const char *e = getenv("WHITTLE_DELTANET_SNAP_CAP");
    const int d = e ? atoi(e) : 32;
    return d < 0 ? 0 : d;
}

whittle_session *whittle_session_new(whittle_engine *eng, int max_ctx) {
    return whittle_session_new_rollback(eng, max_ctx, default_rollback());
}

whittle_session *whittle_session_new_rollback(whittle_engine *eng, int max_ctx,
                                              int rollback) {
    const bb_config *c = &eng->cfg;
    if (max_ctx <= 0 || rollback < 0) return NULL;
    if (max_ctx > c->max_seq_len) max_ctx = c->max_seq_len;

    whittle_session *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->eng = eng;
    s->prompt_rollback = -1;
    s->decode_rollback = 1;
    s->max_ctx = max_ctx;

    s->kv_dim = c->n_head_kv * c->head_dim;
    const size_t cache = (size_t)c->n_layer * (size_t)max_ctx * (size_t)s->kv_dim;
    /* The host KV cache is read only by the CPU step (qwen_session_step). A session on the GPU
     * keeps its own (whittle_metal_session_create) and never falls back to the CPU: if the Metal
     * session cannot be made, this one fails. So the host copy is not allocated then. It is
     * n_layer x max_ctx x kv_dim halves twice, every layer, attention or not: 4.3 GB of address
     * space at 32k, more than iOS lets an app reserve. */
#if defined(WHITTLE_HAVE_METAL)
    const int host_kv = eng->metal == NULL;
#else
    const int host_kv = 1;
#endif
    s->k_cache = host_kv ? malloc(cache * sizeof(f16_t)) : NULL;
    s->v_cache = host_kv ? malloc(cache * sizeof(f16_t)) : NULL;
    s->probs = malloc((size_t)max_ctx * sizeof(float));
    if ((host_kv && (!s->k_cache || !s->v_cache)) || !s->probs) {
        whittle_session_free(s);
        return NULL;
    }

    /* Qwen DeltaNet: allocate the persistent recurrent+conv state (and its
     * rollback ring) iff the model has any linear-attention layer. */
    {
        s->lin_slot = malloc((size_t)c->n_layer * sizeof(int));
        if (!s->lin_slot) { whittle_session_free(s); return NULL; }
        int nlin = 0;
        for (int i = 0; i < c->n_layer; i++)
            s->lin_slot[i] = (c->layer_kinds[i] == BB_LINEAR_ATTN) ? nlin++ : -1;
        s->lin_layers = nlin;
        if (nlin > 0) {
            const int n_v = c->lin_n_v_heads, dk = c->lin_k_dim, dv = c->lin_v_dim;
            const int key_dim = c->lin_n_k_heads * dk;
            const int conv_dim = 2 * key_dim + n_v * dv;
            s->lin_state_stride = (size_t)n_v * dk * dv;
            s->lin_conv_stride = (size_t)(c->lin_conv - 1) * conv_dim;
            s->snap_cap = rollback;
            const size_t st = (size_t)nlin * s->lin_state_stride;
            const size_t cv = (size_t)nlin * s->lin_conv_stride;
            s->lin_state = calloc(st ? st : 1, sizeof(float));
            s->lin_conv = calloc(cv ? cv : 1, sizeof(float));
            s->lin_state_owned = 1;
            /* At depth 0 there is no ring: nothing is ever restored. */
            const int ring = s->snap_cap > 0;
            s->snap_pos = ring ? malloc((size_t)s->snap_cap * sizeof(int)) : NULL;
            /* Page-aligned so the GPU prefill can write snapshots into it
             * no-copy (whittle_metal_prefill). Still lazily backed. */
            s->snap_state = ring ? page_alloc((size_t)s->snap_cap * st * sizeof(float)) : NULL;
            s->snap_conv =
                ring ? page_alloc((size_t)s->snap_cap * (cv ? cv : 1) * sizeof(float)) : NULL;
            if (!s->lin_state || !s->lin_conv ||
                (ring && (!s->snap_pos || !s->snap_state || !s->snap_conv))) {
                whittle_session_free(s);
                return NULL;
            }
            for (int i = 0; i < s->snap_cap; i++) s->snap_pos[i] = -1;
        }
    }
#if defined(WHITTLE_HAVE_METAL)
    if (eng->metal) {
        s->metal_sess = whittle_metal_session_create(eng->metal, max_ctx);
        if (!s->metal_sess) {
            whittle_session_free(s);
            return NULL;
        }
        /* Point the DeltaNet state at the GPU's shared buffers. The recurrence
         * runs in shaders, so the host copy allocated above would be a state
         * nothing reads — snapshot/rollback/reset must act on the bytes the
         * kernels see. Unified memory makes that a re-point rather than a copy;
         * the rollback ring itself stays host-side, since it is only ever
         * touched between steps. */
        if (s->lin_layers > 0) {
            float *gpu_state = NULL, *gpu_conv = NULL;
            whittle_metal_session_deltanet_state(s->metal_sess, &gpu_state, &gpu_conv);
            if (!gpu_state || !gpu_conv) {
                whittle_session_free(s);
                return NULL;
            }
            free(s->lin_state);
            free(s->lin_conv);
            s->lin_state = gpu_state;
            s->lin_conv = gpu_conv;
            s->lin_state_owned = 0;
        }
    }
#endif
    return s;
}

void whittle_session_free(whittle_session *s) {
    if (!s) return;
#if defined(WHITTLE_HAVE_METAL)
    if (s->metal_sess) whittle_metal_session_destroy(s->metal_sess);
#endif
    free(s->k_cache); free(s->v_cache);
    free(s->probs);
    free(s->lin_slot);
    if (s->lin_state_owned) { free(s->lin_state); free(s->lin_conv); }
    free(s->snap_pos); free(s->snap_state); free(s->snap_conv);
    free(s->rope3);
    free(s);
}

void whittle_session_reset(whittle_session *s) {
    s->pos = 0;
    s->mrope = 0;
    s->rope_delta = 0;
#ifdef WHITTLE_HAVE_METAL
    if (s->metal_sess) whittle_metal_clear_rope(s->metal_sess);
#endif
    /* DeltaNet state is not overwrite-on-reuse like the KV cache — clear it so a
     * reset session decodes from a genuinely fresh recurrence. */
    if (s->lin_layers > 0) {
        memset(s->lin_state, 0, (size_t)s->lin_layers * s->lin_state_stride * sizeof(float));
        memset(s->lin_conv, 0, (size_t)s->lin_layers * s->lin_conv_stride * sizeof(float));
        for (int i = 0; i < s->snap_cap; i++) s->snap_pos[i] = -1;
    }
}
whittle_engine *whittle_session_engine(const whittle_session *s) { return s->eng; }

size_t whittle_session_state_bytes(const whittle_session *s) {
    if (!s || s->lin_layers <= 0) return 0;
    return (size_t)s->lin_layers * (s->lin_state_stride + s->lin_conv_stride) * sizeof(float);
}

int whittle_session_state_save(const whittle_session *s, void *buf) {
    if (!s) return 1;
    if (s->lin_layers <= 0) return 0;
    const size_t st = (size_t)s->lin_layers * s->lin_state_stride, cv = (size_t)s->lin_layers * s->lin_conv_stride;
    memcpy(buf, s->lin_state, st * sizeof(float));
    if (cv) memcpy((float *)buf + st, s->lin_conv, cv * sizeof(float));
    return 0;
}

/* After a move to s->pos (rollback, a loaded prefix): the next text slot's position follows the
 * slot before it. */
static void rope_resync(whittle_session *s) {
    if (!s->mrope) return;
    if (s->pos == 0) {
        s->rope_delta = 0;
        return;
    }
    const int32_t *r = s->rope3 + (size_t)(s->pos - 1) * 3;
    int m = r[0] > r[1] ? r[0] : r[1];
    if (r[2] > m) m = r[2];
    s->rope_delta = m + 1 - s->pos;
}

/* Text slots [from, to) at their positions, into the GPU's table; nothing without images. */
static int rope_text(whittle_session *s, int from, int to) {
    if (!s->mrope || from >= to) return 0;
    for (int p = from; p < to; p++) {
        const int32_t r = (int32_t)(p + s->rope_delta);
        s->rope3[(size_t)p * 3] = s->rope3[(size_t)p * 3 + 1] = s->rope3[(size_t)p * 3 + 2] = r;
    }
#ifdef WHITTLE_HAVE_METAL
    return whittle_metal_set_rope(s->metal_sess, from, to - from, s->rope3 + (size_t)from * 3,
                                  s->eng->mm_sec_h, s->eng->mm_sec_w);
#else
    return 1;
#endif
}

int whittle_session_state_load(whittle_session *s, const void *buf, int pos) {
    if (!s || pos < 0 || pos > s->max_ctx) return 1;
    if (s->lin_layers > 0) {
        const size_t st = (size_t)s->lin_layers * s->lin_state_stride, cv = (size_t)s->lin_layers * s->lin_conv_stride;
        memcpy(s->lin_state, buf, st * sizeof(float));
        if (cv) memcpy(s->lin_conv, (const float *)buf + st, cv * sizeof(float));
        for (int i = 0; i < s->snap_cap; i++)
            if (s->snap_pos[i] >= pos) s->snap_pos[i] = -1; /* a later timeline's snapshots */
    }
    s->pos = pos;
    rope_resync(s);
    return 0;
}

int whittle_session_pos(const whittle_session *s) { return s->pos; }

int whittle_session_max_ctx(const whittle_session *s) { return s->max_ctx; }

int whittle_session_uses_metal(const whittle_session *s) { return s->metal_sess ? 1 : 0; }

/* Save/restore the whole linear state, keyed by absolute position, into the
 * rollback ring. Snapshot is taken at a step's entry (state valid for pos); a
 * later set_pos(pos) restores it. No-op when the model has no DeltaNet layer. */
static void deltanet_snapshot(whittle_session *s, int pos) {
    if (s->lin_layers <= 0 || s->snap_cap == 0) return;
    const int slot = pos % s->snap_cap;
    const size_t st = (size_t)s->lin_layers * s->lin_state_stride;
    const size_t cv = (size_t)s->lin_layers * s->lin_conv_stride;
    memcpy(s->snap_state + (size_t)slot * st, s->lin_state, st * sizeof(float));
    if (cv) memcpy(s->snap_conv + (size_t)slot * cv, s->lin_conv, cv * sizeof(float));
    s->snap_pos[slot] = pos;
}

int whittle_session_set_decode_rollback(whittle_session *s, int on) {
    s->decode_rollback = on != 0;
    return 0;
}

int whittle_session_set_prompt_rollback(whittle_session *s, int depth) {
    s->prompt_rollback = depth;
    return 0;
}

int whittle_session_set_pos(whittle_session *s, int pos) {
    /* Rollback only: the KV for [0, pos) was written by prior evals and stays
     * valid; positions beyond are overwritten next eval. The Metal session is
     * stateless w.r.t. position (pos is passed per step/batch), so committing
     * the accepted prefix is just moving this counter. */
    if (!s || pos < 0 || pos > s->pos) return 1;
    /* DeltaNet: the recurrence can't be rewound in place, so restore the whole
     * linear state from the snapshot ring. A target older than snap_cap steps
     * back was never snapshotted (or has been overwritten) — refuse rather than
     * silently continue from a wrong state. */
    if (s->lin_layers > 0 && pos != s->pos) {
        if (s->snap_cap == 0) return 2;
        const int slot = pos % s->snap_cap;
        if (s->snap_pos[slot] != pos) return 2;
        const size_t st = (size_t)s->lin_layers * s->lin_state_stride;
        const size_t cv = (size_t)s->lin_layers * s->lin_conv_stride;
        memcpy(s->lin_state, s->snap_state + (size_t)slot * st, st * sizeof(float));
        if (cv) memcpy(s->lin_conv, s->snap_conv + (size_t)slot * cv, cv * sizeof(float));
    }
    s->pos = pos;
    rope_resync(s);
    return 0;
}

/* Single-position partial RoPE (hybrid Qwen3.5): rotate only the first rotary_dim of
 * each head_dim, pass the rest. rotary_dim == head_dim is the full-rotation case. */
static void rope_one_partial(float *x, int pos, int n_head, int head_dim,
                             int rotary_dim, float theta) {
    const int half = rotary_dim / 2;
    for (int h = 0; h < n_head; h++) {
        float *v = x + (size_t)h * (size_t)head_dim;
        for (int i = 0; i < half; i++) {
            const float freq = powf(theta, -(float)(2 * i) / (float)rotary_dim);
            const float a = (float)pos * freq;
            const float c = cosf(a), sn = sinf(a);
            const float x1 = v[i], x2 = v[i + half];
            v[i] = x1 * c - x2 * sn;
            v[i + half] = x2 * c + x1 * sn;
        }
    }
}

/* Single-token Gated-DeltaNet step (decode). Reads the pre-normed input row h
 * (n_embd), advances the persistent per-head fast-weight state S (n_v,dk,dv) and
 * the causal-conv history (last w−1 columns of the conv_dim projection), and
 * writes the layer's attention output into out (n_embd). The conv history is ordered
 * oldest→newest and shifted by one each call. */
static int qwen_deltanet_step(const whittle_engine *eng, const bb_block *b, const float *h,
                              float *state, float *conv_hist, float *out) {
    const bb_config *c = &eng->cfg;
    const int d = c->n_embd;
    const int n_k = c->lin_n_k_heads, n_v = c->lin_n_v_heads;
    const int dk = c->lin_k_dim, dv = c->lin_v_dim, w = c->lin_conv;
    const int key_dim = n_k * dk, value_dim = n_v * dv, conv_dim = 2 * key_dim + value_dim;
    const int rep = n_v / n_k;
    const float eps = c->rms_norm_eps, qscale = 1.0f / sqrtf((float)dk);

    float *mixed = malloc((size_t)conv_dim * sizeof(float)); /* la_in_qkv(h) */
    float *conv = malloc((size_t)conv_dim * sizeof(float));  /* post conv1d+SiLU */
    float *q = malloc((size_t)n_v * dk * sizeof(float));
    float *k = malloc((size_t)n_v * dk * sizeof(float));
    float *gg = malloc((size_t)n_v * sizeof(float));   /* log-decay g (holds a first) */
    float *beta = malloc((size_t)n_v * sizeof(float)); /* write gate */
    float *z = malloc((size_t)value_dim * sizeof(float));
    float *core = malloc((size_t)value_dim * sizeof(float));
    /* Per-head column vectors for the recurrence's contiguous passes (see below). */
    float *kvm = malloc((size_t)dv * sizeof(float));
    float *dl = malloc((size_t)dv * sizeof(float));
    int rc = 0;
    if (!mixed || !conv || !q || !k || !gg || !beta || !z || !core || !kvm || !dl) {
        rc = 3;
        goto done;
    }

    tg_linear(eng, &b->la_in_qkv, h, 1, mixed);
    /* causal depthwise conv (width w) over [conv_hist … mixed] + SiLU. The window
     * for tap jj is conv_hist column jj (jj<w−1) or the new mixed column (jj==w−1). */
    for (int ch = 0; ch < conv_dim; ch++) {
        float acc = 0.0f;
        for (int jj = 0; jj < w; jj++) {
            const float in = (jj == w - 1) ? mixed[ch]
                                           : conv_hist[(size_t)jj * conv_dim + ch];
            acc += b->la_conv[(size_t)ch * w + jj] * in;
        }
        conv[ch] = acc / (1.0f + expf(-acc));
    }
    /* shift the history one column left and append the new mixed column */
    for (int jj = 0; jj < w - 2; jj++)
        memcpy(conv_hist + (size_t)jj * conv_dim, conv_hist + (size_t)(jj + 1) * conv_dim,
               (size_t)conv_dim * sizeof(float));
    if (w >= 2)
        memcpy(conv_hist + (size_t)(w - 2) * conv_dim, mixed, (size_t)conv_dim * sizeof(float));

    /* gates: a = in_proj_a(h); β = sigmoid(in_proj_b(h)); g = −exp(A_log)·softplus(a+dt_bias) */
    fp_linear(b->la_in_a, h, 1, d, n_v, gg);
    fp_linear(b->la_in_b, h, 1, d, n_v, beta);
    for (int hv = 0; hv < n_v; hv++) {
        const float sp = gg[hv] + b->la_dt_bias[hv];
        const float softplus = sp > 0.0f ? sp + log1pf(expf(-sp)) : log1pf(expf(sp));
        gg[hv] = -expf(b->la_A_log[hv]) * softplus;
        beta[hv] = 1.0f / (1.0f + expf(-beta[hv]));
    }

    /* split q/k from conv, repeat_interleave n_k→n_v, L2-norm, scale q */
    for (int hv = 0; hv < n_v; hv++) {
        const int kh = hv / rep;
        const float *qs = conv + (size_t)kh * dk;
        const float *ks = conv + key_dim + (size_t)kh * dk;
        float *qd = q + (size_t)hv * dk;
        float *kd = k + (size_t)hv * dk;
        float qn = 0.0f, kn = 0.0f;
        for (int i = 0; i < dk; i++) {
            qn += qs[i] * qs[i];
            kn += ks[i] * ks[i];
        }
        const float qinv = 1.0f / sqrtf(qn + 1e-6f), kinv = 1.0f / sqrtf(kn + 1e-6f);
        for (int i = 0; i < dk; i++) {
            qd[i] = qs[i] * qinv * qscale;
            kd[i] = ks[i] * kinv;
        }
    }

    tg_linear(eng, &b->la_in_z, h, 1, z);

    /* delta-rule recurrence on the carried per-head fast-weight state (dk, dv) */
    for (int hv = 0; hv < n_v; hv++) {
        float *S = state + (size_t)hv * dk * dv;
        const float gt = expf(gg[hv]);
        const float bt = beta[hv];
        const float *kt = k + (size_t)hv * dk;
        const float *qt = q + (size_t)hv * dk;
        const float *vt = conv + 2 * key_dim + (size_t)hv * dv;
        float *co = core + (size_t)hv * dv;
        /* S is (dk, dv) row-major, so the reductions run along dk — the *strided*
         * axis. Written the obvious way (iv outer, ik inner) every access steps
         * dv floats = 512 B at the 9B's dv=128: one cache line touched per 4
         * bytes used, a power-of-two stride that lands on a fraction of the L1
         * sets, and nothing the vectoriser can do.
         *
         * Interchanged: ik outer, iv inner, so every access is contiguous. Same
         * arithmetic in the same accumulation order (each kvm[iv]/co[iv] still
         * sums over ik ascending), and no cross-iv dependency existed to break —
         * column iv's update never fed column iv+1's read. The decay folds into
         * the first pass and the rank-1 update fuses with the read-out, so S is
         * walked twice rather than four times. */
        for (int iv = 0; iv < dv; iv++) kvm[iv] = 0.0f;
        for (int ik = 0; ik < dk; ik++) { /* pass 1: decay + kᵀ·S */
            float *sr = S + (size_t)ik * dv;
            const float kk = kt[ik];
            for (int iv = 0; iv < dv; iv++) {
                sr[iv] *= gt;
                kvm[iv] += sr[iv] * kk;
            }
        }
        for (int iv = 0; iv < dv; iv++) dl[iv] = (vt[iv] - kvm[iv]) * bt;
        for (int iv = 0; iv < dv; iv++) co[iv] = 0.0f;
        for (int ik = 0; ik < dk; ik++) { /* pass 2: rank-1 write, then qᵀ·S */
            float *sr = S + (size_t)ik * dv;
            const float kk = kt[ik], qq = qt[ik];
            for (int iv = 0; iv < dv; iv++) {
                sr[iv] += kk * dl[iv];
                co[iv] += sr[iv] * qq;
            }
        }
    }

    /* gated RMSNorm over head_v_dim: normed · weight · silu(z) */
    for (int hv = 0; hv < n_v; hv++) {
        float *co = core + (size_t)hv * dv;
        const float *zt = z + (size_t)hv * dv;
        float ss = 0.0f;
        for (int iv = 0; iv < dv; iv++) ss += co[iv] * co[iv];
        const float inv = 1.0f / sqrtf(ss / (float)dv + eps);
        for (int iv = 0; iv < dv; iv++) {
            const float zz = zt[iv];
            co[iv] = co[iv] * inv * b->la_norm[iv] * (zz / (1.0f + expf(-zz)));
        }
    }

    tg_linear(eng, &b->la_out, core, 1, out);

done:
    free(mixed); free(conv); free(q); free(k); free(gg); free(beta); free(z);
    free(core); free(kvm); free(dl);
    return rc;
}

/* One token through every layer on the CPU. Full-attention layers append KV at s->pos;
 * DeltaNet layers advance their carried recurrent+conv state via qwen_deltanet_step.
 * Logits only when want_logits. */
/* Per-category wall time for one CPU decode step, printed to stderr when
 * whittle_engine_options.profile is set. */
static double whittle_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int qwen_session_step(whittle_session *s, int32_t token, int want_logits,
                             float *logits_out) {
    const whittle_engine *eng = s->eng;
    const bb_config *c = &eng->cfg;
    const int prof = eng->opts.profile;
    double t_dn = 0.0, t_attn = 0.0, t_ffn = 0.0, t_snap = 0.0, t_head = 0.0, t_mark = 0.0;
    const double t_step0 = prof ? whittle_now_s() : 0.0;
    if (s->pos >= s->max_ctx) return 1;
    if (token < 0 || token >= c->n_vocab) return 2;
    const int d = c->n_embd, n_head = c->n_head, n_kv = c->n_head_kv;
    const int hd = c->head_dim, rot = c->rotary_dim, n_rep = n_head / n_kv;
    const int attn_dim = n_head * hd, kv_dim = n_kv * hd;
    const int grp = c->attn_output_gate ? 2 * hd : hd;
    const int q_out = n_head * grp;
    const int pos = s->pos;
    const float eps = c->rms_norm_eps, scale = 1.0f / sqrtf((float)hd);

    float *x = malloc((size_t)d * sizeof(float));
    float *h = malloc((size_t)d * sizeof(float));
    float *qkv = malloc((size_t)q_out * sizeof(float));
    float *query = malloc((size_t)attn_dim * sizeof(float));
    float *gate = malloc((size_t)attn_dim * sizeof(float));
    float *krow = malloc((size_t)kv_dim * sizeof(float));
    float *vrow = malloc((size_t)kv_dim * sizeof(float));
    float *ctx = malloc((size_t)attn_dim * sizeof(float));
    float *out = malloc((size_t)d * sizeof(float));
    float *ffn_g = malloc((size_t)c->n_ff * sizeof(float));
    float *ffn_u = malloc((size_t)c->n_ff * sizeof(float));
    int rc = 0;
    if (!x || !h || !qkv || !query || !gate || !krow || !vrow || !ctx || !out ||
        !ffn_g || !ffn_u) {
        rc = 3;
        goto done;
    }

    embed_row(eng, token, x);

    /* Snapshot the DeltaNet state for this position before advancing it, so a
     * later set_pos(pos) can roll the recurrence back here (no-op if no linear). */
    if (prof) t_mark = whittle_now_s();
    deltanet_snapshot(s, pos);
    if (prof) t_snap += whittle_now_s() - t_mark;

    for (int layer = 0; layer < c->n_layer; layer++) {
        const bb_block *b = &eng->blocks[layer];

        rms_norm(x, b->attn_norm, d, eps, h);
        if (prof) t_mark = whittle_now_s();
        if (b->kind == BB_LINEAR_ATTN) {
            const int slot = s->lin_slot[layer];
            float *S = s->lin_state + (size_t)slot * s->lin_state_stride;
            float *ch = s->lin_conv + (size_t)slot * s->lin_conv_stride;
            rc = qwen_deltanet_step(eng, b, h, S, ch, out);
            if (rc) goto done;
            for (int i = 0; i < d; i++) x[i] += out[i];
            if (prof) t_dn += whittle_now_s() - t_mark;
        } else {
            f16_t *kc = s->k_cache + ((size_t)layer * (size_t)s->max_ctx) * (size_t)s->kv_dim;
            f16_t *vc = s->v_cache + ((size_t)layer * (size_t)s->max_ctx) * (size_t)s->kv_dim;
            tg_linear(eng, &b->attn_q, h, 1, qkv);
            for (int hh = 0; hh < n_head; hh++) {
                const float *src = qkv + (size_t)hh * grp;
                float *qd = query + (size_t)hh * hd;
                for (int i = 0; i < hd; i++) qd[i] = src[i];
                if (c->attn_output_gate) {
                    float *gd = gate + (size_t)hh * hd;
                    for (int i = 0; i < hd; i++) gd[i] = src[hd + i];
                }
                rms_norm(qd, b->attn_q_norm, hd, eps, qd);
            }
            tg_linear(eng, &b->attn_k, h, 1, krow);
            for (int kk = 0; kk < n_kv; kk++) {
                float *kd = krow + (size_t)kk * hd;
                rms_norm(kd, b->attn_k_norm, hd, eps, kd);
            }
            tg_linear(eng, &b->attn_v, h, 1, vrow);
            rope_one_partial(query, pos, n_head, hd, rot, c->rope_theta);
            rope_one_partial(krow, pos, n_kv, hd, rot, c->rope_theta);
            for (int i = 0; i < kv_dim; i++) {
                kc[(size_t)pos * kv_dim + i] = f32_to_f16(krow[i]);
                vc[(size_t)pos * kv_dim + i] = f32_to_f16(vrow[i]);
            }

            for (int hh = 0; hh < n_head; hh++) {
                const int kvh = hh / n_rep; /* GQA */
                const float *qh = query + (size_t)hh * hd;
                const size_t koff = (size_t)kvh * hd;
                float maxs = -INFINITY;
                for (int j = 0; j <= pos; j++) {
                    const f16_t *kj = kc + (size_t)j * kv_dim + koff;
                    float sc = 0.0f;
                    for (int i = 0; i < hd; i++) sc += qh[i] * f16_to_f32(kj[i]);
                    sc *= scale;
                    s->probs[j] = sc;
                    if (sc > maxs) maxs = sc;
                }
                float sum = 0.0f;
                for (int j = 0; j <= pos; j++) {
                    s->probs[j] = expf(s->probs[j] - maxs);
                    sum += s->probs[j];
                }
                float *ct = ctx + (size_t)hh * hd;
                for (int i = 0; i < hd; i++) ct[i] = 0.0f;
                for (int j = 0; j <= pos; j++) {
                    const float p = s->probs[j] / sum;
                    const f16_t *vj = vc + (size_t)j * kv_dim + koff;
                    for (int i = 0; i < hd; i++) ct[i] += p * f16_to_f32(vj[i]);
                }
            }
            if (c->attn_output_gate)
                for (int i = 0; i < attn_dim; i++) ctx[i] *= 1.0f / (1.0f + expf(-gate[i]));

            tg_linear(eng, &b->attn_output, ctx, 1, out);
            for (int i = 0; i < d; i++) x[i] += out[i];
            if (prof) t_attn += whittle_now_s() - t_mark;
        }

        if (prof) t_mark = whittle_now_s();
        rms_norm(x, b->ffn_norm, d, eps, h);
        tg_linear(eng, &b->ffn_gate, h, 1, ffn_g);
        tg_linear(eng, &b->ffn_up, h, 1, ffn_u);
        for (int i = 0; i < c->n_ff; i++) {
            const float g = ffn_g[i];
            ffn_g[i] = (g / (1.0f + expf(-g))) * ffn_u[i];
        }
        tg_linear(eng, &b->ffn_down, ffn_g, 1, out);
        for (int i = 0; i < d; i++) x[i] += out[i];
        if (prof) t_ffn += whittle_now_s() - t_mark;
    }
    s->pos = pos + 1;

    if (want_logits) {
        if (prof) t_mark = whittle_now_s();
        rms_norm(x, eng->output_norm, d, eps, h);
        lm_head_gemv(eng, h, logits_out);
        if (prof) t_head += whittle_now_s() - t_mark;
    }

    if (prof) {
        int n_lin = 0;
        for (int i = 0; i < c->n_layer; i++)
            if (c->layer_kinds && c->layer_kinds[i] == BB_LINEAR_ATTN) n_lin++;
        const int n_full = c->n_layer - n_lin;
        const double total = whittle_now_s() - t_step0;
        fprintf(stderr,
                "[whittle-cpu] tok %d total %.1f ms | deltanet %.1f (%dL, %.2f/layer) "
                "attn %.1f (%dA, %.2f/layer) ffn %.1f snapshot %.1f lm_head %.1f\n",
                pos, total * 1e3, t_dn * 1e3, n_lin,
                n_lin ? t_dn * 1e3 / n_lin : 0.0, t_attn * 1e3, n_full,
                n_full ? t_attn * 1e3 / n_full : 0.0, t_ffn * 1e3, t_snap * 1e3,
                t_head * 1e3);
    }

done:
    free(x); free(h); free(qkv); free(query); free(gate); free(krow); free(vrow);
    free(ctx); free(out); free(ffn_g); free(ffn_u);
    return rc;
}

/* whittle_session_eval with the slots' RoPE positions already in place. */
static int session_eval(whittle_session *s, const int32_t *tokens, int n_tokens, float *logits_out);

int whittle_session_eval(whittle_session *s, const int32_t *tokens, int n_tokens,
                      float *logits_out) {
    if (n_tokens <= 0) return 1;
    if (s->pos + n_tokens > s->max_ctx) return 1;
    if (rope_text(s, s->pos, s->pos + n_tokens)) return 1;
    return session_eval(s, tokens, n_tokens, logits_out);
}

int whittle_engine_set_mrope(whittle_engine *eng, int image_token_id, const int section[3],
                             int interleaved) {
    if (!eng || !interleaved || image_token_id < 0 || image_token_id >= eng->cfg.n_vocab ||
        section[0] + section[1] + section[2] != eng->cfg.rotary_dim / 2)
        return 1;
    eng->mm_image_token = image_token_id;
    eng->mm_sec_h = section[1];
    eng->mm_sec_w = section[2];
    eng->mm_on = 1;
    return 0;
}

/* bf16 round to nearest even, as the served model holds an image's embeddings */
static float round_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7f800000u) != 0x7f800000u) u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    float y;
    memcpy(&y, &u, 4);
    return y;
}

int whittle_session_eval_image(whittle_session *s, const float *embd, int grid_h, int grid_w,
                               float *logits_out) {
    whittle_engine *eng = s->eng;
    const int n = grid_h * grid_w, d = eng->cfg.n_embd;
    if (!eng->mm_on || !s->metal_sess || grid_h <= 0 || grid_w <= 0 || s->pos + n > s->max_ctx)
        return 1;
#ifdef WHITTLE_HAVE_METAL
    if (!s->rope3) {
        s->rope3 = calloc((size_t)s->max_ctx * 3, sizeof(int32_t));
        if (!s->rope3) return 1;
    }
    if (!s->mrope) { /* the text so far at its own positions, for a rollback into it */
        for (int p = 0; p < s->pos; p++)
            s->rope3[(size_t)p * 3] = s->rope3[(size_t)p * 3 + 1] = s->rope3[(size_t)p * 3 + 2] = p;
        s->mrope = 1;
        s->rope_delta = 0;
    }
    /* the image's patches at (r, r + row, r + column), r the position the image starts at */
    const int pos0 = s->pos, r = pos0 + s->rope_delta;
    for (int i = 0; i < n; i++) {
        int32_t *q = s->rope3 + (size_t)(pos0 + i) * 3;
        q[0] = r;
        q[1] = r + i / grid_w;
        q[2] = r + i % grid_w;
    }
    float *rows = malloc(sizeof(float) * (size_t)n * d);
    int32_t *toks = malloc(sizeof(int32_t) * (size_t)n);
    float *lg = logits_out ? logits_out : malloc(sizeof(float) * (size_t)eng->cfg.n_vocab);
    int rc = (!rows || !toks || !lg) ? 1 : 0;
    if (!rc) {
        for (size_t k = 0; k < (size_t)n * d; k++) rows[k] = round_bf16(embd[k]);
        for (int i = 0; i < n; i++) toks[i] = eng->mm_image_token;
        rc = whittle_metal_set_rope(s->metal_sess, pos0, n, s->rope3 + (size_t)pos0 * 3, eng->mm_sec_h,
                                    eng->mm_sec_w);
        if (!rc) rc = whittle_metal_set_image(s->metal_sess, pos0, n, rows, d);
        if (!rc) rc = session_eval(s, toks, n, lg);
        whittle_metal_set_image(s->metal_sess, 0, 0, NULL, d);
    }
    if (!rc) s->rope_delta = r + (grid_h > grid_w ? grid_h : grid_w) - s->pos;
    free(rows);
    free(toks);
    if (lg != logits_out) free(lg);
    return rc;
#else
    (void)embd; (void)logits_out;
    return 1;
#endif
}

static int session_eval(whittle_session *s, const int32_t *tokens, int n_tokens, float *logits_out) {
    /* The CPU path: full-attention KV and the DeltaNet recurrence, a token at a time. */
    if (!s->metal_sess) {
        if (s->mrope) return 1; /* images run on the GPU only */
        for (int t = 0; t < n_tokens; t++) {
            const int rc = qwen_session_step(s, tokens[t], t == n_tokens - 1, logits_out);
            if (rc) return rc;
        }
        return 0;
    }
#if defined(WHITTLE_HAVE_METAL)
    if (s->metal_sess) {
        /* GPU path. Multi-token calls (prefill) run in batched chunks on
         * the k4 layout — one bits stream serves the whole chunk; other
         * layouts fall back to token-at-a-time. Logits only for the
         * final token (same prefill economy as CPU). */
        /* Batched prefill amortises the bits stream across the chunk —
         * a win exactly when decode is DRAM-bound (iPhone), measured a
         * LOSS on the ALU-bound M2 Pro (the GEMM does M× the select
         * work per load and its accumulator state cuts occupancy). */
        /* Hybrid (DeltaNet) prefill, one call: every position a rollback can
         * never reach -- all but the last snap_cap, see the snapshot comment
         * below -- runs through the chunked GEMMs, and the rest through the
         * same encoder on decode's per-token kernels, bit-identical to
         * stepping them, snapshots and final-token logits included (the
         * snapshots taken on the GPU). Returns 5 without touching state on a
         * model it does not implement, and the loop below steps the prompt.
         * A single token is a decode step whose snapshot the GPU stores as it
         * loads the state, rather than a host copy of all of it (~50 MB on the
         * 9B) before every token. WHITTLE_ENGINE_NO_BATCH keeps the whole
         * prompt on that loop. */
        /* A single token with decode rollback off (a plain decode loop, which never rolls back):
         * the same step kernels with no snapshot stored, saving the GPU a write of the whole
         * DeltaNet state (~50 MB on the 9B) every token. Its slot is marked empty, so a
         * rollback to here is refused rather than restoring a stale state. */
        if (n_tokens == 1 && !s->decode_rollback && s->lin_layers > 0) {
            if (s->snap_cap > 0) s->snap_pos[s->pos % s->snap_cap] = -1;
            const int rc = whittle_metal_step(s->eng->metal, s->metal_sess, tokens[0], s->pos, 1,
                                              logits_out);
            if (rc != 0) return rc;
            s->pos++;
            return 0;
        }
        int t0 = 0;
        /* Rollback depth 0: batch every token but the last, and step that one
         * for the logits, with no snapshot anywhere. */
        if (s->lin_layers > 0 && s->snap_cap == 0 && !getenv("WHITTLE_ENGINE_NO_BATCH")) {
            if (n_tokens > 1) {
                const int rc = whittle_metal_prefill(s->eng->metal, s->metal_sess, tokens,
                                                     n_tokens - 1, s->pos, 0, NULL, NULL, 0,
                                                     NULL);
                if (rc == 0) {
                    s->pos += n_tokens - 1;
                    t0 = n_tokens - 1;
                } else if (rc != 5) {
                    return rc;
                }
            }
        } else if (s->lin_layers > 0 && !getenv("WHITTLE_ENGINE_NO_BATCH")) {
            int n_exact = n_tokens < s->snap_cap ? n_tokens : s->snap_cap;
            if (n_tokens > 1 && s->prompt_rollback >= 0 && s->prompt_rollback < n_exact)
                n_exact = s->prompt_rollback;
            /* The slots about to be rewritten hold nothing valid until the
             * GPU has written them. */
            for (int t = n_tokens - n_exact; t < n_tokens; t++)
                s->snap_pos[(s->pos + t) % s->snap_cap] = -1;
            const int rc = whittle_metal_prefill(s->eng->metal, s->metal_sess, tokens,
                                                 n_tokens, s->pos, n_exact, s->snap_state,
                                                 s->snap_conv, s->snap_cap, logits_out);
            if (rc == 0) {
                for (int t = n_tokens - n_exact; t < n_tokens; t++)
                    s->snap_pos[(s->pos + t) % s->snap_cap] = s->pos + t;
                s->pos += n_tokens;
                return 0;
            }
            if (rc != 5) return rc;
            /* 5 also means the rollback ring could not be wrapped for the GPU
             * snapshots, which a device may refuse for a buffer this large.
             * That needs no ring, so batch everything a rollback cannot reach
             * without snapshots and step the tail below, snapshotting on the
             * CPU. Rather than all n tokens per token, which is ~5x slower. */
            if (n_tokens > s->snap_cap) {
                const int nb = n_tokens - s->snap_cap;
                const int rc2 = whittle_metal_prefill(s->eng->metal, s->metal_sess, tokens,
                                                      nb, s->pos, 0, s->snap_state,
                                                      s->snap_conv, s->snap_cap, NULL);
                if (rc2 == 0) {
                    s->pos += nb;
                    t0 = nb;
                } else if (rc2 != 5) {
                    return rc2;
                }
            }
        }
        for (int t = t0; t < n_tokens; t++) {
            /* Same contract as the CPU path: snapshot the recurrence for this
             * position before the step destroys it, so set_pos can roll back
             * here. The state lives in the GPU's shared buffers, and the step
             * before it has already been waited on, so this reads settled
             * bytes. No-op unless the model has a DeltaNet layer.
             *
             * Only the last snap_cap positions of a multi-token call can ever be
             * restored: the ring is keyed by pos % snap_cap and set_pos refuses
             * anything older, so an earlier snapshot is overwritten before it
             * could be read. Skipping those leaves every ring slot holding
             * exactly the value it would have held otherwise. Each snapshot is
             * the whole recurrence state (~50 MB on a 9B model), so on a
             * 512-token prompt this drops ~24 GB of copying. */
            if (n_tokens - t <= s->snap_cap) deltanet_snapshot(s, s->pos);
            const int rc = whittle_metal_step(s->eng->metal, s->metal_sess,
                                           tokens[t], s->pos,
                                           t == n_tokens - 1, logits_out);
            if (rc != 0) return rc;
            s->pos++;
        }
        return 0;
    }
#endif
    return 1;
}

int whittle_engine_has_mtp(const whittle_engine *eng) { return eng->has_mtp && eng->metal; }

int whittle_engine_mtp_default(const whittle_engine *eng) {
    if (!whittle_engine_has_mtp(eng)) return 0;
#ifdef WHITTLE_HAVE_METAL
    return whittle_metal_mtp_drafts(eng->metal);
#else
    return 0;
#endif
}

int whittle_engine_draft_vocab(const whittle_engine *eng, int32_t *ids, int cap) {
    if (!eng->has_mtp) return 0;
    for (int j = 0; j < eng->n_plane && j < cap; j++) ids[j] = (int32_t)eng->plane_rows[j];
    return eng->n_plane;
}

#ifdef WHITTLE_HAVE_METAL
#define WHITTLE_MTP_SESSION(s) ((s)->eng->has_mtp && (s)->metal_sess)
#else
#define WHITTLE_MTP_SESSION(s) ((void)(s), 0)
#endif

int whittle_session_mtp_follow(whittle_session *s, int on) {
    if (!WHITTLE_MTP_SESSION(s)) return 5;
#ifdef WHITTLE_HAVE_METAL
    whittle_metal_set_mtp_follow(s->metal_sess, on);
#endif
    (void)on;
    return 0;
}

int whittle_session_verify_logits(whittle_session *s, const int32_t *tokens, int n,
                                  float *logits) {
    if (!WHITTLE_MTP_SESSION(s)) return 5;
    if (n < 1 || n > s->snap_cap || s->pos + n > s->max_ctx) return 1;
    if (rope_text(s, s->pos, s->pos + n)) return 1;
    int rc = 5;
#ifdef WHITTLE_HAVE_METAL
    for (int t = 0; t < n; t++) s->snap_pos[(s->pos + t) % s->snap_cap] = -1;
    rc = whittle_metal_verify(s->eng->metal, s->metal_sess, tokens, n, s->pos, s->snap_state,
                              s->snap_conv, s->snap_cap, logits);
    if (rc == 0) {
        for (int t = 0; t < n; t++) s->snap_pos[(s->pos + t) % s->snap_cap] = s->pos + t;
        s->pos += n;
    }
#else
    (void)tokens;
    (void)logits;
#endif
    return rc;
}

int whittle_session_mtp(whittle_session *s, int src, int row0, const int32_t *next, int n,
                        int pos0, float *draft_logits) {
    if (!WHITTLE_MTP_SESSION(s)) return 5;
#ifdef WHITTLE_HAVE_METAL
    /* the head's slots past the trunk are text the trunk has not yet run */
    if (pos0 + n > s->pos && pos0 + n <= s->max_ctx &&
        rope_text(s, pos0 > s->pos ? pos0 : s->pos, pos0 + n))
        return 1;
    return whittle_metal_mtp(s->eng->metal, s->metal_sess, src, row0, next, n, pos0,
                             draft_logits);
#else
    (void)src; (void)row0; (void)next; (void)n; (void)pos0; (void)draft_logits;
    return 5;
#endif
}

int whittle_engine_warm(whittle_engine *eng) {
#if defined(WHITTLE_HAVE_METAL)
    if (eng->metal) return whittle_metal_warm(eng->metal);
#endif
    /* CPU path: stride-read a byte per page; the compiler must not elide
     * the faulting loads. */
    volatile const unsigned char *p = (volatile const unsigned char *)eng->map;
    unsigned char acc = 0;
    for (size_t off = 0; off < eng->map_size; off += 4096) acc ^= p[off];
    return acc == 0xFF ? 1 : 0; /* value is irrelevant; defeat elision */
}

/* ---------------------------------------------------------- tokeniser -- */

int whittle_engine_n_pieces(const whittle_engine *eng) { return eng->n_pieces; }

int whittle_engine_tokenize(whittle_engine *eng, const char *text, int add_bos,
                         int32_t *out, int out_cap) {
    if (eng->n_pieces == 0 || !text || out_cap <= 0) return -1;
    if (eng->bpe) {
        /* Qwen has no bos (special_ids[0] is -1), so add_bos is honoured only
         * where one exists rather than silently prepending piece 0. */
        int n = 0;
        if (add_bos && eng->bos_id >= 0) out[n++] = eng->bos_id;
        const int got = bb_bpe_encode(eng->bpe, text, strlen(text), out + n, out_cap - n,
                                      NULL, 0);
        return got < 0 ? -1 : n + got;
    }
    return -1;
}

int whittle_engine_piece_text(const whittle_engine *eng, int32_t id, char *buf,
                           size_t cap) {
    if (eng->n_pieces == 0 || id < 0 || id >= eng->n_pieces) return -1;
    if (eng->bpe && eng->tok_special && eng->piece_types[id] == 3 && !eng->tok_special[id]) {
        /* an added token that is not special (<think>, <tool_call>) is its own text, as HF's
         * decode(skip_special_tokens=True) keeps it; rare, so found by a scan of the blob */
        const char *p = eng->tok_blob, *end = eng->tok_blob_end;
        for (int i = 0; i < id && p < end; i++) {
            const char *z = memchr(p, 0, (size_t)(end - p));
            p = z ? z + 1 : end;
        }
        const char *z = p < end ? memchr(p, 0, (size_t)(end - p)) : NULL;
        if (!z) return -1;
        const size_t n = (size_t)(z - p);
        if (n > cap) return -1;
        memcpy(buf, p, n);
        return (int)n;
    }
    if (eng->bpe) return bb_bpe_piece_bytes(eng->bpe, id, buf, cap);
    return -1;
}
