/* whittle_vision.m — see whittle_vision.h. The CPU encoder: Accelerate's sgemm for the linears and attention,
 * float32 throughout, each bf16 weight matrix widened to float32 as its layer runs (the file stays mapped, so a
 * phone holds the tower at its file size plus one matrix). The arithmetic follows transformers'
 * Qwen3_5VisionModel step by step, in its order and precision where that matters:
 *
 * - the position table: per patch, its (row, column) mapped onto the 48 x 48 table with corners aligned,
 *   src = index * (side - 1) / max(size - 1, 1) in float32, the two taps either side (clamped to the table)
 *   weighted 1 - |src - tap|, the four products summed;
 * - the rotary: per head the first half of the 72 dims rotated by the patch's row, at 18 frequencies, then by
 *   its column, those 36 angles applied as rotate_half does (dims j and j + 36 paired), cos and sin in float32;
 * - attention: softmax(q k^T * 72^-0.5) v over all of the image's patches, per head;
 * - the MLP's GELU is the tanh form (gelu_pytorch_tanh), the merger's the exact erf form (nn.GELU()). */
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "whittle_vision.h"
#include "whittle_metal4.h"

#define VB_MAGIC "WHITLBIN"

typedef struct {
    const uint16_t *w, *b; /* bf16, w (out, in) row-major as nn.Linear holds it */
    int in, out;
} vlin;

typedef struct {
    const uint16_t *n1w, *n1b, *n2w, *n2b;
    vlin qkv, proj, fc1, fc2;
} vblock;

struct whittle_vision {
    void *map;
    size_t map_size;
    int depth, hidden, inter, heads, head_dim, in_dim, merge, side, out_dim;
    float eps;
    whittle_image_cfg img;
    whittle_vision_text text;
    vlin patch;               /* the Conv3d as a linear over a patch row: (hidden, 3 * T * P * P) */
    const uint16_t *pos;      /* (side * side, hidden) */
    vblock *blocks;
    const uint16_t *mnw, *mnb; /* the merger's LayerNorm, per patch */
    vlin mfc1, mfc2;
    float *wbuf;              /* one weight matrix widened to float32 */
    size_t wbuf_n;
    void *mtl;                /* the Metal encoder (WVMetal), or NULL: the CPU's */
};

static int wv_metal_init(whittle_vision *v, char *err, size_t errn);
static void wv_metal_free(whittle_vision *v);

static int fail(char *err, size_t errn, const char *fmt, const char *a) {
    snprintf(err, errn, fmt, a);
    return -1;
}

static inline float bf16f(uint16_t h) {
    union { uint32_t u; float f; } c = {(uint32_t)h << 16};
    return c.f;
}

static void widen(const uint16_t *src, float *dst, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = bf16f(src[i]);
}

/* ---------------------------------------------------------------- open -- */

static const uint16_t *tensor(NSDictionary *byname, const char *base, NSString *name, NSArray *shape, char *err,
                              size_t errn) {
    NSDictionary *t = byname[name];
    if (!t) {
        snprintf(err, errn, "the vision file has no %s", name.UTF8String);
        return NULL;
    }
    if (![t[@"dtype"] isEqual:@"bf16"]) {
        snprintf(err, errn, "%s: %s, where the tower is bf16", name.UTF8String, [t[@"dtype"] UTF8String]);
        return NULL;
    }
    if (shape && ![t[@"shape"] isEqual:shape]) {
        snprintf(err, errn, "%s: shape %s, where the header's config gives %s", name.UTF8String,
                 [t[@"shape"] description].UTF8String, shape.description.UTF8String);
        return NULL;
    }
    return (const uint16_t *)(base + [t[@"offset"] unsignedLongLongValue]);
}

static int lin(vlin *l, NSDictionary *byname, const char *base, NSString *prefix, int in, int out, char *err,
               size_t errn) {
    l->in = in;
    l->out = out;
    l->w = tensor(byname, base, [prefix stringByAppendingString:@".weight"], @[ @(out), @(in) ], err, errn);
    l->b = tensor(byname, base, [prefix stringByAppendingString:@".bias"], @[ @(out) ], err, errn);
    return (l->w && l->b) ? 0 : -1;
}

static int cfg_int(NSDictionary *c, NSString *key, int *out, char *err, size_t errn) {
    id v = c[key];
    if (![v isKindOfClass:[NSNumber class]]) return fail(err, errn, "the vision file's config has no %s", key.UTF8String);
    *out = [v intValue];
    return 0;
}

/* The header's config and tensor table into v. Returns 0, or -1 with err set. */
static int parse(whittle_vision *v, NSDictionary *h, const char *base, const char *path, char *err, size_t errn) {
    NSDictionary *c = [h isKindOfClass:[NSDictionary class]] ? h[@"config"] : nil;
    NSDictionary *im = c[@"image"], *tx = c[@"text"];
    if (!c || ![c[@"arch"] isEqual:@"whittle-qwen3.5-vision"] || !im || !tx) {
        snprintf(err, errn, "%s: not a whittle-qwen3.5-vision file", path);
        return -1;
    }
    int in_ch, patch, temporal, npos;
    if (cfg_int(c, @"depth", &v->depth, err, errn) || cfg_int(c, @"hidden_size", &v->hidden, err, errn) ||
        cfg_int(c, @"intermediate_size", &v->inter, err, errn) || cfg_int(c, @"num_heads", &v->heads, err, errn) ||
        cfg_int(c, @"in_channels", &in_ch, err, errn) || cfg_int(c, @"patch_size", &patch, err, errn) ||
        cfg_int(c, @"temporal_patch_size", &temporal, err, errn) ||
        cfg_int(c, @"spatial_merge_size", &v->merge, err, errn) ||
        cfg_int(c, @"num_position_embeddings", &npos, err, errn) ||
        cfg_int(c, @"out_hidden_size", &v->out_dim, err, errn))
        return -1;
    if (![c[@"hidden_act"] isEqual:@"gelu_pytorch_tanh"]) {
        snprintf(err, errn, "hidden_act %s: the encoder has gelu_pytorch_tanh", [[c[@"hidden_act"] description] UTF8String]);
        return -1;
    }
    v->eps = [c[@"layer_norm_eps"] floatValue];
    v->head_dim = v->hidden / v->heads;
    v->side = (int)lround(sqrt(npos));
    v->in_dim = in_ch * temporal * patch * patch;
    if (v->side * v->side != npos || v->head_dim * v->heads != v->hidden || v->head_dim % 4 || in_ch != 3) {
        snprintf(err, errn, "%s: a tower shape the encoder does not take", path);
        return -1;
    }
    whittle_image_cfg *ic = &v->img;
    ic->min_pixels = [im[@"min_pixels"] intValue];
    ic->max_pixels = [im[@"max_pixels"] intValue];
    ic->patch = [im[@"patch_size"] intValue];
    ic->temporal = [im[@"temporal_patch_size"] intValue];
    ic->merge = [im[@"merge_size"] intValue];
    ic->rescale = [im[@"rescale_factor"] doubleValue];
    for (int i = 0; i < 3; i++) {
        ic->mean[i] = [im[@"mean"][i] floatValue];
        ic->std[i] = [im[@"std"][i] floatValue];
    }
    if (![im[@"resample"] isEqual:@"bicubic"] || ic->patch != patch || ic->temporal != temporal || ic->merge != v->merge) {
        snprintf(err, errn, "%s: image processing the encoder does not take", path);
        return -1;
    }
    whittle_vision_text *t = &v->text;
    t->image_token_id = [tx[@"image_token_id"] intValue];
    t->video_token_id = [tx[@"video_token_id"] intValue];
    t->vision_start_token_id = [tx[@"vision_start_token_id"] intValue];
    t->vision_end_token_id = [tx[@"vision_end_token_id"] intValue];
    for (int i = 0; i < 3; i++) t->mrope_section[i] = [tx[@"mrope_section"][i] intValue];
    t->mrope_interleaved = [tx[@"mrope_interleaved"] boolValue];

    NSMutableDictionary *byname = [NSMutableDictionary dictionary];
    for (NSDictionary *e in h[@"tensors"]) {
        if ([e[@"offset"] unsignedLongLongValue] + [e[@"nbytes"] unsignedLongLongValue] > v->map_size) {
            snprintf(err, errn, "%s: %s runs past the end of the file", path, [e[@"name"] UTF8String]);
            return -1;
        }
        byname[e[@"name"]] = e;
    }
    const int H = v->hidden, M2 = v->merge * v->merge;
    NSString *P = @"model.visual.";
    v->patch.in = v->in_dim;
    v->patch.out = H;
    v->patch.w = tensor(byname, base, [P stringByAppendingString:@"patch_embed.proj.weight"],
                        @[ @(H), @(in_ch), @(temporal), @(patch), @(patch) ], err, errn);
    v->patch.b = tensor(byname, base, [P stringByAppendingString:@"patch_embed.proj.bias"], @[ @(H) ], err, errn);
    v->pos = tensor(byname, base, [P stringByAppendingString:@"pos_embed.weight"], @[ @(npos), @(H) ], err, errn);
    if (!v->patch.w || !v->patch.b || !v->pos) return -1;
    v->blocks = calloc((size_t)v->depth, sizeof(vblock));
    for (int i = 0; i < v->depth; i++) {
        vblock *b = &v->blocks[i];
        NSString *bp = [NSString stringWithFormat:@"%@blocks.%d.", P, i];
        NSArray *vec = @[ @(H) ];
        if (!(b->n1w = tensor(byname, base, [bp stringByAppendingString:@"norm1.weight"], vec, err, errn)) ||
            !(b->n1b = tensor(byname, base, [bp stringByAppendingString:@"norm1.bias"], vec, err, errn)) ||
            !(b->n2w = tensor(byname, base, [bp stringByAppendingString:@"norm2.weight"], vec, err, errn)) ||
            !(b->n2b = tensor(byname, base, [bp stringByAppendingString:@"norm2.bias"], vec, err, errn)) ||
            lin(&b->qkv, byname, base, [bp stringByAppendingString:@"attn.qkv"], H, 3 * H, err, errn) ||
            lin(&b->proj, byname, base, [bp stringByAppendingString:@"attn.proj"], H, H, err, errn) ||
            lin(&b->fc1, byname, base, [bp stringByAppendingString:@"mlp.linear_fc1"], H, v->inter, err, errn) ||
            lin(&b->fc2, byname, base, [bp stringByAppendingString:@"mlp.linear_fc2"], v->inter, H, err, errn))
            return -1;
    }
    if (!(v->mnw = tensor(byname, base, [P stringByAppendingString:@"merger.norm.weight"], @[ @(H) ], err, errn)) ||
        !(v->mnb = tensor(byname, base, [P stringByAppendingString:@"merger.norm.bias"], @[ @(H) ], err, errn)) ||
        lin(&v->mfc1, byname, base, [P stringByAppendingString:@"merger.linear_fc1"], H * M2, H * M2, err, errn) ||
        lin(&v->mfc2, byname, base, [P stringByAppendingString:@"merger.linear_fc2"], H * M2, v->out_dim, err, errn))
        return -1;
    size_t big = 0;
    const vlin *all[] = {&v->patch, &v->blocks[0].qkv, &v->blocks[0].proj, &v->blocks[0].fc1,
                         &v->blocks[0].fc2, &v->mfc1, &v->mfc2};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) {
        const size_t n = (size_t)all[i]->in * all[i]->out;
        if (n > big) big = n;
    }
    v->wbuf_n = big;
    v->wbuf = malloc(sizeof(float) * big);
    return 0;
}

whittle_vision *whittle_vision_open(const char *path, char *err, size_t errn) {
    whittle_vision *v = calloc(1, sizeof *v);
    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0 || st.st_size < 16) {
        snprintf(err, errn, "%s: cannot open", path);
        if (fd >= 0) close(fd);
        free(v);
        return NULL;
    }
    v->map_size = (size_t)st.st_size;
    v->map = mmap(NULL, v->map_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (v->map == MAP_FAILED) {
        snprintf(err, errn, "%s: cannot map", path);
        free(v);
        return NULL;
    }
    const char *base = v->map;
    uint64_t hlen;
    memcpy(&hlen, base + 8, 8);
    if (memcmp(base, VB_MAGIC, 8) != 0 || 16 + hlen > v->map_size) {
        snprintf(err, errn, "%s: not a .whittlebin", path);
        whittle_vision_close(v);
        return NULL;
    }
    int rc = -1;
    @autoreleasepool {
        NSData *hd = [NSData dataWithBytesNoCopy:(void *)(base + 16) length:hlen freeWhenDone:NO];
        NSDictionary *h = [NSJSONSerialization JSONObjectWithData:hd options:0 error:NULL];
        rc = parse(v, h, base, path, err, errn);
    }
    if (rc) {
        whittle_vision_close(v);
        return NULL;
    }
    const char *cpu = getenv("WHITTLE_VISION_CPU");
    if (!(cpu && *cpu && *cpu != '0')) {
        char merr[256];
        if (wv_metal_init(v, merr, sizeof merr)) fprintf(stderr, "[whittle-vision] %s: encoding on the CPU\n", merr);
        /* bf16 where the GPU has matrix units (A-OKVQA: 87.7%, the served model 87.0%), else
         * float32; WHITTLE_VISION_PRECISION=f32 keeps float32, =bf16 asks for bf16 and says when it cannot */
        const char *prec = getenv("WHITTLE_VISION_PRECISION");
        const int want = !(prec && !strcmp(prec, "f32"));
        if (want && whittle_vision_set_bf16(v, 1) && prec && !strcmp(prec, "bf16"))
            fprintf(stderr, "[whittle-vision] bf16 needs an Apple10 GPU (M5, A19): float32\n");
    }
    return v;
}

void whittle_vision_close(whittle_vision *v) {
    if (!v) return;
    wv_metal_free(v);
    if (v->map && v->map != MAP_FAILED) munmap(v->map, v->map_size);
    free(v->blocks);
    free(v->wbuf);
    free(v);
}

const whittle_image_cfg *whittle_vision_image_cfg(const whittle_vision *v) { return &v->img; }
const whittle_vision_text *whittle_vision_text_cfg(const whittle_vision *v) { return &v->text; }
int whittle_vision_out_dim(const whittle_vision *v) { return v->out_dim; }

int whittle_vision_n_embd(const whittle_vision *v, const whittle_image_patches *p) {
    return p->n_rows / (v->merge * v->merge);
}

/* -------------------------------------------------------------- encode -- */

/* y (n, out) = x (n, in) W^T + b */
static void linear(whittle_vision *v, const vlin *l, const float *x, int n, float *y) {
    widen(l->w, v->wbuf, (size_t)l->in * l->out);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, l->out, l->in, 1.0f, x, l->in, v->wbuf, l->in, 0.0f, y,
                l->out);
    float b[l->out];
    widen(l->b, b, (size_t)l->out);
    for (int i = 0; i < n; i++) vDSP_vadd(y + (size_t)i * l->out, 1, b, 1, y + (size_t)i * l->out, 1, (vDSP_Length)l->out);
}

/* LayerNorm over each row: biased variance, as torch */
static void layer_norm(const float *x, int n, int d, const uint16_t *wb, const uint16_t *bb, float eps, float *y) {
    float w[d], b[d];
    widen(wb, w, (size_t)d);
    widen(bb, b, (size_t)d);
    for (int i = 0; i < n; i++) {
        const float *r = x + (size_t)i * d;
        float *o = y + (size_t)i * d;
        double mean = 0, var = 0;
        for (int j = 0; j < d; j++) mean += r[j];
        mean /= d;
        for (int j = 0; j < d; j++) var += (r[j] - mean) * (r[j] - mean);
        var /= d;
        const float inv = (float)(1.0 / sqrt(var + eps)), m = (float)mean;
        for (int j = 0; j < d; j++) o[j] = (r[j] - m) * inv * w[j] + b[j];
    }
}

static void gelu_tanh(float *x, size_t n) {
    const float k = 0.7978845608028654f; /* sqrt(2 / pi) */
    for (size_t i = 0; i < n; i++) {
        const float a = x[i];
        x[i] = 0.5f * a * (1.0f + tanhf(k * (a + 0.044715f * a * a * a)));
    }
}

static void gelu_erf(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) x[i] = 0.5f * x[i] * (1.0f + erff(x[i] * (float)M_SQRT1_2));
}

/* Each row's (row, column) on the patch grid: rows go merge window by merge window. */
static void patch_rc(const whittle_vision *v, const whittle_image_patches *p, int r, int *row, int *col) {
    const int m = v->merge, within = r % (p->grid_h * p->grid_w), bw = p->grid_w / m;
    *row = (within / (m * m * bw)) * m + (within / m) % m;
    *col = ((within / (m * m)) % bw) * m + within % m;
}

/* One axis of the table: the two taps either side of src and their weights, float32 as transformers has it. */
static void axis_taps(int index, int size, int side, int tap[2], float w[2]) {
    const float src = (float)index * (float)(side - 1) / (float)(size - 1 > 1 ? size - 1 : 1);
    const float fl = floorf(src);
    for (int o = 0; o < 2; o++) {
        const int t = (int)fl + o;
        tap[o] = t < 0 ? 0 : t > side - 1 ? side - 1 : t;
        const float wt = 1.0f - fabsf(src - fl - (float)o);
        w[o] = wt > 0 ? wt : 0;
    }
}

/* A still image's grid, whole merge windows, rows as the tower takes them. */
static int check_grid(const whittle_vision *v, const whittle_image_patches *p, char *err, size_t errn) {
    if (p->dim != v->in_dim || p->grid_t != 1 || p->grid_h % v->merge || p->grid_w % v->merge ||
        p->n_rows != p->grid_h * p->grid_w) {
        snprintf(err, errn, "patches %dx%dx%d of %d: not a still image's grid for this tower", p->grid_t, p->grid_h,
                 p->grid_w, p->dim);
        return -1;
    }
    return 0;
}

/* The position table resampled to the grid: (n, hidden), added to the patch embedding. */
static void pos_table(const whittle_vision *v, const whittle_image_patches *p, float *dst) {
    const int H = v->hidden;
    for (int r = 0; r < p->n_rows; r++) {
        int row, col, ht[2], wt[2];
        float hw[2], ww[2];
        patch_rc(v, p, r, &row, &col);
        axis_taps(row, p->grid_h, v->side, ht, hw);
        axis_taps(col, p->grid_w, v->side, wt, ww);
        float *acc = dst + (size_t)r * H;
        memset(acc, 0, sizeof(float) * (size_t)H);
        for (int a = 0; a < 2; a++)
            for (int b = 0; b < 2; b++) {
                const float wgt = hw[a] * ww[b];
                const uint16_t *e = v->pos + ((size_t)ht[a] * v->side + wt[b]) * H;
                for (int j = 0; j < H; j++) acc[j] += bf16f(e[j]) * wgt;
            }
    }
}

/* The rotary's angles per patch, (n, head_dim): cos in [0, D/2), sin in [D/2, D); the first half of each
 * holds the row's 18 frequencies, the second the column's. */
static void rope_table(const whittle_vision *v, const whittle_image_patches *p, float *cs) {
    const int D = v->head_dim, half = D / 2, nf = D / 4;
    float inv[nf];
    for (int i = 0; i < nf; i++) inv[i] = 1.0f / powf(10000.0f, (float)(2 * i) / (float)half);
    for (int r = 0; r < p->n_rows; r++) {
        int row, col;
        patch_rc(v, p, r, &row, &col);
        float *c = cs + (size_t)r * D;
        for (int i = 0; i < nf; i++) {
            const float fh = (float)row * inv[i], fw = (float)col * inv[i];
            c[i] = cosf(fh);
            c[nf + i] = cosf(fw);
            c[half + i] = sinf(fh);
            c[half + nf + i] = sinf(fw);
        }
    }
}

int whittle_vision_encode_cpu(whittle_vision *v, const whittle_image_patches *p, float *out, char *err, size_t errn) {
    const int n = p->n_rows, H = v->hidden, D = v->head_dim, NH = v->heads, F = v->inter, M2 = v->merge * v->merge;
    const int half = D / 2;
    if (check_grid(v, p, err, errn)) return -1;
    float *x = malloc(sizeof(float) * (size_t)n * H), *h = malloc(sizeof(float) * (size_t)n * H),
          *qkv = malloc(sizeof(float) * (size_t)n * 3 * H), *ff = malloc(sizeof(float) * (size_t)n * F),
          *s = malloc(sizeof(float) * (size_t)n * n), *cs = malloc(sizeof(float) * (size_t)n * D);
    if (!x || !h || !qkv || !ff || !s || !cs) {
        free(x), free(h), free(qkv), free(ff), free(s), free(cs);
        snprintf(err, errn, "out of memory for %d patches", n);
        return -1;
    }

    /* patch embedding, then the position table resampled to the grid */
    linear(v, &v->patch, p->rows, n, x);
    pos_table(v, p, h);
    vDSP_vadd(x, 1, h, 1, x, 1, (vDSP_Length)n * H);
    rope_table(v, p, cs);

    const float scale = 1.0f / sqrtf((float)D);
    for (int l = 0; l < v->depth; l++) {
        const vblock *b = &v->blocks[l];
        layer_norm(x, n, H, b->n1w, b->n1b, v->eps, h);
        linear(v, &b->qkv, h, n, qkv);
        /* rotary on q and k: (q, k, v) x heads x D per row */
        for (int r = 0; r < n; r++) {
            const float *c = cs + (size_t)r * D, *sn = c + half;
            for (int part = 0; part < 2; part++)
                for (int hd = 0; hd < NH; hd++) {
                    float *q = qkv + (size_t)r * 3 * H + (size_t)part * H + (size_t)hd * D;
                    for (int j = 0; j < half; j++) {
                        const float a = q[j], z = q[j + half];
                        q[j] = a * c[j] - z * sn[j];
                        q[j + half] = z * c[j] + a * sn[j];
                    }
                }
        }
        for (int hd = 0; hd < NH; hd++) {
            const float *q = qkv + (size_t)hd * D, *k = qkv + H + (size_t)hd * D, *vv = qkv + 2 * H + (size_t)hd * D;
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, n, D, 1.0f, q, 3 * H, k, 3 * H, 0.0f, s, n);
            for (int i = 0; i < n; i++) {
                float *sr = s + (size_t)i * n, mx;
                vDSP_vsmul(sr, 1, &scale, sr, 1, (vDSP_Length)n);
                vDSP_maxv(sr, 1, &mx, (vDSP_Length)n);
                const float neg = -mx;
                vDSP_vsadd(sr, 1, &neg, sr, 1, (vDSP_Length)n);
                const int nn = n;
                vvexpf(sr, sr, &nn);
                float sum;
                vDSP_sve(sr, 1, &sum, (vDSP_Length)n);
                const float is = 1.0f / sum;
                vDSP_vsmul(sr, 1, &is, sr, 1, (vDSP_Length)n);
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, D, n, 1.0f, s, n, vv, 3 * H, 0.0f,
                        h + (size_t)hd * D, H);
        }
        linear(v, &b->proj, h, n, qkv);
        vDSP_vadd(x, 1, qkv, 1, x, 1, (vDSP_Length)n * H);
        layer_norm(x, n, H, b->n2w, b->n2b, v->eps, h);
        linear(v, &b->fc1, h, n, ff);
        gelu_tanh(ff, (size_t)n * F);
        linear(v, &b->fc2, ff, n, h);
        vDSP_vadd(x, 1, h, 1, x, 1, (vDSP_Length)n * H);
    }

    /* the merger: LN per patch, each window's patches side by side (rows are in window order already) */
    layer_norm(x, n, H, v->mnw, v->mnb, v->eps, h);
    const int nm = n / M2;
    float *m1 = malloc(sizeof(float) * (size_t)nm * H * M2);
    linear(v, &v->mfc1, h, nm, m1);
    gelu_erf(m1, (size_t)nm * H * M2);
    linear(v, &v->mfc2, m1, nm, out);
    free(m1);
    free(x), free(h), free(qkv), free(ff), free(s), free(cs);
    return 0;
}

/* --------------------------------------------------------------- Metal -- */
/* The same encoder on the GPU. One GEMM kernel serves every product: float32 A times B, B either a bf16
 * weight (out, in) taken transposed, plus its bias, or a float32 operand transposed (q k^T) or not (scores v);
 * 64 x 64 tiles of C, K in steps of 16 through threadgroup memory, four simdgroups of 32 x 32 (8 x 8 float
 * matrices), accumulating in float32. The grid's z runs over attention heads, each offset by its own strides. The
 * position table and the rotary's angles come from the CPU (pos_table, rope_table), as on the CPU path.
 * Math is compiled safe (no fast math): tanh, exp and rsqrt at full precision; erf, which MSL lacks, by
 * Abramowitz and Stegun 7.1.26 (absolute error under 1.5e-7). */

#import <Metal/Metal.h>
#include <mach/vm_page_size.h>

static const char *kVisionMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

static inline float ldv(ushort h) { return as_type<float>(uint(h) << 16); }
static inline float ldv(float f) { return f; }
/* float to bf16, round to nearest even (the bf16 mode's activations) */
static inline ushort rbf(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}

struct gemm_args {
    int M, N, K, lda, ldb, ldc;
    int za, zb, zc;   /* per-z offsets of A, B and C, in elements */
    float alpha;
    int has_bias;
    int epi;          /* then: 1 gelu (tanh form), 2 gelu (erf), 3 added to C (the residual) */
};

static inline float gelu_t(float a) { return 0.5f * a * (1.0f + precise::tanh(0.7978845608028654f * (a + 0.044715f * a * a * a))); }
static inline float erf_as(float x);
static inline float gelu_e(float a) { return 0.5f * a * (1.0f + erf_as(a * 0.7071067811865476f)); }
static inline float epi_f(float v, int e) { return e == 1 ? gelu_t(v) : e == 2 ? gelu_e(v) : v; }

/* eight consecutive values as floats: two 4-wide loads (callers keep them 8-byte aligned) */
static inline void ld8(device const ushort *p, thread float *o) {
    const ushort4 a = *(device const ushort4 *)p, b = *(device const ushort4 *)(p + 4);
    o[0] = ldv(a.x), o[1] = ldv(a.y), o[2] = ldv(a.z), o[3] = ldv(a.w);
    o[4] = ldv(b.x), o[5] = ldv(b.y), o[6] = ldv(b.z), o[7] = ldv(b.w);
}
static inline void ld8(device const float *p, thread float *o) {
    const float4 a = *(device const float4 *)p, b = *(device const float4 *)(p + 4);
    o[0] = a.x, o[1] = a.y, o[2] = a.z, o[3] = a.w, o[4] = b.x, o[5] = b.y, o[6] = b.z, o[7] = b.w;
}

/* 64 x 64 tiles of C, K in steps of 16; four simdgroups in a 2 x 2 grid, each 32 x 32 of C as 4 x 4 float 8 x 8
 * matrices. Each thread stages 8 values of A and 8 of B a step, 4 wide where the tile is inside the matrix. */
template <typename TB, bool TB_T>
kernel void vgemm(device const float *A [[buffer(0)]], device const TB *B [[buffer(1)]],
                  device const ushort *bias [[buffer(2)]], device float *C [[buffer(3)]],
                  constant gemm_args &g [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                  ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float As[64 * 16];
    threadgroup float Bs[16 * 64];
    threadgroup float Cs[64 * 64];
    A += (long)tg.z * g.za;
    B += (long)tg.z * g.zb;
    C += (long)tg.z * g.zc;
    const int m0 = tg.y * 64, n0 = tg.x * 64;
    const short sm = sg / 2, sn = sg % 2;
    simdgroup_float8x8 mc[4][4];
    _Pragma("clang loop unroll(full)") for (short i = 0; i < 4; i++)
        _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; j++) mc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.f);
    /* this thread's share of each step's tiles */
    const short ar = tid / 2, ac = (tid % 2) * 8;               /* A: row ar, k ac .. ac + 7 */
    const short bn = TB_T ? tid / 2 : (tid % 8) * 8;            /* B^T: column bn, k bk ..; B: k bk, columns bn .. */
    const short bk = TB_T ? (tid % 2) * 8 : tid / 8;
    for (int k0 = 0; k0 < g.K; k0 += 16) {
        float va[8], vb[8];
        const int gm = m0 + ar, gk = k0 + ac;
        if (gm < g.M && gk + 8 <= g.K) ld8(A + (long)gm * g.lda + gk, va);
        else for (short e = 0; e < 8; e++) va[e] = (gm < g.M && gk + e < g.K) ? A[(long)gm * g.lda + gk + e] : 0.f;
        if (TB_T) {
            const int gn = n0 + bn, gkb = k0 + bk;
            if (gn < g.N && gkb + 8 <= g.K) ld8(B + (long)gn * g.ldb + gkb, vb);
            else for (short e = 0; e < 8; e++) vb[e] = (gn < g.N && gkb + e < g.K) ? ldv(B[(long)gn * g.ldb + gkb + e]) : 0.f;
        } else {
            const int gkb = k0 + bk, gn = n0 + bn;
            if (gkb < g.K && gn + 8 <= g.N) ld8(B + (long)gkb * g.ldb + gn, vb);
            else for (short e = 0; e < 8; e++) vb[e] = (gkb < g.K && gn + e < g.N) ? ldv(B[(long)gkb * g.ldb + gn + e]) : 0.f;
        }
        _Pragma("clang loop unroll(full)") for (short e = 0; e < 8; e++) As[ar * 16 + ac + e] = va[e];
        if (TB_T) _Pragma("clang loop unroll(full)") for (short e = 0; e < 8; e++) Bs[(bk + e) * 64 + bn] = vb[e];
        else _Pragma("clang loop unroll(full)") for (short e = 0; e < 8; e++) Bs[bk * 64 + bn + e] = vb[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)") for (short kk = 0; kk < 16; kk += 8) {
            simdgroup_float8x8 ma[4], mb[4];
            _Pragma("clang loop unroll(full)") for (short i = 0; i < 4; i++) simdgroup_load(ma[i], As + (sm * 32 + i * 8) * 16 + kk, 16);
            _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; j++) simdgroup_load(mb[j], Bs + kk * 64 + sn * 32 + j * 8, 64);
            _Pragma("clang loop unroll(full)") for (short i = 0; i < 4; i++)
                _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; j++) simdgroup_multiply_accumulate(mc[i][j], ma[i], mb[j], mc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    _Pragma("clang loop unroll(full)") for (short i = 0; i < 4; i++)
        _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; j++) simdgroup_store(mc[i][j], Cs + (sm * 32 + i * 8) * 64 + sn * 32 + j * 8, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short q = tid; q < 64 * 16; q += 128) {
        const short r = q / 16, c = (q % 16) * 4;
        const int gm = m0 + r, gn = n0 + c;
        if (gm >= g.M) continue;
        float4 v = float4(Cs[r * 64 + c], Cs[r * 64 + c + 1], Cs[r * 64 + c + 2], Cs[r * 64 + c + 3]) * g.alpha;
        if (gn + 4 <= g.N) {
            if (g.has_bias) v += float4(ldv(bias[gn]), ldv(bias[gn + 1]), ldv(bias[gn + 2]), ldv(bias[gn + 3]));
            device float4 *cp = (device float4 *)(C + (long)gm * g.ldc + gn);
            if (g.epi == 3) v = *cp + v;
            else if (g.epi) v = float4(epi_f(v.x, g.epi), epi_f(v.y, g.epi), epi_f(v.z, g.epi), epi_f(v.w, g.epi));
            *cp = v;
        } else {
            for (short e = 0; e < 4; e++)
                if (gn + e < g.N) {
                    device float *cp = C + (long)gm * g.ldc + gn + e;
                    const float y = v[e] + (g.has_bias ? ldv(bias[gn + e]) : 0.f);
                    *cp = g.epi == 3 ? *cp + y : epi_f(y, g.epi);
                }
        }
    }
}

#define VGEMM_ARGS(TB) device const float *A [[buffer(0)]], device const TB *B [[buffer(1)]], \
    device const ushort *bias [[buffer(2)]], device float *C [[buffer(3)]], constant gemm_args &g [[buffer(4)]], \
    uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], \
    ushort sg [[simdgroup_index_in_threadgroup]]
template [[host_name("vgemm_bf16_t")]] kernel void vgemm<ushort, true>(VGEMM_ARGS(ushort));
template [[host_name("vgemm_f32_t")]] kernel void vgemm<float, true>(VGEMM_ARGS(float));
template [[host_name("vgemm_f32_n")]] kernel void vgemm<float, false>(VGEMM_ARGS(float));

/* LayerNorm, one row per 256-thread threadgroup: mean, then the biased variance about it */
kernel void vln(device const float *x [[buffer(0)]], device void *yv [[buffer(1)]], device const ushort *w [[buffer(2)]],
                device const ushort *b [[buffer(3)]], constant int &d [[buffer(4)]], constant float &eps [[buffer(5)]],
                constant int &out_bf [[buffer(6)]],
                uint row [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    device const float *r = x + (long)row * d;
    float s = 0.f;
    for (int j = tid; j < d; j += 256) s += r[j];
    s = simd_sum(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = 0.f;
    for (short i = 0; i < 8; i++) mean += part[i];
    mean /= d;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float q = 0.f;
    for (int j = tid; j < d; j += 256) {
        const float t = r[j] - mean;
        q += t * t;
    }
    q = simd_sum(q);
    if (lane == 0) part[sg] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float var = 0.f;
    for (short i = 0; i < 8; i++) var += part[i];
    var /= d;
    const float inv = precise::rsqrt(var + eps);
    if (out_bf) {
        device ushort *o = (device ushort *)yv + (long)row * d;
        for (int j = tid; j < d; j += 256) o[j] = rbf((r[j] - mean) * inv * ldv(w[j]) + ldv(b[j]));
    } else {
        device float *o = (device float *)yv + (long)row * d;
        for (int j = tid; j < d; j += 256) o[j] = (r[j] - mean) * inv * ldv(w[j]) + ldv(b[j]);
    }
}

kernel void vgelu_tanh(device float *x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    const float a = x[i];
    x[i] = 0.5f * a * (1.0f + precise::tanh(0.7978845608028654f * (a + 0.044715f * a * a * a)));
}

inline float erf_as(float x) {
    const float s = sign(x), a = fabs(x), t = 1.0f / (1.0f + 0.3275911f * a);
    const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t +
                            0.254829592f) * t * precise::exp(-a * a);
    return s * y;
}

kernel void vgelu_erf(device float *x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    x[i] = 0.5f * x[i] * (1.0f + erf_as(x[i] * 0.7071067811865476f));
}

kernel void vadd(device float *x [[buffer(0)]], device const float *y [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    x[i] += y[i];
}

/* the rotary on q and k of each row: x = (part * heads + head) * (D / 2) + j, y = row */
kernel void vrope(device float *qkv [[buffer(0)]], device const float *cs [[buffer(1)]], constant int &H [[buffer(2)]],
                  constant int &D [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    const int hd = D / 2, j = gid.x % hd, hp = gid.x / hd, r = gid.y;
    device float *q = qkv + (long)r * 3 * H + (long)hp * D;
    const float c = cs[(long)r * D + j], s = cs[(long)r * D + hd + j];
    const float a = q[j], z = q[j + hd];
    q[j] = a * c - z * s;
    q[j + hd] = z * c + a * s;
}

/* Attention for one head over all of the image's patches, fused (flash attention): softmax(q k^T * scale) v
 * without the n x n scores. A threadgroup takes 64 queries of one head (grid y), four simdgroups of 16 (two
 * 8-row blocks, so each key and value tile loaded serves twice the queries); keys and values go through
 * threadgroup memory 32 at a time. Each simdgroup keeps its queries' running max m and sum l per row and
 * its 16 x 72 output as 2 x 9 float 8 x 8 matrices, rescaled by diag(exp(m_old - m_new)) as each block of
 * keys raises the max; at the end divided by l. Everything in float32, exp at full precision. */
#define FA_D 72
#define FA_ND (FA_D / 8)
#define FA_R 2
#define FA_Q (32 * FA_R)
#define FA_U _Pragma("clang loop unroll(full)")
kernel void vattn72(device const float *qkv [[buffer(0)]], device void *out [[buffer(1)]],
                    constant int &n [[buffer(2)]], constant int &H [[buffer(3)]], constant float &scale [[buffer(4)]],
                    constant int &out_bf [[buffer(5)]],
                    uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float KV[2 * 32 * FA_D];           /* the queries first, then each block's keys and values */
    threadgroup float *Ks = KV, *Vs = KV + 32 * FA_D;
    threadgroup float Ss[4][8 * FA_R * 32];        /* each simdgroup's scores, then probabilities */
    threadgroup float Dg[4][FA_R][64];             /* each simdgroup's diagonal rescales */
    const int q0 = tg.x * FA_Q, head = tg.y, ld = 3 * H;
    device const float *Q = qkv + head * FA_D, *K = qkv + H + head * FA_D, *V = qkv + 2 * H + head * FA_D;
    /* stage the queries (zero past the last), then each simdgroup takes its 8 FA_R rows into registers */
    for (short e = tid; e < FA_Q * (FA_D / 4); e += 128) {
        const short r = e / (FA_D / 4), c = (e % (FA_D / 4)) * 4;
        const float4 v = (q0 + r < n) ? *(device const float4 *)(Q + (long)(q0 + r) * ld + c) : float4(0.f);
        *(threadgroup float4 *)(KV + r * FA_D + c) = v;
    }
    for (short e = lane; e < FA_R * 64; e += 32) Dg[sg][e / 64][e % 64] = 0.f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 qf[FA_R][FA_ND], of[FA_R][FA_ND];
    FA_U for (short rb = 0; rb < FA_R; rb++)
        FA_U for (short d = 0; d < FA_ND; d++) {
            simdgroup_load(qf[rb][d], KV + (sg * 8 * FA_R + rb * 8) * FA_D + d * 8, FA_D);
            of[rb][d] = make_filled_simdgroup_matrix<float, 8>(0.f);
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    /* lane's row of the simdgroup's 8 FA_R and its share of the block's 32 keys */
    constexpr short LPR = 4 / FA_R, CPL = 32 / LPR; /* lanes a row, keys a lane */
    const short r = lane / LPR, c = (lane % LPR) * CPL;
    float m = -INFINITY, l = 0.f;
    for (int k0 = 0; k0 < n; k0 += 32) {
        for (short e = tid; e < 32 * (FA_D / 4); e += 128) {
            const short kr = e / (FA_D / 4), kc = (e % (FA_D / 4)) * 4;
            const bool in = k0 + kr < n;
            *(threadgroup float4 *)(Ks + kr * FA_D + kc) = in ? *(device const float4 *)(K + (long)(k0 + kr) * ld + kc) : float4(0.f);
            *(threadgroup float4 *)(Vs + kr * FA_D + kc) = in ? *(device const float4 *)(V + (long)(k0 + kr) * ld + kc) : float4(0.f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        /* scores: 8 FA_R queries x 32 keys */
        simdgroup_float8x8 sf[FA_R][4];
        FA_U for (short rb = 0; rb < FA_R; rb++)
            FA_U for (short j = 0; j < 4; j++) sf[rb][j] = make_filled_simdgroup_matrix<float, 8>(0.f);
        FA_U for (short d = 0; d < FA_ND; d++) {
            FA_U for (short j = 0; j < 4; j++) {
                simdgroup_float8x8 kt;
                simdgroup_load(kt, Ks + j * 8 * FA_D + d * 8, FA_D, ulong2(0, 0), true);
                FA_U for (short rb = 0; rb < FA_R; rb++) simdgroup_multiply_accumulate(sf[rb][j], qf[rb][d], kt, sf[rb][j]);
            }
        }
        FA_U for (short rb = 0; rb < FA_R; rb++)
            FA_U for (short j = 0; j < 4; j++) simdgroup_store(sf[rb][j], Ss[sg] + rb * 8 * 32 + j * 8, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        /* online softmax on the lane's CPL scores of its row; LPR lanes a row */
        float sv[CPL], bm = -INFINITY;
        FA_U for (short e = 0; e < CPL; e++) {
            sv[e] = (k0 + c + e < n) ? Ss[sg][r * 32 + c + e] * scale : -INFINITY;
            bm = max(bm, sv[e]);
        }
        FA_U for (short x = 1; x < LPR; x <<= 1) bm = max(bm, simd_shuffle_xor(bm, x));
        const float mn = max(m, bm), alpha = precise::exp(m - mn);
        float bs = 0.f;
        FA_U for (short e = 0; e < CPL; e++) {
            const float pe = precise::exp(sv[e] - mn);
            Ss[sg][r * 32 + c + e] = pe;
            bs += pe;
        }
        FA_U for (short x = 1; x < LPR; x <<= 1) bs += simd_shuffle_xor(bs, x);
        l = l * alpha + bs;
        m = mn;
        if (c == 0) Dg[sg][r / 8][(r % 8) * 9] = alpha;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        /* o = diag(alpha) o + p v */
        FA_U for (short rb = 0; rb < FA_R; rb++) {
            simdgroup_float8x8 dg;
            simdgroup_load(dg, Dg[sg][rb], 8);
            FA_U for (short d = 0; d < FA_ND; d++) simdgroup_multiply(of[rb][d], dg, of[rb][d]);
        }
        FA_U for (short j = 0; j < 4; j++) {
            simdgroup_float8x8 pf[FA_R];
            FA_U for (short rb = 0; rb < FA_R; rb++) simdgroup_load(pf[rb], Ss[sg] + rb * 8 * 32 + j * 8, 32);
            FA_U for (short d = 0; d < FA_ND; d++) {
                simdgroup_float8x8 vf;
                simdgroup_load(vf, Vs + j * 8 * FA_D + d * 8, FA_D);
                FA_U for (short rb = 0; rb < FA_R; rb++) simdgroup_multiply_accumulate(of[rb][d], pf[rb], vf, of[rb][d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    /* o / l, through threadgroup memory so rows past the last query are not written */
    if (c == 0) Dg[sg][r / 8][(r % 8) * 9] = 1.0f / l;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    FA_U for (short rb = 0; rb < FA_R; rb++) {
        simdgroup_float8x8 dg;
        simdgroup_load(dg, Dg[sg][rb], 8);
        FA_U for (short d = 0; d < FA_ND; d++) {
            simdgroup_multiply(of[rb][d], dg, of[rb][d]);
            simdgroup_store(of[rb][d], KV + (sg * 8 * FA_R + rb * 8) * FA_D + d * 8, FA_D);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short e = tid; e < FA_Q * (FA_D / 4); e += 128) {
        const short rr = e / (FA_D / 4), cc = (e % (FA_D / 4)) * 4;
        if (q0 + rr >= n) continue;
        const float4 v = *(threadgroup float4 *)(KV + rr * FA_D + cc);
        const long at = (long)(q0 + rr) * H + head * FA_D + cc;
        if (out_bf) *(device ushort4 *)((device ushort *)out + at) = ushort4(rbf(v.x), rbf(v.y), rbf(v.z), rbf(v.w));
        else *(device float4 *)((device float *)out + at) = v;
    }
}

/* softmax(row * scale), one row per 256-thread threadgroup */
kernel void vsoftmax(device float *s [[buffer(0)]], constant int &n [[buffer(1)]], constant float &scale [[buffer(2)]],
                     uint row [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    device float *r = s + (long)row * n;
    float m = -INFINITY;
    for (int j = tid; j < n; j += 256) m = max(m, r[j] * scale);
    m = simd_max(m);
    if (lane == 0) part[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = part[0];
    for (short i = 1; i < 8; i++) m = max(m, part[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.f;
    for (int j = tid; j < n; j += 256) {
        const float e = precise::exp(r[j] * scale - m);
        r[j] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    if (lane == 0) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0.f;
    for (short i = 0; i < 8; i++) sum += part[i];
    const float inv = 1.0f / sum;
    for (int j = tid; j < n; j += 256) r[j] *= inv;
}
)MSL";

/* The bf16 mode (whittle_vision_set_bf16; Apple10 GPUs, M5 and A19, with Metal 4): the linears on the matrix
 * units (matmul2d), bf16 weights as stored times bf16 activations, summed in float32. The activations a linear
 * reads are bf16 as their producer writes them (the LayerNorm, the attention, the GELU after fc1 and the
 * merger's fc1); the residual stream, q, k, v, the rotary, the attention's softmax and the merger's output stay
 * float32. The served model runs its tower in bf16 throughout (residual stream included). */
static const char *kVisionMmMSL = R"MSL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

static inline ushort rbf(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}
static inline float fbf(ushort h) { return as_type<float>(uint(h) << 16); }
static inline float gelu_t(float a) { return 0.5f * a * (1.0f + precise::tanh(0.7978845608028654f * (a + 0.044715f * a * a * a))); }
static inline float erf_as(float x) {
    const float s = sign(x), a = fabs(x), t = 1.0f / (1.0f + 0.3275911f * a);
    const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t +
                            0.254829592f) * t * precise::exp(-a * a);
    return s * y;
}
static inline float gelu_e(float a) { return 0.5f * a * (1.0f + erf_as(a * 0.7071067811865476f)); }

/* x (n floats) to bf16 */
kernel void vcvt(device const float *x [[buffer(0)]], device ushort *o [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    o[i] = rbf(x[i]);
}

/* the epilogue: 0 store float, 1 gelu (tanh) to bf16, 2 gelu (erf) to bf16, 3 add into float C (the residual) */
struct mm_args { int M, N, K, ldc, epi; };

/* C (M x N) = X (M x K bf16) W^T (W: N x K bf16) + bias, then the epilogue. TN output columns x TM rows a
 * threadgroup, NSG simdgroups, K in steps of KS, both operands read in place. */
template <int TN, int TM, int KS, int NSG>
kernel void vmm(device const ushort *X [[buffer(0)]], device const ushort *W [[buffer(1)]],
                device const ushort *bias [[buffer(2)]], device void *C [[buffer(3)]],
                constant mm_args &g [[buffer(4)]], uint2 tgp [[threadgroup_position_in_grid]]) {
    const int n0 = (int)tgp.y * TN, t0 = (int)tgp.x * TM;
    using XT = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
    using WT = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
    XT x((device bfloat *)(X + (long)t0 * g.K), dextents<int32_t, 2>(g.K, min(TM, g.M - t0)), array<int, 2>({1, g.K}));
    WT w((device bfloat *)(W + (long)n0 * g.K), dextents<int32_t, 2>(g.K, min(TN, g.N - n0)), array<int, 2>({1, g.K}));
    constexpr auto desc = matmul2d_descriptor(TM, TN, KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto cT = op.template get_destination_cooperative_tensor<XT, WT, float>();
    const uint16_t cap = cT.get_capacity();
    for (uint16_t i = 0; i < cap; ++i)
        if (cT.is_valid_element(i)) cT[i] = 0.f;
    for (int k0 = 0; k0 < g.K; k0 += KS) {
        auto xs = x.slice(k0, 0);
        auto ws = w.slice(k0, 0);
        op.run(xs, ws, cT);
    }
    for (uint16_t i = 0; i < cap; ++i) {
        if (!cT.is_valid_element(i)) continue;
        const auto idx = cT.get_multidimensional_index(i);
        const int n = n0 + idx[0], m = t0 + idx[1];
        if (m >= g.M || n >= g.N) continue;
        const float v = cT[i] + fbf(bias[n]);
        const long at = (long)m * g.ldc + n;
        if (g.epi == 1) ((device ushort *)C)[at] = rbf(gelu_t(v));
        else if (g.epi == 2) ((device ushort *)C)[at] = rbf(gelu_e(v));
        else if (g.epi == 3) ((device float *)C)[at] += v;
        else ((device float *)C)[at] = v;
    }
}
#define VMM(TN, TM, KS, NSG) template [[host_name("vmm_" #TN "_" #TM "_" #KS "_" #NSG)]] kernel void vmm<TN, TM, KS, NSG>( \
    device const ushort *, device const ushort *, device const ushort *, device void *, constant mm_args &, uint2);
VMM(64, 64, 64, 4)
/* Attention on the matrix units (the bf16 mode): q and k as half, v as bf16, per head, the 72 dims padded to 80
 * with zeros (vpack, q pre-scaled); then per head and TQ queries: S = Q K^T over KB-key blocks (matmul2d), the
 * online softmax in float in threadgroup memory, P as bf16, O += P V (matmul2d), O rescaled per row first;
 * the output, its 72 dims, as bf16 into the next linear's input. Every query sees every key (no mask but past
 * the last patch). */
/* q and k as half (11 bits: the scores' precision), p and v as bf16 (float's range: a few images carry values
 * half would flush or lose); this pair measured closest to exact */
#define VA_T half
#define VA_TV bfloat
#define VA_D 72
#define VA_DP 80
struct va_args { int n, H, NH; float scale; };

kernel void vpack(device const float *qkv [[buffer(0)]], device VA_T *qh [[buffer(1)]], constant va_args &a [[buffer(2)]],
                  uint3 gid [[thread_position_in_grid]]) {
    const int d = gid.x, t = gid.y, z = gid.z, part = z / a.NH, head = z % a.NH;
    if (d >= VA_DP || t >= a.n) return;
    const float v = d < VA_D ? qkv[(long)t * 3 * a.H + part * a.H + head * VA_D + d] : 0.f;
    const long at = (((long)part * a.NH + head) * a.n + t) * VA_DP + d;
    if (part == 2) ((device VA_TV *)qh)[at] = (VA_TV)v;
    else qh[at] = (VA_T)(part == 0 ? v * a.scale : v);
}

template <int TQ, int KB, int NSG>
kernel void vattn_mm(device const VA_T *qh [[buffer(0)]], device ushort *o [[buffer(1)]], constant va_args &a [[buffer(2)]],
                     uint2 tgp [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int D = VA_DP, R = TQ, NT = 32 * NSG, TPR = NT / R, CPT = KB / TPR;
    static_assert(NT % R == 0 && KB % TPR == 0 && TPR <= 32, "thread layout");
    threadgroup float S[R * KB];
    threadgroup VA_TV P[R * KB];
    threadgroup float AL[R];
    const int head = (int)tgp.y, t0 = (int)tgp.x * TQ, n = a.n;
    const int nr = min(TQ, n - t0);
    const long plane = (long)a.NH * n * D;
    using DT = tensor<device VA_T, dextents<int32_t, 2>, tensor_inline>;
    DT Q((device VA_T *)(qh + ((long)head * n + t0) * D), dextents<int32_t, 2>(D, nr), array<int, 2>({1, D}));
    DT K((device VA_T *)(qh + plane + (long)head * n * D), dextents<int32_t, 2>(D, n), array<int, 2>({1, D}));
    using VT = tensor<device VA_TV, dextents<int32_t, 2>, tensor_inline>;
    VT V((device VA_TV *)qh + 2 * plane + (long)head * n * D, dextents<int32_t, 2>(D, n), array<int, 2>({1, D}));
    using PT = tensor<threadgroup VA_TV, extents<int32_t, KB, R>, tensor_inline>;
    PT Pt((threadgroup VA_TV *)P, extents<int32_t, KB, R>());
    constexpr auto dS = matmul2d_descriptor(R, KB, D, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(R, D, KB, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroups<NSG>> opS;
    matmul2d<dO, execution_simdgroups<NSG>> opO;
    auto cS = opS.template get_destination_cooperative_tensor<DT, DT, float>();
    auto cO = opO.template get_destination_cooperative_tensor<PT, VT, float>();
    constexpr int CAPS = 2 * R * KB / NT, CAPO = 2 * R * D / NT;
    const uint16_t capS = cS.get_capacity(), capO = cO.get_capacity();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < CAPO; ++i)
        if (i < capO && cO.is_valid_element(i)) cO[i] = 0.0f;
    const int row = tid / TPR, part = tid % TPR;
    const bool live = row < nr;
    float mrow = -INFINITY, lrow = 0.0f;
    for (int kb = 0; kb < n; kb += KB) {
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
            const float v = (live && kb + col < n) ? S[row * KB + col] : -INFINITY;
            sv[c] = v;
            mx = max(mx, v);
        }
#pragma clang loop unroll(full)
        for (int w = 1; w < TPR; w <<= 1) mx = max(mx, simd_shuffle_xor(mx, (ushort)w));
        const float mnew = max(mrow, mx);
        const float alpha = mnew == -INFINITY ? 1.0f : precise::exp(mrow - mnew);
        float sum = 0.0f;
#pragma clang loop unroll(full)
        for (int c = 0; c < CPT; c++) {
            const float pv = mnew == -INFINITY ? 0.0f : precise::exp(sv[c] - mnew);
            P[row * KB + part * CPT + c] = (VA_TV)pv;
            sum += pv;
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
        const int r = idx[1], d = idx[0];
        if (r >= nr || d >= VA_D) continue;
        o[(long)(t0 + r) * a.H + head * VA_D + d] = rbf(cO[i] / AL[r]);
    }
}
template [[host_name("vattn_mm_32_64_4")]] kernel void vattn_mm<32, 64, 4>(device const VA_T *, device ushort *,
    constant va_args &, uint2, ushort);
)MSL";

typedef struct {
    int M, N, K, lda, ldb, ldc;
    int za, zb, zc;
    float alpha;
    int has_bias;
    int epi; /* 1 gelu tanh, 2 gelu erf, 3 add into C */
} wv_gemm_args;

@interface WVMetal : NSObject {
  @public
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    id<MTLBuffer> weights;
    id<MTLComputePipelineState> gemm_bf16_t, gemm_f32_t, gemm_f32_n, ln, gelu_tanh, gelu_erf, add, rope, softmax, attn72;
    id<MTLComputePipelineState> mm, cvt, pack, attn_mm; /* the bf16 mode's kernels (Apple10 and Metal 4), nil elsewhere */
    int mm_tn, mm_tm, bf16, mm_threads, attn_q, attn_threads;
}
@end
@implementation WVMetal
@end

/* Floats of attention scores held at once: heads run in groups that fit (128 MB). */
#define WV_SCORE_BUDGET (32u << 20)

static WVMetal *wv_metal_make(whittle_vision *v, char *err, size_t errn) {
    WVMetal *m = [WVMetal new];
    m->dev = MTLCreateSystemDefaultDevice();
    if (!m->dev) {
        snprintf(err, errn, "no Metal device");
        return nil;
    }
    m->q = [m->dev newCommandQueue];
    MTLCompileOptions *o = [MTLCompileOptions new];
    if (@available(macOS 15.0, iOS 18.0, *)) o.mathMode = MTLMathModeSafe;
    NSError *e = nil;
    id<MTLLibrary> lib = [m->dev newLibraryWithSource:@(kVisionMSL) options:o error:&e];
    if (!lib) {
        snprintf(err, errn, "vision kernels: %s", e.localizedDescription.UTF8String);
        return nil;
    }
    id<MTLComputePipelineState> __strong *slots[] = {&m->gemm_bf16_t, &m->gemm_f32_t, &m->gemm_f32_n, &m->ln,
                                                     &m->gelu_tanh,   &m->gelu_erf,   &m->add,        &m->rope,
                                                     &m->softmax,     &m->attn72};
    const char *names[] = {"vgemm_bf16_t", "vgemm_f32_t", "vgemm_f32_n", "vln",     "vgelu_tanh",
                           "vgelu_erf",    "vadd",        "vrope",       "vsoftmax",     "vattn72"};
    for (size_t i = 0; i < sizeof names / sizeof *names; i++) {
        id<MTLFunction> f = [lib newFunctionWithName:@(names[i])];
        *slots[i] = f ? [m->dev newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!*slots[i]) {
            snprintf(err, errn, "vision kernel %s: %s", names[i], e ? e.localizedDescription.UTF8String : "missing");
            return nil;
        }
    }
    /* the bf16 mode's kernels, where the GPU has matrix units (Apple10: M5, A19) */
    if (@available(macOS 26.0, iOS 26.0, *)) {
        if ([m->dev supportsFamily:WHITTLE_GPU_FAMILY_APPLE10]) {
            MTLCompileOptions *o4 = [MTLCompileOptions new];
            o4.languageVersion = WHITTLE_MSL_VERSION_4_0;
            o4.mathMode = MTLMathModeSafe;
            NSError *me = nil;
            id<MTLLibrary> ml = [m->dev newLibraryWithSource:@(kVisionMmMSL) options:o4 error:&me];
            /* 64 x 128 tiles, 8 simdgroups: 64 x 64 on 4 and 128-wide K steps measured the same on an M5 */
            /* 64 x 64 tiles on 4 simdgroups, and attention in 32-query tiles on 4: on an iPhone 17 Pro, 0.315 s
             * for a 640 x 480 image against 0.333 s with 64 x 128 tiles on 8 and 64-query tiles (the M5 the same
             * within 1%); 32-wide or 32-high GEMM tiles were slower on both */
            const int tn = 64, tm = 64, nsg = 4;
            id<MTLFunction> fm = [ml newFunctionWithName:@"vmm_64_64_64_4"];
            id<MTLFunction> fc = [ml newFunctionWithName:@"vcvt"], fp = [ml newFunctionWithName:@"vpack"],
                            fa = [ml newFunctionWithName:@"vattn_mm_32_64_4"];
            m->mm = fm ? [m->dev newComputePipelineStateWithFunction:fm error:&me] : nil;
            m->cvt = fc ? [m->dev newComputePipelineStateWithFunction:fc error:&me] : nil;
            m->pack = fp ? [m->dev newComputePipelineStateWithFunction:fp error:&me] : nil;
            m->attn_mm = fa ? [m->dev newComputePipelineStateWithFunction:fa error:&me] : nil;
            if (!m->mm || !m->cvt || !m->pack || !m->attn_mm || m->mm.maxTotalThreadsPerThreadgroup < (NSUInteger)(32 * nsg) ||
                m->attn_mm.maxTotalThreadsPerThreadgroup < 128) {
                if (me) fprintf(stderr, "[whittle-vision] bf16 kernels unavailable: %s\n", me.localizedDescription.UTF8String);
                m->mm = m->cvt = m->pack = m->attn_mm = nil;
            } else {
                m->mm_tn = tn;
                m->mm_tm = tm;
                m->mm_threads = 32 * nsg;
                m->attn_q = 32;
                m->attn_threads = 128;
            }
        }
    }
    const size_t page = (size_t)vm_page_size, len = (v->map_size + page - 1) / page * page;
    m->weights = [m->dev newBufferWithBytesNoCopy:v->map length:len options:MTLResourceStorageModeShared deallocator:nil];
    if (!m->weights) {
        snprintf(err, errn, "cannot wrap the vision file for Metal");
        return nil;
    }
    return m;
}

static int wv_metal_init(whittle_vision *v, char *err, size_t errn) {
    @autoreleasepool {
        WVMetal *m = wv_metal_make(v, err, errn);
        if (!m) return -1;
        v->mtl = (void *)CFBridgingRetain(m);
    }
    return 0;
}

static void wv_metal_free(whittle_vision *v) {
    if (v->mtl) CFBridgingRelease(v->mtl);
    v->mtl = NULL;
}

const char *whittle_vision_backend(const whittle_vision *v) {
    return v->mtl ? (((__bridge WVMetal *)v->mtl)->bf16 ? "metal bf16" : "metal") : "cpu";
}

int whittle_vision_set_pixels(whittle_vision *v, int min_pixels, int max_pixels) {
    whittle_image_cfg *ic = &v->img;
    const int lo = min_pixels > 0 ? min_pixels : ic->min_pixels, hi = max_pixels > 0 ? max_pixels : ic->max_pixels;
    const int f = ic->patch * ic->merge;
    if (lo < f * f || lo > hi || hi > 16777216) return -1;
    ic->min_pixels = lo;
    ic->max_pixels = hi;
    return 0;
}

int whittle_vision_set_bf16(whittle_vision *v, int on) {
    WVMetal *m = v->mtl ? (__bridge WVMetal *)v->mtl : nil;
    if (on && (!m || !m->mm)) return -1;
    if (m) m->bf16 = on ? 1 : 0;
    return 0;
}

static inline NSUInteger woff(const whittle_vision *v, const void *p) {
    return (NSUInteger)((const char *)p - (const char *)v->map);
}

/* C = alpha * A op(B) (+ bias), z problems apart by (za, zb, zc) elements; A, C and float B offsets in floats */
static void wv_gemm(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps, id<MTLBuffer> a, NSUInteger aoff,
                    id<MTLBuffer> b, NSUInteger boff_bytes, id<MTLBuffer> bias, NSUInteger bias_off, id<MTLBuffer> c,
                    NSUInteger coff, wv_gemm_args g, int z) {
    [enc setComputePipelineState:ps];
    [enc setBuffer:a offset:aoff * sizeof(float) atIndex:0];
    [enc setBuffer:b offset:boff_bytes atIndex:1];
    [enc setBuffer:(bias ? bias : b) offset:(bias ? bias_off : 0) atIndex:2];
    [enc setBuffer:c offset:coff * sizeof(float) atIndex:3];
    [enc setBytes:&g length:sizeof g atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(g.N + 63) / 64, (NSUInteger)(g.M + 63) / 64, (NSUInteger)z)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

/* the bf16 mode: y = x W^T + b on the matrix units, x bf16, then epi (vmm's: 0 store float, 1 / 2 gelu tanh /
 * erf to bf16, 3 add into float y) */
static void wv_mm(const whittle_vision *v, WVMetal *m, id<MTLComputeCommandEncoder> enc, const vlin *l, id<MTLBuffer> x,
                  int n, id<MTLBuffer> y, int epi) {
    const int g[5] = {n, l->out, l->in, l->out, epi};
    [enc setComputePipelineState:m->mm];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:m->weights offset:woff(v, l->w) atIndex:1];
    [enc setBuffer:m->weights offset:woff(v, l->b) atIndex:2];
    [enc setBuffer:y offset:0 atIndex:3];
    [enc setBytes:g length:sizeof g atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(n + m->mm_tm - 1) / (NSUInteger)m->mm_tm,
                                          (NSUInteger)(l->out + m->mm_tn - 1) / (NSUInteger)m->mm_tn, 1)
        threadsPerThreadgroup:MTLSizeMake((NSUInteger)m->mm_threads, 1, 1)];
}

/* y = x W^T + b, then epi (see wv_gemm_args) */
static void wv_linear(const whittle_vision *v, WVMetal *m, id<MTLComputeCommandEncoder> enc, const vlin *l,
                      id<MTLBuffer> x, int n, id<MTLBuffer> y, int epi) {
    wv_gemm_args g = {n, l->out, l->in, l->in, l->in, l->out, 0, 0, 0, 1.0f, 1, epi};
    wv_gemm(enc, m->gemm_bf16_t, x, 0, m->weights, woff(v, l->w), m->weights, woff(v, l->b), y, 0, g, 1);
}

static void wv_ln(const whittle_vision *v, WVMetal *m, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, int n,
                  const uint16_t *w, const uint16_t *b, id<MTLBuffer> y, int out_bf) {
    const int d = v->hidden;
    [enc setBytes:&out_bf length:sizeof out_bf atIndex:6];
    [enc setComputePipelineState:m->ln];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:y offset:0 atIndex:1];
    [enc setBuffer:m->weights offset:woff(v, w) atIndex:2];
    [enc setBuffer:m->weights offset:woff(v, b) atIndex:3];
    [enc setBytes:&d length:sizeof d atIndex:4];
    [enc setBytes:&v->eps length:sizeof v->eps atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void wv_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps, id<MTLBuffer> x, id<MTLBuffer> y,
                  size_t count) {
    [enc setComputePipelineState:ps];
    [enc setBuffer:x offset:0 atIndex:0];
    if (y) [enc setBuffer:y offset:0 atIndex:1];
    [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static int wv_encode_metal(whittle_vision *v, const whittle_image_patches *p, float *out, char *err, size_t errn) {
    const int n = p->n_rows, H = v->hidden, D = v->head_dim, NH = v->heads, F = v->inter, M2 = v->merge * v->merge;
    const int nm = n / M2;
    WVMetal *m = (__bridge WVMetal *)v->mtl;
    @autoreleasepool {
        const MTLResourceOptions sh = MTLResourceStorageModeShared;
        int hc = (int)(WV_SCORE_BUDGET / ((size_t)n * n));
        if (hc < 1) hc = 1;
        if (hc > NH) hc = NH;
        id<MTLBuffer> rows = [m->dev newBufferWithBytes:p->rows length:sizeof(float) * (size_t)n * p->dim options:sh];
        id<MTLBuffer> pos = [m->dev newBufferWithLength:sizeof(float) * (size_t)n * H options:sh];
        id<MTLBuffer> cs = [m->dev newBufferWithLength:sizeof(float) * (size_t)n * D options:sh];
        id<MTLBuffer> x = [m->dev newBufferWithLength:sizeof(float) * (size_t)n * H options:sh];
        id<MTLBuffer> h = [m->dev newBufferWithLength:sizeof(float) * (size_t)n * H options:sh];
        id<MTLBuffer> qkv = [m->dev newBufferWithLength:sizeof(float) * (size_t)n * 3 * H options:sh];
        id<MTLBuffer> ff = [m->dev newBufferWithLength:sizeof(float) * (size_t)n * F options:sh];
        id<MTLBuffer> s = [m->dev newBufferWithLength:(D == 72 ? 4 : sizeof(float) * (size_t)n * n * hc) options:sh];
        id<MTLBuffer> m1 = [m->dev newBufferWithLength:sizeof(float) * (size_t)nm * H * M2 options:sh];
        id<MTLBuffer> o = [m->dev newBufferWithLength:sizeof(float) * (size_t)nm * v->out_dim options:sh];
        if (!rows || !pos || !cs || !x || !h || !qkv || !ff || !s || !m1 || !o) {
            snprintf(err, errn, "out of GPU memory for %d patches", n);
            return -1;
        }
        pos_table(v, p, pos.contents);
        rope_table(v, p, cs.contents);
        /* the bf16 mode: h, ff and m1 hold bf16 (in buffers sized for float), the patch rows a bf16 copy */
        const int bf = m->bf16 && m->mm && D == 72;
        id<MTLBuffer> rows_bf = bf ? [m->dev newBufferWithLength:2 * (size_t)n * p->dim options:sh] : nil;
        id<MTLBuffer> qkvh = bf ? [m->dev newBufferWithLength:2 * 3 * (size_t)NH * n * 80 options:sh] : nil; /* vpack's */

        id<MTLCommandBuffer> cb = [m->q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (bf) {
            wv_1d(enc, m->cvt, rows, rows_bf, (size_t)n * p->dim);
            wv_mm(v, m, enc, &v->patch, rows_bf, n, x, 0);
        } else {
            wv_linear(v, m, enc, &v->patch, rows, n, x, 0);
        }
        wv_1d(enc, m->add, x, pos, (size_t)n * H);
        const float scale = 1.0f / sqrtf((float)D);
        for (int l = 0; l < v->depth; l++) {
            const vblock *b = &v->blocks[l];
            wv_ln(v, m, enc, x, n, b->n1w, b->n1b, h, bf);
            if (bf) wv_mm(v, m, enc, &b->qkv, h, n, qkv, 0);
            else wv_linear(v, m, enc, &b->qkv, h, n, qkv, 0);
            [enc setComputePipelineState:m->rope];
            [enc setBuffer:qkv offset:0 atIndex:0];
            [enc setBuffer:cs offset:0 atIndex:1];
            [enc setBytes:&H length:sizeof H atIndex:2];
            [enc setBytes:&D length:sizeof D atIndex:3];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)(2 * NH * (D / 2)), (NSUInteger)n, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            if (bf) { /* the matrix units */
                const struct { int n, H, NH; float scale; } va = {n, H, NH, scale};
                [enc setComputePipelineState:m->pack];
                [enc setBuffer:qkv offset:0 atIndex:0];
                [enc setBuffer:qkvh offset:0 atIndex:1];
                [enc setBytes:&va length:sizeof va atIndex:2];
                [enc dispatchThreads:MTLSizeMake(80, (NSUInteger)n, 3 * (NSUInteger)NH) threadsPerThreadgroup:MTLSizeMake(80, 4, 1)];
                [enc setComputePipelineState:m->attn_mm];
                [enc setBuffer:qkvh offset:0 atIndex:0];
                [enc setBuffer:h offset:0 atIndex:1];
                [enc setBytes:&va length:sizeof va atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(n + m->attn_q - 1) / (NSUInteger)m->attn_q, (NSUInteger)NH, 1)
                    threadsPerThreadgroup:MTLSizeMake((NSUInteger)m->attn_threads, 1, 1)];
            } else if (D == 72) { /* fused */
                [enc setComputePipelineState:m->attn72];
                [enc setBuffer:qkv offset:0 atIndex:0];
                [enc setBuffer:h offset:0 atIndex:1];
                [enc setBytes:&n length:sizeof n atIndex:2];
                [enc setBytes:&H length:sizeof H atIndex:3];
                [enc setBytes:&scale length:sizeof scale atIndex:4];
                [enc setBytes:&bf length:sizeof bf atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(n + 63) / 64, (NSUInteger)NH, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else for (int h0 = 0; h0 < NH; h0 += hc) {
                const int z = (NH - h0 < hc) ? NH - h0 : hc;
                wv_gemm_args qk = {n, n, D, 3 * H, 3 * H, n, D, D, n * n, 1.0f, 0, 0};
                wv_gemm(enc, m->gemm_f32_t, qkv, (NSUInteger)h0 * D, qkv, sizeof(float) * ((NSUInteger)H + (NSUInteger)h0 * D),
                        nil, 0, s, 0, qk, z);
                [enc setComputePipelineState:m->softmax];
                [enc setBuffer:s offset:0 atIndex:0];
                [enc setBytes:&n length:sizeof n atIndex:1];
                [enc setBytes:&scale length:sizeof scale atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n * z, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                wv_gemm_args sv = {n, D, n, n, 3 * H, H, n * n, D, D, 1.0f, 0, 0};
                wv_gemm(enc, m->gemm_f32_n, s, 0, qkv, sizeof(float) * (2 * (NSUInteger)H + (NSUInteger)h0 * D), nil, 0, h,
                        (NSUInteger)h0 * D, sv, z);
            }
            if (bf) {
                wv_mm(v, m, enc, &b->proj, h, n, x, 3);  /* x += attn */
                wv_ln(v, m, enc, x, n, b->n2w, b->n2b, h, 1);
                wv_mm(v, m, enc, &b->fc1, h, n, ff, 1);  /* gelu (tanh), bf16 */
                wv_mm(v, m, enc, &b->fc2, ff, n, x, 3);  /* x += mlp */
            } else {
                wv_linear(v, m, enc, &b->proj, h, n, x, 3);  /* x += attn */
                wv_ln(v, m, enc, x, n, b->n2w, b->n2b, h, 0);
                wv_linear(v, m, enc, &b->fc1, h, n, ff, 1);  /* gelu (tanh) */
                wv_linear(v, m, enc, &b->fc2, ff, n, x, 3);  /* x += mlp */
            }
        }
        wv_ln(v, m, enc, x, n, v->mnw, v->mnb, h, bf);
        if (bf) {
            wv_mm(v, m, enc, &v->mfc1, h, nm, m1, 2);  /* gelu (erf), bf16 */
            wv_mm(v, m, enc, &v->mfc2, m1, nm, o, 0);
        } else {
            wv_linear(v, m, enc, &v->mfc1, h, nm, m1, 2);  /* gelu (erf) */
            wv_linear(v, m, enc, &v->mfc2, m1, nm, o, 0);
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            snprintf(err, errn, "vision encoder on the GPU: %s",
                     cb.error ? cb.error.localizedDescription.UTF8String : "did not complete");
            return -1;
        }
        memcpy(out, o.contents, sizeof(float) * (size_t)nm * v->out_dim);
    }
    return 0;
}

int whittle_vision_encode(whittle_vision *v, const whittle_image_patches *p, float *out, char *err, size_t errn) {
    if (check_grid(v, p, err, errn)) return -1;
    return v->mtl ? wv_encode_metal(v, p, out, err, errn) : whittle_vision_encode_cpu(v, p, out, err, errn);
}
