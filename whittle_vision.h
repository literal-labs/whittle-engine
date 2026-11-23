/* whittle_vision.h — the vision tower: a companion .whittlebin (whittle-9b-vision.whittlebin) that turns an
 * image's patch rows (whittle_image.h) into the language model's image embeddings, one per merged 2x2
 * patch window, as the model's own vision encoder does (transformers' Qwen3_5VisionModel):
 *
 *   patch embedding (the 3D convolution as a linear map over a patch row) + the learned position table,
 *   bilinearly interpolated (corners aligned) to the image's patch grid;
 *   depth x [ x += attn(LN1(x)), 2D rotary on q and k from each patch's (row, column), full attention
 *             over the image's patches; x += fc2(gelu_tanh(fc1(LN2(x)))) ];
 *   merger: LN per patch, each merge window's patches side by side, fc2(gelu(fc1(.))).
 *
 * Weights are the published bf16; the arithmetic is float32 (Accelerate on the CPU). */
#ifndef WHITTLE_VISION_H
#define WHITTLE_VISION_H

#include <stddef.h>

#include "whittle_image.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct whittle_vision whittle_vision;

/* How the language model takes an image (the file's "text" block). */
typedef struct {
    int image_token_id, video_token_id, vision_start_token_id, vision_end_token_id;
    int mrope_section[3];
    int mrope_interleaved;
} whittle_vision_text;

whittle_vision *whittle_vision_open(const char *path, char *err, size_t errn);
void whittle_vision_close(whittle_vision *v);

const whittle_image_cfg *whittle_vision_image_cfg(const whittle_vision *v);
const whittle_vision_text *whittle_vision_text_cfg(const whittle_vision *v);
/* The width of an image embedding: the language model's hidden size. */
int whittle_vision_out_dim(const whittle_vision *v);
/* Image embeddings a patch grid makes: one per merge window. */
int whittle_vision_n_embd(const whittle_vision *v, const whittle_image_patches *p);

/* Patch rows to image embeddings: out holds whittle_vision_n_embd(v, p) * whittle_vision_out_dim(v) floats,
 * merge window by merge window as the rows are. On the GPU (Metal) where there is one, else the CPU.
 * Returns 0, or -1 with err set. */
int whittle_vision_encode(whittle_vision *v, const whittle_image_patches *p, float *out, char *err, size_t errn);
/* The same on the CPU (Accelerate): the reference the GPU's is checked against. */
int whittle_vision_encode_cpu(whittle_vision *v, const whittle_image_patches *p, float *out, char *err, size_t errn);
/* "metal", "metal bf16" or "cpu": where whittle_vision_encode runs. WHITTLE_VISION_CPU=1 at open keeps it on
 * the CPU. */
const char *whittle_vision_backend(const whittle_vision *v);
/* The bf16 mode, the default where the GPU has it: the linears and the attention on the GPU's matrix units
 * with bf16 activations, the residual stream float32. 2.4x faster than float32, within 1-3% of exact (float32:
 * ~1e-5; the served model's bf16 tower: 4-14%); A-OKVQA 87.7%, the served model 87.0%. Apple10 GPUs (M5,
 * A19) only: returns -1 elsewhere, leaving float32. WHITTLE_VISION_PRECISION=f32 at open keeps float32. */
int whittle_vision_set_bf16(whittle_vision *v, int on);
/* Bounds on an image's resized area in pixels, in place of the vision file's (its min_pixels and max_pixels,
 * 65,536 and 802,816 in Whittle's, the cap it was trained and evaluated at). smart_resize keeps each side a
 * whole multiple of patch * merge (32 px) and the area within the bounds, so any value is valid; an image
 * becomes up to max_pixels / (patch * merge)^2 tokens. 0 keeps that bound. Returns -1, the bounds unchanged,
 * unless (patch * merge)^2 <= min <= max <= 16,777,216 (Qwen3.5's own processor's limit). */
int whittle_vision_set_pixels(whittle_vision *v, int min_pixels, int max_pixels);

#ifdef __cplusplus
}
#endif
#endif
