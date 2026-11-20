/* whittle_image.h — an image as the vision tower's input: decoded, resized to whole merged patches,
 * normalised and cut into the tower's patch rows, as the model's image processor does it
 * (transformers' Qwen2VLImageProcessor, the torchvision backend the served model uses).
 *
 * The rows: one per patch, grid_t * grid_h * grid_w of them, each 3 * temporal * patch * patch floats
 * ordered channel, frame, row, column. A still image fills both frames of a temporal patch. Rows go
 * merge window by merge window (merge x merge patches each, row-major inside), windows row-major. */
#ifndef WHITTLE_IMAGE_H
#define WHITTLE_IMAGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The image processing, as the vision file's header gives it ("image"). */
typedef struct {
    int min_pixels, max_pixels;  /* bounds on the resized area */
    int patch, temporal, merge;  /* patch side, frames per temporal patch, merge side */
    double rescale;              /* 1/255 */
    float mean[3], std[3];
} whittle_image_cfg;

typedef struct {
    float *rows;                 /* n_rows * dim floats */
    int grid_t, grid_h, grid_w;  /* patches along time, height, width */
    int n_rows, dim;
    int width, height;           /* the resized image */
} whittle_image_patches;

/* Decode JPEG, PNG, HEIC or any format ImageIO reads into 8-bit RGB, rows top to bottom, no padding: a JPEG
 * through libjpeg-turbo as the server's Pillow decodes it, a PNG through libpng (link libjpeg, libpng16 and
 * libz: tools/build_image_libs.sh), the rest through ImageIO. *rgb is malloc'd (free it). Returns 0, or -1 with err set. */
int whittle_image_decode(const void *bytes, size_t n, uint8_t **rgb, int *width, int *height, char *err,
                         size_t errn);

/* The resized size: whole multiples of patch * merge, near the original aspect, inside the pixel bounds
 * (Qwen2-VL's smart_resize). Returns 0, or -1 with err set (an aspect beyond 200:1). */
int whittle_image_size(int width, int height, const whittle_image_cfg *cfg, int *out_w, int *out_h,
                       char *err, size_t errn);

/* 8-bit RGB to patch rows: resize (antialiased bicubic), rescale, normalise, cut into patches.
 * Returns 0, or -1 with err set; free with whittle_image_patches_free. */
int whittle_image_patches_rgb(const uint8_t *rgb, int width, int height, const whittle_image_cfg *cfg,
                              whittle_image_patches *out, char *err, size_t errn);

void whittle_image_patches_free(whittle_image_patches *p);

#ifdef __cplusplus
}
#endif
#endif
