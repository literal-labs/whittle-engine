/* whittle_image.m — see whittle_image.h. Plain C, written to match the served image path (Pillow's decode, then
 * transformers' Qwen2VLImageProcessor on torchvision):
 *
 * - decode: a JPEG through libjpeg-turbo, the version Pillow 12.3.0 bundles (3.1.4.1, tools/build_libjpeg.sh),
 *   with libjpeg's defaults as Pillow keeps them (integer IDCT, smooth chroma upsampling, YCbCr or grey to
 *   RGB), so its pixels are the server's on every device; ImageIO's JPEG decoding differs from Pillow's and
 *   even between a Mac and an iPhone. A PNG through libpng (decode_png): lossless, so its samples are Pillow's,
 *   where iOS's ImageIO premultiplies alpha. Anything else (HEIC, WebP, a CMYK JPEG) through Apple's ImageIO, its
 *   decoded samples taken as they are and made RGB as Pillow's convert("RGB") does (decode_samples): alpha
 *   dropped (not composited or premultiplied), no colour management, grey repeated, a palette looked up,
 *   16-bit RGB to its high byte and 16-bit grey clipped to 255 (Pillow's I;16); a layout it does not know
 *   is drawn into an sRGB bitmap instead;
 * - resize: antialiased bicubic on the uint8 image as ATen's uint8 path does it (torchvision keeps a uint8
 *   image uint8 on the CPU): weights from Keys' cubic (a = -0.5, widened by the scale when shrinking,
 *   normalised to sum 1) in double, then int16 at a precision set by the largest weight; each pass sums
 *   in integers and rounds back to uint8; width first, then height, a pass only where the size changes;
 * - rescale and normalise fused, as the processor does: (x - mean / rescale) / (std / rescale), float32;
 * - patches: see whittle_image.h. */
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <setjmp.h>
#include <string.h>

#include <jpeglib.h>
#include <png.h>

#include "whittle_image.h"

/* libjpeg reports a fatal error through error_exit; return to the decoder rather than exit */
typedef struct {
    struct jpeg_error_mgr pub;
    jmp_buf jb;
    char msg[JMSG_LENGTH_MAX];
} jerr_mgr;

static void jerr_exit(j_common_ptr c) {
    jerr_mgr *e = (jerr_mgr *)c->err;
    (*c->err->format_message)(c, e->msg);
    longjmp(e->jb, 1);
}

static void jerr_quiet(j_common_ptr c, int level) {
    (void)c, (void)level;
}

/* A JPEG to 8-bit RGB through libjpeg-turbo. Returns 1 when done, 0 for a JPEG it leaves to ImageIO (CMYK),
 * -1 with err set when the file is broken. */
static int decode_jpeg(const void *bytes, size_t n, uint8_t **rgb, int *width, int *height, char *err, size_t errn) {
    struct jpeg_decompress_struct ci;
    jerr_mgr je;
    uint8_t *volatile out = NULL;
    ci.err = jpeg_std_error(&je.pub);
    je.pub.error_exit = jerr_exit;
    je.pub.emit_message = jerr_quiet;
    if (setjmp(je.jb)) {
        snprintf(err, errn, "JPEG: %s", je.msg);
        jpeg_destroy_decompress(&ci);
        free(out);
        return -1;
    }
    jpeg_create_decompress(&ci);
    jpeg_mem_src(&ci, bytes, (unsigned long)n);
    jpeg_read_header(&ci, TRUE);
    if (ci.jpeg_color_space == JCS_CMYK || ci.jpeg_color_space == JCS_YCCK) {
        jpeg_destroy_decompress(&ci);
        return 0;
    }
    ci.out_color_space = JCS_RGB;
    jpeg_start_decompress(&ci);
    const size_t w = ci.output_width, h = ci.output_height;
    out = malloc(w * h * 3);
    while (ci.output_scanline < ci.output_height) {
        JSAMPROW row = out + (size_t)ci.output_scanline * w * 3;
        jpeg_read_scanlines(&ci, &row, 1);
    }
    jpeg_finish_decompress(&ci);
    jpeg_destroy_decompress(&ci);
    *rgb = out;
    *width = (int)w;
    *height = (int)h;
    return 1;
}

/* libpng reads from memory */
typedef struct {
    const uint8_t *p;
    size_t n, at;
} png_mem;

static void png_mem_read(png_structp ps, png_bytep out, png_size_t len) {
    png_mem *m = png_get_io_ptr(ps);
    if (m->at + len > m->n) png_error(ps, "truncated PNG");
    memcpy(out, m->p + m->at, len);
    m->at += len;
}

static void png_quiet(png_structp ps, png_const_charp msg) {
    (void)ps, (void)msg;
}

/* A PNG to 8-bit RGB as Pillow's open + convert("RGB") gives it: no gamma or colour management, a palette
 * looked up (its transparency ignored), grey (1, 2, 4 bits scaled to 8) repeated, alpha dropped, 16-bit RGB
 * to its high byte, 16-bit grey (Pillow's I;16) clipped to 255. Returns 0, or -1 with err set. */
static int decode_png(const void *bytes, size_t n, uint8_t **rgb, int *width, int *height, char *err, size_t errn) {
    png_mem m = {bytes, n, 0};
    png_structp ps = png_create_read_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, png_quiet);
    png_infop pi = ps ? png_create_info_struct(ps) : NULL;
    uint8_t *volatile out = NULL;
    png_bytep *volatile rows = NULL;
    if (!pi) {
        png_destroy_read_struct(&ps, NULL, NULL);
        snprintf(err, errn, "PNG: out of memory");
        return -1;
    }
    if (setjmp(png_jmpbuf(ps))) {
        png_destroy_read_struct(&ps, &pi, NULL);
        free(out);
        free(rows);
        snprintf(err, errn, "not a PNG libpng can read");
        return -1;
    }
    png_set_read_fn(ps, &m, png_mem_read);
    png_set_user_limits(ps, 1u << 15, 1u << 15);
    png_read_info(ps, pi);
    const png_uint_32 w = png_get_image_width(ps, pi), h = png_get_image_height(ps, pi);
    const int ct = png_get_color_type(ps, pi), depth = png_get_bit_depth(ps, pi);
    const int grey16 = depth == 16 && ct == PNG_COLOR_TYPE_GRAY; /* Pillow's I;16: clipped below, not narrowed */
    if (ct == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(ps);
    if (ct == PNG_COLOR_TYPE_GRAY && depth < 8) png_set_expand_gray_1_2_4_to_8(ps);
    if (depth == 16 && !grey16) png_set_strip_16(ps);
    if (png_get_valid(ps, pi, PNG_INFO_tRNS) && ct != PNG_COLOR_TYPE_PALETTE) png_set_tRNS_to_alpha(ps);
    png_set_strip_alpha(ps);
    if (!grey16 && (ct == PNG_COLOR_TYPE_GRAY || ct == PNG_COLOR_TYPE_GRAY_ALPHA)) png_set_gray_to_rgb(ps);
    png_set_interlace_handling(ps);
    png_read_update_info(ps, pi);
    const size_t rb = png_get_rowbytes(ps, pi);
    if (rb != (grey16 ? 2 : 3) * (size_t)w) png_error(ps, "unexpected PNG layout");
    uint8_t *buf = malloc(rb * h);
    rows = malloc(sizeof(png_bytep) * h);
    for (png_uint_32 y = 0; y < h; y++) rows[y] = buf + y * rb;
    out = buf;
    png_read_image(ps, rows);
    png_read_end(ps, NULL);
    png_destroy_read_struct(&ps, &pi, NULL);
    free(rows);
    if (grey16) { /* big-endian 16-bit grey to RGB, clipped */
        uint8_t *o = malloc((size_t)w * h * 3);
        for (size_t i = 0; i < (size_t)w * h; i++) {
            const unsigned v = (unsigned)buf[2 * i] << 8 | buf[2 * i + 1];
            o[3 * i] = o[3 * i + 1] = o[3 * i + 2] = (uint8_t)(v > 255 ? 255 : v);
        }
        free(buf);
        buf = o;
    }
    *rgb = buf;
    *width = (int)w;
    *height = (int)h;
    return 0;
}

/* ImageIO's decoded samples to RGB as Pillow's convert("RGB") does (see the top). Returns 1 when done, 0 for a
 * layout it leaves to drawing (float, premultiplied alpha, CMYK, ...). */
static int decode_samples(CGImageRef img, uint8_t **rgb) {
    const size_t w = CGImageGetWidth(img), h = CGImageGetHeight(img), bpc = CGImageGetBitsPerComponent(img),
                 bpp = CGImageGetBitsPerPixel(img), stride = CGImageGetBytesPerRow(img);
    const CGBitmapInfo info = CGImageGetBitmapInfo(img);
    const CGImageAlphaInfo ai = CGImageGetAlphaInfo(img);
    const uint32_t order = info & kCGBitmapByteOrderMask;
    CGColorSpaceRef cs = CGImageGetColorSpace(img);
    const CGColorSpaceModel model = cs ? CGColorSpaceGetModel(cs) : kCGColorSpaceModelUnknown;
    if ((info & kCGBitmapFloatComponents) || (bpc != 8 && bpc != 16) || ai == kCGImageAlphaPremultipliedFirst ||
        ai == kCGImageAlphaPremultipliedLast || ai == kCGImageAlphaOnly || bpp % bpc)
        return 0;
    const size_t ch = bpp / bpc, bytes = bpc / 8;
    const int first = ai == kCGImageAlphaFirst || ai == kCGImageAlphaNoneSkipFirst; /* alpha before the colour */
    const int has_a = ai != kCGImageAlphaNone;
    size_t colour; /* colour channels: 3 (RGB), 1 (grey or a palette index) */
    if (model == kCGColorSpaceModelRGB) colour = 3;
    else if (model == kCGColorSpaceModelMonochrome || model == kCGColorSpaceModelIndexed) colour = 1;
    else return 0;
    if (ch != colour + (has_a ? 1 : 0)) return 0;
    /* little-endian 32-bit words reverse an 8-bit pixel's channels; 16-bit samples have their own order */
    const int rev8 = bytes == 1 && order == kCGBitmapByteOrder32Little && bpp == 32;
    const int le16 = bytes == 2 && order == kCGBitmapByteOrder16Little;
    if (bytes == 1 && order != kCGBitmapByteOrderDefault && order != kCGBitmapByteOrder32Big && !rev8) return 0;
    if (bytes == 2 && order != kCGBitmapByteOrderDefault && order != kCGBitmapByteOrder16Big && !le16) return 0;
    uint8_t pal[256 * 3];
    size_t npal = 0;
    if (model == kCGColorSpaceModelIndexed) {
        if (bytes != 1 || CGColorSpaceGetModel(CGColorSpaceGetBaseColorSpace(cs)) != kCGColorSpaceModelRGB) return 0;
        npal = CGColorSpaceGetColorTableCount(cs);
        if (npal > 256) return 0;
        CGColorSpaceGetColorTable(cs, pal);
    }
    CFDataRef data = CGDataProviderCopyData(CGImageGetDataProvider(img));
    if (!data) return 0;
    const uint8_t *src = CFDataGetBytePtr(data);
    uint8_t *out = malloc(w * h * 3);
    for (size_t y = 0; y < h; y++)
        for (size_t x = 0; x < w; x++) {
            const uint8_t *px = src + y * stride + x * ch * bytes;
            unsigned v[4];
            for (size_t c = 0; c < ch; c++) {
                const size_t k = rev8 ? ch - 1 - c : c;
                v[c] = bytes == 1 ? px[k] : le16 ? (unsigned)(px[2 * k] | px[2 * k + 1] << 8) : (unsigned)(px[2 * k] << 8 | px[2 * k + 1]);
            }
            const unsigned *col = v + (has_a && first ? 1 : 0);
            uint8_t *o = out + (y * w + x) * 3;
            if (colour == 3) {
                for (int c = 0; c < 3; c++) o[c] = (uint8_t)(bytes == 1 ? col[c] : col[c] >> 8); /* Pillow's RGB;16B */
            } else if (model == kCGColorSpaceModelIndexed) {
                const unsigned i = col[0] < npal ? col[0] : 0;
                memcpy(o, pal + 3 * i, 3);
            } else {
                const unsigned g = bytes == 1 ? col[0] : (col[0] > 255 ? 255 : col[0]); /* Pillow's I;16 -> L clips */
                o[0] = o[1] = o[2] = (uint8_t)g;
            }
        }
    CFRelease(data);
    *rgb = out;
    return 1;
}

int whittle_image_decode(const void *bytes, size_t n, uint8_t **rgb, int *width, int *height, char *err,
                         size_t errn) {
    *rgb = NULL;
    const uint8_t *b = bytes;
    if (n > 3 && b[0] == 0xFF && b[1] == 0xD8 && b[2] == 0xFF) {
        const int r = decode_jpeg(bytes, n, rgb, width, height, err, errn);
        if (r) return r > 0 ? 0 : -1;
    }
    if (n > 8 && !memcmp(b, "\x89PNG\r\n\x1a\n", 8)) return decode_png(bytes, n, rgb, width, height, err, errn);
    @autoreleasepool {
        CFDataRef data = CFDataCreate(NULL, bytes, (CFIndex)n);
        CGImageSourceRef src = data ? CGImageSourceCreateWithData(data, NULL) : NULL;
        CGImageRef img = src ? CGImageSourceCreateImageAtIndex(src, 0, NULL) : NULL;
        if (!img) {
            snprintf(err, errn, "not an image ImageIO can decode");
            if (src) CFRelease(src);
            if (data) CFRelease(data);
            return -1;
        }
        const size_t w = CGImageGetWidth(img), h = CGImageGetHeight(img);
        *width = (int)w;
        *height = (int)h;
        if (decode_samples(img, rgb)) {
            CGImageRelease(img);
            CFRelease(src);
            CFRelease(data);
            return 0;
        }
        uint8_t *rgba = malloc(w * h * 4);
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        /* a layout decode_samples does not take, drawn into sRGB: alpha premultiplied and colour managed, so
         * not Pillow's pixels where an image has transparency or a colour profile */
        CGContextRef ctx = CGBitmapContextCreate(rgba, w, h, 8, w * 4, cs, (CGBitmapInfo)kCGImageAlphaNoneSkipLast);
        CGContextSetBlendMode(ctx, kCGBlendModeCopy);
        CGContextSetInterpolationQuality(ctx, kCGInterpolationNone);
        CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)w, (CGFloat)h), img);
        CGContextRelease(ctx);
        CGColorSpaceRelease(cs);
        CGImageRelease(img);
        CFRelease(src);
        CFRelease(data);
        uint8_t *out = malloc(w * h * 3);
        for (size_t i = 0; i < w * h; i++) memcpy(out + 3 * i, rgba + 4 * i, 3);
        free(rgba);
        *rgb = out;
        *width = (int)w;
        *height = (int)h;
    }
    return 0;
}

int whittle_image_size(int width, int height, const whittle_image_cfg *cfg, int *out_w, int *out_h,
                       char *err, size_t errn) {
    const int f = cfg->patch * cfg->merge;
    const double h = height, w = width;
    if (fmax(h, w) / fmin(h, w) > 200) {
        snprintf(err, errn, "aspect ratio %.0f:1 is beyond 200:1", fmax(h, w) / fmin(h, w));
        return -1;
    }
    /* Python's round(): half to even, the default rounding mode */
    int hb = (int)nearbyint(h / f) * f, wb = (int)nearbyint(w / f) * f;
    if ((double)hb * wb > cfg->max_pixels) {
        const double beta = sqrt(h * w / cfg->max_pixels);
        hb = (int)fmax(f, floor(h / beta / f) * f);
        wb = (int)fmax(f, floor(w / beta / f) * f);
    } else if ((double)hb * wb < cfg->min_pixels) {
        const double beta = sqrt(cfg->min_pixels / (h * w));
        hb = (int)ceil(h * beta / f) * f;
        wb = (int)ceil(w * beta / f) * f;
    }
    *out_w = wb;
    *out_h = hb;
    return 0;
}

/* Keys' cubic, a = -0.5, in double: ATen's aa_filter<double> with its cubic_convolution1/2 */
static double cubic(double x) {
    const double A = -0.5;
    x = fabs(x);
    if (x < 1.0) return ((A + 2) * x - (A + 3)) * x * x + 1;
    if (x < 2.0) return ((A * x - 5 * A) * x + 8 * A) * x - 4 * A;
    return 0.0;
}

/* One dimension's resize, as ATen's uint8 path (_compute_index_ranges_int16_weights): per output index the
 * first input index, the tap count and int16 weights at a precision set by the largest weight. */
typedef struct {
    int *xmin, *xsize;
    int16_t *w;
    int taps;
    unsigned precision;
} aa_plan;

static void aa_plan_make(aa_plan *p, int in, int out) {
    const double scale = (double)in / (double)out;
    const double support = (scale >= 1.0) ? (4 * 0.5) * scale : 4 * 0.5;
    const double invscale = (scale >= 1.0) ? 1.0 / scale : 1.0;
    p->taps = (int)ceil(support) * 2 + 1;
    p->xmin = malloc(sizeof(int) * out);
    p->xsize = malloc(sizeof(int) * out);
    double *wd = calloc((size_t)out * p->taps, sizeof(double)), wt_max = 0;
    for (int i = 0; i < out; i++) {
        const double center = scale * (i + 0.5);
        long xmin = (long)(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        long xmax = (long)(center + support + 0.5);
        if (xmax > in) xmax = in;
        long xsize = xmax - xmin;
        if (xsize < 0) xsize = 0;
        if (xsize > p->taps) xsize = p->taps;
        double *w = wd + (size_t)i * p->taps, total = 0;
        for (long j = 0; j < xsize; j++) {
            w[j] = cubic(((double)(j + xmin) - center + 0.5) * invscale);
            total += w[j];
        }
        if (total != 0.0)
            for (long j = 0; j < xsize; j++) {
                w[j] /= total;
                if (w[j] > wt_max) wt_max = w[j];
            }
        p->xmin[i] = (int)xmin;
        p->xsize[i] = (int)xsize;
    }
    unsigned prec = 0;
    for (prec = 0; prec < 22; ++prec)
        if ((int)(0.5 + wt_max * (1 << (prec + 1))) >= (1 << 15)) break;
    p->precision = prec;
    p->w = malloc(sizeof(int16_t) * (size_t)out * p->taps);
    for (size_t k = 0; k < (size_t)out * p->taps; k++) {
        const double v = wd[k] * (1 << prec);
        p->w[k] = (int16_t)((v < 0) ? (int)(-0.5 + v) : (int)(0.5 + v));
    }
    free(wd);
}

static void aa_plan_free(aa_plan *p) {
    free(p->xmin);
    free(p->xsize);
    free(p->w);
}

/* One pass along a dimension of a 3-plane uint8 image [3][h][w]: along width (horizontal) or height. */
static uint8_t *aa_pass(const uint8_t *src, int w, int h, int out, int horizontal) {
    aa_plan p;
    aa_plan_make(&p, horizontal ? w : h, out);
    const int ow = horizontal ? out : w, oh = horizontal ? h : out;
    uint8_t *dst = malloc(3 * (size_t)ow * oh);
    const int half = 1 << (p.precision - 1);
    for (int c = 0; c < 3; c++)
        for (int y = 0; y < oh; y++)
            for (int x = 0; x < ow; x++) {
                const int i = horizontal ? x : y;
                const int16_t *wt = p.w + (size_t)i * p.taps;
                int acc = half;
                for (int j = 0; j < p.xsize[i]; j++) {
                    const int k = p.xmin[i] + j;
                    const uint8_t t = horizontal ? src[((size_t)c * h + y) * w + k] : src[((size_t)c * h + k) * w + x];
                    acc += t * wt[j];
                }
                acc >>= p.precision;
                dst[((size_t)c * oh + y) * ow + x] = (uint8_t)(acc < 0 ? 0 : acc > 255 ? 255 : acc);
            }
    aa_plan_free(&p);
    return dst;
}

int whittle_image_patches_rgb(const uint8_t *rgb, int width, int height, const whittle_image_cfg *cfg,
                              whittle_image_patches *out, char *err, size_t errn) {
    memset(out, 0, sizeof *out);
    int W, H;
    if (whittle_image_size(width, height, cfg, &W, &H, err, errn)) return -1;
    /* channel planes, uint8; then width, then height, each pass only where the size changes */
    uint8_t *res = malloc(3 * (size_t)width * height);
    for (int c = 0; c < 3; c++)
        for (int i = 0; i < width * height; i++) res[(size_t)c * width * height + i] = rgb[3 * (size_t)i + c];
    int cw = width, ch = height;
    if (W != cw) {
        uint8_t *t = aa_pass(res, cw, ch, W, 1);
        free(res);
        res = t;
        cw = W;
    }
    if (H != ch) {
        uint8_t *t = aa_pass(res, cw, ch, H, 0);
        free(res);
        res = t;
        ch = H;
    }
    /* rescale and normalise, fused: (x - mean / rescale) / (std / rescale) */
    float m[3], sd[3];
    for (int c = 0; c < 3; c++) { /* in double, then float: mean * (1 / rescale), as the processor fuses them */
        m[c] = (float)((double)cfg->mean[c] * (1.0 / cfg->rescale));
        sd[c] = (float)((double)cfg->std[c] * (1.0 / cfg->rescale));
    }
    const int P = cfg->patch, T = cfg->temporal, M = cfg->merge;
    out->grid_t = 1;  /* a still image: one temporal patch, its frames the same image */
    out->grid_h = H / P;
    out->grid_w = W / P;
    out->n_rows = out->grid_t * out->grid_h * out->grid_w;
    out->dim = 3 * T * P * P;
    out->width = W;
    out->height = H;
    out->rows = malloc(sizeof(float) * (size_t)out->n_rows * out->dim);
    int r = 0;
    for (int bh = 0; bh < out->grid_h / M; bh++)
        for (int bw = 0; bw < out->grid_w / M; bw++)
            for (int mh = 0; mh < M; mh++)
                for (int mw = 0; mw < M; mw++, r++) {
                    const int y0 = (bh * M + mh) * P, x0 = (bw * M + mw) * P;
                    float *o = out->rows + (size_t)r * out->dim;
                    for (int c = 0; c < 3; c++)
                        for (int t = 0; t < T; t++)
                            for (int y = 0; y < P; y++)
                                for (int x = 0; x < P; x++)
                                    *o++ = ((float)res[((size_t)c * H + y0 + y) * W + x0 + x] - m[c]) / sd[c];
                }
    free(res);
    return 0;
}

void whittle_image_patches_free(whittle_image_patches *p) {
    free(p->rows);
    p->rows = NULL;
}
