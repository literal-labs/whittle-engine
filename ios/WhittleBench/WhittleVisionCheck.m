/* WHITTLE_PROTOCOL=vision: the vision encoder and image processing on the phone, against references made on
 * the Mac. Documents/vision/: vision.whittlebin; list.txt (names); in/<name>.txt and .pv (the processor's
 * patch rows); ref/<name>.f64.emb (transformers' embeddings in float64); img/<name>.<ext> (the image files
 * those rows came from); corpus/{list.txt, in/<file>, out/<file>.rgb} (more files and Pillow's pixels).
 * Writes Documents/out/vision.txt, its first line WHITTLE_NONCE: per image the GPU's and the CPU's time and
 * their error against the reference; per image file whether the phone's decode and patches match the served
 * processor's; then the corpus's pixels against Pillow's. */
#import <Metal/Metal.h>
#import <UIKit/UIKit.h>
#include <math.h>

#include "whittle_image.h"
#include "whittle_vision.h"

static NSMutableString *g_out;
static void say(NSString *fmt, ...) NS_FORMAT_FUNCTION(1, 2);
static void say(NSString *fmt, ...) {
    va_list a;
    va_start(a, fmt);
    NSString *s = [[NSString alloc] initWithFormat:fmt arguments:a];
    va_end(a);
    [g_out appendString:s];
    [g_out appendString:@"\n"];
    fprintf(stderr, "%s\n", s.UTF8String);
}

static NSString *cmp(const float *a, const float *b, size_t n) {
    double d2 = 0, b2 = 0, a2 = 0, dot = 0, mx = 0;
    for (size_t i = 0; i < n; i++) {
        const double d = (double)a[i] - b[i];
        d2 += d * d, b2 += (double)b[i] * b[i], a2 += (double)a[i] * a[i], dot += (double)a[i] * b[i];
        if (fabs(d) > mx) mx = fabs(d);
    }
    return [NSString stringWithFormat:@"max|d| %.3g, rel %.3g, cos %.9f", mx, sqrt(d2 / b2), dot / sqrt(a2 * b2)];
}

void whittle_bench_vision(void) {
    NSString *root = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES)[0];
    NSString *docs = [root stringByAppendingPathComponent:@"vision"];
    const char *nonce = getenv("WHITTLE_NONCE");
    g_out = [NSMutableString stringWithFormat:@"%s\n", nonce ? nonce : "-"];
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    say(@"device %@, GPU %@, thermal %ld", UIDevice.currentDevice.model, dev.name,
        (long)NSProcessInfo.processInfo.thermalState);
    char err[512];
    NSDate *t0 = [NSDate date];
    whittle_vision *v = whittle_vision_open([docs stringByAppendingPathComponent:@"vision.whittlebin"].UTF8String, err, sizeof err);
    if (!v) {
        say(@"open: %s", err);
        goto done;
    }
    say(@"opened in %.2f s, backend %s", -[t0 timeIntervalSinceNow], whittle_vision_backend(v));
    {
        NSString *list = [NSString stringWithContentsOfFile:[docs stringByAppendingPathComponent:@"list.txt"]
                                                  encoding:NSUTF8StringEncoding error:NULL];
        for (NSString *name in [list componentsSeparatedByCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet]) {
            if (!name.length) continue;
            NSString *txt = [NSString stringWithContentsOfFile:[docs stringByAppendingFormat:@"/in/%@.txt", name]
                                                      encoding:NSUTF8StringEncoding error:NULL];
            int w, h, gt, gh, gw, n, dim;
            if (sscanf(txt.UTF8String, "%d %d %d %d %d %d %d", &w, &h, &gt, &gh, &gw, &n, &dim) != 7) {
                say(@"%@: no in/%@.txt", name, name);
                continue;
            }
            NSData *pv = [NSData dataWithContentsOfFile:[docs stringByAppendingFormat:@"/in/%@.pv", name]];
            NSData *ref = [NSData dataWithContentsOfFile:[docs stringByAppendingFormat:@"/ref/%@.f64.emb", name]];
            whittle_image_patches p = {(float *)pv.bytes, gt, gh, gw, n, dim, w, h};
            const int ne = whittle_vision_n_embd(v, &p), od = whittle_vision_out_dim(v);
            const size_t m = (size_t)ne * od;
            float *g = malloc(sizeof(float) * m), *c = malloc(sizeof(float) * m);
            double best = 1e9, first = 0;
            for (int r = 0; r < 4; r++) {
                NSDate *t = [NSDate date];
                if (whittle_vision_encode(v, &p, g, err, sizeof err)) {
                    say(@"%@: encode: %s", name, err);
                    break;
                }
                const double s = -[t timeIntervalSinceNow];
                if (r == 0) first = s;
                if (s < best) best = s;
            }
            NSDate *t = [NSDate date];
            whittle_vision_encode_cpu(v, &p, c, err, sizeof err);
            const double cpu_s = -[t timeIntervalSinceNow];
            say(@"%@: %dx%d patches -> %d x %d; %s %.3f s (first %.3f), cpu %.3f s, thermal %ld", name, gh, gw, ne, od,
                whittle_vision_backend(v), best, first, cpu_s, (long)NSProcessInfo.processInfo.thermalState);
            if (ref.length == m * sizeof(float)) {
                say(@"  %s vs transformers f64: %@", whittle_vision_backend(v), cmp(g, ref.bytes, m));
                say(@"  cpu vs transformers f64: %@", cmp(c, ref.bytes, m));
            } else {
                say(@"  no reference (ref/%@.f64.emb)", name);
            }
            say(@"  %s vs cpu: %@", whittle_vision_backend(v), cmp(g, c, m));
            free(g);
            free(c);
        }
        /* the phone's decode and patches of each image file, against the served processor's patch rows */
        NSArray *imgs = [NSFileManager.defaultManager contentsOfDirectoryAtPath:[docs stringByAppendingPathComponent:@"img"] error:NULL];
        for (NSString *f in [imgs sortedArrayUsingSelector:@selector(compare:)]) {
            NSString *name = f.stringByDeletingPathExtension;
            NSData *bytes = [NSData dataWithContentsOfFile:[docs stringByAppendingFormat:@"/img/%@", f]];
            NSData *ref = [NSData dataWithContentsOfFile:[docs stringByAppendingFormat:@"/in/%@.pv", name]];
            uint8_t *rgb;
            int w, h;
            whittle_image_patches p;
            NSDate *t = [NSDate date];
            if (whittle_image_decode(bytes.bytes, bytes.length, &rgb, &w, &h, err, sizeof err) ||
                whittle_image_patches_rgb(rgb, w, h, whittle_vision_image_cfg(v), &p, err, sizeof err)) {
                say(@"img %@: %s", f, err);
                continue;
            }
            const double ms = -[t timeIntervalSinceNow] * 1e3;
            free(rgb);
            const size_t m = (size_t)p.n_rows * p.dim;
            size_t diff = 0;
            if (ref.length == m * sizeof(float))
                for (size_t i = 0; i < m; i++) diff += p.rows[i] != ((const float *)ref.bytes)[i];
            say(@"img %@: %dx%d -> %dx%d patches in %.1f ms; vs the served processor's patch rows: %@", f, w, h,
                p.grid_h, p.grid_w, ms,
                ref.length == m * sizeof(float) ? [NSString stringWithFormat:@"%zu of %zu values differ", diff, m]
                                                : @"size mismatch");
            whittle_image_patches_free(&p);
        }
        /* corpus/: each file's pixels against Pillow's (corpus/out/<name>.rgb) */
        NSString *cdir = [docs stringByAppendingPathComponent:@"corpus"];
        NSString *clist = [NSString stringWithContentsOfFile:[cdir stringByAppendingPathComponent:@"list.txt"]
                                                    encoding:NSUTF8StringEncoding error:NULL];
        if (clist) {
            int nf = 0, nbad = 0;
            double tsum = 0;
            for (NSString *name in [clist componentsSeparatedByString:@"\n"]) {
                if (!name.length) continue;
                @autoreleasepool {
                    NSData *b = [NSData dataWithContentsOfFile:[cdir stringByAppendingFormat:@"/in/%@", name]];
                    NSData *px = [NSData dataWithContentsOfFile:[cdir stringByAppendingFormat:@"/out/%@.rgb", name]];
                    uint8_t *rgb;
                    int w, h;
                    NSDate *t = [NSDate date];
                    const int rc = whittle_image_decode(b.bytes, b.length, &rgb, &w, &h, err, sizeof err);
                    tsum += -[t timeIntervalSinceNow];
                    nf++;
                    if (rc) {
                        say(@"corpus %@: %s", name, err);
                        nbad++;
                        continue;
                    }
                    const size_t m = (size_t)w * h * 3;
                    size_t d = px.length == m ? 0 : m;
                    if (px.length == m)
                        for (size_t k = 0; k < m; k++) d += rgb[k] != ((const uint8_t *)px.bytes)[k];
                    if (d) {
                        say(@"corpus %@: %zu of %zu values differ from Pillow", name, d, m);
                        nbad++;
                    }
                    free(rgb);
                }
            }
            say(@"corpus: %d files, %d differ from Pillow 12.3.0; decode %.2f ms a file on average", nf, nbad,
                nf ? tsum / nf * 1e3 : 0.0);
        }
        whittle_vision_close(v);
    }
done:;
    NSString *outd = [root stringByAppendingPathComponent:@"out"];
    [NSFileManager.defaultManager createDirectoryAtPath:outd withIntermediateDirectories:YES attributes:nil error:nil];
    [g_out writeToFile:[outd stringByAppendingPathComponent:@"vision.txt"] atomically:YES encoding:NSUTF8StringEncoding error:NULL];
}
