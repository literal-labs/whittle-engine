/* WHITTLE_PROTOCOL=vismem: the app's memory with the language model, and the vision tower beside it, set up as
 * tg_server sets them up (Metal, a rollback ring of the MTP default's depth, two prefix-cache states), through a
 * chat turn per image: <|vision_start|>, the image's embeddings, <|vision_end|>, a question, then a greedy
 * decode. At each stage: the physical footprint (what iOS counts toward the app's limit) and
 * os_proc_available_memory (how much more the app may take); a thread samples both every 5 ms between stages,
 * so a stage's peak is caught too. The images are drawn here (a gradient with noise), so the job needs no image
 * files: the memory an image takes depends on its size, not its content.
 *   WHITTLE_VISMEM_CTX       context (default 8192)
 *   WHITTLE_VISMEM_SIZES     image sizes, WxH, comma-separated (default 640x480,1600x1220: 1,200 and 3,072 patches)
 *   WHITTLE_VISMEM_DECODE    tokens generated after each image (default 64)
 *   WHITTLE_VISMEM_VISION    0: the language model alone, one text turn (default 1)
 *   WHITTLE_VISION_PRECISION f32 or bf16, as tg_server's --vision-precision
 * Reads Documents/model.whittlebin and Documents/vision/vision.whittlebin; writes Documents/out/vismem.json,
 * its "nonce" field WHITTLE_NONCE. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <os/proc.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>

#include "whittle_engine.h"
#include "whittle_image.h"
#include "whittle_vision.h"

static uint64_t footprint_now(uint64_t *peak) {
    task_vm_info_data_t vi;
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vi, &n) != KERN_SUCCESS) return 0;
    if (peak) *peak = vi.ledger_phys_footprint_peak;
    return vi.phys_footprint;
}

static _Atomic uint64_t g_max_fp, g_min_avail;
static _Atomic int g_run;

static void *sampler(void *arg) {
    (void)arg;
    while (atomic_load(&g_run)) {
        const uint64_t f = footprint_now(NULL), a = os_proc_available_memory();
        if (f > atomic_load(&g_max_fp)) atomic_store(&g_max_fp, f);
        if (a < atomic_load(&g_min_avail)) atomic_store(&g_min_avail, a);
        usleep(5000);
    }
    return NULL;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static NSMutableArray *g_stages;
static double g_t0;

/* A stage done: the footprint now, the ledger's peak, and the sampler's extremes since the last stage. */
static void stage(NSString *name, NSDictionary *extra) {
    uint64_t peak = 0;
    const uint64_t now = footprint_now(&peak), avail = os_proc_available_memory();
    uint64_t mx = atomic_exchange(&g_max_fp, now), mn = atomic_exchange(&g_min_avail, avail);
    if (now > mx) mx = now;
    if (avail < mn) mn = avail;
    NSMutableDictionary *d = [@{@"stage": name, @"t_s": @(now_s() - g_t0), @"footprint": @(now), @"ledger_peak": @(peak),
                                @"avail": @(avail), @"stage_max_footprint": @(mx), @"stage_min_avail": @(mn)} mutableCopy];
    if (extra) [d addEntriesFromDictionary:extra];
    [g_stages addObject:d];
    fprintf(stderr, "[vismem] %-24s footprint %.3f GB (stage max %.3f), available %.3f GB (stage min %.3f)\n", name.UTF8String,
            now / 1e9, mx / 1e9, avail / 1e9, mn / 1e9);
}

static int argmax(const float *l, int n) {
    int b = 0;
    for (int i = 1; i < n; i++)
        if (l[i] > l[b]) b = i;
    return b;
}

static int env_int(const char *k, int d) {
    const char *v = getenv(k);
    return v && *v ? atoi(v) : d;
}

/* w x h RGB: a gradient with a little noise, so no two patches are alike */
static uint8_t *draw(int w, int h) {
    uint8_t *rgb = malloc((size_t)w * h * 3);
    uint32_t r = 12345;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            r = r * 1664525u + 1013904223u;
            uint8_t *p = rgb + ((size_t)y * w + x) * 3;
            p[0] = (uint8_t)(255 * x / w), p[1] = (uint8_t)(255 * y / h), p[2] = (uint8_t)(r >> 24);
        }
    return rgb;
}

static void generate(whittle_session *s, float *lg, int nv, int n) {
    for (int i = 0; i < n; i++) {
        int32_t tok = argmax(lg, nv);
        whittle_session_eval(s, &tok, 1, lg);
    }
}

void whittle_bench_vismem(void) {
    NSString *docs = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES)[0];
    const char *nonce = getenv("WHITTLE_NONCE"), *sizes_env = getenv("WHITTLE_VISMEM_SIZES");
    const int ctx = env_int("WHITTLE_VISMEM_CTX", 8192), n_gen = env_int("WHITTLE_VISMEM_DECODE", 64),
              use_vision = env_int("WHITTLE_VISMEM_VISION", 1);
    NSArray<NSString *> *sizes =
        [@(sizes_env && *sizes_env ? sizes_env : "640x480,1600x1220") componentsSeparatedByString:@","];
    g_stages = [NSMutableArray array];
    NSMutableDictionary *res = [@{@"nonce": @(nonce ? nonce : "-"), @"ctx": @(ctx), @"generate": @(n_gen),
                                  @"ram": @(NSProcessInfo.processInfo.physicalMemory)} mutableCopy];
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    res[@"gpu"] = dev.name ?: @"";
    g_t0 = now_s();
    atomic_store(&g_max_fp, 0);
    atomic_store(&g_min_avail, UINT64_MAX);
    atomic_store(&g_run, 1);
    pthread_t th;
    pthread_create(&th, NULL, sampler, NULL);
    stage(@"launch", nil);

    char err[512] = {0};
    whittle_engine_options o;
    whittle_engine_options_init(&o);
    o.backend = 1;
    whittle_engine *m =
        whittle_engine_open_ex([docs stringByAppendingPathComponent:@"model.whittlebin"].UTF8String, &o, err, sizeof err);
    whittle_session *s = NULL;
    whittle_vision *v = NULL;
    float *lg = NULL;
    void *pc[2] = {NULL, NULL};
    if (!m) {
        res[@"error"] = [NSString stringWithFormat:@"model: %s", err];
        goto done;
    }
    whittle_engine_warm(m);
    stage(@"model open", nil);
    {
        const int drafts = whittle_engine_mtp_default(m), depth = (drafts > 1 ? drafts : 1) + 1; /* tg_server's ring */
        s = whittle_session_new_rollback(m, ctx, depth);
        if (!s) {
            res[@"error"] = @"session";
            goto done;
        }
        /* tg_server's two prefix-cache states, written once a prompt is cached: written here, so they count */
        const size_t sb = whittle_session_state_bytes(s);
        for (int k = 0; k < 2; k++) {
            pc[k] = malloc(sb);
            whittle_session_state_save(s, pc[k]);
        }
        res[@"mtp_drafts"] = @(drafts);
        res[@"rollback"] = @(depth);
        res[@"state_bytes"] = @(sb);
    }
    stage(@"session", nil);
    const int nv = whittle_engine_n_vocab(m);
    lg = malloc(sizeof(float) * (size_t)nv);
    int32_t t[256];
    int nt = whittle_engine_tokenize(m, "<|im_start|>user\n", 0, t, 256);
    whittle_session_eval(s, t, nt, lg);
    if (!use_vision) {
        nt = whittle_engine_tokenize(m, "Describe a busy street at night.<|im_end|>\n<|im_start|>assistant\n", 0, t, 256);
        whittle_session_eval(s, t, nt, lg);
        generate(s, lg, nv, n_gen);
        stage(@"text turn", @{@"pos": @(whittle_session_pos(s))});
        goto done;
    }
    v = whittle_vision_open([docs stringByAppendingPathComponent:@"vision/vision.whittlebin"].UTF8String, err, sizeof err);
    if (!v) {
        res[@"error"] = [NSString stringWithFormat:@"vision: %s", err];
        goto done;
    }
    {
        const whittle_vision_text *vt = whittle_vision_text_cfg(v);
        const int merge = whittle_vision_image_cfg(v)->merge;
        whittle_engine_set_mrope(m, vt->image_token_id, vt->mrope_section, vt->mrope_interleaved);
        res[@"vision_backend"] = @(whittle_vision_backend(v));
        stage(@"vision open", nil);
        for (NSString *size in sizes) {
            int w = 0, h = 0;
            if (sscanf(size.UTF8String, "%dx%d", &w, &h) != 2 || w <= 0 || h <= 0) {
                res[@"error"] = [NSString stringWithFormat:@"size %@: WxH", size];
                goto done;
            }
            uint8_t *rgb = draw(w, h);
            whittle_image_patches p = {0};
            const int bad = whittle_image_patches_rgb(rgb, w, h, whittle_vision_image_cfg(v), &p, err, sizeof err);
            free(rgb);
            if (bad) {
                res[@"error"] = [NSString stringWithFormat:@"%@: %s", size, err];
                goto done;
            }
            float *e = malloc(sizeof(float) * (size_t)whittle_vision_n_embd(v, &p) * whittle_vision_out_dim(v));
            const double t1 = now_s();
            if (whittle_vision_encode(v, &p, e, err, sizeof err)) {
                res[@"error"] = [NSString stringWithFormat:@"encode %@: %s", size, err];
                free(e);
                whittle_image_patches_free(&p);
                goto done;
            }
            stage([NSString stringWithFormat:@"encode %@", size],
                  @{@"width": @(w), @"height": @(h), @"patches": @(p.n_rows), @"tokens": @(whittle_vision_n_embd(v, &p)),
                    @"encode_s": @(now_s() - t1)});
            int32_t vs = vt->vision_start_token_id, ve = vt->vision_end_token_id;
            whittle_session_eval(s, &vs, 1, lg);
            whittle_session_eval_image(s, e, p.grid_h / merge, p.grid_w / merge, lg);
            whittle_session_eval(s, &ve, 1, lg);
            free(e);
            whittle_image_patches_free(&p);
            nt = whittle_engine_tokenize(m, "What is in this picture?<|im_end|>\n<|im_start|>assistant\n", 0, t, 256);
            whittle_session_eval(s, t, nt, lg);
            generate(s, lg, nv, n_gen);
            stage([NSString stringWithFormat:@"turn %@", size], @{@"pos": @(whittle_session_pos(s))});
            nt = whittle_engine_tokenize(m, "<|im_end|>\n<|im_start|>user\n", 0, t, 256);
            whittle_session_eval(s, t, nt, lg);
        }
    }
done:
    atomic_store(&g_run, 0);
    pthread_join(th, NULL);
    stage(@"end", nil);
    res[@"stages"] = g_stages;
    NSString *outd = [docs stringByAppendingPathComponent:@"out"];
    [NSFileManager.defaultManager createDirectoryAtPath:outd withIntermediateDirectories:YES attributes:nil error:nil];
    [[NSJSONSerialization dataWithJSONObject:res options:NSJSONWritingPrettyPrinted error:nil]
        writeToFile:[outd stringByAppendingPathComponent:@"vismem.json"]
         atomically:YES];
    fprintf(stderr, "[whittle] DONE vismem%s%s\n", res[@"error"] ? ": " : "", res[@"error"] ? [res[@"error"] UTF8String] : "");
    free(lg);
    free(pc[0]), free(pc[1]);
    if (v) whittle_vision_close(v);
    if (s) whittle_session_free(s);
    if (m) whittle_engine_free(m);
}
