#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <os/proc.h>
#include <unistd.h>
#include <mach/mach.h>
#import "whittle_engine.h"
#import <time.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

/* This process's physical footprint now and at its peak, in bytes (what jetsam counts). The mapped
 * model file is file-backed and not in it, though the GPU reads it in place. */
static NSDictionary *footprint(void) {
    task_vm_info_data_t vi;
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vi, &n) != KERN_SUCCESS) return @{};
    return @{@"now": @(vi.phys_footprint), @"peak": @(vi.ledger_phys_footprint_peak)};
}

static int argmax(const float *l, int n) {
    int best = 0; float bv = l[0];
    for (int i = 1; i < n; i++) if (l[i] > bv) { bv = l[i]; best = i; }
    return best;
}

void whittle_bench_vision(void); /* WhittleVisionCheck.m */
void whittle_bench_vismem(void); /* WhittleVisionMemory.m */

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* tg_cli.c's main, compiled in as tg_cli_main (project.yml): the cli protocol runs exactly the
 * tool the Mac's parity check and bench run, one job per launch, so each job is a fresh process
 * as it is on the Mac. */
extern int tg_cli_main(int argc, char **argv);

#ifdef WHITTLE_LLAMA_BENCH
/* llama.cpp's llama-bench as a library (tools/llama-bench, llama-bench-impl), linked only when
 * ios_bench.py --build --llama-ios points at an iOS build of whittle-llama.cpp: the same model as a
 * GGUF, on llama.cpp, on the same phone. WHITTLE_TOOL=llama-bench runs it instead of tg_cli. */
extern int llama_bench(int argc, char **argv) __asm__("__Z11llama_benchiPPc"); /* C++: int llama_bench(int, char **) */
#endif
#ifdef WHITTLE_LLAMA_CLI
/* llama.cpp's llama-cli as a library (tools/cli, llama-cli-impl): one single-turn generation per launch, with
 * the fork's speculative modes (WHITTLE_TOOL=llama-cli). */
extern int llama_cli(int argc, char **argv) __asm__("__Z9llama_cliiPPc"); /* C++: int llama_cli(int, char **) */
#endif

static const char *thermal_name(void) {
    static const char *names[] = {"nominal", "fair", "serious", "critical"};
    return names[(int)NSProcessInfo.processInfo.thermalState];
}

static NSDictionary *battery(void) {
    __block NSDictionary *d;
    dispatch_sync(dispatch_get_main_queue(), ^{
        UIDevice *u = UIDevice.currentDevice;
        u.batteryMonitoringEnabled = YES;
        static NSString *states[] = {@"unknown", @"unplugged", @"charging", @"full"};
        d = @{@"level": @(u.batteryLevel), @"state": states[(int)u.batteryState]};
    });
    return d;
}

/* End the process with rc once the app is active; call it off the main thread. An app that exits
 * while iOS is still launching it (a thermal check takes ~0.1 s) is launched again ~0.6 s later,
 * without the launch's environment, so the relaunch ran the default tg250 bench: a model load and
 * three 250/250 reps that nobody asked for, while a driver waited for the phone to cool. That was
 * the WhittleBench process (a new pid) still listed by `devicectl device info processes` after a
 * thermal check. Waiting until active, then half a second, stops the relaunch. _exit, not exit():
 * exit() from this thread left the process alive (atexit/UIKit). */
static void quit(int rc) {
    for (int i = 0; i < 50; i++) {
        __block BOOL active;
        dispatch_sync(dispatch_get_main_queue(), ^{
            active = UIApplication.sharedApplication.applicationState == UIApplicationStateActive;
        });
        if (active) break;
        usleep(100000);
    }
    usleep(500000);
    fflush(NULL);
    _exit(rc);
}

@interface BenchVC : UIViewController
@property (nonatomic, strong) UILabel *label;
@property (nonatomic, strong) UILabel *statusLabel;
@end

@implementation BenchVC

- (void)viewDidLoad {
    [super viewDidLoad];
    self.view.backgroundColor = UIColor.blackColor;
    self.label = [[UILabel alloc] init];
    self.label.font = [UIFont monospacedSystemFontOfSize:48 weight:UIFontWeightBold];
    self.label.textColor = UIColor.greenColor;
    self.label.text = @"Running...";
    self.label.textAlignment = NSTextAlignmentCenter;
    self.label.translatesAutoresizingMaskIntoConstraints = NO;
    [self.view addSubview:self.label];
    self.statusLabel = [[UILabel alloc] init];
    self.statusLabel.font = [UIFont systemFontOfSize:14];
    self.statusLabel.textColor = UIColor.lightGrayColor;
    self.statusLabel.text = @"Loading model...";
    self.statusLabel.textAlignment = NSTextAlignmentCenter;
    self.statusLabel.numberOfLines = 0;
    self.statusLabel.translatesAutoresizingMaskIntoConstraints = NO;
    [self.view addSubview:self.statusLabel];
    [NSLayoutConstraint activateConstraints:@[
        [self.label.centerXAnchor constraintEqualToAnchor:self.view.centerXAnchor],
        [self.label.centerYAnchor constraintEqualToAnchor:self.view.centerYAnchor],
        [self.statusLabel.topAnchor constraintEqualToAnchor:self.label.bottomAnchor constant:20],
        [self.statusLabel.centerXAnchor constraintEqualToAnchor:self.view.centerXAnchor],
    ]];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        [self runBench];
    });
}

/* WHITTLE_PROTOCOL=cli WHITTLE_JOB=<name>: run tg_cli (or, with WHITTLE_TOOL=llama-bench, the linked
 * llama-bench) with the arguments in
 * Documents/jobs/<name>.args (NUL-separated; "@model" is Documents/model.whittlebin and
 * "@docs/x" is Documents/x), stdout and stderr to Documents/out/<name>.out and .err, the device
 * and its thermal state before and after to Documents/out/<name>.info.json, then exit with
 * tg_cli's status. Any other WHITTLE_* variable passed at launch reaches the engine as on a Mac.
 * Driven by ios_bench.py. */
- (void)runCli {
    NSString *docs = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES)[0];
    const char *job = getenv("WHITTLE_JOB");
    if (!job || strchr(job, '/')) { fprintf(stderr, "[whittle] DONE cli - rc 2 (WHITTLE_JOB)\n"); quit(2); }
    NSString *jobs = [docs stringByAppendingPathComponent:@"jobs"];
    NSString *outd = [docs stringByAppendingPathComponent:@"out"];
    [NSFileManager.defaultManager createDirectoryAtPath:outd withIntermediateDirectories:YES attributes:nil error:nil];
    NSString *base = [outd stringByAppendingPathComponent:@(job)];
    NSData *raw = [NSData dataWithContentsOfFile:[jobs stringByAppendingPathComponent:
                                                  [NSString stringWithFormat:@"%s.args", job]]];
    if (!raw) { fprintf(stderr, "[whittle] DONE cli %s rc 2 (no args file)\n", job); quit(2); }
    const char *tool = getenv("WHITTLE_TOOL"); /* tg_cli (default) or llama-bench */
    const bool llama = tool && !strcmp(tool, "llama-bench");
    const bool lcli = tool && !strcmp(tool, "llama-cli");
#ifndef WHITTLE_LLAMA_CLI
    if (lcli) { fprintf(stderr, "[whittle] DONE cli %s rc 3 (built without llama-cli)\n", job); quit(3); }
#endif
#ifndef WHITTLE_LLAMA_BENCH
    if (llama) { fprintf(stderr, "[whittle] DONE cli %s rc 3 (built without llama-bench)\n", job); quit(3); }
#endif
    NSMutableArray<NSString *> *args = [NSMutableArray arrayWithObject:lcli ? @"llama-cli" : llama ? @"llama-bench" : @"tg_cli"];
    const char *p = raw.bytes, *end = p + raw.length;
    while (p < end) {
        size_t n = strnlen(p, (size_t)(end - p));
        NSString *a = [[NSString alloc] initWithBytes:p length:n encoding:NSUTF8StringEncoding];
        if ([a isEqualToString:@"@model"]) a = [docs stringByAppendingPathComponent:@"model.whittlebin"];
        else if ([a hasPrefix:@"@docs/"]) a = [docs stringByAppendingPathComponent:[a substringFromIndex:6]];
        [args addObject:a];
        p += n + 1;
    }
    int argc = (int)args.count;
    char **argv = calloc((size_t)argc + 1, sizeof(char *));
    for (int i = 0; i < argc; i++) argv[i] = strdup(args[i].UTF8String);

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSProcessInfo *pi = NSProcessInfo.processInfo;
    NSString *tool_name = lcli ? @"llama-cli" : llama ? @"llama-bench" : @"tg_cli";
    NSMutableDictionary *info = [@{
        @"job": @(job), @"tool": tool_name, @"nonce": @(getenv("WHITTLE_NONCE") ?: "-"), @"gpu": dev.name ?: @"", @"apple10": @([dev supportsFamily:MTLGPUFamilyApple10]),
        @"apple9": @([dev supportsFamily:MTLGPUFamilyApple9]),
        @"gpu_budget": @(dev.recommendedMaxWorkingSetSize), @"ram": @(pi.physicalMemory),
        @"os": pi.operatingSystemVersionString, @"lowpower": @(pi.lowPowerModeEnabled),
        @"thermal_start": @(thermal_name()), @"avail_mem_start": @(os_proc_available_memory()),
        @"battery_start": battery(), @"time_start": @(NSDate.date.timeIntervalSince1970),
    } mutableCopy];
    /* WHITTLE_BRIGHTNESS (0 to 1): the display's brightness for this job, set before it starts, since a
     * whole-phone power reading includes the display (ios_bench.py's energy steps pass --brightness).
     * iOS keeps an app's setting while the app is in front, and applies it a moment later (read at once,
     * the old value comes back), so it is read back after half a second and recorded. */
    const char *bright = getenv("WHITTLE_BRIGHTNESS");
    if (bright) {
        const double b = atof(bright);
        __block double now = -1;
        dispatch_sync(dispatch_get_main_queue(), ^{ UIScreen.mainScreen.brightness = (CGFloat)b; });
        usleep(500000);
        dispatch_sync(dispatch_get_main_queue(), ^{ now = UIScreen.mainScreen.brightness; });
        info[@"brightness_set"] = @(b);
        info[@"brightness_read"] = @(now);
    }
    const int con = dup(2);
    dprintf(con, "[whittle] cli %s: %d args, thermal %s\n", job, argc - 1, thermal_name());
    dispatch_async(dispatch_get_main_queue(), ^{
        self.label.text = @"cli";
        self.statusLabel.text = @(job);
    });
    freopen([base stringByAppendingString:@".out"].UTF8String, "w", stdout);
    freopen([base stringByAppendingString:@".err"].UTF8String, "w", stderr);
    const double t0 = now_s();
    int rc;
#ifdef WHITTLE_LLAMA_CLI
    if (lcli) rc = llama_cli(argc, argv); else
#endif
#ifdef WHITTLE_LLAMA_BENCH
    rc = llama ? llama_bench(argc, argv) : tg_cli_main(argc, argv);
#else
    rc = tg_cli_main(argc, argv);
#endif
    fflush(stdout);
    fflush(stderr);
    info[@"rc"] = @(rc);
    info[@"wall_s"] = @(now_s() - t0);
    info[@"time_end"] = @(NSDate.date.timeIntervalSince1970); /* unix time: lines a job up with a power trace */
    info[@"thermal_end"] = @(thermal_name());
    info[@"battery_end"] = battery();
    info[@"footprint"] = footprint();
    info[@"avail_mem_end"] = @(os_proc_available_memory());
    [[NSJSONSerialization dataWithJSONObject:info options:0 error:nil]
        writeToFile:[base stringByAppendingString:@".info.json"] atomically:YES];
    dprintf(con, "[whittle] DONE cli %s rc %d thermal %s %.1fs\n", job, rc, thermal_name(), now_s() - t0);
    quit(rc);
}

- (void)runBench {
    /* WHITTLE_PROTOCOL=thermal reports the OS thermal state and exits without
     * loading the model, so a driver can wait for `nominal` before a run. */
    const char *proto0 = getenv("WHITTLE_PROTOCOL");
    if (proto0 && !strcmp(proto0, "thermal")) {
        static const char *names[] = {"nominal", "fair", "serious", "critical"};
        NSProcessInfo *pi = NSProcessInfo.processInfo;
        fprintf(stderr, "[whittle] DONE thermal %s lowpower %d\n", names[(int)pi.thermalState],
                (int)pi.lowPowerModeEnabled);
        /* and to a file: a launch's console can miss the line of an app that exits at once */
        NSString *docs = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES)[0];
        NSString *outd = [docs stringByAppendingPathComponent:@"out"];
        [NSFileManager.defaultManager createDirectoryAtPath:outd withIntermediateDirectories:YES attributes:nil error:nil];
        const char *nonce = getenv("WHITTLE_NONCE");
        [[NSString stringWithFormat:@"%s %s %d\n", nonce ? nonce : "-", names[(int)pi.thermalState],
                                    (int)pi.lowPowerModeEnabled]
            writeToFile:[outd stringByAppendingPathComponent:@"thermal.txt"] atomically:YES
               encoding:NSUTF8StringEncoding error:nil];
        quit(0);
    }
    if (proto0 && !strcmp(proto0, "cli")) {
        [self runCli];
        return;
    }
    if (proto0 && !strcmp(proto0, "vismem")) {
        dispatch_async(dispatch_get_main_queue(), ^{ self.label.text = @"vismem"; });
        whittle_bench_vismem();
        quit(0);
    }
    if (proto0 && !strcmp(proto0, "vision")) {
        dispatch_async(dispatch_get_main_queue(), ^{ self.label.text = @"vision"; });
        whittle_bench_vision();
        quit(0);
    }
    NSString *docs = NSSearchPathForDirectoriesInDomains(
        NSDocumentDirectory, NSUserDomainMask, YES)[0];
    NSString *modelPath = [docs stringByAppendingPathComponent:@"model.whittlebin"];
    struct stat st;
    if (stat(modelPath.UTF8String, &st) != 0) {
        fprintf(stderr, "[whittle] model not found at %s\n", modelPath.UTF8String);
        dispatch_async(dispatch_get_main_queue(), ^{
            self.statusLabel.text = [NSString stringWithFormat:@"No model at %@", modelPath];
            self.label.text = @"- tok/s";
        });
        return;
    }
    fprintf(stderr, "[whittle] model found: %s (%lld bytes)\n", modelPath.UTF8String, (long long)st.st_size);
    char err[512] = {0};
    whittle_engine_options opts;
    whittle_engine_options_init(&opts);
    opts.backend = 1; // Metal
    whittle_engine *eng = whittle_engine_open_ex(modelPath.UTF8String, &opts, err, sizeof err);
    if (!eng) {
        NSString *e = [NSString stringWithUTF8String:err];
        fprintf(stderr, "[whittle] open failed: %s\n", err);
        dispatch_async(dispatch_get_main_queue(), ^{
            self.statusLabel.text = [NSString stringWithFormat:@"Open failed: %@", e];
            self.label.text = @"- tok/s";
        });
        return;
    }
    int nVocab = whittle_engine_n_vocab(eng);
    fprintf(stderr, "[whittle] engine opened, vocab=%d\n", nVocab);
    float *logits = malloc((size_t)nVocab * sizeof(float));
    whittle_session *sess = whittle_session_new(eng, 2048);
    fprintf(stderr, "[whittle] session created, metal=%d\n", whittle_session_uses_metal(sess));
    // Two protocols, both reported.
    //
    //   tg128    1-token prompt, 128 generated, 5 reps — llama-bench's tg128
    //            shape.
    //   tg250    250-token prompt, 250 generated, 3 reps, mean — matches the
    //            published mlx-swift protocol a third-party number is quoted
    //            under. Decode slows as the KV cache grows, so a 1-token-prompt
    //            figure is not comparable with one taken behind a 250-token
    //            prompt; without this the two cannot be put side by side.
    //
    // Mean is reported alongside best because the published figure is a mean,
    // and this device throttles ~27% across five reps — best-of and mean are
    // materially different statistics here, so quoting one against the other
    // would overstate us.
    int32_t *prompt = malloc(512 * sizeof(int32_t));
    for (int i = 0; i < 512; i++) prompt[i] = (int32_t)((i % (nVocab - 2)) + 1);

    int32_t tok = 1;
    whittle_session_eval(sess, &tok, 1, logits);
    for (int i = 0; i < 8; i++) {
        tok = argmax(logits, nVocab);
        whittle_session_eval(sess, &tok, 1, logits);
    }
    whittle_session_reset(sess);
    fprintf(stderr, "[whittle] warmup done\n");

    double tg128Best = 0, tg128Mean = 0, tgBest = 0, tgMean = 0, ppMean = 0;
    double pp512Best = 0, pp512Mean = 0;

    // One protocol per launch by default. Running both back to back measures
    // the second one on a heat-soaked device: this phone loses ~39% across
    // three 250-token reps, which is larger than any kernel change being
    // tested. Select with WHITTLE_PROTOCOL=tg128|tg250 (default tg250, the
    // comparable one); WHITTLE_PROTOCOL=both restores the back-to-back run
    // and is only meaningful if you do not care about the second figure.
    const char *proto = getenv("WHITTLE_PROTOCOL");
    if (!proto) proto = "tg250";
    const int wantTg128 = !strcmp(proto, "tg128") || !strcmp(proto, "both");
    const int wantTg  = !strcmp(proto, "tg250") || !strcmp(proto, "both");
    /* pp512: prefill throughput over a 512-token prompt, nothing generated, the
     * shape published prefill figures use. Not part of `both`. */
    const int wantPp  = !strcmp(proto, "pp512");
    /* WHITTLE_PAUSE: seconds idle between reps (default 0.5). The GPU's power
     * budget runs out within seconds of full load and refills within ~30 s,
     * long before iOS reports a thermal state, so back-to-back reps measure a
     * throttling curve; a 30 s pause measures the unthrottled speed.
     * WHITTLE_REPS overrides the rep count, e.g. 10 back to back for the
     * sustained figure. */
    const char *ev;
    const double pause = (ev = getenv("WHITTLE_PAUSE")) ? atof(ev) : 0.5;
    const int repsOverride = (ev = getenv("WHITTLE_REPS")) ? atoi(ev) : 0;
    static const char *thermalName[] = {"nominal", "fair", "serious", "critical"};
    fprintf(stderr, "[whittle] protocol=%s pause=%.1fs lowpower=%d\n", proto, pause,
            (int)NSProcessInfo.processInfo.lowPowerModeEnabled);

    for (int phase = 0; phase < 3; phase++) {
        if (phase == 0 && !wantTg128) continue;
        if (phase == 1 && !wantTg) continue;
        if (phase == 2 && !wantPp) continue;
        static const int promptLen[] = {1, 250, 512}, predictLen[] = {128, 250, 0};
        static const char *names[] = {"tg128", "tg250", "pp512"};
        const int nPrompt  = promptLen[phase];
        const int nPredict = predictLen[phase];
        const int nReps    = repsOverride > 0 ? repsOverride : (phase ? 3 : 5);
        const char *name   = names[phase];
        double best = 0, sum = 0, ppSum = 0;

        for (int r = 0; r < nReps; r++) {
            whittle_session_reset(sess);
            double p0 = now_s();
            whittle_session_eval(sess, prompt, nPrompt, logits);
            const double pps = nPrompt / (now_s() - p0);
            ppSum += pps;
            double t0 = now_s();
            for (int i = 0; i < nPredict; i++) {
                tok = argmax(logits, nVocab);
                if (whittle_session_eval(sess, &tok, 1, logits) != 0) break;
            }
            /* pp512 ranks on the prefill rate; the others on decode. */
            const double tps = nPredict ? nPredict / (now_s() - t0) : pps;
            if (tps > best) best = tps;
            sum += tps;
            fprintf(stderr, "[whittle] %s rep %d: %.1f tok/s (thermal %s)\n", name, r, tps,
                    thermalName[(int)NSProcessInfo.processInfo.thermalState]);
            usleep((useconds_t)(pause * 1e6));
        }
        if (phase == 2)      { pp512Best = best; pp512Mean = sum / nReps; }
        else if (phase == 1) { tgBest = best; tgMean = sum / nReps; ppMean = ppSum / nReps; }
        else                 { tg128Best = best; tg128Mean = sum / nReps; }
    }
    free(prompt);

    fprintf(stderr, "[whittle] DONE tg128(1/128): best %.1f mean %.1f | "
                    "tg250(250/250): best %.1f mean %.1f prefill %.1f tok/s | "
                    "pp512: best %.1f mean %.1f tok/s\n",
            tg128Best, tg128Mean, tgBest, tgMean, ppMean, pp512Best, pp512Mean);

    whittle_session_free(sess);
    whittle_engine_free(eng);
    free(logits);
    dispatch_async(dispatch_get_main_queue(), ^{
        self.label.text = [NSString stringWithFormat:@"%.1f tok/s", tgMean];
        self.statusLabel.text = [NSString stringWithFormat:
            @"tg250 mean %.1f · best %.1f\ntg128(1/128) mean %.1f · best %.1f\nprefill %.1f · %d vocab",
            tgMean, tgBest, tg128Mean, tg128Best, ppMean, nVocab];
    });
}
@end

/* iOS 27 refuses to launch an app that has not adopted the scene
 * lifecycle, so the window belongs to the scene rather than the app. */
@interface SceneDelegate : UIResponder <UIWindowSceneDelegate>
@property (nonatomic, strong) UIWindow *window;
@end

@implementation SceneDelegate
- (void)scene:(UIScene *)scene
    willConnectToSession:(UISceneSession *)session
                 options:(UISceneConnectionOptions *)options {
    self.window = [[UIWindow alloc] initWithWindowScene:(UIWindowScene *)scene];
    self.window.rootViewController = [[BenchVC alloc] init];
    [self.window makeKeyAndVisible];
}
@end

@interface AppDelegate : UIResponder <UIApplicationDelegate>
@end
@implementation AppDelegate
- (BOOL)application:(UIApplication *)app didFinishLaunchingWithOptions:(NSDictionary *)opts {
    return YES;
}
@end

int main(int argc, char *argv[]) {
    @autoreleasepool {
        UIApplicationMain(argc, argv, nil, @"AppDelegate");
    }
}
