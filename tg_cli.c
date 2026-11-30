/* tg_cli — generate, time and dump with whittle_engine + whittle_gen from the command line.
 *
 *   tg_cli <model.whittlebin> -p "prompt" [-n 64] [--metal] [--mtp K] [--temp T] [--seed S] [--chat]
 *          sampling: Qwen3.5-9B's model card (--no-think: its non-thinking settings) unless a flag
 *          sets it: --temp / --top-p / --top-k build on greedy (--card: on the card), --greedy is greedy
 *          [--lookup M] [--lookup-draft K]   prompt lookup: draft from an M-token match in the context
 *   tg_cli <model.whittlebin> --ids 1,2,3 --dump logits.f32   every position's logits (vocab order)
 *   tg_cli <model.whittlebin> --ids 1,2,3 -n 16 --greedy-ids  greedy continuation printed as ids
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "whittle_gen.h"

static int g_print_text = 1;
static const whittle_engine *g_m;
static int32_t g_out[65536];
static int g_nout;

static int on_token(int32_t tok, void *user) {
    (void)user;
    if (g_nout < (int)(sizeof g_out / sizeof g_out[0])) g_out[g_nout++] = tok;
    if (g_print_text) {
        char buf[256];
        int n = whittle_engine_piece_text(g_m, tok, buf, sizeof buf);
        if (n > 0) fwrite(buf, 1, (size_t)n, stdout);
        fflush(stdout);
    }
    return 0;
}

static int parse_ids(const char *s, int32_t *out, int cap) {
    int n = 0;
    while (*s && n < cap) {
        out[n++] = (int32_t)strtol(s, (char **)&s, 10);
        while (*s == ',' || *s == ' ') s++;
    }
    return n;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.whittlebin> [-p prompt | --ids a,b,c] [-n N] [--metal] [--mtp K]\n"
                        "       [--temp T] [--top-p P] [--top-k K] [--card | --greedy] [--seed S] [--chat] [--no-think]\n"
                        "       [--dump file.f32] [--greedy-ids] [--threads N] [--ctx N] [--lookup M] [--lookup-draft K]\n"
                        "       [--ignore-eos]\n", argv[0]);
        return 2;
    }
    const char *path = argv[1], *prompt = NULL, *ids_s = NULL, *dump = NULL;
    unsigned long long seed0 = 1;
    const char *time_spec = NULL;
    int draws = 0, reps = 3, n_new = 32, metal = 0, mtp = 0, chat = 0, think = 1, greedy_ids = 0, threads = 0, ctx = 8192;
    int ignore_eos = 0; /* generate all -n tokens past end of sequence, for fixed-length benchmarks */
    whittle_lookup lookup = {.min_match = 0, .max_draft = 6};
    /* the sampler: the model card's unless a flag sets one; --temp / --top-p / --top-k build on greedy
     * (as they always have, so a bench's explicit sampler is unchanged) or on the card with --card */
    int base = 0; /* 0: the card's (thinking or not, by --no-think), 1: greedy, 2: the card's thinking */
    float o_temp = -1, o_top_p = -1;
    int o_top_k = -1, seed_set = 0;
    unsigned long long seed = 0;
    whittle_sampler smp;
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "-p") && v) { prompt = v; i++; }
        else if (!strcmp(a, "--ids") && v) { ids_s = v; i++; }
        else if (!strcmp(a, "-n") && v) { n_new = atoi(v); i++; }
        else if (!strcmp(a, "--metal")) metal = 1;
        else if (!strcmp(a, "--mtp") && v) { mtp = atoi(v); i++; }
        else if (!strcmp(a, "--lookup") && v) { lookup.min_match = atoi(v); i++; }
        else if (!strcmp(a, "--lookup-draft") && v) { lookup.max_draft = atoi(v); i++; }
        else if (!strcmp(a, "--temp") && v) { o_temp = (float)atof(v); i++; }
        else if (!strcmp(a, "--top-p") && v) { o_top_p = (float)atof(v); i++; }
        else if (!strcmp(a, "--top-k") && v) { o_top_k = atoi(v); i++; }
        else if (!strcmp(a, "--seed") && v) { seed = strtoull(v, NULL, 10); seed_set = 1; i++; }
        else if (!strcmp(a, "--card")) base = 2;
        else if (!strcmp(a, "--greedy")) base = 1;
        else if (!strcmp(a, "--chat")) chat = 1;
        else if (!strcmp(a, "--no-think")) think = 0;
        else if (!strcmp(a, "--dump") && v) { dump = v; i++; }
        else if (!strcmp(a, "--greedy-ids")) greedy_ids = 1;
        else if (!strcmp(a, "--ignore-eos")) ignore_eos = 1;
        else if (!strcmp(a, "--threads") && v) { threads = atoi(v); i++; }
        else if (!strcmp(a, "--ctx") && v) { ctx = atoi(v); i++; }
        else if (!strcmp(a, "--draws") && v) { draws = atoi(v); i++; }
        else if (!strcmp(a, "--time") && v) { time_spec = v; i++; }
        else if (!strcmp(a, "--reps") && v) { reps = atoi(v); i++; }
        else if (!strcmp(a, "--seed0") && v) { seed0 = strtoull(v, NULL, 10); i++; }
        else { fprintf(stderr, "unknown argument %s\n", a); return 2; }
    }
    /* --greedy-ids (a parity check) and an explicit --temp / --top-p / --top-k start from greedy */
    if (!base && (greedy_ids || o_temp >= 0 || o_top_p >= 0 || o_top_k >= 0)) base = 1;
    if (base == 1) whittle_sampler_greedy(&smp);
    else if (base == 2 || think) whittle_sampler_card(&smp);
    else whittle_sampler_card_no_think(&smp);
    if (o_temp >= 0) smp.temperature = o_temp;
    if (o_top_p >= 0) smp.top_p = o_top_p;
    if (o_top_k >= 0) smp.top_k = o_top_k;
    if (seed_set) smp.seed = seed;
    smp.ignore_eos = ignore_eos;
    char err[512];
    whittle_engine_options opts;
    whittle_engine_options_init(&opts);
    opts.backend = metal;
    opts.n_threads = threads;
    whittle_engine *m = whittle_engine_open_ex(path, &opts, err, sizeof err);
    if (!m) { fprintf(stderr, "open: %s\n", err); return 1; }
    if (metal) whittle_engine_warm(m);
    g_m = m;
    int32_t *ids = malloc(sizeof(int32_t) * 65536);
    int n = 0;
    if (time_spec) {
        /* The standard on-device measures:
         *   --time decode:D:N   prefill D random tokens, then N decode steps, each feeding the greedy
         *                       token; prints the decode seconds (fastest of --reps)
         *   --time prompt:P     P random tokens through to the first token's logits (TTFT); fastest
         *   --time prefill:D:P  prefill D random tokens (untimed), then P more through to the first
         *                       token's logits: llama-bench's pp P at depth D (-p P -n 0 -d D); fastest
         *   --time bw:MB        the GPU's sustained read bandwidth over an MB-megabyte buffer (GB/s, fastest
         *                       of --reps): the ceiling decode's tokens/s x weight bytes is held against
         * Random ids are fixed by --seed0; each repetition starts from an empty session. */
        char kind[16] = {0};
        int a1 = 0, a2 = 0;
        sscanf(time_spec, "%15[^:]:%d:%d", kind, &a1, &a2);
        if (!strcmp(kind, "bw")) {
            const size_t bytes = (size_t)(a1 > 0 ? a1 : 1024) << 20;
            const double gbps = whittle_engine_read_bandwidth(bytes, reps);
            if (gbps <= 0) { fprintf(stderr, "bw: no Metal device, or the buffer could not be allocated\n"); return 1; }
            printf("{\"kind\":\"bw\",\"a\":%d,\"b\":0,\"bytes\":%zu,\"gbps\":%.3f,\"seconds\":%.6f}\n", a1 > 0 ? a1 : 1024,
                   bytes, gbps, (double)bytes / gbps / 1e9);
            return 0;
        }
        const int need = (a1 > 0 ? a1 : 0) + (a2 > 0 ? a2 : 0) + 16 + (strcmp(kind, "decodeslope") ? 0 : reps * 320);
        /* As plain generation runs: a 2-slot ring, and neither the prompt nor the decode steps
         * store DeltaNet snapshots (the library's default 32-slot ring writes a ~50 MB snapshot
         * every token, which generation never does) */
        whittle_session *ts = whittle_session_new_rollback(m, need > ctx ? need : ctx, 1);
        if (!ts) { fprintf(stderr, "session alloc failed\n"); return 1; }
        whittle_session_set_prompt_rollback(ts, 0);
        whittle_session_set_decode_rollback(ts, 0);
        const int V = whittle_engine_n_vocab(m);
        const int n_rnd = a1 + (!strcmp(kind, "prefill") && a2 > 0 ? a2 : 0);
        int32_t *rnd = malloc(sizeof(int32_t) * (size_t)(n_rnd + 1));
        unsigned long long x = seed0 * 0x9E3779B97F4A7C15ull + 1;
        for (int i = 0; i < n_rnd; i++) { x = x * 6364136223846793005ull + 1442695040888963407ull; rnd[i] = (int32_t)((x >> 33) % 150000u) + 1000; }
        float *lg = malloc(sizeof(float) * (size_t)V);
        double best = 1e30;
        for (int r = 0; r < (strcmp(kind, "decodeslope") ? reps : 1); r++) {
            whittle_session_reset(ts);
            if (!strcmp(kind, "decode")) {
                if (a1 > 0 && whittle_session_eval(ts, rnd, a1, lg)) { fprintf(stderr, "eval failed\n"); return 1; }
                int32_t tok = 1000;
                if (a1 > 0) tok = whittle_argmax(lg, V);
                struct timespec t0, t1;
                clock_gettime(CLOCK_MONOTONIC, &t0);
                for (int i = 0; i < a2; i++) {
                    if (whittle_session_eval(ts, &tok, 1, lg)) { fprintf(stderr, "eval failed\n"); return 1; }
                    tok = whittle_argmax(lg, V);
                }
                clock_gettime(CLOCK_MONOTONIC, &t1);
                const double t = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
                if (t < best) best = t;
            } else if (!strcmp(kind, "decodeslope")) {
                /* prefill D once, then pairs of 64- and 256-step decodes from the state it leaves:
                 * the slope between them, best of --reps pairs (depth drifts by < 1k tokens) */
                if (a1 > 0 && whittle_session_eval(ts, rnd, a1, lg)) { fprintf(stderr, "eval failed\n"); return 1; }
                int32_t tok = 1000;
                double fast[2] = {1e30, 1e30}; /* fastest of the reps, per length (the frame's rule) */
                for (int pr = 0; pr < reps; pr++) {
                    double tt[2];
                    const int lens[2] = {64, 256};
                    for (int li = 0; li < 2; li++) {
                        struct timespec t0, t1;
                        clock_gettime(CLOCK_MONOTONIC, &t0);
                        for (int i = 0; i < lens[li]; i++) {
                            if (whittle_session_eval(ts, &tok, 1, lg)) { fprintf(stderr, "eval failed\n"); return 1; }
                            tok = whittle_argmax(lg, V);
                        }
                        clock_gettime(CLOCK_MONOTONIC, &t1);
                        tt[li] = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
                    }
                    if (tt[0] < fast[0]) fast[0] = tt[0];
                    if (tt[1] < fast[1]) fast[1] = tt[1];
                }
                best = (256 - 64) / (fast[1] - fast[0]); /* reported as a rate (tok/s) for this kind */
            } else if (!strcmp(kind, "prefill")) {
                /* as a prompt is evaluated: no snapshots; the depth untimed, then a2 tokens timed */
                whittle_session_set_prompt_rollback(ts, 0);
                if (a1 > 0 && whittle_session_eval(ts, rnd, a1, lg)) { fprintf(stderr, "eval failed\n"); return 1; }
                struct timespec t0, t1;
                clock_gettime(CLOCK_MONOTONIC, &t0);
                if (whittle_session_eval(ts, rnd + a1, a2, lg)) { fprintf(stderr, "eval failed\n"); return 1; }
                clock_gettime(CLOCK_MONOTONIC, &t1);
                const double t = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
                if (t < best) best = t;
            } else if (!strcmp(kind, "prompt")) {
                /* as whittle_generate (and so the server) evaluates a prompt: no snapshots */
                whittle_session_set_prompt_rollback(ts, 0);
                struct timespec t0, t1;
                clock_gettime(CLOCK_MONOTONIC, &t0);
                if (whittle_session_eval(ts, rnd, a1, lg)) { fprintf(stderr, "eval failed\n"); return 1; }
                const int32_t b = whittle_argmax(lg, V);
                clock_gettime(CLOCK_MONOTONIC, &t1);
                const double t = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
                if (t < best) best = t;
                (void)b;
            } else { fprintf(stderr, "unknown --time kind %s\n", kind); return 2; }
        }
        printf("{\"kind\":\"%s\",\"a\":%d,\"b\":%d,\"seconds\":%.6f}\n", kind, a1, a2, best);
        return 0;
    }
    if (ids_s) n = parse_ids(ids_s, ids, 65536);
    else if (prompt) {
        char *text = (char *)prompt;
        if (chat) {
            size_t L = strlen(prompt) + 128;
            text = malloc(L);
            snprintf(text, L, "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s", prompt,
                     think ? "<think>\n" : "<think>\n\n</think>\n\n");
        }
        n = whittle_engine_tokenize(m, text, 0, ids, 65536);
        if (n < 0) { fprintf(stderr, "tokenize failed\n"); return 1; }
    } else { fprintf(stderr, "need -p or --ids\n"); return 2; }

    /* Rollback depth: MTP's verify rolls back at most `mtp` positions, so the DeltaNet snapshot ring
     * needs mtp + 1 slots, not the library's 32 (each slot is the whole recurrent state, ~50 MB; a
     * deep ring cost ~0.5 GB a draft on iOS for nothing). WHITTLE_DELTANET_SNAP_CAP still overrides. */
    const int lk_draft = lookup.max_draft > 0 ? (lookup.max_draft < 15 ? lookup.max_draft : 15) : 6; /* 0 = 6, as the library */
    const int drafts = lookup.min_match > 0 && lk_draft > mtp ? lk_draft : mtp; /* prompt lookup's too */
    /* Room for the prompt, every generated token and a step's drafts: a fixed-length run
     * (--ignore-eos) would otherwise stop with "generate failed" as it nears --ctx */
    if (ctx < n + n_new + drafts + 1) ctx = n + n_new + drafts + 1;
    whittle_session *s = getenv("WHITTLE_DELTANET_SNAP_CAP")
                             ? whittle_session_new(m, ctx)
                             : whittle_session_new_rollback(m, ctx, (drafts > 1 ? drafts : 1) + 1);
    if (!s) { fprintf(stderr, "session alloc failed\n"); return 1; }
    if (dump) {
        const int V = whittle_engine_n_vocab(m);
        float *all = malloc((size_t)n * V * sizeof(float));
        for (int i = 0; i < n; i++)
            if (whittle_session_eval(s, &ids[i], 1, all + (size_t)i * V)) { fprintf(stderr, "eval failed\n"); return 1; }
        FILE *f = fopen(dump, "wb");
        fwrite(all, sizeof(float), (size_t)n * V, f);
        fclose(f);
        printf("{\"ids\":[");
        for (int i = 0; i < n; i++) {
            int best = 0;
            for (int j = 1; j < V; j++) if (all[(size_t)i * V + j] > all[(size_t)i * V + best]) best = j;
            printf("%s%d", i ? "," : "", best);
        }
        printf("]}\n");
        return 0;
    }
    if (draws > 0) {
        /* N independent generations, seeds seed0 .. seed0 + N - 1, one JSON line each. */
        g_print_text = 0;
        whittle_gen_stats st;
        int acc = 0, dr = 0;
        for (int d = 0; d < draws; d++) {
            whittle_session_reset(s);
            smp.seed = seed0 + (unsigned long long)d;
            g_nout = 0;
            if (whittle_generate_lookup(s, ids, n, &smp, mtp, &lookup, n_new, on_token, NULL, &st)) { fprintf(stderr, "generate failed\n"); return 1; }
            acc += st.n_accepted;
            dr += st.n_drafted;
            printf("[");
            for (int i = 0; i < g_nout; i++) printf("%s%d", i ? "," : "", g_out[i]);
            printf("]\n");
        }
        fprintf(stderr, "[tg] %d draws, drafts %d accepted %d\n", draws, dr, acc);
        return 0;
    }
    g_print_text = !greedy_ids;
    whittle_gen_stats st;
    const int grc = whittle_generate_lookup(s, ids, n, &smp, mtp, &lookup, n_new, on_token, NULL, &st);
    if (grc) {
        fprintf(stderr, "generate failed (rc %d)\n", grc);
        return 1;
    }
    if (greedy_ids) {
        printf("{\"tokens\":[");
        for (int i = 0; i < g_nout; i++) printf("%s%d", i ? "," : "", g_out[i]);
        printf("]}\n");
    } else {
        printf("\n");
    }
    fprintf(stderr,
            "[tg] prompt %d tok, %.1f tok/s prefill | %d generated, %.2f tok/s decode | ttft %.3fs | "
            "steps %d, drafts %d accepted %d (%.0f%%)\n",
            st.n_prompt, st.t_prefill_s > 0 ? st.n_prompt / st.t_prefill_s : 0, st.n_generated,
            st.t_decode_s > 0 ? st.n_generated / st.t_decode_s : 0, st.t_first_token_s, st.n_steps,
            st.n_drafted, st.n_accepted, st.n_drafted ? 100.0 * st.n_accepted / st.n_drafted : 0.0);
    if (lookup.min_match > 0)
        fprintf(stderr, "[tg] lookup: %d of %d steps, drafts %d accepted %d (%.0f%%)\n", st.n_lookup_steps, st.n_steps,
                st.n_lookup_drafted, st.n_lookup_accepted,
                st.n_lookup_drafted ? 100.0 * st.n_lookup_accepted / st.n_lookup_drafted : 0.0);
    whittle_session_free(s);
    whittle_engine_free(m);
    return 0;
}
