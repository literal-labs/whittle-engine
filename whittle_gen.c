/* Generation on a whittle_session: the sampler, plain decoding and MTP speculative decoding.
 *
 * Distributions follow vLLM's order, the one the trainer samples under: presence penalty over the
 * tokens generated so far, temperature, top-k, top-p, then a draw. A sampled token's
 * distribution is the processed one, and speculative sampling accepts a draft d drawn from the
 * drafter's processed q with probability min(1, p(d)/q(d)), else draws from norm(max(0, p - q)),
 * which is exact in distribution (Leviathan et al. 2023; Chen et al. 2023).
 *
 * MTP (as the trainer serves it): MTP slot i reads the trunk's final-normed hidden
 * h_i and token x_{i+1}, at position i; its output predicts x_{i+2}. Each step:
 *   1. the head has run over the slots the last verify made true (h of each accepted row, the
 *      token after it), the last of which is the first draft's slot;
 *   2. later drafts chain: the head's own normed output and the previous draft as the next slot
 *      (overwritten by the next step's true slots);
 *   3. the trunk verifies [x_t, d_1..d_k] in one pass, each row bit-identical to stepping it and
 *      its DeltaNet state kept, so a rejection rolls back exactly (whittle_session_set_pos).
 * Drafts are over the head's draft vocabulary (whittle_engine_draft_vocab), as the trainer's harness drafts.
 */
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "whittle_gen.h"

#define MTP_MAX 15 /* drafts per step: a verify carries at most 16 rows */

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

void whittle_sampler_card(whittle_sampler *smp) {
    memset(smp, 0, sizeof *smp);
    smp->temperature = 1.0f;
    smp->top_p = 0.95f;
    smp->top_k = 20;
    smp->presence_penalty = 1.5f;
    smp->repetition_penalty = 1.0f;
}

void whittle_sampler_card_no_think(whittle_sampler *smp) {
    whittle_sampler_card(smp);
    smp->temperature = 0.7f;
    smp->top_p = 0.8f;
}

void whittle_sampler_greedy(whittle_sampler *smp) {
    memset(smp, 0, sizeof *smp);
    smp->top_p = 1.0f;
    smp->repetition_penalty = 1.0f;
}

/* ------------------------------------------------------------- rng ---- */

static uint64_t splitmix(uint64_t *x) {
    uint64_t z = (*x += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static double rng_u01(uint64_t *x) { return (double)(splitmix(x) >> 11) * (1.0 / 9007199254740992.0); }

/* ------------------------------------------------------ distributions -- */

/* A processed distribution: the token ids it gives mass to and their probabilities. */
#define TG_DIST_MAX 4096
typedef struct {
    int n;
    int32_t id[TG_DIST_MAX];
    float p[TG_DIST_MAX];
} tg_dist;

/* The seen set: generated token ids, for the presence penalty. */
typedef struct {
    uint32_t *bits;
    int32_t *list;
    int n, cap;
} tg_seen;

static int seen_has(const tg_seen *s, int32_t id) { return (s->bits[id >> 5] >> (id & 31)) & 1u; }
static void seen_add(tg_seen *s, int32_t id) {
    if (seen_has(s, id)) return;
    s->bits[id >> 5] |= 1u << (id & 31);
    if (s->n == s->cap) {
        s->cap = s->cap ? 2 * s->cap : 256;
        s->list = realloc(s->list, (size_t)s->cap * sizeof *s->list);
    }
    s->list[s->n++] = id;
}
static void seen_del(tg_seen *s, int32_t id) { /* only for the most recent, speculative adds */
    if (!seen_has(s, id)) return;
    s->bits[id >> 5] &= ~(1u << (id & 31));
    for (int i = s->n - 1; i >= 0; i--)
        if (s->list[i] == id) { s->list[i] = s->list[--s->n]; break; }
}

/* Logit i is token ID(i): i itself, or ids[i] over a draft vocabulary. */
#define ID(i) (ids ? ids[i] : (int32_t)(i))

/* Greedy: the largest logit, ties to the smallest token id (torch.argmax over the vocabulary
 * order returns the first maximum). */
static int32_t argmax_id(const float *lg, int n, const int32_t *ids) {
#if defined(__ARM_NEON)
    /* The whole vocabulary (ids NULL, so the tie-break is the lowest index): the largest value
     * with NEON, then its first index. The same token as the loop below, in half the time
     * (123 -> 60 us over 248k logits on an M5 Max), every decode step. */
    if (!ids && n >= 16) {
        float32x4_t m0 = vdupq_n_f32(lg[0]), m1 = m0, m2 = m0, m3 = m0;
        int i = 0;
        for (; i + 16 <= n; i += 16) {
            m0 = vmaxq_f32(m0, vld1q_f32(lg + i));
            m1 = vmaxq_f32(m1, vld1q_f32(lg + i + 4));
            m2 = vmaxq_f32(m2, vld1q_f32(lg + i + 8));
            m3 = vmaxq_f32(m3, vld1q_f32(lg + i + 12));
        }
        float mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        for (; i < n; i++)
            if (lg[i] > mx) mx = lg[i];
        if (mx == mx) /* no NaN: the first index holding the largest value */
            for (i = 0; i < n; i++)
                if (lg[i] == mx) return i;
    }
#endif
    int best = 0;
    float bv = lg[0];
    for (int i = 1; i < n; i++) {
        const float v = lg[i];
        if (v > bv || (v == bv && ID(i) < ID(best))) { bv = v; best = i; }
    }
    return ID(best);
}

/* Process logits lg[0, n) (token ids ID(i)) into a distribution. Greedy is a point mass. */
static void make_dist(const float *lg, int n, const int32_t *ids, const whittle_sampler *smp,
                      const tg_seen *seen, tg_dist *d) {
    if (smp->temperature <= 0.0f) {
        d->n = 1;
        d->id[0] = argmax_id(lg, n, ids);
        d->p[0] = 1.0f;
        return;
    }
    const float pp = smp->presence_penalty, rp = smp->repetition_penalty, T = smp->temperature;
    const uint32_t *ex = smp->penalty_exempt;
    int k = smp->top_k > 0 ? smp->top_k : TG_DIST_MAX;
    if (k > TG_DIST_MAX) k = TG_DIST_MAX;
    if (k > n) k = n;
    /* Top-k of the penalised logits by insertion into a sorted buffer (k is small, 20 for the card). */
    static __thread float val[TG_DIST_MAX];
    int cnt = 0;
#define PEN(i, x)                                                                   \
    do {                                                                            \
        if (seen && seen_has(seen, (i)) && !(ex && (ex[(i) >> 5] >> ((i) & 31)) & 1u)) { \
            if (rp != 1.0f) (x) = (x) > 0 ? (x) / rp : (x) * rp;                    \
            (x) -= pp;                                                              \
        }                                                                           \
    } while (0)
    /* Penalties only lower a logit when rp >= 1 and pp >= 0, so once k are kept, a run of 16
     * whose raw values are all <= the k-th could never enter: skip it with one NEON compare.
     * The kept set is the loop's own (173 -> 21 us over 248k logits on an M5 Max). */
#if defined(__ARM_NEON)
    const int skip_ok = rp >= 1.0f && pp >= 0.0f;
#endif
    for (int i = 0; i < n; i++) {
#if defined(__ARM_NEON)
        if (skip_ok && cnt == k && (i & 15) == 0 && i + 16 <= n) {
            const float32x4_t t = vdupq_n_f32(val[k - 1]);
            uint32x4_t g = vcgtq_f32(vld1q_f32(lg + i), t);
            g = vorrq_u32(g, vcgtq_f32(vld1q_f32(lg + i + 4), t));
            g = vorrq_u32(g, vcgtq_f32(vld1q_f32(lg + i + 8), t));
            g = vorrq_u32(g, vcgtq_f32(vld1q_f32(lg + i + 12), t));
            if (vmaxvq_u32(g) == 0) {
                i += 15;
                continue;
            }
        }
#endif
        float x = lg[i];
        const int32_t id = ID(i);
        PEN(id, x);
        if (cnt == k && x <= val[k - 1]) continue;
        int j = cnt < k ? cnt++ : k - 1;
        while (j > 0 && (val[j - 1] < x || (val[j - 1] == x && d->id[j - 1] > id))) {
            val[j] = val[j - 1];
            d->id[j] = d->id[j - 1];
            j--;
        }
        val[j] = x;
        d->id[j] = id;
    }
#undef PEN
    /* temperature, softmax over the kept set (sorted descending) */
    double sum = 0;
    for (int i = 0; i < cnt; i++) {
        const double e = exp((double)(val[i] - val[0]) / T);
        d->p[i] = (float)e;
        sum += e;
    }
    for (int i = 0; i < cnt; i++) d->p[i] = (float)(d->p[i] / sum);
    /* top-p: the smallest prefix whose mass reaches top_p (always at least one) */
    int keep = cnt;
    if (smp->top_p > 0.0f && smp->top_p < 1.0f) {
        double c = 0;
        for (int i = 0; i < cnt; i++) {
            c += d->p[i];
            if (c >= smp->top_p) { keep = i + 1; break; }
        }
    }
    /* min-p: drop tokens below min_p * max */
    if (smp->min_p > 0.0f) {
        const float floor_p = smp->min_p * d->p[0];
        int kk = 0;
        while (kk < keep && d->p[kk] >= floor_p) kk++;
        keep = kk ? kk : 1;
    }
    double s2 = 0;
    for (int i = 0; i < keep; i++) s2 += d->p[i];
    for (int i = 0; i < keep; i++) d->p[i] = (float)(d->p[i] / s2);
    d->n = keep;
}

static float dist_p(const tg_dist *d, int32_t id) {
    for (int i = 0; i < d->n; i++)
        if (d->id[i] == id) return d->p[i];
    return 0.0f;
}

static int32_t dist_draw(const tg_dist *d, uint64_t *rng) {
    if (d->n == 1) return d->id[0];
    const double u = rng_u01(rng);
    double c = 0;
    for (int i = 0; i < d->n; i++) {
        c += d->p[i];
        if (u < c) return d->id[i];
    }
    return d->id[d->n - 1];
}

/* Draw from norm(max(0, p - q)) — the residual after a rejected draft. */
static int32_t residual_draw(const tg_dist *p, const tg_dist *q, uint64_t *rng) {
    double tot = 0;
    for (int i = 0; i < p->n; i++) {
        const double r = (double)p->p[i] - (double)dist_p(q, p->id[i]);
        if (r > 0) tot += r;
    }
    if (tot <= 0) return dist_draw(p, rng);
    const double u = rng_u01(rng) * tot;
    double c = 0;
    int32_t last = p->id[0];
    for (int i = 0; i < p->n; i++) {
        const double r = (double)p->p[i] - (double)dist_p(q, p->id[i]);
        if (r <= 0) continue;
        c += r;
        last = p->id[i];
        if (u < c) return p->id[i];
    }
    return last;
}

#undef ID

/* ---------------------------------------------------------- generate -- */

typedef struct {
    const whittle_engine *eng;
    const whittle_sampler *smp;
    whittle_token_cb cb;
    void *user;
    whittle_gen_stats *st;
    double t_call;
    int max_new;
    int32_t *hist; /* prompt lookup: this call's prompt, then every token emitted */
    int hist_n, hist_cap;
} gen_ctx;

/* Emit one token; 1 when generation must stop. */
static int emit(gen_ctx *g, int32_t tok) {
    if (g->hist && g->hist_n < g->hist_cap) g->hist[g->hist_n++] = tok;
    if (g->st->n_generated == 0) g->st->t_first_token_s = now_s() - g->t_call;
    g->st->n_generated++;
    int stop = g->cb ? g->cb(tok, g->user) : 0;
    if ((!g->smp->ignore_eos && whittle_engine_is_eos(g->eng, tok)) ||
        g->st->n_generated >= g->max_new)
        stop = 1;
    return stop;
}

/* Prompt lookup's drafts: when the last m tokens of h occurred earlier, up to k of the tokens that
 * followed the latest such occurrence, into out. Returns how many (0: no match). */
static int lookup_draft(const int32_t *h, int n, int m, int k, int32_t *out) {
    if (n <= m) return 0;
    const int32_t *suf = h + n - m;
    for (int i = n - m - 1; i >= 0; i--) {
        if (h[i] != suf[0] || memcmp(h + i, suf, (size_t)m * sizeof *h)) continue;
        int c = 0; /* the tokens known after the occurrence, up to k, never an image's slot (negative) */
        while (c < k && i + m + c < n && h[i + m + c] >= 0) {
            out[c] = h[i + m + c];
            c++;
        }
        if (c) return c;
    }
    return 0;
}

int32_t whittle_argmax(const float *logits, int n) {
    return n > 0 ? argmax_id(logits, n, NULL) : -1;
}

int whittle_generate(whittle_session *s, const int32_t *prompt, int n_prompt,
                     const whittle_sampler *smp_in, int mtp_drafts, int max_new,
                     whittle_token_cb cb, void *user, whittle_gen_stats *stats) {
    return whittle_generate_lookup(s, prompt, n_prompt, smp_in, mtp_drafts, NULL, max_new, cb, user, stats);
}

int whittle_generate_lookup(whittle_session *s, const int32_t *prompt, int n_prompt,
                            const whittle_sampler *smp_in, int mtp_drafts, const whittle_lookup *lookup,
                            int max_new, whittle_token_cb cb, void *user, whittle_gen_stats *stats) {
    whittle_engine *eng = whittle_session_engine(s);
    const int V = whittle_engine_n_vocab(eng);
    whittle_gen_stats local;
    whittle_gen_stats *st = stats ? stats : &local;
    memset(st, 0, sizeof *st);
    whittle_sampler smp = *smp_in;
    if (smp.repetition_penalty == 0.0f) smp.repetition_penalty = 1.0f;
    if (smp.top_p == 0.0f) smp.top_p = 1.0f;
    uint64_t rng = smp.seed ? smp.seed : 0x5eedULL;
    if (mtp_drafts > MTP_MAX) mtp_drafts = MTP_MAX;
    if (mtp_drafts > 0 && !whittle_engine_has_mtp(eng)) mtp_drafts = 0;
    if (n_prompt <= 0 || max_new <= 0) return -1;
    const int lk_min = lookup && lookup->min_match > 0 ? lookup->min_match : 0;
    int lk_max = lookup && lookup->max_draft > 0 ? lookup->max_draft : 6;
    if (lk_max > MTP_MAX) lk_max = MTP_MAX;

    gen_ctx g = {eng, &smp, cb, user, st, now_s(), max_new, NULL, 0, 0};
    if (lk_min) {
        const int nc = lookup->context && lookup->n_context > 0 ? lookup->n_context : 0;
        g.hist_cap = nc + n_prompt + max_new + 1;
        if (!(g.hist = malloc((size_t)g.hist_cap * sizeof *g.hist))) return -3;
        if (nc) memcpy(g.hist, lookup->context, (size_t)nc * sizeof *g.hist);
        memcpy(g.hist + nc, prompt, (size_t)n_prompt * sizeof *prompt);
        g.hist_n = nc + n_prompt;
    }
    tg_seen seen = {calloc((size_t)V / 32 + 1, 4), NULL, 0, 0};
    const int n_draft = mtp_drafts ? whittle_engine_draft_vocab(eng, NULL, 0) : 0;
    int32_t *dids = mtp_drafts ? malloc((size_t)n_draft * sizeof *dids) : NULL;
    float *lg = malloc((size_t)(MTP_MAX + 1) * (size_t)V * sizeof(float));
    float *dlg = mtp_drafts ? malloc((size_t)n_draft * sizeof(float)) : NULL;
    tg_dist *pd = malloc(sizeof *pd), *qd = malloc((size_t)(MTP_MAX + 1) * sizeof *qd);
    int rc = 0;
    if (!seen.bits || !lg || !pd || !qd || (mtp_drafts && (!dids || !dlg))) { rc = -3; goto out; }
    if (mtp_drafts) whittle_engine_draft_vocab(eng, dids, n_draft);

    /* Prefill; with MTP the head runs over the prompt's slots alongside. */
    const int trunk_start = whittle_session_pos(s);
    double t0 = now_s();
    if (mtp_drafts) whittle_session_mtp_follow(s, 1);
    whittle_session_set_prompt_rollback(s, 0); /* nothing here rolls back into the prompt */
    rc = whittle_session_eval(s, prompt, n_prompt, lg);
    whittle_session_set_prompt_rollback(s, -1);
    if (mtp_drafts) whittle_session_mtp_follow(s, 0);
    if (rc) goto out;
    st->n_prompt = n_prompt;
    make_dist(lg, V, NULL, &smp, &seen, pd);
    int32_t x = dist_draw(pd, &rng); /* the token just emitted, not yet in the trunk */
    seen_add(&seen, x);
    /* The prompt's last slot: (h of its last row, x), the first draft's. */
    if (mtp_drafts &&
        (rc = whittle_session_mtp(s, 0, -1, &x, 1, trunk_start + n_prompt - 1, dlg)))
        goto out;
    st->t_prefill_s = now_s() - t0;
    t0 = now_s();
    if (emit(&g, x)) goto done;

    if (mtp_drafts <= 0 && !lk_min) {
        /* Nothing below rolls back (the last token drawn is emitted, never fed), so the steps
         * store no DeltaNet snapshots. */
        whittle_session_set_decode_rollback(s, 0);
        for (;;) {
            if (whittle_session_pos(s) >= whittle_session_max_ctx(s)) break; /* the context is full */
            if ((rc = whittle_session_eval(s, &x, 1, lg))) break;
            st->n_steps++;
            make_dist(lg, V, NULL, &smp, &seen, pd);
            x = dist_draw(pd, &rng);
            seen_add(&seen, x);
            if (emit(&g, x)) break;
        }
        whittle_session_set_decode_rollback(s, 1);
        if (rc) goto out;
        goto done;
    }

    /* Speculative steps. Invariant at the top: x is emitted but not in the trunk, which ends at
     * position T - 1; dlg holds the first draft's logits (slot T - 1, with x as its token). */
    for (;;) {
        const int T = whittle_session_pos(s);
        /* A step's k + 1 rows must fit the context: fewer drafts near its end, none past it */
        const int room = whittle_session_max_ctx(s) - T - 1;
        if (room < 0) goto done;
        int32_t rows[MTP_MAX + 1];
        int added[MTP_MAX + 1];
        rows[0] = x;
        /* Prompt lookup first: a match's continuation is drafted as certain (q = 1 on it). */
        int k = lk_min ? lookup_draft(g.hist, g.hist_n, lk_min, lk_max < room ? lk_max : room, rows + 1) : 0;
        const int from_lookup = k > 0;
        for (int j = 1; j <= k; j++) {
            qd[j].n = 1;
            qd[j].id[0] = rows[j];
            qd[j].p[0] = 1.0f;
        }
        if (!from_lookup && mtp_drafts <= 0) {
            /* Prompt lookup without MTP and no match: a plain step, as the loop above takes. A
             * single-token eval is bit-identical to a one-row verify and draws the same token, but
             * reads the weights through the decode GEMV and stores no DeltaNet snapshot: nothing
             * rolls back to it, since a later verify rolls back only within its own rows. */
            whittle_session_set_decode_rollback(s, 0);
            rc = whittle_session_eval(s, &x, 1, lg);
            whittle_session_set_decode_rollback(s, 1);
            if (rc) goto out;
            st->n_steps++;
            make_dist(lg, V, NULL, &smp, &seen, pd);
            x = dist_draw(pd, &rng);
            seen_add(&seen, x);
            if (emit(&g, x)) goto done;
            continue;
        }
        if (!from_lookup) {
            k = mtp_drafts < room ? mtp_drafts : room;
            for (int j = 1; j <= k; j++) {
                make_dist(dlg, n_draft, dids, &smp, &seen, &qd[j]);
                rows[j] = dist_draw(&qd[j], &rng);
                added[j] = !seen_has(&seen, rows[j]);
                seen_add(&seen, rows[j]); /* the next draft is conditioned on this one */
                if (j < k && (rc = whittle_session_mtp(s, 1, 0, &rows[j], 1, T + j - 1, dlg)))
                    goto out;
            }
            for (int j = k; j >= 1; j--)
                if (added[j]) seen_del(&seen, rows[j]);
        }
        /* Verify [x, d_1..d_k]: k + 1 trunk rows. */
        if ((rc = whittle_session_verify_logits(s, rows, k + 1, lg))) goto out;
        st->n_steps++;
        if (from_lookup) {
            st->n_lookup_steps++;
            st->n_lookup_drafted += k;
        } else {
            st->n_drafted += k;
        }
        int a = 0; /* drafts accepted */
        int32_t next = 0;
        int stop = 0;
        for (;;) {
            make_dist(lg + (size_t)a * V, V, NULL, &smp, &seen, pd);
            if (a == k) { next = dist_draw(pd, &rng); break; }
            const int32_t d = rows[a + 1];
            int ok;
            if (smp.temperature <= 0.0f) {
                ok = pd->id[0] == d;
            } else {
                const float pv = dist_p(pd, d), qv = dist_p(&qd[a + 1], d);
                ok = qv > 0 && rng_u01(&rng) < (double)(pv / qv);
            }
            if (!ok) {
                next = smp.temperature <= 0.0f ? pd->id[0] : residual_draw(pd, &qd[a + 1], &rng);
                break;
            }
            seen_add(&seen, d);
            a++;
            if (from_lookup) st->n_lookup_accepted++;
            else st->n_accepted++;
            if ((stop = emit(&g, d))) break;
        }
        /* Keep x and the accepted drafts. */
        if ((rc = whittle_session_set_pos(s, T + a + 1))) goto out;
        if (stop) goto done;
        seen_add(&seen, next);
        if (emit(&g, next)) goto done;
        /* The head's true slots for the kept rows: (h of row j, the token after it) at T + j
         * for j = 0..a, the token after row a being `next`. The last is the next first draft. */
        int32_t nxt[MTP_MAX + 1];
        for (int j = 0; j < a; j++) nxt[j] = rows[j + 1];
        nxt[a] = next;
        if (mtp_drafts > 0 && (rc = whittle_session_mtp(s, 0, 0, nxt, a + 1, T, dlg))) goto out;
        x = next;
    }

done:
    st->t_decode_s = now_s() - t0;
out:
    free(seen.bits);
    free(seen.list);
    free(dids);
    free(lg);
    free(dlg);
    free(pd);
    free(qd);
    free(g.hist);
    return rc;
}
