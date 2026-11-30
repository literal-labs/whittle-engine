/* Generation on a whittle_session: the sampler, and speculative decoding with the
 * model's MTP head where it carries one (whittle_engine_has_mtp). */
#ifndef WHITTLE_GEN_H
#define WHITTLE_GEN_H

#include <stdint.h>

#include "whittle_engine.h"

#ifdef __cplusplus
extern "C" {
#endif

/* temperature <= 0 is greedy. top_k 0 = off, top_p 1 = off, min_p 0 = off.
 * presence_penalty is OpenAI-style (subtracted once from every token generated so far). */
typedef struct {
    float temperature;
    float top_p;
    int32_t top_k;
    float min_p;
    float presence_penalty;
    float repetition_penalty; /* 1 = off */
    uint64_t seed;
    int32_t ignore_eos; /* 1 = generate past EOS (benchmarks), as llama.cpp's ignore_eos */
    /* Optional bitmap over the vocabulary (bit id%32 of word id/32): tokens the presence and
     * repetition penalties never apply to (punctuation, the prompt's words). NULL = none, vLLM's. */
    const uint32_t *penalty_exempt;
} whittle_sampler;

/* The model card's sampler, thinking mode, general tasks (Qwen3.5-9B card "Best
 * Practices", as the trainer's sampler holds it and the trainer's harness times decode under):
 * temperature 1.0, top_p 0.95, top_k 20, presence_penalty 1.5. */
void whittle_sampler_card(whittle_sampler *smp);
/* The card's non-thinking sampler (thinking off): temperature 0.7, top_p 0.8, top_k 20,
 * presence_penalty 1.5. */
void whittle_sampler_card_no_think(whittle_sampler *smp);
void whittle_sampler_greedy(whittle_sampler *smp);

typedef struct {
    int32_t n_prompt;
    int32_t n_generated;
    int32_t n_drafted;  /* MTP drafts proposed */
    int32_t n_accepted; /* MTP drafts accepted */
    int32_t n_steps;    /* trunk steps (verify passes) */
    double t_prefill_s;
    double t_decode_s;
    double t_first_token_s; /* from the call to the first token emitted */
    int32_t n_lookup_steps;    /* steps whose drafts came from prompt lookup */
    int32_t n_lookup_drafted;  /* prompt-lookup drafts proposed */
    int32_t n_lookup_accepted; /* prompt-lookup drafts accepted */
} whittle_gen_stats;

/* Prompt lookup: drafts taken from the context itself. When the last min_match tokens (of this
 * call's prompt and what it has generated so far) occurred earlier, the tokens that followed that
 * earlier occurrence, up to max_draft of them, are the step's drafts, verified in one trunk pass as
 * MTP's are; a step with no such match drafts with the MTP head (or decodes plainly). As exact as
 * MTP: greedy emits the greedy tokens, sampled is speculative sampling with the draft as certain.
 * It pays on output that copies its input (editing code, quoting a document): a long match is
 * mostly accepted, and one pass then advances up to max_draft + 1 tokens. min_match 0 = off. */
typedef struct {
    int32_t min_match; /* tokens that must match (8 is safe: shorter matches displace MTP's better drafts) */
    int32_t max_draft; /* drafts a step at most (0 = 6, the fastest on an M5 and an iPhone 17 Pro; at most 15) */
    const int32_t *context; /* optional: tokens already in the session before `prompt` (a server's cached prefix), */
    int32_t n_context;      /* searched as well: a reply copies from the whole conversation, not only the new part */
} whittle_lookup;

/* The greedy token of a logits row: the largest value, ties to the lowest id (torch.argmax's
 * choice), NEON-vectorised (about 60 us over 248k logits on an M5 Max, against about 0.3 ms
 * for a scalar loop). The generator's greedy step uses it; benches timing decode should too. */
int32_t whittle_argmax(const float *logits, int n);

/* Called per emitted token; return non-zero to stop. */
typedef int (*whittle_token_cb)(int32_t token, void *user);

/* Append `prompt` to whatever the session holds and generate up to max_new tokens with
 * `smp`, stopping at an EOS id (emitted to the callback and counted) or when the callback
 * asks. mtp_drafts > 0 drafts that many tokens per step with the MTP head and verifies them
 * in one trunk pass: greedy MTP emits exactly the greedy tokens, sampled MTP is exact in
 * distribution (speculative sampling). It needs a rollback depth above mtp_drafts and is
 * ignored on a model or backend without the head. Returns 0 or non-zero on error. */
int whittle_generate(whittle_session *s, const int32_t *prompt, int n_prompt,
                     const whittle_sampler *smp, int mtp_drafts, int max_new,
                     whittle_token_cb cb, void *user, whittle_gen_stats *stats);

/* whittle_generate with prompt lookup (NULL or min_match 0: the same as whittle_generate). Needs a
 * rollback depth above max(mtp_drafts, max_draft). */
int whittle_generate_lookup(whittle_session *s, const int32_t *prompt, int n_prompt,
                            const whittle_sampler *smp, int mtp_drafts, const whittle_lookup *lookup,
                            int max_new, whittle_token_cb cb, void *user, whittle_gen_stats *stats);

#ifdef __cplusplus
}
#endif

#endif /* WHITTLE_GEN_H */
