/* Byte-level BPE — see whittle_bpe.h for the shape of the thing. */

#include "whittle_bpe.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "whittle_unicode.h"

/* ------------------------------------------------------------- unicode -- */

static uint32_t uc_lookup(const bb_uc_range *tab, int n, uint32_t cp) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        if (cp < tab[mid].lo) hi = mid - 1;
        else if (cp > tab[mid].hi) lo = mid + 1;
        else return tab[mid].v;
    }
    return 0;
}

static inline uint32_t uc_cat(uint32_t cp) { return uc_lookup(bb_uc_cat, BB_UC_CAT_N, cp); }
static inline uint32_t uc_ccc(uint32_t cp) { return uc_lookup(bb_uc_ccc, BB_UC_CCC_N, cp); }
static inline int uc_is_space(uint32_t cp) {
    return uc_lookup(bb_uc_space, BB_UC_SPACE_N, cp) != 0;
}
static inline int uc_is_letter(uint32_t cp) { return (uc_cat(cp) & BB_UC_LETTER) != 0; }
static inline int uc_is_number(uint32_t cp) { return (uc_cat(cp) & BB_UC_NUMBER) != 0; }
static inline int uc_is_mark(uint32_t cp) { return (uc_cat(cp) & BB_UC_MARK) != 0; }

/* Does (a, b) compose to a single codepoint under NFC? */
static int uc_composes(uint32_t a, uint32_t b) {
    int lo = 0, hi = BB_UC_COMP_N - 1;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        const bb_uc_composite *c = &bb_uc_comp[mid];
        if (a < c->a || (a == c->a && b < c->b)) hi = mid - 1;
        else if (a > c->a || (a == c->a && b > c->b)) lo = mid + 1;
        else return 1;
    }
    /* Hangul LV/LVT composition is algorithmic and absent from the table. */
    if (a >= 0x1100u && a < 0x1113u && b >= 0x1161u && b < 0x1176u) return 1;
    if (a >= 0xAC00u && a < 0xD7A4u && (a - 0xAC00u) % 28u == 0u && b > 0x11A7u && b < 0x11C3u)
        return 1;
    return 0;
}

/* ----------------------------------------------------------------- utf8 -- */

/* Decode one codepoint. Returns bytes consumed, or 0 on malformed input —
 * callers treat 0 as "not decodable", never as "skip one byte", so malformed
 * UTF-8 cannot silently shift the rest of the split. */
static int utf8_next(const char *s, size_t len, uint32_t *cp) {
    const unsigned char *u = (const unsigned char *)s;
    if (len == 0) return 0;
    if (u[0] < 0x80u) { *cp = u[0]; return 1; }
    if ((u[0] & 0xE0u) == 0xC0u && len >= 2 && (u[1] & 0xC0u) == 0x80u) {
        *cp = ((uint32_t)(u[0] & 0x1Fu) << 6) | (u[1] & 0x3Fu);
        return *cp >= 0x80u ? 2 : 0;
    }
    if ((u[0] & 0xF0u) == 0xE0u && len >= 3 && (u[1] & 0xC0u) == 0x80u &&
        (u[2] & 0xC0u) == 0x80u) {
        *cp = ((uint32_t)(u[0] & 0x0Fu) << 12) | ((uint32_t)(u[1] & 0x3Fu) << 6) | (u[2] & 0x3Fu);
        return *cp >= 0x800u ? 3 : 0;
    }
    if ((u[0] & 0xF8u) == 0xF0u && len >= 4 && (u[1] & 0xC0u) == 0x80u &&
        (u[2] & 0xC0u) == 0x80u && (u[3] & 0xC0u) == 0x80u) {
        *cp = ((uint32_t)(u[0] & 0x07u) << 18) | ((uint32_t)(u[1] & 0x3Fu) << 12) |
              ((uint32_t)(u[2] & 0x3Fu) << 6) | (u[3] & 0x3Fu);
        return (*cp >= 0x10000u && *cp <= 0x10FFFFu) ? 4 : 0;
    }
    return 0;
}

/* ------------------------------------------------------------------ NFC -- */

/* The tokeniser file declares an NFC normaliser, so text that is not already
 * NFC would tokenise differently here than in `tokenizers`. The engine detects
 * that and refuses rather than normalising.
 *
 * Detection is exact, not conservative. The cheap version — "refuse anything
 * with a combining mark" — would reject ordinary Devanagari, which is exactly
 * the text the qwen3.5 pre-tokeniser's \p{M} clause exists to handle. So a mark
 * is only a problem when it would actually compose with what precedes it, which
 * is what the composite table answers.
 *
 * Normalising (rather than refusing) needs the canonical *decomposition* tables
 * on top of these; see the backlog. */
int bb_bpe_is_nfc(const char *text, size_t len) {
    size_t i = 0;
    uint32_t last_starter = 0;
    uint32_t last_ccc = 0;
    int have_starter = 0;
    while (i < len) {
        uint32_t cp;
        const int n = utf8_next(text + i, len - i, &cp);
        if (n == 0) return 0; /* malformed UTF-8 is not NFC either */
        const uint32_t ccc = uc_ccc(cp);
        /* Out of canonical order. */
        if (ccc != 0 && last_ccc > ccc) return 0;
        /* Composes away on its own (a singleton, or an excluded composite). */
        if (uc_lookup(bb_uc_nfc_no, BB_UC_NFC_NO_N, cp)) return 0;
        /* Would compose with the last starter, if nothing blocks it. A blocker
         * is an intervening character with ccc >= this one's. */
        if (have_starter && ccc != 0 && last_ccc < ccc && uc_composes(last_starter, cp)) return 0;
        if (ccc == 0) {
            if (have_starter && uc_composes(last_starter, cp)) return 0;
            last_starter = cp;
            have_starter = 1;
        }
        last_ccc = ccc;
        i += (size_t)n;
    }
    return 1;
}

/* -------------------------------------------------------- byte alphabet -- */

/* GPT-2's byte -> printable-codepoint map. The 188 bytes that are already
 * printable stand for themselves; the other 68 go to U+0100.. in byte order.
 * The point is that no piece string ever contains a space, a newline or a NUL,
 * which is what lets pieces be '\0'-joined and split on whitespace-free text. */
#define BB_BPE_MAX_ALPHA_CP 0x144u

static void byte_alphabet(uint32_t *byte2cp) {
    int printable[256];
    for (int b = 0; b < 256; b++) printable[b] = 0;
    for (int b = '!'; b <= '~'; b++) printable[b] = 1;
    for (int b = 0xA1; b <= 0xAC; b++) printable[b] = 1;
    for (int b = 0xAE; b <= 0xFF; b++) printable[b] = 1;
    uint32_t next = 256u;
    for (int b = 0; b < 256; b++) byte2cp[b] = printable[b] ? (uint32_t)b : next++;
}

/* ---------------------------------------------------------------- state -- */

typedef struct {
    uint64_t key; /* (left << 32) | right */
    int32_t rank;
    int32_t result;
} bpe_merge;

typedef struct {
    const char *text;
    uint32_t len;
    int32_t id;
} bpe_added;

struct bb_bpe {
    const char **piece;   /* id -> NUL-terminated text inside the mmap */
    int n_pieces;
    const uint8_t *types;
    bpe_merge *merges;    /* sorted by key */
    int n_merges;
    int pretok;
    int32_t cp_id[BB_BPE_MAX_ALPHA_CP]; /* alphabet codepoint -> piece id, -1 absent */
    uint32_t byte2cp[256];
    int32_t cp2byte[BB_BPE_MAX_ALPHA_CP];
    bpe_added *added;
    int n_added;
};

static int merge_cmp(const void *a, const void *b) {
    const uint64_t ka = ((const bpe_merge *)a)->key, kb = ((const bpe_merge *)b)->key;
    return (ka > kb) - (ka < kb);
}

static const bpe_merge *merge_find(const bb_bpe *b, int32_t left, int32_t right) {
    const uint64_t key = ((uint64_t)(uint32_t)left << 32) | (uint32_t)right;
    int lo = 0, hi = b->n_merges - 1;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        if (key < b->merges[mid].key) hi = mid - 1;
        else if (key > b->merges[mid].key) lo = mid + 1;
        else return &b->merges[mid];
    }
    return NULL;
}

static void set_err(char *err, size_t cap, const char *msg) {
    if (err && cap) snprintf(err, cap, "%s", msg);
}

bb_bpe *bb_bpe_new(const uint8_t *pieces, size_t pieces_len, int n_pieces,
                   const uint8_t *types, const float *merges, int n_merges,
                   int pretok, char *err, size_t err_len) {
    if (pretok != BB_BPE_PRETOK_QWEN2 && pretok != BB_BPE_PRETOK_QWEN3_5) {
        set_err(err, err_len, "bpe: unknown pre-tokeniser variant");
        return NULL;
    }
    bb_bpe *b = calloc(1, sizeof *b);
    if (!b) return NULL;
    b->n_pieces = n_pieces;
    b->types = types;
    b->n_merges = n_merges;
    b->pretok = pretok;
    b->piece = malloc((size_t)n_pieces * sizeof *b->piece);
    b->merges = malloc((size_t)(n_merges > 0 ? n_merges : 1) * sizeof *b->merges);
    if (!b->piece || !b->merges) {
        bb_bpe_free(b);
        return NULL;
    }

    /* Index the '\0'-joined blob. */
    const char *p = (const char *)pieces;
    const char *end = p + pieces_len;
    for (int i = 0; i < n_pieces; i++) {
        if (p >= end) {
            set_err(err, err_len, "bpe: tokenizer.pieces blob is shorter than the piece count");
            bb_bpe_free(b);
            return NULL;
        }
        b->piece[i] = p;
        p += strlen(p) + 1;
    }

    byte_alphabet(b->byte2cp);
    for (uint32_t c = 0; c < BB_BPE_MAX_ALPHA_CP; c++) {
        b->cp_id[c] = -1;
        b->cp2byte[c] = -1;
    }
    for (int byte = 0; byte < 256; byte++) b->cp2byte[b->byte2cp[byte]] = byte;

    /* Single-codepoint pieces inside the alphabet's range, found in one pass —
     * the alternative is sorting 248k strings to look up 256 of them. */
    for (int i = 0; i < n_pieces; i++) {
        uint32_t cp;
        const size_t plen = strlen(b->piece[i]);
        const int n = utf8_next(b->piece[i], plen, &cp);
        if (n > 0 && (size_t)n == plen && cp < BB_BPE_MAX_ALPHA_CP && b->cp2byte[cp] >= 0)
            b->cp_id[cp] = i;
    }
    for (int byte = 0; byte < 256; byte++) {
        if (b->cp_id[b->byte2cp[byte]] < 0) {
            set_err(err, err_len, "bpe: vocabulary is missing a byte-level alphabet piece");
            bb_bpe_free(b);
            return NULL;
        }
    }

    for (int i = 0; i < n_merges; i++) {
        const int32_t l = (int32_t)merges[3 * i], r = (int32_t)merges[3 * i + 1];
        const int32_t res = (int32_t)merges[3 * i + 2];
        if (l < 0 || l >= n_pieces || r < 0 || r >= n_pieces || res < 0 || res >= n_pieces) {
            set_err(err, err_len, "bpe: a merge references a piece id outside the vocabulary");
            bb_bpe_free(b);
            return NULL;
        }
        b->merges[i].key = ((uint64_t)(uint32_t)l << 32) | (uint32_t)r;
        b->merges[i].rank = i; /* row order IS the rank; recorded before sorting */
        b->merges[i].result = res;
    }
    qsort(b->merges, (size_t)n_merges, sizeof *b->merges, merge_cmp);

    /* Added tokens are the control-typed pieces. They are matched literally
     * before any splitting, so they never reach the merge loop. */
    for (int i = 0; i < n_pieces; i++)
        if (types[i] == 3) b->n_added++;
    if (b->n_added) {
        b->added = malloc((size_t)b->n_added * sizeof *b->added);
        if (!b->added) {
            bb_bpe_free(b);
            return NULL;
        }
        int k = 0;
        for (int i = 0; i < n_pieces; i++) {
            if (types[i] != 3) continue;
            b->added[k].text = b->piece[i];
            b->added[k].len = (uint32_t)strlen(b->piece[i]);
            b->added[k].id = i;
            k++;
        }
    }
    return b;
}

void bb_bpe_free(bb_bpe *b) {
    if (!b) return;
    free(b->piece);
    free(b->merges);
    free(b->added);
    free(b);
}

/* --------------------------------------------------------- pretokenise -- */

/* Marks join letter runs under qwen3.5 and not under qwen2 — the only
 * difference between the two patterns, and the reason the variant is recorded
 * in the file instead of assumed. */
static inline int pretok_letterish(const bb_bpe *b, uint32_t cp) {
    return uc_is_letter(cp) || (b->pretok == BB_BPE_PRETOK_QWEN3_5 && uc_is_mark(cp));
}

/* The negated class of alternative 4: ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
 * (qwen3.5) / ` ?[^\s\p{L}\p{N}]+[\r\n]*` (qwen2). */
static inline int pretok_puncty(const bb_bpe *b, uint32_t cp) {
    return !uc_is_space(cp) && !uc_is_number(cp) && !pretok_letterish(b, cp);
}

static int ascii_lower(int c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; }

/* `(?i:'s|'t|'re|'ve|'m|'ll|'d)` — length of the match at s, or 0. */
static size_t pretok_contraction(const char *s, size_t len) {
    static const char *const two[] = {"s", "t", "m", "d"};
    static const char *const three[] = {"re", "ve", "ll"};
    if (len < 2 || s[0] != '\'') return 0;
    for (size_t i = 0; i < sizeof two / sizeof two[0]; i++)
        if (ascii_lower((unsigned char)s[1]) == two[i][0]) return 2;
    if (len < 3) return 0;
    for (size_t i = 0; i < sizeof three / sizeof three[0]; i++)
        if (ascii_lower((unsigned char)s[1]) == three[i][0] &&
            ascii_lower((unsigned char)s[2]) == three[i][1])
            return 3;
    return 0;
}

/* One pre-tokeniser match at the start of `s`. Always > 0 for len > 0: the
 * pattern's last alternative is `\s+` and the one before it covers every
 * non-space, so there is no input the regex fails on and no "skip a byte"
 * path to get out of step with. */
static size_t pretok_next(const bb_bpe *b, const char *s, size_t len) {
    uint32_t cp;
    int n = utf8_next(s, len, &cp);
    if (n == 0) return 1; /* malformed byte: emit alone rather than desync */

    /* 1. contractions */
    const size_t contraction = pretok_contraction(s, len);
    if (contraction) return contraction;

    /* 2. `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+` — note the optional prefix excludes
     *    only letters and numbers, so it can be a mark, a space or punctuation.
     *    The `?` backtracks, hence the two attempts. */
    {
        const int prefix_ok = cp != '\r' && cp != '\n' && !uc_is_letter(cp) && !uc_is_number(cp);
        if (prefix_ok) {
            uint32_t c2;
            const int n2 = utf8_next(s + n, len - (size_t)n, &c2);
            if (n2 > 0 && pretok_letterish(b, c2)) {
                size_t run = (size_t)n;
                for (;;) {
                    uint32_t c;
                    const int k = utf8_next(s + run, len - run, &c);
                    if (k == 0 || !pretok_letterish(b, c)) break;
                    run += (size_t)k;
                }
                return run;
            }
        }
        if (pretok_letterish(b, cp)) {
            size_t run = 0;
            for (;;) {
                uint32_t c;
                const int k = utf8_next(s + run, len - run, &c);
                if (k == 0 || !pretok_letterish(b, c)) break;
                run += (size_t)k;
            }
            return run;
        }
    }

    /* 3. `\p{N}` — one digit at a time, which is why numbers tokenise
     *    digit-by-digit in this family. */
    if (uc_is_number(cp)) return (size_t)n;

    /* 4. ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*` */
    {
        size_t start = 0;
        if (cp == ' ') {
            uint32_t c2;
            const int n2 = utf8_next(s + 1, len - 1, &c2);
            if (n2 > 0 && pretok_puncty(b, c2)) start = 1;
        }
        if (start == 1 || pretok_puncty(b, cp)) {
            size_t run = start;
            for (;;) {
                uint32_t c;
                const int k = utf8_next(s + run, len - run, &c);
                if (k == 0 || !pretok_puncty(b, c)) break;
                run += (size_t)k;
            }
            while (run < len && (s[run] == '\r' || s[run] == '\n')) run++;
            return run;
        }
    }

    /* Everything left starts with whitespace. Measure the run once; 5-7 all
     * carve it up. */
    size_t ws = 0;
    for (;;) {
        uint32_t c;
        const int k = utf8_next(s + ws, len - ws, &c);
        if (k == 0 || !uc_is_space(c)) break;
        ws += (size_t)k;
    }
    if (ws == 0) return (size_t)n; /* unreachable given 4, but never return 0 */

    /* 5. `\s*[\r\n]+` — greedy `\s*` backtracks until a newline follows, so
     *    this is the run up to and including its last newline. */
    size_t last_nl = 0;
    for (size_t i = 0; i < ws; i++)
        if (s[i] == '\r' || s[i] == '\n') last_nl = i + 1;
    if (last_nl) return last_nl;

    /* 6. `\s+(?!\S)` — the run, unless a non-space follows, in which case the
     *    last whitespace character is left for the next match. This is what
     *    puts the space on the *front* of the following word. */
    if (ws == len) return ws;
    if (ws >= 2) {
        /* ws counts bytes: a single multi-byte space (U+00A0, U+2009, ...)
         * steps back to 0, and a zero-length match would stall the caller.
         * One whitespace character before a non-space is 7's match. */
        size_t back = ws - 1;
        while (back > 0 && ((unsigned char)s[back] & 0xC0u) == 0x80u) back--;
        if (back > 0) return back;
    }

    /* 7. `\s+` */
    return ws;
}

/* -------------------------------------------------------------- encode -- */

/* One pre-tokenised word -> ids, appended to out. */
static int encode_word(const bb_bpe *b, const char *word, size_t len, int32_t *out,
                       int out_cap, int n_out, char *err, size_t err_len) {
    if (len == 0) return n_out;
    int32_t *sym = malloc(len * sizeof *sym);
    if (!sym) return -1;
    int n_sym = 0;
    for (size_t i = 0; i < len; i++)
        sym[n_sym++] = b->cp_id[b->byte2cp[(unsigned char)word[i]]];

    /* Merge lowest-rank-first. O(n^2) in the word length, which is bounded by
     * the pre-tokeniser: words are one run of letters, digits or punctuation. */
    for (;;) {
        int best = -1, best_at = -1;
        const bpe_merge *best_m = NULL;
        for (int i = 0; i + 1 < n_sym; i++) {
            const bpe_merge *m = merge_find(b, sym[i], sym[i + 1]);
            if (m && (best < 0 || m->rank < best)) {
                best = m->rank;
                best_at = i;
                best_m = m;
            }
        }
        if (best_at < 0) break;
        sym[best_at] = best_m->result;
        memmove(&sym[best_at + 1], &sym[best_at + 2],
                (size_t)(n_sym - best_at - 2) * sizeof *sym);
        n_sym--;
    }

    if (n_out + n_sym > out_cap) {
        set_err(err, err_len, "bpe: token buffer too small");
        free(sym);
        return -1;
    }
    for (int i = 0; i < n_sym; i++) out[n_out++] = sym[i];
    free(sym);
    return n_out;
}

/* Longest added token matching at `s`, or NULL. */
static const bpe_added *added_at(const bb_bpe *b, const char *s, size_t len) {
    const bpe_added *best = NULL;
    for (int i = 0; i < b->n_added; i++) {
        const bpe_added *a = &b->added[i];
        if (a->len <= len && memcmp(s, a->text, a->len) == 0 && (!best || a->len > best->len))
            best = a;
    }
    return best;
}

int bb_bpe_encode(const bb_bpe *b, const char *text, size_t text_len, int32_t *out,
                  int out_cap, char *err, size_t err_len) {
    if (!bb_bpe_is_nfc(text, text_len)) {
        set_err(err, err_len,
                "input is not NFC-normalised; this tokeniser declares an NFC "
                "normaliser and the engine detects rather than applies it");
        return -1;
    }
    int n_out = 0;
    size_t i = 0;
    size_t seg = 0; /* start of the current non-special segment */
    while (i <= text_len) {
        const bpe_added *a = (i < text_len) ? added_at(b, text + i, text_len - i) : NULL;
        if (!a && i < text_len) {
            i++;
            continue;
        }
        /* Flush the ordinary text before this added token (or before the end). */
        size_t p = seg;
        while (p < i) {
            const size_t w = pretok_next(b, text + p, i - p);
            n_out = encode_word(b, text + p, w, out, out_cap, n_out, err, err_len);
            if (n_out < 0) return -1;
            p += w;
        }
        if (!a) break;
        if (n_out >= out_cap) {
            set_err(err, err_len, "bpe: token buffer too small");
            return -1;
        }
        out[n_out++] = a->id;
        i += a->len;
        seg = i;
    }
    return n_out;
}

int bb_bpe_piece_bytes(const bb_bpe *b, int32_t id, char *buf, size_t cap) {
    if (id < 0 || id >= b->n_pieces) return -1;
    if (b->types[id] == 3) return 0; /* added token: no text of its own */
    const char *p = b->piece[id];
    const size_t len = strlen(p);
    size_t i = 0, n = 0;
    while (i < len) {
        uint32_t cp;
        const int k = utf8_next(p + i, len - i, &cp);
        if (k == 0 || cp >= BB_BPE_MAX_ALPHA_CP || b->cp2byte[cp] < 0) return -1;
        if (n >= cap) return -1;
        buf[n++] = (char)(unsigned char)b->cp2byte[cp];
        i += (size_t)k;
    }
    return (int)n;
}
