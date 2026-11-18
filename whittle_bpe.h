/* Byte-level BPE tokeniser — the Qwen family's encoder.
 *
 * The engine's other tokeniser (in whittle_engine.c) is SentencePiece: it merges
 * the adjacent pair whose concatenation has the best per-piece score, over a
 * string where spaces have become U+2581. That is a different algorithm from
 * this one in every step, not a different serialisation of it, so the two share
 * the flat-array plumbing and nothing else.
 *
 * Byte-level BPE is four stages:
 *   1. reject input that is not already NFC (see whittle_bpe.c on why reject)
 *   2. cut out the added tokens (<|im_start|> and friends), which never merge
 *   3. split the rest on a Unicode-property regex, hand-coded per known pattern
 *   4. map each byte through the GPT-2 printable alphabet, then merge adjacent
 *      pairs lowest-rank-first using the shipped merge table
 *
 * Kept in its own translation unit because none of it touches weights, and
 * whittle_engine.c is long enough.
 */
#ifndef WHITTLE_BPE_H
#define WHITTLE_BPE_H

#include <stddef.h>
#include <stdint.h>

/* Mirrors enum bb_pretok in whittle_engine.c. Duplicated rather than shared
 * because that header carries the whole engine; the values are pinned by
 * bb_bpe_new refusing anything else. */
enum bb_bpe_pretok { BB_BPE_PRETOK_QWEN2 = 1, BB_BPE_PRETOK_QWEN3_5 = 2 };

typedef struct bb_bpe bb_bpe;

/* Build the encoder from the flat arrays as they sit in the mmap.
 *
 * `pieces` is the '\0'-joined blob, `types` is one byte per piece (3 = control,
 * i.e. an added token), `merges` is (n_merges, 3) of [left, right, result] ids
 * in f32 with the row index as the rank. Nothing is copied out of the mmap
 * except the small derived indices.
 *
 * Returns NULL with `err` set on a malformed table. */
bb_bpe *bb_bpe_new(const uint8_t *pieces, size_t pieces_len, int n_pieces,
                   const uint8_t *types, const float *merges, int n_merges,
                   int pretok, char *err, size_t err_len);

void bb_bpe_free(bb_bpe *b);

/* text -> ids. Returns the count, or -1 with `err` set.
 *
 * -1 on non-NFC input is a deliberate refusal, not a capacity failure. */
int bb_bpe_encode(const bb_bpe *b, const char *text, size_t text_len,
                  int32_t *out, int out_cap, char *err, size_t err_len);

/* id -> the raw bytes it stands for. Returns the byte count, 0 for an added
 * token (they have no text), or -1 if the id is out of range or the piece
 * holds a character outside the byte-level alphabet. */
int bb_bpe_piece_bytes(const bb_bpe *b, int32_t id, char *buf, size_t cap);

/* Is `text` already in NFC? Exposed for the tests, which need to distinguish a
 * refusal from a bug. */
int bb_bpe_is_nfc(const char *text, size_t len);

#endif /* WHITTLE_BPE_H */
