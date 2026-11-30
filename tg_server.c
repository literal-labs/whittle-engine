/* tg_server — an OpenAI-compatible HTTP server over whittle_engine.h + whittle_gen.h.
 *
 *   tg_server <model.whittlebin> [--host 127.0.0.1] [--port 8080] [--ctx 32768] [--cpu]
 *             [--mtp-greedy K] [--mtp-sampled K] [--lookup M] [--lookup-draft K] [--name NAME] [--api-key KEY]
 *             [--reasoning separate|raw] [--default-thinking on|off] [--cors-origin ORIGIN]
 *
 * Security: no CORS headers unless --cors-origin names an origin; POST bodies must be
 * application/json (so a cross-origin page cannot send one without a preflight); the Host header
 * must name this server exactly (DNS rebinding); a non-loopback --host requires --api-key, whose
 * bearer token must then match exactly.
 *
 * Endpoints: GET / (the bundled chat UI, tg_ui.html), GET /v1/models, GET /health,
 * POST /v1/chat/completions, POST /v1/completions, POST /v1/render (the chat template applied).
 * Streaming is server-sent events in OpenAI's chunk format (stream: true), with usage on the last
 * chunk when stream_options.include_usage is set, and always in the non-streaming body.
 *
 * One request generates at a time (batch 1, as the engine is built for); others wait in arrival
 * order. Everything is plain POSIX sockets and threads: no dependencies beyond the engine.
 *
 * Chat requests are rendered with a native port of the checkpoint's chat template
 * (chat_template.jinja, Qwen3.5): system, user, assistant (with reasoning and tool calls), tool
 * results, the tools block, and the generation prompt with thinking on or off
 * (chat_template_kwargs.enable_thinking). tools/tg_server_test.py checks the rendering against
 * HF's apply_chat_template. The model's reasoning (<think> ... </think>) comes back as
 * message.reasoning_content and its answer as message.content, as vLLM's reasoning parser does
 * (--reasoning raw keeps them together); <tool_call> blocks come back as OpenAI tool_calls.
 */
#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "tg_ui_src.h" /* generated from tg_ui.html */
#include "whittle_gen.h"
#include "whittle_image.h"
#include "whittle_vision.h"

typedef struct tg_json {
    int type;
    double num;
    char *str;
    struct tg_json **kids;
    char **keys;
    int n, cap;
} tg_json;
enum { TG_JS_NULL, TG_JS_NUM, TG_JS_STR, TG_JS_ARR, TG_JS_OBJ, TG_JS_BOOL };
static const tg_json *tg_json_get(const tg_json *v, const char *key);
static void tg_json_free(tg_json *v);

static double tg_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ------------------------------------------------------------------ json -- */
/* A small JSON reader for request bodies: objects, arrays, strings, numbers, true/false/null. */

static void js_skip(const char **p) {
    while (**p == ' ' || **p == '\n' || **p == '\t' || **p == '\r') (*p)++;
}

static tg_json *js_new(int type) {
    tg_json *v = calloc(1, sizeof *v);
    if (v) v->type = type;
    return v;
}

static int js_push(tg_json *v, char *key, tg_json *child) {
    if (v->n == v->cap) {
        int cap = v->cap ? v->cap * 2 : 8;
        tg_json **c = realloc(v->kids, (size_t)cap * sizeof *c);
        char **k = realloc(v->keys, (size_t)cap * sizeof *k);
        if (!c || !k) return -1;
        v->kids = c;
        v->keys = k;
        v->cap = cap;
    }
    v->kids[v->n] = child;
    v->keys[v->n] = key;
    v->n++;
    return 0;
}

static int js_hex4(const char *h, unsigned *out) {
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        const char c = h[i];
        int d;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
        else return -1; /* also stops at the terminating NUL: no read past it */
        v = v * 16 + (unsigned)d;
    }
    *out = v;
    return 0;
}

static char *js_str(const char **p) {
    if (**p != '"') return NULL;
    (*p)++;
    size_t cap = 32, n = 0;
    char *out = malloc(cap);
    if (!out) return NULL;
    while (**p && **p != '"') {
        unsigned c = (unsigned char)**p;
        char buf[4];
        int nb = 1;
        if (c == '\\') {
            (*p)++;
            switch (**p) {
            case 'n': buf[0] = '\n'; break;
            case 't': buf[0] = '\t'; break;
            case 'r': buf[0] = '\r'; break;
            case 'b': buf[0] = '\b'; break;
            case 'f': buf[0] = '\f'; break;
            case '"': case '\\': case '/': buf[0] = **p; break;
            case 'u': {
                unsigned cp;
                if (js_hex4(*p + 1, &cp)) goto bad;
                *p += 4;
                if (cp >= 0xD800 && cp < 0xDC00) {
                    unsigned lo;
                    if ((*p)[1] != '\\' || (*p)[2] != 'u' || js_hex4(*p + 3, &lo) || lo < 0xDC00 || lo > 0xDFFF) goto bad;
                    *p += 6;
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                } else if (cp >= 0xDC00 && cp < 0xE000) {
                    goto bad;
                }
                if (cp < 0x80) buf[0] = (char)cp;
                else if (cp < 0x800) { buf[0] = (char)(0xC0 | cp >> 6); buf[1] = (char)(0x80 | (cp & 63)); nb = 2; }
                else if (cp < 0x10000) { buf[0] = (char)(0xE0 | cp >> 12); buf[1] = (char)(0x80 | ((cp >> 6) & 63)); buf[2] = (char)(0x80 | (cp & 63)); nb = 3; }
                else { buf[0] = (char)(0xF0 | cp >> 18); buf[1] = (char)(0x80 | ((cp >> 12) & 63)); buf[2] = (char)(0x80 | ((cp >> 6) & 63)); buf[3] = (char)(0x80 | (cp & 63)); nb = 4; }
                break;
            }
            default: goto bad; /* unknown escape, or the NUL at the end of the input */
            }
        } else {
            buf[0] = (char)c;
        }
        if (n + (size_t)nb + 1 > cap) {
            cap *= 2;
            char *o = realloc(out, cap);
            if (!o) goto bad;
            out = o;
        }
        memcpy(out + n, buf, (size_t)nb);
        n += (size_t)nb;
        (*p)++;
    }
    if (**p != '"') goto bad;
    (*p)++;
    out[n] = 0;
    return out;
bad:
    free(out);
    return NULL;
}

#define JS_MAX_DEPTH 128

static tg_json *js_parse_d(const char **p, int depth);
static tg_json *js_parse(const char **p) { return js_parse_d(p, 0); }

static tg_json *js_parse_d(const char **p, int depth) {
    js_skip(p);
    tg_json *v = NULL;
    if (depth > JS_MAX_DEPTH) return NULL; /* bounded recursion */
    if (**p == '{') {
        v = js_new(TG_JS_OBJ);
        (*p)++;
        js_skip(p);
        if (**p == '}') { (*p)++; return v; }
        for (;;) {
            js_skip(p);
            char *k = js_str(p);
            if (!k) goto bad;
            js_skip(p);
            if (**p != ':') { free(k); goto bad; }
            (*p)++;
            tg_json *c = js_parse_d(p, depth + 1);
            if (!c) { free(k); goto bad; }
            js_push(v, k, c);
            js_skip(p);
            if (**p == ',') { (*p)++; continue; }
            if (**p == '}') { (*p)++; return v; }
            goto bad;
        }
    } else if (**p == '[') {
        v = js_new(TG_JS_ARR);
        (*p)++;
        js_skip(p);
        if (**p == ']') { (*p)++; return v; }
        for (;;) {
            tg_json *c = js_parse_d(p, depth + 1);
            if (!c) goto bad;
            js_push(v, NULL, c);
            js_skip(p);
            if (**p == ',') { (*p)++; continue; }
            if (**p == ']') { (*p)++; return v; }
            goto bad;
        }
    } else if (**p == '"') {
        v = js_new(TG_JS_STR);
        v->str = js_str(p);
        if (!v->str) goto bad;
        return v;
    } else if (!strncmp(*p, "true", 4)) {
        v = js_new(TG_JS_BOOL); v->num = 1; *p += 4; return v;
    } else if (!strncmp(*p, "false", 5)) {
        v = js_new(TG_JS_BOOL); v->num = 0; *p += 5; return v;
    } else if (!strncmp(*p, "null", 4)) {
        v = js_new(TG_JS_NULL); *p += 4; return v;
    } else {
        char *end;
        double d = strtod(*p, &end);
        if (end == *p) return NULL;
        v = js_new(TG_JS_NUM);
        v->num = d;
        v->str = strndup(*p, (size_t)(end - *p)); /* the lexeme, for re-serialisation */
        *p = end;
        return v;
    }
bad:
    tg_json_free(v);
    return NULL;
}

static tg_json *tg_json_parse(const char *text) {
    const char *p = text;
    tg_json *v = js_parse(&p);
    if (!v) return NULL;
    js_skip(&p);
    if (*p) { tg_json_free(v); return NULL; }
    return v;
}

static void tg_json_free(tg_json *v) {
    if (!v) return;
    for (int i = 0; i < v->n; i++) {
        tg_json_free(v->kids[i]);
        free(v->keys ? v->keys[i] : NULL);
    }
    free(v->kids);
    free(v->keys);
    free(v->str);
    free(v);
}

static const tg_json *tg_json_get(const tg_json *v, const char *key) {
    if (!v || v->type != TG_JS_OBJ) return NULL;
    for (int i = 0; i < v->n; i++)
        if (!strcmp(v->keys[i], key)) return v->kids[i];
    return NULL;
}

/* ------------------------------------------------------------- strings -- */

typedef struct {
    char *p;
    size_t n, cap;
} sbuf;

static void sb_grow(sbuf *b, size_t need) {
    if (b->n + need + 1 <= b->cap) return;
    size_t cap = b->cap ? b->cap : 256;
    while (cap < b->n + need + 1) cap *= 2;
    b->p = realloc(b->p, cap);
    b->cap = cap;
}
static void sb_putn(sbuf *b, const char *s, size_t n) {
    sb_grow(b, n);
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
}
static void sb_puts(sbuf *b, const char *s) { sb_putn(b, s, strlen(s)); }
static void sb_printf(sbuf *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void sb_printf(sbuf *b, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    char tmp[512];
    int n = vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    if (n < (int)sizeof tmp) { sb_putn(b, tmp, (size_t)n); return; }
    sb_grow(b, (size_t)n);
    va_start(ap, fmt);
    vsnprintf(b->p + b->n, (size_t)n + 1, fmt, ap);
    va_end(ap);
    b->n += (size_t)n;
}
static void sb_free(sbuf *b) { free(b->p); b->p = NULL; b->n = b->cap = 0; }

/* A JSON string literal (with quotes), as Python's json.dumps(ensure_ascii=False) writes it. */
static void sb_json_str(sbuf *b, const char *s, size_t n) {
    sb_putn(b, "\"", 1);
    for (size_t i = 0; i < n; i++) {
        const unsigned char c = (unsigned char)s[i];
        switch (c) {
        case '"': sb_puts(b, "\\\""); break;
        case '\\': sb_puts(b, "\\\\"); break;
        case '\n': sb_puts(b, "\\n"); break;
        case '\r': sb_puts(b, "\\r"); break;
        case '\t': sb_puts(b, "\\t"); break;
        case '\b': sb_puts(b, "\\b"); break;
        case '\f': sb_puts(b, "\\f"); break;
        default:
            if (c < 0x20) sb_printf(b, "\\u%04x", c);
            else sb_putn(b, (const char *)&c, 1);
        }
    }
    sb_putn(b, "\"", 1);
}
static void sb_json_cstr(sbuf *b, const char *s) { sb_json_str(b, s, strlen(s)); }

/* Re-serialise a parsed JSON value as json.dumps does by default (", " and ": " separators, keys in
 * their order): Jinja's tojson in HF chat templates. */
static void sb_json_value(sbuf *b, const tg_json *v) {
    /* depth is bounded by the parser (JS_MAX_DEPTH), so this recursion is too */
    if (!v) { sb_puts(b, "null"); return; }
    switch (v->type) {
    case TG_JS_NULL: sb_puts(b, "null"); break;
    case TG_JS_BOOL: sb_puts(b, v->num ? "true" : "false"); break;
    case TG_JS_NUM: sb_puts(b, v->str ? v->str : "0"); break;
    case TG_JS_STR: sb_json_cstr(b, v->str); break;
    case TG_JS_ARR:
        sb_puts(b, "[");
        for (int i = 0; i < v->n; i++) { if (i) sb_puts(b, ", "); sb_json_value(b, v->kids[i]); }
        sb_puts(b, "]");
        break;
    case TG_JS_OBJ:
        sb_puts(b, "{");
        for (int i = 0; i < v->n; i++) {
            if (i) sb_puts(b, ", ");
            sb_json_cstr(b, v->keys[i]);
            sb_puts(b, ": ");
            sb_json_value(b, v->kids[i]);
        }
        sb_puts(b, "}");
        break;
    }
}

static const char *jstr(const tg_json *o, const char *k) {
    const tg_json *v = tg_json_get(o, k);
    return v && v->type == TG_JS_STR ? v->str : NULL;
}
static int jhas_num(const tg_json *o, const char *k, double *out) {
    const tg_json *v = tg_json_get(o, k);
    if (!v || (v->type != TG_JS_NUM && v->type != TG_JS_BOOL)) return 0;
    *out = v->num;
    return 1;
}

/* Copy s trimmed of leading/trailing whitespace (Jinja's |trim). */
static char *trim_dup(const char *s) {
    if (!s) return strdup("");
    while (*s && isspace((unsigned char)*s)) s++;
    size_t n = strlen(s);
    while (n && isspace((unsigned char)s[n - 1])) n--;
    return strndup(s, n);
}

/* ------------------------------------------------------- chat template -- */

/* render_content: a string, or an array of parts whose text parts are joined (images refused). */
/* Images (--vision): the vision tower, and a request's images in the order its prompt renders them.
 * Each image is decoded and cut into patch rows as the served processor does (whittle_image.h) when
 * the prompt is rendered, and encoded only when the session evaluates it (eval_span): a turn whose
 * prefix the cache holds never encodes its images again. In the prompt's tokens an image is gh·gw
 * negative keys derived from its bytes, so the prefix cache matches an image by content. */
static whittle_vision *g_vision;
#define TG_MAX_IMAGES 16

typedef struct {
    whittle_image_patches p;
    int gh, gw;     /* merged patches: the image's tokens are gh·gw */
    uint32_t hash;  /* of the image's bytes */
    int32_t key0;   /* the key of its first token */
} req_image;

typedef struct {
    req_image v[TG_MAX_IMAGES];
    int n;
} req_images;

static void imgs_clear(req_images *im) {
    for (int i = 0; i < im->n; i++) whittle_image_patches_free(&im->v[i].p);
    im->n = 0;
}

/* tokens an image adds beyond the one <|image_pad|> the template writes */
static int imgs_extra(const req_images *im) {
    int e = 0;
    for (int i = 0; i < im->n; i++) e += im->v[i].gh * im->v[i].gw - 1;
    return e;
}

static int b64_val(int c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}

/* A data: URL's bytes (base64 only). NULL with err set when it is not one. */
static uint8_t *data_url(const char *url, size_t *n, char *err, size_t errn) {
    const char *comma = strncmp(url, "data:", 5) ? NULL : strchr(url, ',');
    if (!comma || (size_t)(comma - url) < 7 || strncmp(comma - 7, ";base64", 7)) {
        snprintf(err, errn, "an image must be a base64 data: URL (data:image/...;base64,...); URLs are not fetched");
        return NULL;
    }
    const char *p = comma + 1;
    uint8_t *out = malloc(strlen(p) / 4 * 3 + 3);
    size_t o = 0;
    uint32_t acc = 0;
    int bits = 0;
    for (; *p && *p != '='; p++) {
        const int v = b64_val((unsigned char)*p);
        if (v < 0) {
            if (*p == '\n' || *p == '\r' || *p == ' ') continue;
            free(out);
            snprintf(err, errn, "the image's base64 is malformed");
            return NULL;
        }
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out[o++] = (uint8_t)(acc >> bits);
        }
    }
    *n = o;
    return out;
}

/* An image content part's URL: OpenAI's {"type":"image_url","image_url":{"url":..}} (or a string),
 * or {"type":"image","image":..}. NULL when the part is not an image. */
static const char *image_part_url(const tg_json *it) {
    const tg_json *u = tg_json_get(it, "image_url");
    if (u && u->type == TG_JS_STR) return u->str;
    if (u && u->type == TG_JS_OBJ) return jstr(u, "url");
    const tg_json *im = tg_json_get(it, "image");
    if (im && im->type == TG_JS_STR) return im->str;
    return NULL;
}

/* Decode an image part into im (the prompt's next image). */
static int image_add(req_images *im, const char *url, char *err, size_t errn) {
    if (im->n >= TG_MAX_IMAGES) {
        snprintf(err, errn, "at most %d images a request", TG_MAX_IMAGES);
        return -1;
    }
    size_t nb = 0;
    uint8_t *bytes = data_url(url, &nb, err, errn), *rgb = NULL;
    if (!bytes) return -1;
    req_image *r = &im->v[im->n];
    memset(r, 0, sizeof *r);
    int w, h;
    char e2[256];
    if (whittle_image_decode(bytes, nb, &rgb, &w, &h, e2, sizeof e2) ||
        whittle_image_patches_rgb(rgb, w, h, whittle_vision_image_cfg(g_vision), &r->p, e2, sizeof e2)) {
        snprintf(err, errn, "image %d: %s", im->n + 1, e2);
        free(bytes);
        free(rgb);
        return -1;
    }
    uint32_t hv = 2166136261u;
    for (size_t i = 0; i < nb; i++) hv = (hv ^ bytes[i]) * 16777619u;
    free(bytes);
    free(rgb);
    r->hash = hv;
    r->gh = r->p.grid_h / whittle_vision_image_cfg(g_vision)->merge;
    r->gw = r->p.grid_w / whittle_vision_image_cfg(g_vision)->merge;
    im->n++;
    return 0;
}

static int has_image_part(const tg_json *content) {
    for (int i = 0; content && content->type == TG_JS_ARR && i < content->n; i++)
        if (image_part_url(content->kids[i])) return 1;
    return 0;
}

/* imgs: where the prompt's images go, in render order (NULL: render the placeholder only) */
static int render_content(const tg_json *content, sbuf *out, char *err, size_t errn, req_images *imgs) {
    if (!content || content->type == TG_JS_NULL) return 0;
    if (content->type == TG_JS_STR) { sb_puts(out, content->str); return 0; }
    if (content->type == TG_JS_ARR) {
        for (int i = 0; i < content->n; i++) {
            const tg_json *it = content->kids[i];
            const char *type = jstr(it, "type");
            if (tg_json_get(it, "video") || (type && !strcmp(type, "video"))) {
                snprintf(err, errn, "video parts are not supported");
                return -1;
            }
            const char *url = image_part_url(it);
            if (url || (type && (!strcmp(type, "image") || !strcmp(type, "image_url")))) {
                if (!g_vision) {
                    snprintf(err, errn, "this server runs without the vision tower (--vision): image parts are not supported");
                    return -1;
                }
                if (!url) { snprintf(err, errn, "an image part without its image"); return -1; }
                if (imgs && image_add(imgs, url, err, errn)) return -1;
                sb_puts(out, "<|vision_start|><|image_pad|><|vision_end|>");
                continue;
            }
            const char *text = jstr(it, "text");
            if (!text) { snprintf(err, errn, "unexpected content part"); return -1; }
            sb_puts(out, text);
        }
        return 0;
    }
    snprintf(err, errn, "unexpected content type");
    return -1;
}

static char *content_trim(const tg_json *msg, char *err, size_t errn, int *rc, req_images *imgs) {
    sbuf b = {0};
    *rc = render_content(tg_json_get(msg, "content"), &b, err, errn, imgs);
    char *t = trim_dup(b.p ? b.p : "");
    sb_free(&b);
    return t;
}

static int starts_with(const char *s, const char *p) { return !strncmp(s, p, strlen(p)); }
static int ends_with(const char *s, const char *p) {
    size_t n = strlen(s), m = strlen(p);
    return n >= m && !strcmp(s + n - m, p);
}

static const char *TOOLS_INSTRUCTIONS =
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
    "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the "
    "specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> "
    "XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function "
    "call in natural language BEFORE the function call, but NOT after\n- If there is no function call "
    "available, answer the question like normal with your current knowledge and do not tell the user about "
    "function calls\n</IMPORTANT>";

#include "tg_tools.c" /* the built-in tools: shares tg_json and sbuf */

/* A system prompt as sent, with each {date} (at most 16) replaced by today's date ("Saturday 7
 * November 2026"). Takes and returns a malloc'd string. */
static char *system_text(char *c) {
    if (!strstr(c, "{date}")) return c;
    char wd[16], rest[48], date[96];
    const time_t now = time(NULL);
    struct tm tm;
    localtime_r(&now, &tm);
    strftime(wd, sizeof wd, "%A", &tm);
    strftime(rest, sizeof rest, "%B %Y", &tm);
    snprintf(date, sizeof date, "%s %d %s", wd, tm.tm_mday, rest);
    sbuf b = {0};
    const char *p = c, *at;
    for (int k = 0; k < 16 && (at = strstr(p, "{date}")); k++) {
        sb_putn(&b, p, (size_t)(at - p));
        sb_puts(&b, date);
        p = at + 6;
    }
    sb_puts(&b, p);
    free(c);
    return b.p;
}

/* The checkpoint's chat_template.jinja, text only. `sys_extra` (or NULL) is appended to the system
 * message (one is made if there is none): the server's own instructions, e.g. for its tools.
 * Returns 0 or -1 with err. */
/* The leading system messages, joined by a blank line: a client that splits its instructions over
 * several (a persona, then a policy) gets them as the one system turn Qwen's template has. *n is
 * how many there were; *rc is set as content_trim sets it. */
static char *leading_system(const tg_json *messages, int *n, char *err, size_t errn, int *rc) {
    sbuf b = {0};
    int k = 0;
    for (; k < messages->n; k++) {
        const tg_json *m = messages->kids[k];
        const char *r = jstr(m, "role");
        if (!r || strcmp(r, "system")) break;
        char *c = content_trim(m, err, errn, rc, NULL);
        if (*rc) { free(c); sb_free(&b); *n = k; return strdup(""); }
        if (*c) { if (b.n) sb_puts(&b, "\n\n"); sb_puts(&b, c); }
        free(c);
    }
    *n = k;
    char *out = strdup(b.p ? b.p : "");
    sb_free(&b);
    return out;
}

static int render_chat(const tg_json *messages, const tg_json *tools, int add_generation_prompt,
                       int enable_thinking, const char *sys_extra, sbuf *out, char *err, size_t errn,
                       req_images *imgs) {
    if (imgs) imgs_clear(imgs);
    if (!messages || messages->type != TG_JS_ARR || messages->n == 0) {
        snprintf(err, errn, "No messages provided.");
        return -1;
    }
    for (int i = 0; i < messages->n; i++) {
        const char *r = jstr(messages->kids[i], "role");
        if (!r || strcmp(r, "system")) break;
        if (has_image_part(tg_json_get(messages->kids[i], "content"))) {
            snprintf(err, errn, "System message cannot contain images.");
            return -1;
        }
    }
    const int nm = messages->n;
    int rc = 0, nsys = 0;
    char *sys = leading_system(messages, &nsys, err, errn, &rc);
    if (rc) { free(sys); return -1; }
    const char *r0 = nsys ? "system" : NULL;
    if (tools && tools->type == TG_JS_ARR && tools->n > 0) {
        sb_puts(out, "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for (int i = 0; i < tools->n; i++) {
            sb_puts(out, "\n");
            sb_json_value(out, tools->kids[i]);
        }
        sb_puts(out, "\n</tools>");
        sb_puts(out, TOOLS_INSTRUCTIONS);
        if (r0) {
            char *c = system_text(strdup(sys));
            if (*c) { sb_puts(out, "\n\n"); sb_puts(out, c); }
            free(c);
        }
        if (sys_extra && *sys_extra) { char *x = system_text(strdup(sys_extra)); sb_puts(out, "\n\n"); sb_puts(out, x); free(x); }
        sb_puts(out, "<|im_end|>\n");
    } else if (r0 || (sys_extra && *sys_extra)) {
        char *c = system_text(strdup(r0 ? sys : ""));
        sb_puts(out, "<|im_start|>system\n");
        sb_puts(out, c);
        if (sys_extra && *sys_extra) { char *x = system_text(strdup(sys_extra)); sb_puts(out, *c ? "\n\n" : ""); sb_puts(out, x); free(x); }
        sb_puts(out, "<|im_end|>\n");
        free(c);
    }
    free(sys);
    /* the last user message that is not a wrapped tool response */
    int multi_step_tool = 1, last_query = nm - 1;
    for (int i = nm - 1; i >= 0; i--) {
        const tg_json *m = messages->kids[i];
        const char *role = jstr(m, "role");
        if (multi_step_tool && role && !strcmp(role, "user")) {
            char *c = content_trim(m, err, errn, &rc, NULL);
            if (rc) { free(c); return -1; }
            if (!(starts_with(c, "<tool_response>") && ends_with(c, "</tool_response>"))) {
                multi_step_tool = 0;
                last_query = i;
            }
            free(c);
        }
    }
    if (multi_step_tool) { snprintf(err, errn, "No user query found in messages."); return -1; }
    for (int i = 0; i < nm; i++) {
        const tg_json *m = messages->kids[i];
        const char *role = jstr(m, "role");
        if (!role) { snprintf(err, errn, "Unexpected message role."); return -1; }
        char *content = content_trim(m, err, errn, &rc, imgs);
        if (rc) { free(content); return -1; }
        if (!strcmp(role, "system")) {
            if (i >= nsys) { free(content); snprintf(err, errn, "System message must be at the beginning."); return -1; }
        } else if (!strcmp(role, "user")) {
            sb_printf(out, "<|im_start|>user\n%s<|im_end|>\n", content);
        } else if (!strcmp(role, "assistant")) {
            char *reasoning = NULL;
            const char *rcs = jstr(m, "reasoning_content");
            char *body = content;
            if (rcs) {
                reasoning = strdup(rcs);
            } else {
                const char *end = strstr(content, "</think>");
                if (end) {
                    /* content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') */
                    char *before = strndup(content, (size_t)(end - content));
                    size_t bl = strlen(before);
                    while (bl && before[bl - 1] == '\n') before[--bl] = 0;
                    const char *st = before, *q = before;
                    while ((q = strstr(q, "<think>"))) { st = q + 7; q += 7; }
                    while (*st == '\n') st++;
                    reasoning = strdup(st);
                    free(before);
                    /* content.split('</think>')[-1].lstrip('\n') */
                    const char *last = end, *q2 = end;
                    while ((q2 = strstr(q2 + 1, "</think>"))) last = q2;
                    const char *after = last + 8;
                    while (*after == '\n') after++;
                    body = strdup(after);
                }
            }
            char *rtrim = trim_dup(reasoning ? reasoning : "");
            if (i > last_query) sb_printf(out, "<|im_start|>assistant\n<think>\n%s\n</think>\n\n%s", rtrim, body);
            else sb_printf(out, "<|im_start|>assistant\n%s", body);
            const tg_json *tc = tg_json_get(m, "tool_calls");
            if (tc && tc->type == TG_JS_ARR) {
                char *bt = trim_dup(body);
                for (int j = 0; j < tc->n; j++) {
                    const tg_json *call = tc->kids[j];
                    const tg_json *fn = tg_json_get(call, "function");
                    if (fn) call = fn;
                    const char *name = jstr(call, "name");
                    if (j == 0) sb_printf(out, "%s<tool_call>\n<function=%s>\n", *bt ? "\n\n" : "", name ? name : "");
                    else sb_printf(out, "\n<tool_call>\n<function=%s>\n", name ? name : "");
                    const tg_json *args = tg_json_get(call, "arguments");
                    tg_json *parsed = NULL;
                    if (args && args->type == TG_JS_STR) { parsed = tg_json_parse(args->str); args = parsed; }
                    if (args && args->type == TG_JS_OBJ) {
                        for (int a = 0; a < args->n; a++) {
                            sb_printf(out, "<parameter=%s>\n", args->keys[a]);
                            const tg_json *av = args->kids[a];
                            if (av->type == TG_JS_OBJ || av->type == TG_JS_ARR) sb_json_value(out, av);
                            else if (av->type == TG_JS_STR) sb_puts(out, av->str);
                            else if (av->type == TG_JS_BOOL) sb_puts(out, av->num ? "True" : "False");
                            else if (av->type == TG_JS_NULL) sb_puts(out, "None");
                            else sb_puts(out, av->str ? av->str : "0");
                            sb_puts(out, "\n</parameter>\n");
                        }
                    }
                    tg_json_free(parsed);
                    sb_puts(out, "</function>\n</tool_call>");
                }
                free(bt);
            }
            sb_puts(out, "<|im_end|>\n");
            free(rtrim);
            free(reasoning);
            if (body != content) free(body);
        } else if (!strcmp(role, "tool")) {
            const char *prev = i > 0 ? jstr(messages->kids[i - 1], "role") : NULL;
            const char *next = i + 1 < nm ? jstr(messages->kids[i + 1], "role") : NULL;
            if (i > 0 && prev && strcmp(prev, "tool")) sb_puts(out, "<|im_start|>user");
            sb_printf(out, "\n<tool_response>\n%s\n</tool_response>", content);
            if (i + 1 < nm && next && strcmp(next, "tool")) sb_puts(out, "<|im_end|>\n");
            else if (i + 1 == nm) sb_puts(out, "<|im_end|>\n");
        } else {
            free(content);
            snprintf(err, errn, "Unexpected message role.");
            return -1;
        }
        free(content);
    }
    if (add_generation_prompt) {
        sb_puts(out, "<|im_start|>assistant\n");
        sb_puts(out, enable_thinking ? "<think>\n" : "<think>\n\n</think>\n\n");
    }
    return 0;
}

/* ------------------------------------------------------------- server -- */

/* The single source of defaults: GET /v1/config serves it (the UI builds its settings from it) and
 * every key is also a request field that overrides it. The defaults are Qwen3.5-9B's model card:
 * thinking on with no budget, the card's thinking-mode sampler (temperature 1.0, top_p 0.95, top_k 20,
 * min_p 0, presence_penalty 1.5) for the thinking and the answer alike, and no system prompt (nor
 * no_tools_system's note; tools_system comes only with built-in tools a request turns on).
 * Sampling: the top-level fields apply to the whole reply; "thinking" and "answer" hold each phase's
 * own, the presence penalty's seen-set starting over at </think>. A reply without thinking starts its
 * answer from "non_thinking" (the card's non-thinking sampler: 0.7, 0.8, 20, 0, 1.5), with the
 * request's top-level fields and "answer" on top. Thinking: reasoning_effort names a budget in
 * "efforts" (thinking_budget sets one directly; 0 is no thinking, -1 no limit); "auto" picks one per
 * request from auto_efforts. "presets" are the UI's opt-in bundles of these fields; the server applies
 * none of them itself. When thinking reaches its budget, or the loop
 * detector sees loop_restarts restarts ("Wait", "Actually", ...) within loop_window tokens or one
 * line loop_line_repeats times, early_stop_text closes it (Qwen's own words for this) and the answer
 * follows (early_stop_text_tools when built-in tools are on: Qwen's words would steer it away from
 * calling one). max_tokens caps the whole reply, thinking included, as OpenAI's does; thinking is closed
 * early enough to leave the answer room, so a reply never ends mid-thought. */
static const char *DEFAULTS_JSON =
    "{\"reasoning_effort\":\"max\",\"auto_efforts\":{\"code\":\"off\",\"math\":\"off\",\"format\":\"low\",\"multiturn\":\"low\","
    "\"creative\":\"off\",\"fact\":\"off\",\"ambiguous\":\"off\",\"default\":\"low\"},\"efforts\":{\"off\":0,\"low\":256,\"medium\":2048,\"high\":8192,\"max\":-1},"
    "\"thinking\":{\"temperature\":1.0,\"top_p\":0.95,\"top_k\":20,\"min_p\":0.0,\"presence_penalty\":1.5,\"repetition_penalty\":1.0},"
    "\"answer\":{\"temperature\":1.0,\"top_p\":0.95,\"top_k\":20,\"min_p\":0.0,\"presence_penalty\":1.5,\"repetition_penalty\":1.0},"
    "\"non_thinking\":{\"temperature\":0.7,\"top_p\":0.8,\"top_k\":20,\"min_p\":0.0,\"presence_penalty\":1.5,\"repetition_penalty\":1.0},"
    "\"penalty_protect\":true,\"loop_restarts\":8,\"loop_window\":512,\"loop_line_repeats\":3,\"answer_repeat_window\":64,"
    "\"early_stop_text\":\"\\n\\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\\n</think>\\n\\n\","
    "\"early_stop_text_tools\":\"\\n\\nConsidering the limited time by the user, I have to act now: I will call a tool if I still need facts, otherwise I will answer directly.\\n</think>\\n\\n\","
    "\"max_tokens\":4096,"
    "\"builtin_tools\":[],\"tool_rounds\":4,\"search_provider\":\"tavily\",\"search_results\":5,\"search_daily_max\":150,\"tool_cache_s\":1800,\"fetch_chars\":6000,"
    "\"no_tools_system\":\"\","
    "\"python_followup\":\"(Now give your final answer: show the code you ran in a ```python block, then what it printed.)\","
    "\"tools_system\":\"Use the tools for facts you are not sure of, anything recent, and all arithmetic; creative, coding and "
    "opinion requests need none. When you used a tool, base your answer on what it returned and cite it inline as [1], [2] "
    "after the sentence it supports; with no tool results, use no citations. The page lists the sources itself, so do not "
    "write a list of them. If the results do not answer the question, say so. Never invent sources or URLs. With the python "
    "tool, run code you write to check it before you answer, and still show the code itself.\","
    "\"system_prompt\":\"\","
    "\"presets\":{"
    "\"card\":{\"label\":\"Model card\",\"reasoning_effort\":\"max\"},"
    "\"assistant\":{\"label\":\"Assistant\",\"reasoning_effort\":\"auto\","
    "\"answer\":{\"temperature\":0.3,\"top_p\":0.8,\"top_k\":20,\"min_p\":0.05,\"presence_penalty\":0.5,\"repetition_penalty\":1.0},"
    "\"system_prompt\":\"You are Whittle 9B, a small assistant from Literal Labs running locally on this Mac (a ternary-compressed Qwen3.5-9B).\\n\\nPick the most likely meaning of the question and one approach, and commit to it. Lead with the answer, at the length the request implies: a quick factual question gets a sentence or two; \\\"tell me about\\\" or \\\"explain\\\" gets a few short, organised paragraphs. Give one solution, not a menu of alternatives, unless asked. If a request is genuinely ambiguous, answer the likeliest reading and state your assumption in one line.\\n\\nAccuracy matters more than completeness. Your memory of specific numbers, dates, names and places is unreliable: only state ones you are confident of, and otherwise say you are not sure.\\n\\nFiction, poems and history about hard subjects are fine; decline only real instructions for causing harm, briefly and without a lecture.\\n\\nYour reply is the final, clean answer, with no drafts and no visible self-corrections or comments about the answer itself.\\n\\n(Reference, for questions about dates or recent events only: today is {date}.)\","
    "\"no_tools_system\":\"Web search is off for this chat. If asked to search, browse or look something up online, start with: "
    "\\\"Web search is off; turn it on with the Tools button.\\\" Then answer from memory if you can, noting that it may be out of date.\"},"
    "\"balanced\":{\"label\":\"Balanced\",\"reasoning_effort\":\"auto\"},"
    "\"precise\":{\"label\":\"Precise\",\"reasoning_effort\":\"medium\",\"answer\":{\"temperature\":0.3,\"top_p\":0.8,\"min_p\":0.05,\"presence_penalty\":0.5}},"
    "\"creative\":{\"label\":\"Creative\",\"reasoning_effort\":\"off\",\"answer\":{\"temperature\":1.0,\"top_p\":0.95,\"min_p\":0.05,\"presence_penalty\":0.5}},"
    "\"code\":{\"label\":\"Code\",\"reasoning_effort\":\"medium\",\"thinking\":{\"temperature\":0.6,\"presence_penalty\":0.0},\"answer\":{\"temperature\":0.6,\"top_p\":0.95,\"min_p\":0.05,\"presence_penalty\":0.0}}}}";

typedef struct {
    whittle_engine *m;
    whittle_session *s;
    const char *name;
    const char *api_key;
    int ctx;
    int mtp_greedy, mtp_sampled;
    whittle_lookup lookup; /* prompt lookup (--lookup M): drafts from an M-token match in the context; 0 = off */
    int reasoning_separate;
    const char *cors_origin; /* NULL: no CORS headers (same-origin only, the bundled UI included) */
    char cors_host[256];     /* the origin's host, matched exactly against Host */
    const char *host;
    const char *allow_hosts[8]; /* --allow-host: further names Host may carry */
    int n_allow;
    int default_thinking;
    tg_json *defaults;       /* DEFAULTS_JSON (or --config): every request field's default */
    uint32_t *exempt_base;   /* tokens no penalty applies to: those without a letter or digit */
    int n_vocab;
    /* prefix cache: the session's KV holds pc_ids[0, pc_n) valid between requests, and the
     * recurrent state is saved at two points of the last prompt: the end of the system block (a new
     * chat with the same system prompt and tools starts there) and the end of the last user turn
     * (the conversation's next request starts there) */
    int32_t *pc_ids;
    int pc_n, pc_cap;
    struct { int pos; void *state; } pc_snap[2];
    size_t pc_bytes;
    int32_t im_start;
    /* GET /v1/stats: running totals and the last requests (written under mu) */
    struct {
        double started;
        long requests, errors, prompt_tokens, completion_tokens, reasoning_tokens, prefix_tokens, tool_calls;
        long close_natural, close_budget, close_loop, close_tool, close_length, answer_loops;
        double decode_s, ttft_s;
        struct { long t; int prompt, gen, think, hit, tools; double ttft, tps; char close[8]; } last[20];
        int n_last;
    } st;
    /* FIFO: a request takes a ticket and generates when it is served */
    pthread_mutex_t mu;
    pthread_cond_t cv;
    unsigned long next_ticket, serving;
    int queued;
} server;

/* Blocking writes with the socket's SO_SNDTIMEO (main): a client that stops reading times out
 * (EAGAIN) and is treated as gone, so it cannot hold the generation turn. */
static int send_all(int fd, const char *p, size_t n) {
    while (n) {
        ssize_t w = send(fd, p, n, 0);
        if (w < 0) { if (errno == EINTR) continue; return -1; /* EAGAIN: the send timeout */ }
        p += w;
        n -= (size_t)w;
    }
    return 0;
}

static server g_srv;

/* The request's value for `key`, else the server's default. */
static const tg_json *opt(const server *sv, const tg_json *req, const char *key) {
    const tg_json *v = req ? tg_json_get(req, key) : NULL;
    return v && v->type != TG_JS_NULL ? v : tg_json_get(sv->defaults, key);
}
static double opt_num(const server *sv, const tg_json *req, const char *key, double dflt) {
    const tg_json *v = opt(sv, req, key);
    return v && (v->type == TG_JS_NUM || v->type == TG_JS_BOOL) ? v->num : dflt;
}
static const char *opt_str(const server *sv, const tg_json *req, const char *key) {
    const tg_json *v = opt(sv, req, key);
    return v && v->type == TG_JS_STR ? v->str : NULL;
}

/* Sampler fields present in object o onto smp. */
static void sampler_apply(whittle_sampler *smp, const tg_json *o) {
    double d;
    if (!o) return;
    if (jhas_num(o, "temperature", &d)) smp->temperature = (float)d;
    if (jhas_num(o, "top_p", &d)) smp->top_p = (float)d;
    if (jhas_num(o, "top_k", &d)) smp->top_k = (int)d;
    if (jhas_num(o, "min_p", &d)) smp->min_p = (float)d;
    if (jhas_num(o, "presence_penalty", &d)) smp->presence_penalty = (float)d;
    if (jhas_num(o, "repetition_penalty", &d)) smp->repetition_penalty = (float)d;
}

static int send_json(int fd, int status, const char *body) {
    const char *reason = status == 200 ? "OK" : status == 400 ? "Bad Request" : status == 401 ? "Unauthorized"
                       : status == 404 ? "Not Found" : status == 405 ? "Method Not Allowed" : status == 403 ? "Forbidden" : status == 415 ? "Unsupported Media Type" : "Internal Server Error";
    char hdr[768], cors[320] = "";
    if (g_srv.cors_origin) snprintf(cors, sizeof cors, "Access-Control-Allow-Origin: %s\r\nVary: Origin\r\n", g_srv.cors_origin);
    int n = snprintf(hdr, sizeof hdr,
                     "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n"
                     "%sConnection: close\r\n\r\n",
                     status, reason, strlen(body), cors);
    if (send_all(fd, hdr, (size_t)n)) return -1;
    return send_all(fd, body, strlen(body));
}

static int send_error(int fd, int status, const char *msg, const char *type) {
    sbuf b = {0};
    sb_puts(&b, "{\"error\":{\"message\":");
    sb_json_cstr(&b, msg);
    sb_printf(&b, ",\"type\":\"%s\",\"param\":null,\"code\":null}}", type);
    int rc = send_json(fd, status, b.p);
    sb_free(&b);
    return rc;
}

/* ------------------------------------------------------- generation -- */

/* Bytes of the longest valid UTF-8 prefix of s[0..n) that ends on a character boundary. */
static size_t utf8_complete(const char *s, size_t n) {
    size_t i = n;
    int back = 0;
    while (i > 0 && back < 4) {
        const unsigned char c = (unsigned char)s[i - 1];
        if ((c & 0xC0) != 0x80) {
            const int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
            return (size_t)back + 1 >= (size_t)len ? n : i - 1;
        }
        i--;
        back++;
    }
    return n;
}

typedef struct {
    server *sv;
    int fd;
    int stream, chat, include_usage;
    int thinking;         /* chat: the prompt opened <think>; output starts in reasoning */
    int max_tokens;
    char **stops;
    int n_stops;
    sbuf text;            /* this round's generated text (a round ends at a built-in tool call) */
    sbuf reasoning_done;  /* earlier rounds' reasoning, for the non-streamed reply */
    size_t sent;          /* bytes of `text` already streamed */
    int in_reasoning;     /* streaming: still inside <think> */
    int stopped_by_stop;
    int client_gone;
    int n_gen;
    int finished_eos;
    char id[48];
    long created;
    /* tool calls are held back when streaming and sent as one delta at the end */
    int holding_tool;
    int ignore_eos;
    int n_think;          /* this round's tokens up to and including </think>; -1 while thinking */
    int n_think_total;    /* reasoning tokens over all rounds */
    /* thinking control: phase 0 thinks, phase 1 answers */
    int phase, budget, think_from, force_close, tool_in_think;
    int loop_restarts, loop_window, loop_line_repeats;
    int restart_at[64], n_restart;
    uint32_t line_hash[256];
    uint8_t line_count[256];
    size_t line_start;
    const int32_t *prompt_ids; /* prompt lookup: the request's tokens (an image's are negative), */
    int prompt_n, prompt_from; /* and how many of them the session held before the first call */
    int32_t *seq; /* prompt lookup: the tokens the session holds for this request, in order: the prompt, */
    int seq_n, seq_cap; /* then each call's feed and what it emitted (a later call copies from them too) */
    int n_lines;
    int content_started;
    int in_fence; /* the answer is inside a ``` code block */
    size_t answer_from; /* where this round's answer starts in text */
    int stray_think; /* the answer stopped at a stray </think> */
    int pre_prose; /* a round wrote prose before its tool call: that streamed, but the answer is the last round's */
    /* answer-phase repetition guard: the same answer_repeat_window tokens twice ends the answer */
    int rep_win, rep_n, rep_seen, answer_looped;
    int32_t rep_ring[128];
    uint32_t rep_key[4096];
    int rep_at[4096];
    size_t *tok_end; /* text length after each answer token, to cut a repeat off */
    int tok_cap;
    const char *think_close; /* how the first round's thinking ended: natural, budget, loop, tool, length */
    int cite_filter, cite_max; /* tools on: [n] above cite_max (the sources returned so far) never streams */
    int code_fence, code_inline, code_ticks; /* where the streamed content is: [n] inside code is code, not a citation */
    /* the last whittle_generate call: where the trunk stood, what it fed, what it emitted */
    int call_p0, call_feed, call_n;
    int32_t call_last;
} gen_req;

static void sse_send(gen_req *g, const char *payload) {
    if (g->client_gone) return;
    sbuf b = {0};
    sb_puts(&b, "data: ");
    sb_puts(&b, payload);
    sb_puts(&b, "\n\n");
    if (send_all(g->fd, b.p, b.n)) g->client_gone = 1;
    sb_free(&b);
}

static void stream_delta(gen_req *g, const char *field, const char *s, size_t n) {
    if (!n) return;
    sbuf b = {0};
    if (g->chat) {
        sb_printf(&b, "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", g->id, g->created);
        sb_json_cstr(&b, g->sv->name);
        sb_printf(&b, ",\"choices\":[{\"index\":0,\"delta\":{\"%s\":", field);
        sb_json_str(&b, s, n);
        sb_puts(&b, "},\"logprobs\":null,\"finish_reason\":null}]}");
    } else {
        sb_printf(&b, "{\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%ld,\"model\":", g->id, g->created);
        sb_json_cstr(&b, g->sv->name);
        sb_puts(&b, ",\"choices\":[{\"index\":0,\"text\":");
        sb_json_str(&b, s, n);
        sb_puts(&b, ",\"logprobs\":null,\"finish_reason\":null}]}");
    }
    sse_send(g, b.p);
    sb_free(&b);
}

/* Advances a markdown code tracker by one character: a run of 3+ backticks toggles a fence, a run of
 * 1-2 toggles inline code outside one. Returns whether c is inside code. */
static int code_step(int *fence, int *inl, int *ticks, char c) {
    if (c == '`') { ++*ticks; return 1; }
    if (*ticks >= 3) *fence ^= 1, *inl = 0;
    else if (*ticks && !*fence) *inl ^= 1;
    *ticks = 0;
    if (c == '\n') *inl = 0;
    return *fence || *inl;
}

/* How many bytes at the end of text[0..n) could still be the start of a stop string or a tag we
 * watch for: those are held back from the stream. */
static size_t holdback(gen_req *g, const char *t, size_t n) {
    size_t hold = 0;
    if (g->cite_filter && !g->in_reasoning) { /* a citation still being written: "[", "[1", "[12", and the spaces before it */
        for (size_t k = 1; k <= 3 && k <= n; k++) {
            if (t[n - k] == '[') { size_t d = n - k + 1; while (d < n && isdigit((unsigned char)t[d])) d++; if (d == n) hold = k; break; }
            if (!isdigit((unsigned char)t[n - k])) break;
        }
        size_t sp = hold;
        while (sp < n && sp < 8 && t[n - sp - 1] == ' ') sp++;
        hold = sp;
    }
    const char *watch[3] = {"</think>", "<tool_call>", NULL};
    for (int i = 0; i < g->n_stops + 2; i++) {
        const char *w = i < g->n_stops ? g->stops[i] : watch[i - g->n_stops];
        if (!w) continue;
        const size_t wl = strlen(w);
        for (size_t k = wl > 1 ? wl - 1 : 0; k >= 1; k--) {
            if (k <= n && !memcmp(t + n - k, w, k)) { if (k > hold) hold = k; break; }
        }
    }
    return hold;
}

/* Content as it streams with tools on: a [n] that names no returned source is dropped, with the space
 * before it. */
static void stream_content(gen_req *g, const char *s, size_t n) {
    if (!g->cite_filter) { stream_delta(g, "content", s, n); return; }
    sbuf o = {0};
    for (size_t i = 0; i < n;) {
        if (code_step(&g->code_fence, &g->code_inline, &g->code_ticks, s[i])) { sb_putn(&o, s + i, 1); i++; continue; }
        if (s[i] == '[' && i + 2 < n + 1) {
            size_t j = i + 1;
            int k = 0;
            while (j < n && j < i + 3 && isdigit((unsigned char)s[j])) k = k * 10 + (s[j++] - '0');
            if (j > i + 1 && j < n && s[j] == ']' && (j + 1 >= n || s[j + 1] != '(') && (k < 1 || k > g->cite_max)) {
                while (o.n && o.p[o.n - 1] == ' ') o.n--;
                i = j + 1;
                continue;
            }
        }
        sb_putn(&o, s + i, 1);
        i++;
    }
    if (o.n) stream_delta(g, "content", o.p, o.n);
    sb_free(&o);
}

/* Stream whatever of g->text is safe to send. */
static void stream_flush(gen_req *g, int final) {
    if (!g->stream) return;
    size_t n = g->text.n;
    if (!final) {
        n = utf8_complete(g->text.p, n);
        const size_t h = holdback(g, g->text.p, n);
        n = n > h ? n - h : 0;
        if (n < g->sent) n = g->sent;
    }
    while (g->sent < n && !g->holding_tool) {
        const char *seg = g->text.p + g->sent;
        size_t len = n - g->sent;
        if (g->chat && g->in_reasoning && g->sv->reasoning_separate) {
            const char *end = strstr(seg, "</think>");
            const char *tc = strstr(seg, "<tool_call>");
            if (tc && (size_t)(tc - seg) < len && (!end || tc < end)) { /* a call inside thinking ends it */
                stream_delta(g, "reasoning_content", seg, (size_t)(tc - seg));
                g->sent += (size_t)(tc - seg);
                g->in_reasoning = 0;
                continue;
            }
            if (end && (size_t)(end - seg) < len) {
                stream_delta(g, "reasoning_content", seg, (size_t)(end - seg));
                g->sent += (size_t)(end - seg) + 8;
                while (g->sent < g->text.n && g->text.p[g->sent] == '\n') g->sent++;
                g->in_reasoning = 0;
                continue;
            }
            stream_delta(g, "reasoning_content", seg, len);
            g->sent += len;
            break;
        }
        if (g->chat) {
            const char *tc = strstr(seg, "<tool_call>");
            if (tc && (size_t)(tc - seg) < len) {
                stream_delta(g, "content", seg, (size_t)(tc - seg));
                g->sent += (size_t)(tc - seg);
                g->holding_tool = 1; /* the rest is tool calls, sent whole at the end */
                break;
            }
        }
        if (g->chat && !g->content_started) { /* a chat answer starts at its first visible character */
            size_t ws = 0;
            while (ws < len && (seg[ws] == '\n' || seg[ws] == ' ')) ws++;
            g->sent += ws;
            seg += ws;
            len -= ws;
            if (!len) continue;
            g->content_started = 1;
        }
        stream_content(g, seg, len);
        g->sent += len;
    }
}

static uint32_t fnv1a(const char *p, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) h = (h ^ (unsigned char)p[i]) * 16777619u;
    return h;
}

/* Thinking-phase loop detector, after token text was appended: 1 when thinking is going round in
 * circles. Restarts are a line or sentence opening with Wait / Actually / Alternatively / Hmm /
 * Hold on; a loop is loop_restarts of them within loop_window tokens, or one line (25+ bytes)
 * written loop_line_repeats times. */
static int think_looping(gen_req *g, size_t nb) {
    const sbuf *t = &g->text;
    static const char *opener[] = {"Wait", "Actually", "Alternatively", "Hmm", "Hold on", NULL};
    if (g->loop_restarts > 0) {
        for (int i = 0; opener[i]; i++) {
            const size_t l = strlen(opener[i]);
            if (t->n < l + 1) continue;
            const char *w = t->p + t->n - l;
            if ((size_t)(t->p + t->n - w) > l + nb) continue;
            if (memcmp(w, opener[i], l)) continue;
            /* a word that starts a line, a bullet or a sentence */
            const char *q = w - 1;
            while (q > t->p && (*q == ' ' || *q == '*' || *q == '(' || *q == '-')) q--;
            if (!(q <= t->p || *q == '\n' || *q == '.' || *q == '?' || *q == '!')) continue;
            g->restart_at[g->n_restart++ % 64] = g->n_gen;
            int recent = 0;
            const int k = g->n_restart < 64 ? g->n_restart : 64;
            for (int j = 0; j < k; j++) recent += g->n_gen - g->restart_at[j] < g->loop_window;
            if (recent >= g->loop_restarts) return 1;
        }
    }
    if (g->loop_line_repeats > 0) {
        for (size_t i = t->n - nb; i < t->n; i++) {
            if (t->p[i] != '\n') continue;
            size_t a = g->line_start, b = i;
            while (a < b && (t->p[a] == ' ' || t->p[a] == '*' || t->p[a] == '-')) a++;
            g->line_start = i + 1;
            if (b - a < 25) continue;
            const uint32_t h = fnv1a(t->p + a, b - a) | 1u;
            uint32_t s = h & 255;
            while (g->line_hash[s] && g->line_hash[s] != h) s = (s + 1) & 255;
            if (!g->line_hash[s]) {
                if (g->n_lines >= 192) continue; /* table nearly full: stop counting new lines */
                g->n_lines++;
            }
            g->line_hash[s] = h;
            if (++g->line_count[s] >= g->loop_line_repeats) return 1;
        }
    }
    return 0;
}

/* After an answer token: 1 when the last rep_win tokens already appeared together earlier in this
 * answer (a model copying its own answer out again). The text is cut back to where the repeat
 * began, or to what has already been streamed. */
static int answer_repeating(gen_req *g, int32_t tok) {
    const int W = g->rep_win > 128 ? 128 : g->rep_win;
    if (g->rep_n == g->tok_cap) {
        g->tok_cap = g->tok_cap ? 2 * g->tok_cap : 1024;
        g->tok_end = realloc(g->tok_end, (size_t)g->tok_cap * sizeof *g->tok_end);
    }
    g->tok_end[g->rep_n] = g->text.n;
    g->rep_ring[g->rep_n % 128] = tok;
    const int i = g->rep_n++;
    if (g->rep_n < W) return 0;
    uint32_t h = 2166136261u;
    for (int k = i - W + 1; k <= i; k++) h = (h ^ (uint32_t)g->rep_ring[k % 128]) * 16777619u;
    h |= 1u;
    uint32_t slot = h & 4095;
    while (g->rep_key[slot] && g->rep_key[slot] != h) slot = (slot + 1) & 4095;
    if (!g->rep_key[slot]) {
        if (g->rep_seen >= 3072) return 0; /* table nearly full: stop watching */
        g->rep_key[slot] = h;
        g->rep_at[slot] = i;
        g->rep_seen++;
        return 0;
    }
    if (i - g->rep_at[slot] < W) return 0; /* overlapping: a run of one repeated token, not a copy */
    const int start = i - W + 1;                     /* where the repeat began */
    size_t cut = start > 0 ? g->tok_end[start - 1] : 0;
    if (cut < g->sent) cut = g->sent;
    while (cut > g->sent && (g->text.p[cut - 1] == ' ' || g->text.p[cut - 1] == '\n')) cut--;
    g->text.n = cut;
    g->text.p[cut] = 0;
    return 1;
}

/* Answer-phase paraphrase guard: one prose line (25+ bytes, outside code fences) written
 * loop_line_repeats times ends the answer. */
static int answer_lines_looping(gen_req *g, size_t nb) {
    const sbuf *t = &g->text;
    if (g->loop_line_repeats <= 0) return 0;
    for (size_t i = t->n - nb; i < t->n; i++) {
        if (t->p[i] != '\n') continue;
        size_t a = g->line_start, b = i;
        g->line_start = i + 1;
        while (a < b && (t->p[a] == ' ' || t->p[a] == '*' || t->p[a] == '-' || t->p[a] == '>')) a++;
        if (b - a >= 3 && !memcmp(t->p + a, "```", 3)) { g->in_fence = !g->in_fence; continue; }
        if (g->in_fence || b - a < 25) continue;
        const uint32_t h = fnv1a(t->p + a, b - a) | 1u;
        uint32_t s = h & 255;
        while (g->line_hash[s] && g->line_hash[s] != h) s = (s + 1) & 255;
        if (!g->line_hash[s]) {
            if (g->n_lines >= 192) continue;
            g->n_lines++;
            g->line_hash[s] = h;
        }
        if (++g->line_count[s] >= g->loop_line_repeats) return 1;
    }
    return 0;
}

/* Append to the request's token sequence (prompt lookup's context); a failed grow only drops lookup. */
static void seq_push(gen_req *g, const int32_t *t, int n) {
    if (!g->seq || g->seq_n + n > g->seq_cap) {
        const int cap = (g->seq_n + n) * 2 + 256;
        int32_t *p = realloc(g->seq, (size_t)cap * sizeof *p);
        if (!p) { free(g->seq); g->seq = NULL; g->seq_n = g->seq_cap = 0; return; }
        g->seq = p, g->seq_cap = cap;
    }
    memcpy(g->seq + g->seq_n, t, (size_t)n * sizeof *t);
    g->seq_n += n;
}

static int on_token(int32_t tok, void *user) {
    gen_req *g = user;
    server *sv = g->sv;
    g->n_gen++;
    g->call_n++;
    g->call_last = tok;
    if (g->seq) seq_push(g, &tok, 1);
    if (whittle_engine_is_eos(sv->m, tok) && !g->ignore_eos) { g->finished_eos = 1; return 1; }
    char buf[256];
    const int nb = whittle_engine_piece_text(sv->m, tok, buf, sizeof buf);
    if (nb > 0) sb_putn(&g->text, buf, (size_t)nb);
    if (g->n_think < 0 && g->text.n >= 8 && strstr(g->text.p + (g->text.n > 8 + (size_t)nb ? g->text.n - 8 - (size_t)nb : 0), "</think>"))
        g->n_think = g->n_gen - g->think_from;
    /* stop strings: cut the text at the first match and stop */
    for (int i = 0; i < g->n_stops; i++) {
        const size_t sl = strlen(g->stops[i]);
        if (!sl) continue;
        const size_t from = g->text.n > sl + (size_t)nb ? g->text.n - sl - (size_t)nb : 0;
        char *hit = strstr(g->text.p + from, g->stops[i]);
        if (hit) {
            g->text.n = (size_t)(hit - g->text.p);
            g->text.p[g->text.n] = 0;
            g->stopped_by_stop = 1;
            stream_flush(g, 1);
            return 1;
        }
    }
    if (g->phase == 1 && g->chat && nb > 0 && !g->in_fence) { /* a stray </think> in the answer: the model drafted, or
                                                                * "thought" again, then closed a thinking it never
                                                                * opened. Checked before anything streams. */
        const size_t from = g->text.n > 8 + (size_t)nb ? g->text.n - 8 - (size_t)nb : 0;
        char *hit = strstr(g->text.p + (from > g->answer_from ? from : g->answer_from), "</think>");
        if (hit) {
            *hit = 0; /* a second "Thinking Process:" block before it goes too; otherwise the draft is the answer */
            char *tp = NULL;
            for (char *q = g->text.p + g->answer_from; (q = strstr(q, "Thinking Process:")); q++) tp = q;
            if (tp) hit = tp;
            while (hit > g->text.p + g->answer_from && isspace((unsigned char)hit[-1])) hit--;
            g->text.n = (size_t)(hit - g->text.p);
            g->text.p[g->text.n] = 0;
            if (g->sent > g->text.n) g->sent = g->text.n;
            g->stray_think = 1;
            fprintf(stderr, "[tg_server] stray </think> in the answer: stopped there\n");
            stream_flush(g, 1);
            return 1;
        }
    }
    stream_flush(g, 0);
    if (g->client_gone) return 1;
    if (g->phase == 0 && g->n_think < 0 && nb > 0) {
        if (!g->tool_in_think && strstr(g->text.p + (g->text.n > 11 + (size_t)nb ? g->text.n - 11 - (size_t)nb : 0), "<tool_call>"))
            g->tool_in_think = 1; /* a call from inside thinking: let it finish, never cut it off */
        if (!g->tool_in_think) {
            if (g->n_think < 0 && g->budget > 0 && g->n_gen - g->think_from >= g->budget) { g->force_close = 1; return 1; }
            if (think_looping(g, (size_t)nb)) { g->force_close = 2; return 1; }
        }
    }
    if (g->phase == 0 && g->n_think >= 0) return 1; /* thinking closed: the answer gets its own sampler */
    if (g->phase == 1 && g->chat && nb > 0 && answer_lines_looping(g, (size_t)nb)) {
        g->answer_looped = 2;
        fprintf(stderr, "[tg_server] answer kept repeating a line: stopped\n");
        return 1;
    }
    if (g->phase == 1 && g->rep_win > 0 && answer_repeating(g, tok)) {
        g->answer_looped = 1;
        fprintf(stderr, "[tg_server] answer repeated itself: stopped\n");
        return 1;
    }
    return 0;
}

/* Parse <tool_call> blocks out of `content` (the template's XML form) into OpenAI tool_calls.
 * Returns the number found; `content` is cut at the first block. */
static int parse_tool_calls(char *content, sbuf *calls, const char *id_base) {
    char *first = strstr(content, "<tool_call>");
    if (!first) return 0;
    int n = 0;
    const char *p = first;
    sb_puts(calls, "[");
    while ((p = strstr(p, "<tool_call>"))) {
        const char *end = strstr(p, "</tool_call>");
        if (!end) end = p + strlen(p);
        const char *fn = strstr(p, "<function=");
        if (!fn || fn > end) { p = end; continue; }
        fn += 10;
        const char *fe = strchr(fn, '>');
        if (!fe || fe > end) { p = end; continue; }
        if (n) sb_puts(calls, ",");
        sb_printf(calls, "{\"id\":\"call_%s_%d\",\"type\":\"function\",\"function\":{\"name\":", id_base, n);
        sb_json_str(calls, fn, (size_t)(fe - fn));
        sb_puts(calls, ",\"arguments\":");
        sbuf args = {0};
        sb_puts(&args, "{");
        int na = 0;
        const char *q = fe + 1;
        while ((q = strstr(q, "<parameter=")) && q < end) {
            q += 11;
            const char *qe = strchr(q, '>');
            if (!qe || qe > end) break;
            const char *v = qe + 1;
            if (*v == '\n') v++;
            const char *ve = strstr(v, "</parameter>");
            if (!ve || ve > end) ve = end;
            const char *vt = ve;
            if (vt > v && vt[-1] == '\n') vt--;
            if (na++) sb_puts(&args, ", ");
            sb_json_str(&args, q, (size_t)(qe - q));
            sb_puts(&args, ": ");
            /* a value that parses as JSON (number, object, array, bool) stays JSON; else a string */
            char *raw = strndup(v, (size_t)(vt - v));
            tg_json *pj = tg_json_parse(raw);
            if (pj && pj->type != TG_JS_STR) sb_json_value(&args, pj);
            else sb_json_str(&args, v, (size_t)(vt - v));
            tg_json_free(pj);
            free(raw);
            q = ve;
        }
        sb_puts(&args, "}");
        sb_json_str(calls, args.p, args.n);
        sb_free(&args);
        sb_puts(calls, "}}");
        n++;
        p = end;
    }
    sb_puts(calls, "]");
    /* content before the first call, trailing whitespace dropped */
    size_t cl = (size_t)(first - content);
    while (cl && isspace((unsigned char)content[cl - 1])) cl--;
    content[cl] = 0;
    return n;
}

/* The text in b (sbuf keeps it NUL-terminated) as token ids; -1 with err on failure. */
static int tokenize(server *sv, const sbuf *b, int32_t *ids, int cap, char *err, size_t errn) {
    const int n = whittle_engine_tokenize(sv->m, b->p ? b->p : "", 0, ids, cap);
    if (n < 0) snprintf(err, errn, "tokenize failed");
    return n;
}

/* Number sources once across a reply: a tool result's "[k] " lines become [k + *offset], and
 * *offset moves past them. Parsed within each line. */
static void renumber_sources(sbuf *result, int *offset) {
    const int before = *offset;
    if (!result->p) return;
    sbuf rn = {0};
    int top = 0;
    for (const char *p = result->p; *p;) {
        const char *eol = strchr(p, '\n');
        const size_t ll = eol ? (size_t)(eol - p + 1) : strlen(p);
        size_t d = 1;
        int k = 0;
        while (d < ll && d < 3 && isdigit((unsigned char)p[d])) k = k * 10 + (p[d++] - '0');
        if (p[0] == '[' && d > 1 && d + 1 < ll && p[d] == ']' && p[d + 1] == ' ' && k > 0) {
            sb_printf(&rn, "[%d]", k + *offset);
            sb_putn(&rn, p + d + 1, ll - d - 1);
            if (k > top) top = k;
        } else sb_putn(&rn, p, ll);
        p += ll;
    }
    *offset += top;
    if (top) sb_printf(&rn, "\n(Cite these sources by their numbers, [%d] to [%d], right after the sentences they support; do not list them.)", before + 1, *offset);
    sb_free(result);
    *result = rn;
}

/* Pre-tools: what a request plainly needs, run before the model sees it, so a small model cannot
 * skip it: an explicit arithmetic expression ("48,213 × 7,919") goes to the calculator, a URL to
 * fetch_url. Each finds the first in s; 0 if none. */
static int find_url(const char *s, char *out, size_t cap) {
    const char *u = strstr(s, "https://"), *v = strstr(s, "http://");
    if (!u || (v && v < u)) u = v;
    if (!u) return 0;
    size_t n = strcspn(u, " \t\n\r\"'<>)]");
    while (n && strchr(".,;:!?", u[n - 1])) n--;
    if (n < 10 || n >= cap) return 0;
    memcpy(out, u, n);
    out[n] = 0;
    return 1;
}

/* "tell me about X", "who is X", "who was X", "where is X", "history of X": X, for wikipedia. */
/* The reply ends in a tool call (handed to the client): no attribution line then. */
static int n_calls_hint(const char *content) { return strstr(content, "<tool_call>") != NULL; }

static int find_lookup(const char *s, char *out, size_t cap) {
    static const char *lead[] = {"tell me about ", "who is ", "who was ", "who were ", "where is ", "history of ", "what is the history of ", NULL};
    while (*s == ' ') s++;
    for (int i = 0; lead[i]; i++) {
        const size_t l = strlen(lead[i]);
        if (strncasecmp(s, lead[i], l)) continue;
        const char *x = s + l;
        size_t n = strcspn(x, "?.!\n");
        while (n && x[n - 1] == ' ') n--;
        if (n < 2 || n >= cap || n > 60) return 0;
        /* a subject, not a request: no first or second person, no "how", no code words */
        static const char *no[] = {"you", "your", "me ", "my ", "how ", "a joke", "a story", "a poem", "function", "code", NULL};
        for (int k = 0; no[k]; k++)
            if (strcasestr(x, no[k]) && (size_t)(strcasestr(x, no[k]) - x) < n) return 0;
        memcpy(out, x, n);
        out[n] = 0;
        return 1;
    }
    return 0;
}

static int find_arith(const char *s, char *out, size_t cap) {
    for (const char *p = s; *p; p++) {
        if (!isdigit((unsigned char)*p) && *p != '(') continue;
        size_t o = 0;
        int nums = 0, ops = 0, in_num = 0;
        const char *q = p;
        while (*q && o + 4 < cap) {
            const unsigned char c = (unsigned char)*q;
            int len = 1, op = 0;
            if (isdigit(c)) { if (!in_num) nums++; in_num = 1; }
            else if (c == ',' || c == '.') { if (!(in_num && isdigit((unsigned char)q[1]))) break; }
            else if (c == ' ') {}
            else if (c == '(' || c == ')') in_num = 0;
            else if (strchr("+*/^", c)) op = 1;
            else if (c == '-' && q > s && q[-1] == ' ' && q[1] == ' ') op = 1; /* a spaced minus, not a date */
            else if ((c == 'x' || c == 'X') && q > s && (isdigit((unsigned char)q[-1]) || q[-1] == ' ') &&
                     (isdigit((unsigned char)q[1]) || q[1] == ' ')) op = 1;
            else if (!strncmp((const char *)q, "\xc3\x97", 2) || !strncmp((const char *)q, "\xc3\xb7", 2)) { op = 1; len = 2; }
            else if (!strncmp((const char *)q, "\xe2\x88\x92", 3)) { op = 1; len = 3; }
            else break;
            if (op) { ops++; in_num = 0; }
            memcpy(out + o, q, (size_t)len);
            o += (size_t)len;
            q += len;
        }
        while (o && (out[o - 1] == ' ' || out[o - 1] == '(')) o--;
        out[o] = 0;
        if (nums >= 2 && ops >= 1) return 1;
        if (q > p) p = q - 1;
    }
    return 0;
}

/* What kind of request the last user message is, for reasoning_effort "auto": code, math, format,
 * multiturn, creative, fact, ambiguous or default. Plain keyword rules, checked in that order. */
static int has_word(const char *s, const char *const *words) {
    for (int i = 0; words[i]; i++) {
        const char *p = s;
        const size_t l = strlen(words[i]);
        while ((p = strcasestr(p, words[i]))) {
            const int pre = p == s || !isalnum((unsigned char)p[-1]), post = !isalnum((unsigned char)p[l]);
            if (pre && post) return 1;
            p += l;
        }
    }
    return 0;
}
static const char *request_kind(const tg_json *msgs) {
    if (!msgs || msgs->type != TG_JS_ARR || !msgs->n) return "default";
    const char *t = jstr(msgs->kids[msgs->n - 1], "content");
    if (!t) return "default";
    int turns = 0;
    for (int i = 0; i < msgs->n; i++) turns += jstr(msgs->kids[i], "role") && !strcmp(jstr(msgs->kids[i], "role"), "assistant");
    static const char *code[] = {"function", "code", "python", "javascript", "typescript", "script", "program", "implement", "class",
                                 "bug", "regex", "sql", "algorithm", "compile", "refactor", "unit test", NULL};
    static const char *math[] = {"calculate", "compute", "how many", "how much", "percent", "convert", "area", "average", "speed",
                                 "factorial", "square root", "divided", "multiply", "sum of", "probability", "equation", "solve", NULL};
    static const char *fmt[] = {"sentence", "sentences", "exactly", "only", "bullet", "bullets", "list", "json", "table",
                                "nothing else", "capital letters", "all caps", "translate", "backwards", "comma-separated", "words", NULL};
    static const char *creative[] = {"story", "poem", "haiku", "limerick", "song", "lyrics", "slogan", "names", "imagine",
                                     "describe", "creative", "joke", NULL};
    static const char *fact[] = {"who", "what", "when", "where", "which", "how tall", "how old", "tell me about", "capital",
                                 "history", NULL};
    char arith[256];
    if (has_word(t, code) || strstr(t, "```")) return "code";
    if (find_arith(t, arith, sizeof arith) || has_word(t, math)) return "math";
    if (has_word(t, fmt)) return "format";
    if (turns) return "multiturn";
    if (has_word(t, creative)) return "creative";
    int words = 0;
    for (const char *p = t; *p; p++) words += (p == t || isspace((unsigned char)p[-1])) && !isspace((unsigned char)*p);
    if (has_word(t, fact) && words <= 25) return "fact";
    if (words <= 4) return "ambiguous";
    return "default";
}

/* Whether the last user message is a factual question worth looking up first: the "fact" kind, or a
 * "how many/how much/what is the speed of" question with no numbers in it (auto routes those to math,
 * but there is nothing to compute: "How many bones are in the adult human body?"). */
static int fact_question(const tg_json *msgs) {
    const char *kind = request_kind(msgs);
    if (!strcmp(kind, "fact")) return 1;
    if (strcmp(kind, "math")) return 0;
    const char *t = jstr(msgs->kids[msgs->n - 1], "content");
    static const char *ask[] = {"how many", "how much", "what", "which", NULL};
    static const char *work[] = {"calculate", "compute", "convert", "solve", "average", "probability", "equation", NULL};
    if (!t || strpbrk(t, "0123456789") || !has_word(t, ask) || has_word(t, work)) return 0;
    int words = 0;
    for (const char *p = t; *p; p++) words += (p == t || isspace((unsigned char)p[-1])) && !isspace((unsigned char)*p);
    return words <= 20 && strchr(t, '?') != NULL;
}

/* A bare nudge to go online with no subject of its own ("use internet", "search the web", "look it up"):
 * the question it means is the previous user message. */
static int search_nudge(const char *t) {
    static const char *w[] = {"internet", "web", "online", "search", "google", "look it up", "look that up", "browse", NULL};
    int words = 0;
    for (const char *p = t; *p; p++) words += (p == t || isspace((unsigned char)p[-1])) && !isspace((unsigned char)*p);
    return words <= 6 && has_word(t, w);
}

/* Whether a Wikipedia result is about the subject asked: some result title ("[n] Title" lines) holds
 * every word of three or more letters in the query. Its search also matches body text, so a company
 * with no article returns pages that only mention similar words ("Literal Labs" gave Tsetlin, Glob). */
static int wiki_relevant(const char *res, const char *q) {
    for (const char *l = res; l && *l; l = strchr(l, '\n') ? strchr(l, '\n') + 1 : NULL) {
        if (l[0] != '[' || !isdigit((unsigned char)l[1])) continue;
        const char *t = strchr(l, ']'), *e = strchr(l, '\n');
        if (!t) continue;
        char title[256];
        snprintf(title, sizeof title, "%.*s", (int)((e ? e : l + strlen(l)) - t), t);
        int all = 1;
        for (const char *w = q; *w && all;) {
            while (*w && !isalnum((unsigned char)*w)) w++;
            const char *we = w;
            while (*we && isalnum((unsigned char)*we)) we++;
            if (we - w >= 3) {
                char word[64];
                snprintf(word, sizeof word, "%.*s", (int)(we - w < 63 ? we - w : 63), w);
                all = strcasestr(title, word) != NULL;
            }
            w = we;
        }
        if (all) return 1;
    }
    return 0;
}

/* Tokens in the text b (the tokenizer's own count). */
static int count_tokens(server *sv, const sbuf *b) {
    const size_t cap = b->n + 16;
    int32_t *ids = malloc(cap * sizeof *ids);
    const int n = ids ? whittle_engine_tokenize(sv->m, b->p ? b->p : "", 0, ids, (int)cap) : -1;
    free(ids);
    return n < 0 ? 0 : n;
}

/* A request error, as an HTTP 400 or, once the stream has started (early, for pre-tools), as an
 * error event that ends it. */
static void req_fail(int fd, int streaming, const char *msg) {
    if (!streaming) { send_error(fd, 400, msg, "invalid_request_error"); return; }
    sbuf b = {0};
    sb_puts(&b, "data: {\"error\":{\"message\":");
    sb_json_cstr(&b, msg);
    sb_puts(&b, ",\"type\":\"invalid_request_error\"}}\n\ndata: [DONE]\n\n");
    send_all(fd, b.p, b.n);
    sb_free(&b);
}

/* Starts a chat stream: headers and the role chunk. */
static int stream_open(int fd, server *sv, const char *id, long created) {
    char hdr[512], cors[320] = "";
    if (sv->cors_origin) snprintf(cors, sizeof cors, "Access-Control-Allow-Origin: %s\r\nVary: Origin\r\n", sv->cors_origin);
    snprintf(hdr, sizeof hdr, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n%sConnection: close\r\n\r\n", cors);
    if (send_all(fd, hdr, strlen(hdr))) return -1;
    sbuf b = {0};
    sb_printf(&b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", id, created);
    sb_json_cstr(&b, sv->name);
    sb_puts(&b, ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"logprobs\":null,\"finish_reason\":null}]}\n\n");
    const int rc = send_all(fd, b.p, b.n);
    sb_free(&b);
    return rc;
}

/* One stream event "data: {...}" with this reply's id, the given fields after "choices":[]. */
static void stream_event(int fd, server *sv, const char *id, long created, const char *fields) {
    sbuf b = {0};
    sb_printf(&b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", id, created);
    sb_json_cstr(&b, sv->name);
    sb_printf(&b, ",\"choices\":[],%s}\n\n", fields);
    send_all(fd, b.p, b.n);
    sb_free(&b);
}

/* History pre-read: once a reply is sent and nobody is waiting, prefill what the conversation's next
 * request will begin with (this prompt, minus its generation prompt, plus the reply as an assistant
 * turn and the next "<|im_start|>"), and snapshot the state there. A follow-up then reads only its
 * own new message. It changes no output: the next request still matches token by token, or misses. */
static int prefix_prepare(server *sv, const int32_t *ids, int n, int use_cache, int mtp_follow, double *t_prefill, double *t_load, int *hit,
                          const req_images *im);
static void history_preread(server *sv, const char *prompt_text, const char *reply) {
    if (strstr(prompt_text, "<|image_pad|>")) return; /* its images are not at hand here */
    pthread_mutex_lock(&sv->mu);
    if (sv->queued) { pthread_mutex_unlock(&sv->mu); return; }
    const unsigned long ticket = sv->next_ticket++;
    sv->queued++;
    while (sv->serving != ticket) pthread_cond_wait(&sv->cv, &sv->mu);
    pthread_mutex_unlock(&sv->mu);
    const char *gen = NULL, *p = prompt_text;
    while ((p = strstr(p, "<|im_start|>assistant\n"))) gen = p++;
    if (gen) {
        char *body = trim_dup(reply);
        sbuf t = {0};
        sb_putn(&t, prompt_text, (size_t)(gen - prompt_text));
        sb_printf(&t, "<|im_start|>assistant\n%s<|im_end|>\n<|im_start|>user\n", body);
        free(body);
        int32_t *ids = malloc(sizeof(int32_t) * (t.n + 16));
        const int n = ids ? whittle_engine_tokenize(sv->m, t.p, 0, ids, (int)t.n + 16) : -1;
        double tp = 0, tl = 0;
        int hit = 0;
        if (n > 0 && n + 64 < sv->ctx) {
            const int at = prefix_prepare(sv, ids, n, 1, 1, &tp, &tl, &hit, NULL);
            fprintf(stderr, "[tg_server] history pre-read: %d tokens ready (%d read in %.0f ms)\n", at, at - hit, tp * 1e3);
        }
        free(ids);
        sb_free(&t);
    }
    pthread_mutex_lock(&sv->mu);
    sv->serving++;
    sv->queued--;
    pthread_cond_broadcast(&sv->cv);
    pthread_mutex_unlock(&sv->mu);
}

static int gen_call_acc(whittle_gen_stats *acc, const whittle_gen_stats *stp, int rc);

/* One whittle_generate call over `feed` (appended to what the session holds), into acc. */
static int gen_call(gen_req *g, const int32_t *feed, int n, const whittle_sampler *smp, int max_new, whittle_gen_stats *acc) {
    server *sv = g->sv;
    g->call_p0 = whittle_session_pos(sv->s);
    g->call_feed = n;
    g->call_n = 0;
    whittle_gen_stats st;
    const int k = smp->temperature <= 0 ? sv->mtp_greedy : sv->mtp_sampled;
    if (max_new < 1) max_new = 1;
    /* Prompt lookup searches what the session holds too: g->seq is that, token for token. The first call's
     * context is the cached prefix (the prompt's head); a later call's (the answer after thinking, the turn
     * after a tool result) is the whole prompt, every earlier call's feed and every token they emitted, cut
     * to the session's position (gen_feed rolls the last emitted token back and feeds it again). */
    whittle_lookup lk = sv->lookup;
    if (lk.min_match > 0 && g->prompt_ids) {
        if (!g->seq && g->prompt_from >= 0) seq_push(g, g->prompt_ids, g->prompt_from);
        const int pos = whittle_session_pos(sv->s);
        if (g->seq && pos <= g->seq_n) g->seq_n = pos;
        lk.context = g->seq;
        lk.n_context = g->seq ? g->seq_n : 0;
    }
    /* whittle_generate_lookup copies the context before it emits anything, so seq can grow (and move)
     * during the call: the feed goes in now, on_token appends what the call emits after it. */
    if (lk.min_match > 0 && g->seq) seq_push(g, feed, n);
    const int rc = whittle_generate_lookup(sv->s, feed, n, smp, k, &lk, max_new, on_token, g, &st);
    return gen_call_acc(acc, &st, rc);
}

/* Add one call's stats into the request's. */
static int gen_call_acc(whittle_gen_stats *acc, const whittle_gen_stats *stp, int rc) {
    const whittle_gen_stats st = *stp;
    if (!acc->n_generated && st.n_generated) acc->t_first_token_s = acc->t_prefill_s + acc->t_decode_s + st.t_first_token_s;
    acc->n_prompt += st.n_prompt;
    acc->n_generated += st.n_generated;
    acc->n_drafted += st.n_drafted;
    acc->n_accepted += st.n_accepted;
    acc->n_lookup_steps += st.n_lookup_steps;
    acc->n_lookup_drafted += st.n_lookup_drafted;
    acc->n_lookup_accepted += st.n_lookup_accepted;
    acc->n_steps += st.n_steps;
    acc->t_prefill_s += st.t_prefill_s;
    acc->t_decode_s += st.t_decode_s;
    return rc;
}

/* The next call's feed: the last call's final token, which the trunk may or may not have taken (MTP
 * keeps an accepted draft), then `text` tokenized. Rolls the trunk back one token if it took it, so
 * the feed is never empty. Returns the count or -1. */
static int gen_feed(gen_req *g, const char *text, int32_t last, int32_t **out) {
    server *sv = g->sv;
    if (!g->call_n) return -1;
    const int expected = g->call_p0 + g->call_feed + g->call_n, pos = whittle_session_pos(sv->s);
    if (pos == expected) { if (whittle_session_set_pos(sv->s, expected - 1)) return -1; }
    else if (pos != expected - 1) return -1;
    const size_t tl = text ? strlen(text) : 0;
    int32_t *ids = malloc(sizeof(int32_t) * (tl + 2));
    ids[0] = last >= 0 ? last : g->call_last;
    const int n = tl ? whittle_engine_tokenize(sv->m, text, 0, ids + 1, (int)tl + 1) : 0;
    if (n < 0) { free(ids); return -1; }
    *out = ids;
    return n + 1;
}

typedef struct {
    whittle_sampler think, answer;
    int budget;        /* thinking tokens; -1 no limit */
    const char *early_stop;
} gen_plan;

/* One assistant turn on the session: thinking (its own sampler, budget and loop stop), then the
 * answer (its own sampler, and the presence penalty's seen-set starting over). */
static int gen_turn(gen_req *g, int32_t *feed, int nfeed, const gen_plan *pl, int max_tokens, whittle_gen_stats *acc) {
    int rc;
    g->n_think = g->thinking ? -1 : 0;
    g->force_close = g->tool_in_think = 0;
    g->n_restart = 0;
    g->line_start = g->text.n;
    memset(g->line_hash, 0, sizeof g->line_hash);
    memset(g->line_count, 0, sizeof g->line_count);
    g->n_lines = 0;
    g->think_from = g->n_gen;
    g->rep_n = g->rep_seen = 0;
    memset(g->rep_key, 0, sizeof g->rep_key);
    if (g->thinking) {
        /* max_tokens caps the whole reply, so thinking closes in time to leave the answer room: at
         * the budget, or max_tokens less a reserve (a quarter, up to 256), whichever comes first */
        const int reserve = max_tokens / 4 < 256 ? max_tokens / 4 : 256, room = max_tokens - reserve > 1 ? max_tokens - reserve : 1;
        g->phase = 0;
        g->budget = pl->budget > 0 && pl->budget < room ? pl->budget : room;
        /* on_token closes thinking at the budget; the call itself may run to `room` so a tool call
         * begun inside thinking can finish */
        rc = gen_call(g, feed, nfeed, &pl->think, room, acc);
        if (!g->think_close)
            g->think_close = g->tool_in_think ? "tool" : g->force_close == 1 ? "budget" : g->force_close == 2 ? "loop" : g->n_think >= 0 ? "natural" : "length";
        if (rc || g->client_gone || g->finished_eos || g->stopped_by_stop) return rc;
        if (g->n_think < 0 && !g->force_close) return 0; /* out of tokens while thinking */
        const char *inject = NULL;
        if (g->force_close) { /* close the thinking in Qwen's words; the answer follows */
            inject = pl->early_stop;
            sb_puts(&g->text, inject);
            g->n_think = g->n_gen - g->think_from;
            stream_flush(g, 0);
            fprintf(stderr, "[tg_server] thinking closed at %d tokens (%s)\n", g->n_think, g->force_close == 1 ? "budget" : "loop");
        }
        int32_t *f2 = NULL;
        const int n2 = gen_feed(g, inject, -1, &f2);
        if (n2 < 0) return -1;
        g->phase = 1;
        g->answer_from = g->text.n;
        g->line_start = g->text.n;
        g->n_lines = g->in_fence = 0;
        memset(g->line_hash, 0, sizeof g->line_hash);
        memset(g->line_count, 0, sizeof g->line_count);
        const int left = max_tokens - (g->n_gen - g->think_from);
        rc = gen_call(g, f2, n2, &pl->answer, left, acc);
        free(f2);
        return rc;
    }
    g->phase = 1;
    g->answer_from = g->text.n;
    return gen_call(g, feed, nfeed, &pl->answer, max_tokens, acc);
}

/* This round's reasoning and content: text split at </think> (or at a <tool_call> made inside
 * thinking). Pointers into g->text; reasoning is NUL-terminated in place. */
static void split_round(gen_req *g, char **reasoning, char **content) {
    char *text = g->text.p ? g->text.p : (sb_puts(&g->text, ""), g->text.p);
    *reasoning = NULL;
    *content = text;
    if (!(g->chat && g->thinking && g->sv->reasoning_separate)) return;
    char *end = strstr(text, "</think>"), *tc = strstr(text, "<tool_call>");
    if (tc && (!end || tc < end)) { /* thinking that went straight into a call */
        *content = tc;
        *reasoning = strndup(text, (size_t)(tc - text));
    } else if (end) {
        *reasoning = strndup(text, (size_t)(end - text));
        *content = end + 8;
        while (**content == '\n' || **content == ' ') (*content)++;
    } else {
        *reasoning = strdup(text); /* still thinking when it stopped */
        *content = text + strlen(text);
    }
    size_t rl = strlen(*reasoning);
    while (rl && isspace((unsigned char)(*reasoning)[rl - 1])) (*reasoning)[--rl] = 0;
}

/* Bring the session to the longest cached prefix of ids[0, n) and prefill the rest up to the last
 * <|im_start|> (the generation prompt's), saving the state there and at the end of the system block
 * on the way. Returns where the caller's feed starts (the remaining tokens, at least one), or -1. */
/* The prompt's tokens [from, to) into the session: text runs as tokens, each image (a run of negative
 * keys, which must start at its first token) encoded now and evaluated as embeddings. 0 on success. */
static int eval_span(server *sv, const int32_t *ids, int from, int to, const req_images *im, float *lg) {
    for (int i = from; i < to;) {
        int j = i;
        if (ids[i] >= 0) {
            while (j < to && ids[j] >= 0) j++;
            if (whittle_session_eval(sv->s, ids + i, j - i, lg)) return 1;
            i = j;
            continue;
        }
        const req_image *r = NULL;
        for (int k = 0; im && k < im->n && !r; k++)
            if (im->v[k].key0 == ids[i]) r = &im->v[k];
        if (!r || i + r->gh * r->gw > to) return 1;
        const size_t ne = (size_t)r->gh * r->gw * whittle_vision_out_dim(g_vision);
        float *e = malloc(ne * sizeof(float));
        char err[256];
        const double t0 = tg_now();
        int rc = !e || whittle_vision_encode(g_vision, &r->p, e, err, sizeof err);
        if (rc) fprintf(stderr, "[tg_server] vision: %s\n", e ? err : "out of memory");
        const double t1 = tg_now();
        if (!rc) rc = whittle_session_eval_image(sv->s, e, r->gh, r->gw, lg);
        fprintf(stderr, "[tg_server] image %dx%d -> %d tokens: encoded in %.0f ms, read in %.0f ms\n", r->p.width, r->p.height,
                r->gh * r->gw, (t1 - t0) * 1e3, (tg_now() - t1) * 1e3);
        free(e);
        if (rc) return 1;
        i += r->gh * r->gw;
    }
    return 0;
}

static int prefix_prepare(server *sv, const int32_t *ids, int n, int use_cache, int mtp_follow, double *t_prefill, double *t_load, int *hit,
                          const req_images *im) {
    whittle_session *ss = sv->s;
    if (!use_cache || !sv->pc_bytes) {
        whittle_session_reset(ss);
        sv->pc_n = 0;
        sv->pc_snap[0].pos = sv->pc_snap[1].pos = 0;
        /* images go in here, through the last turn's start: the generation feeds tokens only */
        int last = -1, cut = 0;
        for (int i = 0; i < n; i++) if (ids[i] < 0) last = i;
        if (last < 0) return 0;
        for (int i = last; i < n; i++) if (ids[i] == sv->im_start) cut = i + 1;
        if (!cut || cut >= n) return -1;
        float *lg = malloc((size_t)sv->n_vocab * sizeof(float));
        const double t0 = tg_now();
        const int rc = !lg || eval_span(sv, ids, 0, cut, im, lg);
        free(lg);
        *t_prefill = tg_now() - t0;
        if (rc) { whittle_session_reset(ss); return -1; }
        return cut;
    }
    int common = 0;
    while (common < n && common < sv->pc_n && ids[common] == sv->pc_ids[common]) common++;
    int best = -1;
    for (int k = 0; k < 2; k++) {
        if (sv->pc_snap[k].pos > common) sv->pc_snap[k].pos = 0; /* another conversation's: stale */
        if (sv->pc_snap[k].pos > 0 && sv->pc_snap[k].pos < n && (best < 0 || sv->pc_snap[k].pos > sv->pc_snap[best].pos)) best = k;
    }
    int start = 0;
    const double tl = tg_now();
    if (best >= 0 && !whittle_session_state_load(ss, sv->pc_snap[best].state, sv->pc_snap[best].pos)) start = sv->pc_snap[best].pos;
    else whittle_session_reset(ss);
    *t_load = tg_now() - tl;
    *hit = start;
    /* the cut points: just after the system block's closing turn's next <|im_start|>, and just
     * after the last <|im_start|> (both shared with the conversation's next request) */
    int cut[2] = {0, 0};
    for (int i = 1; i < n; i++)
        if (ids[i] == sv->im_start) { if (!cut[0] && ids[0] == sv->im_start) cut[0] = i + 1; cut[1] = i + 1; }
    if (cut[1] >= n) cut[1] = 0;
    if (cut[0] >= cut[1]) cut[0] = 0;
    const double t0 = tg_now();
    float *lg = NULL;
    for (int k = 0; k < 2; k++) {
        if (cut[k] <= start) continue;
        if (!lg) lg = malloc((size_t)sv->n_vocab * sizeof(float));
        if (mtp_follow) whittle_session_mtp_follow(ss, 1);
        whittle_session_set_prompt_rollback(ss, 0);
        const int rc = eval_span(sv, ids, start, cut[k], im, lg);
        whittle_session_set_prompt_rollback(ss, -1);
        whittle_session_mtp_follow(ss, 0);
        if (rc) { free(lg); whittle_session_reset(ss); sv->pc_n = 0; sv->pc_snap[0].pos = sv->pc_snap[1].pos = 0; return -1; }
        whittle_session_state_save(ss, sv->pc_snap[k].state);
        sv->pc_snap[k].pos = cut[k];
        start = cut[k];
    }
    free(lg);
    *t_prefill = tg_now() - t0;
    if (start > sv->pc_cap) { sv->pc_cap = start + 1024; sv->pc_ids = realloc(sv->pc_ids, (size_t)sv->pc_cap * sizeof(int32_t)); }
    memcpy(sv->pc_ids, ids, (size_t)start * sizeof(int32_t));
    sv->pc_n = start;
    return start;
}

/* Each <|image_pad|> of ids (the rendered images', in order) becomes its image's gh·gw tokens, keyed
 * -(1 + (hash & 0x3fffffff) + j) for its j-th: what the prefix cache compares and eval_span reads.
 * Returns the new count (*out malloc'd), or -1 with err set. */
static int expand_images(const int32_t *ids, int n, req_images *im, int32_t **out, char *err, size_t errn) {
    const int32_t pad = whittle_vision_text_cfg(g_vision)->image_token_id;
    int found = 0;
    for (int i = 0; i < n; i++) found += ids[i] == pad;
    if (found != im->n) {
        snprintf(err, errn, "the prompt holds %d image tokens for %d images", found, im->n);
        *out = NULL;
        return -1;
    }
    int32_t *x = malloc(sizeof(int32_t) * ((size_t)n + (size_t)imgs_extra(im)));
    int o = 0, k = 0;
    for (int i = 0; i < n; i++) {
        if (ids[i] != pad) { x[o++] = ids[i]; continue; }
        req_image *r = &im->v[k++];
        r->key0 = -(int32_t)(1 + (r->hash & 0x3fffffffu));
        for (int j = 0; j < r->gh * r->gw; j++) x[o++] = r->key0 - j;
    }
    *out = x;
    return o;
}

/* handle_generate's work; imgs holds the prompt's images (handle_generate frees them) */
static void handle_generate_imgs(int fd, server *sv, const tg_json *req, int chat, req_images *imgs);

static void handle_generate(int fd, server *sv, const tg_json *req, int chat) {
    req_images *imgs = calloc(1, sizeof *imgs);
    if (!imgs) { send_error(fd, 500, "out of memory", "server_error"); return; }
    handle_generate_imgs(fd, sv, req, chat, imgs);
    imgs_clear(imgs);
    free(imgs);
}

static void handle_generate_imgs(int fd, server *sv, const tg_json *req, int chat, req_images *imgs) {
    char err[512] = {0};
    sbuf prompt = {0};
    double d;
    /* thinking: thinking_budget, else reasoning_effort, else enable_thinking, else the default */
    const tg_json *kw = tg_json_get(req, "chat_template_kwargs");
    const tg_json *efforts = opt(sv, req, "efforts"); /* a request may set its own budgets */
    int budget = -1, thinking = sv->default_thinking;
    const char *effort = jstr(req, "reasoning_effort");
    if (kw && jhas_num(kw, "enable_thinking", &d)) thinking = d != 0;
    if (!effort && thinking && sv->default_thinking) {
        effort = opt_str(sv, NULL, "reasoning_effort");
        /* a client that asks for thinking (enable_thinking: true) gets it, not auto's choice */
        if (effort && !strcmp(effort, "auto") && kw && jhas_num(kw, "enable_thinking", &d) && d != 0) effort = "low";
    }
    /* "auto": the request's kind picks the effort (auto_efforts maps kinds to efforts, from the eval) */
    const char *auto_kind = NULL, *auto_effort = NULL;
    if (effort && !strcmp(effort, "auto")) {
        auto_kind = chat ? request_kind(tg_json_get(req, "messages")) : "default";
        const tg_json *map = opt(sv, req, "auto_efforts");
        const char *pick = jstr(map, auto_kind);
        if (!pick) pick = jstr(map, "default");
        effort = auto_effort = pick ? pick : "low";
    }
    if (effort) {
        /* OpenAI's "xhigh" is this server's "max" (no limit) unless the efforts map names it */
        if (!strcmp(effort, "xhigh") && !tg_json_get(efforts, "xhigh")) effort = "max";
        const tg_json *e = tg_json_get(efforts, effort);
        if (!e && (!strcmp(effort, "none") || !strcmp(effort, "minimal"))) budget = 0;
        else if (!e || e->type != TG_JS_NUM) { send_error(fd, 400, "unknown reasoning_effort", "invalid_request_error"); return; }
        else budget = (int)e->num;
        thinking = budget != 0;
    }
    /* thinking_budget_tokens is the same budget under the name other runtimes use for it; a request
     * giving both with different values is refused rather than one of them silently winning */
    double d2;
    const int has_tb = jhas_num(req, "thinking_budget", &d), has_tbt = jhas_num(req, "thinking_budget_tokens", &d2);
    if (has_tb && has_tbt && d != d2) {
        send_error(fd, 400, "thinking_budget and thinking_budget_tokens disagree", "invalid_request_error");
        return;
    }
    if (has_tbt) d = d2;
    if (has_tb || has_tbt) { budget = (int)d; thinking = budget != 0; }
    /* reported in timings: the effort that set the budget ("thinking_budget" when one was given) */
    const char *eff_name = has_tb || has_tbt ? "thinking_budget" : effort ? effort : thinking ? "on" : "off";
    if (tg_json_get(req, "thinking_budget_tokens") && !has_tbt) {
        send_error(fd, 400, "thinking_budget_tokens must be a number", "invalid_request_error");
        return;
    }
    /* built-in tools: run by the server's own loop; the client's tools pass through as before */
    const tg_json *bt = opt(sv, req, "builtin_tools");
    sbuf tools_json = {0};
    int n_builtin = 0;
    sb_puts(&tools_json, "[");
    for (int i = 0; bt && bt->type == TG_JS_ARR && i < bt->n; i++) {
        const int ix = bt->kids[i]->type == TG_JS_STR ? tt_index(bt->kids[i]->str) : -1;
        if (ix < 0) { send_error(fd, 400, "unknown builtin tool", "invalid_request_error"); sb_free(&tools_json); return; }
        sb_puts(&tools_json, n_builtin++ ? "," : "");
        sb_puts(&tools_json, TT_TOOLS[ix][1]);
    }
    const tg_json *client_tools = tg_json_get(req, "tools");
    for (int i = 0; client_tools && client_tools->type == TG_JS_ARR && i < client_tools->n; i++) {
        sb_puts(&tools_json, n_builtin || i ? "," : "");
        sb_json_value(&tools_json, client_tools->kids[i]);
    }
    sb_puts(&tools_json, "]");
    tg_json *tools = tg_json_parse(tools_json.p);
    sb_free(&tools_json);
    /* a streamed chat with pre-tools opens its stream before running them, so the client sees them */
    const tg_json *st0 = tg_json_get(req, "stream");
    const int want_stream = chat && st0 && st0->num != 0;
    int opened = 0;
    char rid[48];
    const long rcreated = (long)time(NULL);
    snprintf(rid, sizeof rid, "%s-%lx%04x", chat ? "chatcmpl" : "cmpl", (unsigned long)rcreated, rand() & 0xffff);
    sbuf trace = {0};   /* every built-in call, for the non-streamed reply and the stream */
    int src_offset = 0; /* sources numbered so far in this reply */
    double tool_ms = 0;
    int pre_calls = 0, trimmed = 0;
    tg_json *msgs_pre = NULL; /* the request's messages plus the pre-tools' call and result turns */
    sbuf client_prompt = {0}; /* with pre-tools: the prompt of the client's messages alone */
    if (chat && n_builtin && opt_num(sv, req, "auto_tools", 1) != 0) {
        const tg_json *msgs = tg_json_get(req, "messages");
        const tg_json *last = msgs && msgs->type == TG_JS_ARR && msgs->n ? msgs->kids[msgs->n - 1] : NULL;
        const char *role = last ? jstr(last, "role") : NULL, *text = last ? jstr(last, "content") : NULL;
        int has[TT_N_TOOLS] = {0};
        for (int i = 0; bt && bt->type == TG_JS_ARR && i < bt->n; i++)
            if (bt->kids[i]->type == TG_JS_STR && tt_index(bt->kids[i]->str) >= 0) has[tt_index(bt->kids[i]->str)] = 1;
        char found[2048];
        sbuf add = {0};
        static const char *pre_name[3] = {"fetch_url", "calculator", "wikipedia"}, *pre_arg[3] = {"url", "expression", "query"};
        for (int k = 0; role && !strcmp(role, "user") && text && k < 3; k++) {
            const char *name = pre_name[k];
            int fact_q = 0;
            int hit = k == 0 ? find_url(text, found, sizeof found) : k == 1 ? find_arith(text, found, sizeof found)
                                                                              : !pre_calls && find_lookup(text, found, sizeof found);
            if (k == 2 && !hit && !pre_calls && search_nudge(text) && has[tt_index("web_search")]) { /* "use internet": search the question before it */
                for (int m = msgs->n - 2; m >= 0 && !hit; m--) {
                    const char *pr = jstr(msgs->kids[m], "role"), *pc = jstr(msgs->kids[m], "content");
                    if (!pr || strcmp(pr, "user") || !pc || strlen(pc) >= 300) continue;
                    snprintf(found, sizeof found, "%s", pc);
                    size_t fl = strlen(found);
                    while (fl && strchr("?.! \n", found[fl - 1])) found[--fl] = 0;
                    hit = fact_q = fl > 2;
                    name = "web_search";
                }
            }
            if (k == 2 && !hit && !pre_calls && fact_question(msgs) && strlen(text) < sizeof found) {
                /* a factual question with tools on: look it up first, so the answer rests on a source */
                snprintf(found, sizeof found, "%s", text);
                size_t fl = strlen(found);
                while (fl && strchr("?.! \n", found[fl - 1])) found[--fl] = 0;
                hit = fl > 2;
                fact_q = hit;
                /* a question, not a title: web search finds its answer where Wikipedia's title search cannot */
                if (hit && has[tt_index("web_search")]) name = "web_search";
            }
            if (!hit || (!has[tt_index(name)] && !fact_q)) continue;
            if (!has[tt_index(name)]) continue;
            sbuf args = {0}, result = {0};
            sb_printf(&args, "{\"%s\":", pre_arg[k]);
            sb_json_cstr(&args, found);
            sb_puts(&args, "}");
            if (want_stream && !opened) opened = stream_open(fd, sv, rid, rcreated) == 0;
            if (opened) {
                sbuf f = {0};
                sb_puts(&f, "\"tool_status\":{\"name\":");
                sb_json_cstr(&f, name);
                sb_puts(&f, ",\"arguments\":");
                sb_json_cstr(&f, args.p);
                sb_puts(&f, ",\"state\":\"running\"}");
                stream_event(fd, sv, rid, rcreated, f.p);
                sb_free(&f);
            }
            const double tt = tg_now();
            tt_run(name, args.p, opt_str(sv, req, "search_provider"), 5, (int)opt_num(sv, req, "fetch_chars", 6000), &result);
            if (!strcmp(name, "wikipedia") && has[tt_index("web_search")] && !wiki_relevant(result.p ? result.p : "", found)) {
                /* no article on the subject: the web, which knows companies, people and recent things */
                fprintf(stderr, "[tg_server] pre-tool wikipedia had no article on \"%s\": web_search instead\n", found);
                name = "web_search";
                result.n = 0;
                if (opened) {
                    sbuf f = {0};
                    sb_puts(&f, "\"tool_status\":{\"name\":\"web_search\",\"arguments\":");
                    sb_json_cstr(&f, args.p);
                    sb_puts(&f, ",\"state\":\"running\"}");
                    stream_event(fd, sv, rid, rcreated, f.p);
                    sb_free(&f);
                }
                tt_run(name, args.p, opt_str(sv, req, "search_provider"), 5, (int)opt_num(sv, req, "fetch_chars", 6000), &result);
            }
            const double ms = (tg_now() - tt) * 1e3;
            tool_ms += ms;
            renumber_sources(&result, &src_offset);
            fprintf(stderr, "[tg_server] pre-tool %s %s -> %zu bytes in %.0f ms\n", name, args.p, result.n, ms);
            sb_puts(&add, ",{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"type\":\"function\",\"function\":{\"name\":");
            sb_json_cstr(&add, name);
            sb_puts(&add, ",\"arguments\":");
            sb_puts(&add, args.p);
            sb_puts(&add, "}}]},{\"role\":\"tool\",\"content\":");
            sb_json_cstr(&add, result.p ? result.p : "");
            sb_puts(&add, "}");
            if (trace.n) sb_puts(&trace, ",");
            const size_t trace_mark = trace.n;
            sb_puts(&trace, "{\"name\":");
            sb_json_cstr(&trace, name);
            sb_puts(&trace, ",\"arguments\":");
            sb_json_cstr(&trace, args.p);
            sb_puts(&trace, ",\"result\":");
            sb_json_str(&trace, result.p ? result.p : "", result.n > 4000 ? 4000 : result.n);
            sb_printf(&trace, ",\"ms\":%.0f,\"auto\":true}", ms);
            if (opened) { /* this call's trace, now */
                const char *item = trace.p + trace_mark;
                sbuf f = {0};
                sb_printf(&f, "\"tool_trace\":[%s]", item);
                stream_event(fd, sv, rid, rcreated, f.p);
                sb_free(&f);
            }
            pre_calls++;
            sb_free(&args);
            sb_free(&result);
        }
        if (pre_calls) {
            sbuf all = {0};
            sb_json_value(&all, msgs);
            all.n--; /* reopen the array */
            sb_puts(&all, add.p);
            sb_puts(&all, "]");
            msgs_pre = tg_json_parse(all.p);
            sb_free(&all);
        }
        sb_free(&add);
    }
    if (chat) {
        /* the server's system prompt when the request brings none ("system_prompt": "" for none),
         * then the tools' instructions */
        const tg_json *msgs = msgs_pre ? msgs_pre : tg_json_get(req, "messages");
        const char *r0 = msgs && msgs->type == TG_JS_ARR && msgs->n ? jstr(msgs->kids[0], "role") : NULL;
        const char *dsys = r0 && !strcmp(r0, "system") ? NULL : opt_str(sv, req, "system_prompt");
        const int any_tools = n_builtin || (client_tools && client_tools->type == TG_JS_ARR && client_tools->n);
        const char *tsys = opt_str(sv, req, any_tools ? (n_builtin ? "tools_system" : "") : "no_tools_system");
        sbuf extra = {0};
        if (dsys && *dsys) sb_puts(&extra, dsys);
        if (tsys && *tsys) { if (extra.n) sb_puts(&extra, "\n\n"); sb_puts(&extra, tsys); }
        int bad = render_chat(msgs, tools, 1, thinking, extra.p, &prompt, err, sizeof err, imgs);
        /* the client's own turns, without the pre-tools': what its next request starts with */
        if (msgs_pre && !bad) render_chat(tg_json_get(req, "messages"), tools, 1, thinking, extra.p, &client_prompt, err, sizeof err, NULL);
        /* a conversation longer than the context loses its oldest turns (never the system message or
         * the last one), so it keeps working rather than failing */
        const int want = (int)opt_num(sv, req, "max_tokens", 4096), room = want < 2048 ? want : 2048;
        const int first = r0 && !strcmp(r0, "system") ? 1 : 0;
        while (!bad && msgs && msgs->type == TG_JS_ARR && count_tokens(sv, &prompt) + imgs_extra(imgs) + room + 8 >= sv->ctx) {
            int keep_from = first + trimmed + 1;
            while (keep_from < msgs->n - 1 && strcmp(jstr(msgs->kids[keep_from], "role") ? jstr(msgs->kids[keep_from], "role") : "", "user")) keep_from++;
            if (keep_from >= msgs->n) break; /* only the last message is left: the prompt is too long anyway */
            trimmed = keep_from - first;
            sbuf j = {0};
            sb_puts(&j, "[");
            if (first) { sb_json_value(&j, msgs->kids[0]); sb_puts(&j, ","); }
            for (int i = keep_from; i < msgs->n; i++) { sb_json_value(&j, msgs->kids[i]); if (i + 1 < msgs->n) sb_puts(&j, ","); }
            sb_puts(&j, "]");
            tg_json *tm = tg_json_parse(j.p);
            sb_free(&j);
            prompt.n = 0;
            bad = !tm || render_chat(tm, tools, 1, thinking, extra.p, &prompt, err, sizeof err, imgs);
            tg_json_free(tm);
        }
        if (trimmed) fprintf(stderr, "[tg_server] context: dropped the oldest %d message(s) to fit\n", trimmed);
        sb_free(&extra);
        if (bad) {
            req_fail(fd, opened, err);
            sb_free(&prompt);
            tg_json_free(tools);
            tg_json_free(msgs_pre);
            sb_free(&client_prompt);
            sb_free(&trace);
            return;
        }
    } else {
        const tg_json *p = tg_json_get(req, "prompt");
        if (p && p->type == TG_JS_ARR && p->n == 1) p = p->kids[0];
        if (!p || p->type != TG_JS_STR) {
            send_error(fd, 400, "prompt must be a string", "invalid_request_error");
            tg_json_free(tools);
            return;
        }
        sb_puts(&prompt, p->str);
        thinking = 0; /* raw completions: no phases */
    }
    tg_json_free(tools);
    tg_json_free(msgs_pre);
    /* samplers: the card's, then the defaults' phase (a chat reply without thinking: non_thinking, the
     * request's own or the default), then the request's top level, then its phase */
    gen_plan pl;
    whittle_sampler base;
    whittle_sampler_card(&base);
    if (jhas_num(req, "seed", &d)) base.seed = (uint64_t)d;
    else base.seed = (uint64_t)time(NULL) ^ (uint64_t)(uintptr_t)&base;
    if (jhas_num(req, "ignore_eos", &d)) base.ignore_eos = d != 0;
    pl.think = pl.answer = base;
    sampler_apply(&pl.think, tg_json_get(sv->defaults, "thinking"));
    sampler_apply(&pl.answer, tg_json_get(sv->defaults, chat ? "answer" : "thinking"));
    if (chat && !thinking) sampler_apply(&pl.answer, opt(sv, req, "non_thinking"));
    sampler_apply(&pl.think, req);
    sampler_apply(&pl.answer, req);
    sampler_apply(&pl.think, tg_json_get(req, "thinking"));
    sampler_apply(&pl.answer, tg_json_get(req, "answer"));
    pl.budget = budget;
    /* with tools on, closing the thinking must leave the model free to call one */
    pl.early_stop = opt_str(sv, req, n_builtin ? "early_stop_text_tools" : "early_stop_text");
    if (!pl.early_stop) pl.early_stop = "\n</think>\n\n";
    int max_tokens = (int)opt_num(sv, req, "max_tokens", 4096);
    if (jhas_num(req, "max_completion_tokens", &d)) max_tokens = (int)d;
    if (jhas_num(req, "n", &d) && d != 1) { req_fail(fd, opened, "only n = 1 is supported"); sb_free(&prompt); sb_free(&client_prompt); sb_free(&trace); return; }
    gen_req g;
    memset(&g, 0, sizeof g);
    g.sv = sv;
    g.fd = fd;
    g.chat = chat;
    g.ignore_eos = base.ignore_eos;
    g.loop_restarts = (int)opt_num(sv, req, "loop_restarts", 8);
    g.loop_window = (int)opt_num(sv, req, "loop_window", 512);
    g.loop_line_repeats = (int)opt_num(sv, req, "loop_line_repeats", 3);
    g.rep_win = chat ? (int)opt_num(sv, req, "answer_repeat_window", 64) : 0;
    const tg_json *st = tg_json_get(req, "stream");
    g.stream = st && st->num != 0;
    const tg_json *so = tg_json_get(req, "stream_options");
    g.include_usage = so && jhas_num(so, "include_usage", &d) && d != 0;
    g.thinking = chat && thinking;
    g.in_reasoning = g.thinking;
    g.cite_filter = chat && n_builtin;
    g.cite_max = src_offset;
    g.created = (long)time(NULL);
    snprintf(g.id, sizeof g.id, "%s", rid);
    g.created = rcreated;
    const tg_json *stop = tg_json_get(req, "stop");
    char *stop_list[8];
    int ns = 0;
    if (stop && stop->type == TG_JS_STR) stop_list[ns++] = stop->str;
    else if (stop && stop->type == TG_JS_ARR)
        for (int i = 0; i < stop->n && ns < 8; i++)
            if (stop->kids[i]->type == TG_JS_STR) stop_list[ns++] = stop->kids[i]->str;
    g.stops = stop_list;
    g.n_stops = ns;

    /* tokenize */
    char *prompt_text = !chat ? NULL : client_prompt.p ? client_prompt.p : prompt.p ? strdup(prompt.p) : NULL; /* for the history pre-read after the reply */
    int32_t *ids = malloc(sizeof(int32_t) * (size_t)(prompt.n + 16));
    int n = tokenize(sv, &prompt, ids, (int)prompt.n + 16, err, sizeof err);
    sb_free(&prompt);
    if (n > 0 && imgs->n) { /* each image's <|image_pad|> becomes its tokens */
        int32_t *x = NULL;
        n = expand_images(ids, n, imgs, &x, err, sizeof err);
        free(ids);
        ids = x;
    }
    if (n <= 0) { req_fail(fd, opened, n == 0 ? "empty prompt" : err); free(ids); free(prompt_text); sb_free(&trace); return; }
    if (n + 8 >= sv->ctx) { req_fail(fd, opened, "prompt is longer than the context"); free(ids); free(prompt_text); sb_free(&trace); return; }
    if (max_tokens > sv->ctx - n - 8) max_tokens = sv->ctx - n - 8;
    if (max_tokens < 1) max_tokens = 1;
    g.max_tokens = max_tokens;
    /* the penalties spare punctuation and the prompt's own tokens */
    uint32_t *exempt = NULL;
    if (opt_num(sv, req, "penalty_protect", 1) != 0) {
        const size_t words = (size_t)sv->n_vocab / 32 + 1;
        exempt = malloc(words * 4);
        memcpy(exempt, sv->exempt_base, words * 4);
        for (int i = 0; i < n; i++)
            if (ids[i] >= 0 && ids[i] < sv->n_vocab) exempt[ids[i] >> 5] |= 1u << (ids[i] & 31);
        pl.think.penalty_exempt = pl.answer.penalty_exempt = exempt;
    }

    /* wait our turn */
    pthread_mutex_lock(&sv->mu);
    const unsigned long ticket = sv->next_ticket++;
    sv->queued++;
    while (sv->serving != ticket) pthread_cond_wait(&sv->cv, &sv->mu);
    pthread_mutex_unlock(&sv->mu);

    if (g.stream && !opened) { /* (a stream with pre-tools is open already) */
        if (chat) {
            if (stream_open(fd, sv, g.id, g.created)) g.client_gone = 1;
        } else {
            char hdr[512], cors[320] = "";
            if (sv->cors_origin) snprintf(cors, sizeof cors, "Access-Control-Allow-Origin: %s\r\nVary: Origin\r\n", sv->cors_origin);
            snprintf(hdr, sizeof hdr, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n%sConnection: close\r\n\r\n", cors);
            if (send_all(fd, hdr, strlen(hdr))) g.client_gone = 1;
        }
    }
    whittle_gen_stats stats;
    memset(&stats, 0, sizeof stats);
    const double t0 = tg_now();
    double t_pre = 0, t_load = 0;
    int pc_hit = 0;
    const int reuse = chat && opt_num(sv, req, "prefix_cache", 1) != 0;
    const int from = prefix_prepare(sv, ids, n, reuse, opt_num(sv, req, "prefix_mtp", 1) != 0, &t_pre, &t_load, &pc_hit, imgs);
    stats.t_prefill_s = t_pre + t_load;
    const int max_rounds = (int)opt_num(sv, req, "tool_rounds", 4);
    const char *provider = opt_str(sv, req, "search_provider");
    const int n_results = (int)opt_num(sv, req, "search_results", 5), fetch_cap = (int)opt_num(sv, req, "fetch_chars", 6000);
    tt_search_cap = (int)opt_num(sv, NULL, "search_daily_max", 150); /* the server's settings, not a request's */
    tt_cache_s = (int)opt_num(sv, NULL, "tool_cache_s", 1800);
    char last_call[512] = "";
    sbuf py_code = {0}, py_out = {0}; /* the last python call: its code and what it printed */
    int32_t *feed = ids + (from > 0 ? from : 0);
    g.prompt_ids = ids, g.prompt_n = n, g.prompt_from = from > 0 ? from : 0;
    int img_late = 0; /* an image the prefix did not take (one after the last turn's start): fail below */
    for (int i = from > 0 ? from : 0; i < n; i++) img_late |= ids[i] < 0;
    int nfeed = n - (from > 0 ? from : 0);
    int rc = from < 0 || img_late ? -1 : 0, rounds = 0;
    int32_t im_end = -1;
    {
        int32_t t1[4];
        if (whittle_engine_tokenize(sv->m, "<|im_end|>", 0, t1, 4) == 1) im_end = t1[0];
    }
    for (;;) {
        /* max_tokens caps the whole reply across rounds, and the context bounds every round */
        int turn_max = max_tokens - g.n_gen;
        const int ctx_left = sv->ctx - whittle_session_pos(sv->s) - nfeed - 72; /* room for the early-stop text */
        if (ctx_left < turn_max) turn_max = ctx_left;
        if (turn_max < 1) { if (feed < ids || feed >= ids + n) free(feed); break; }
        if (rc) break;
        rc = g.client_gone ? 0 : gen_turn(&g, feed, nfeed, &pl, turn_max, &stats);
        if (feed < ids || feed >= ids + n) free(feed);
        feed = NULL;
        g.n_think_total += g.n_think < 0 ? g.n_gen - g.think_from : g.n_think;
        if (rc || g.client_gone || !n_builtin || !g.finished_eos) break;
        /* the round ended its turn: if it called built-in tools, run them and continue the turn */
        char *reasoning, *content;
        split_round(&g, &reasoning, &content);
        sbuf calls = {0};
        char *cc = strdup(content);
        const int nc = parse_tool_calls(cc, &calls, g.id + 9);
        tg_json *arr = nc ? tg_json_parse(calls.p) : NULL;
        int all_builtin = arr && arr->n > 0;
        for (int i = 0; all_builtin && i < arr->n; i++) {
            const char *name = jstr(tg_json_get(arr->kids[i], "function"), "name");
            int mine = 0;
            for (int j = 0; bt && j < bt->n; j++) mine |= name && bt->kids[j]->type == TG_JS_STR && !strcmp(name, bt->kids[j]->str);
            all_builtin &= mine;
        }
        /* a call after a finished answer is not a request for facts: Qwen's format puts any prose
         * before a call, never after, and a small model sometimes appends one out of habit */
        const size_t pre = strlen(cc);
        if (pre > 300 || strstr(cc, "```")) all_builtin = 0;
        free(cc);
        sb_free(&calls);
        if (!all_builtin) { free(reasoning); tg_json_free(arr); break; } /* an answer, or the client's own tool */
        g.pre_prose |= pre > 0;
        if (g.stream) { /* the next round's thinking and answer start on fresh paragraphs */
            stream_delta(&g, "reasoning_content", "\n\n", 2);
            if (pre) stream_delta(&g, "content", "\n\n", 2);
        }
        /* run them; the responses go back as the template's tool turn */
        { /* the same call again: the model is not using the result; stop the loop and answer */
            const tg_json *fn0 = tg_json_get(arr->kids[0], "function");
            char key0[512];
            snprintf(key0, sizeof key0, "%s %s", jstr(fn0, "name") ? jstr(fn0, "name") : "", jstr(fn0, "arguments") ? jstr(fn0, "arguments") : "");
            if (!strcmp(key0, last_call)) {
                fprintf(stderr, "[tg_server] the same tool call again: ending the tool loop\n");
                free(reasoning);
                tg_json_free(arr);
                break;
            }
        }
        sbuf cont = {0}, chunk = {0};
        sb_puts(&cont, "\n<|im_start|>user");
        rounds++;
        int repeated = 0;
        for (int i = 0; i < arr->n; i++) {
            const tg_json *fn = tg_json_get(arr->kids[i], "function");
            const char *name = jstr(fn, "name"), *args = jstr(fn, "arguments");
            char key[512];
            snprintf(key, sizeof key, "%s %s", name, args ? args : "");
            repeated |= !strcmp(key, last_call);
            snprintf(last_call, sizeof last_call, "%s", key);
            sbuf result = {0};
            if (g.stream) { /* the client can show the call while it runs */
                sbuf ev = {0};
                sb_printf(&ev, "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", g.id, g.created);
                sb_json_cstr(&ev, sv->name);
                sb_puts(&ev, ",\"choices\":[],\"tool_status\":{\"name\":");
                sb_json_cstr(&ev, name ? name : "");
                sb_puts(&ev, ",\"arguments\":");
                sb_json_cstr(&ev, args ? args : "{}");
                sb_puts(&ev, ",\"state\":\"running\"}}");
                sse_send(&g, ev.p);
                sb_free(&ev);
            }
            const double tt = tg_now();
            if (rounds > max_rounds || repeated) sb_puts(&result, "Tool limit reached: answer now from what you already have.");
            else tt_run(name, args, provider, n_results, fetch_cap, &result);
            if (name && !strcmp(name, "python")) { /* keep what ran; and tell the model what its answer needs */
                tg_json *pa = tg_json_parse(args ? args : "{}");
                py_code.n = py_out.n = 0;
                sb_puts(&py_code, pa && jstr(pa, "code") ? jstr(pa, "code") : "");
                sb_putn(&py_out, result.p ? result.p : "", result.n > 2000 ? 2000 : result.n);
                tg_json_free(pa);
                sb_printf(&result, "\n\n%s", opt_str(sv, req, "python_followup"));
            }
            renumber_sources(&result, &src_offset);
            g.cite_max = src_offset;
            const double ms = (tg_now() - tt) * 1e3;
            tool_ms += ms;
            fprintf(stderr, "[tg_server] tool %s %s -> %zu bytes in %.0f ms\n", name, args ? args : "", result.n, ms);
            sb_printf(&cont, "\n<tool_response>\n%s\n</tool_response>", result.p ? result.p : "");
            /* the trace: name, arguments, result (capped), time */
            chunk.n = 0;
            sb_puts(&chunk, "{\"name\":");
            sb_json_cstr(&chunk, name ? name : "");
            sb_puts(&chunk, ",\"arguments\":");
            sb_json_cstr(&chunk, args ? args : "{}");
            sb_puts(&chunk, ",\"result\":");
            sb_json_str(&chunk, result.p ? result.p : "", result.n > 4000 ? 4000 : result.n);
            sb_printf(&chunk, ",\"ms\":%.0f}", ms);
            if (trace.n) sb_puts(&trace, ",");
            sb_puts(&trace, chunk.p);
            if (g.stream) {
                sbuf ev = {0};
                sb_printf(&ev, "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", g.id, g.created);
                sb_json_cstr(&ev, sv->name);
                sb_printf(&ev, ",\"choices\":[],\"tool_trace\":[%s]}", chunk.p);
                sse_send(&g, ev.p);
                sb_free(&ev);
            }
            sb_free(&result);
        }
        sb_free(&chunk);
        tg_json_free(arr);
        sb_printf(&cont, "<|im_end|>\n<|im_start|>assistant\n%s", g.thinking ? "<think>\n" : "<think>\n\n</think>\n\n");
        /* can the turn continue? if not, stop here with this round's text as the reply */
        int32_t *nf = NULL;
        const int nn = rounds > max_rounds + 1 ? -1 : gen_feed(&g, cont.p, im_end, &nf);
        sb_free(&cont);
        if (nn < 0 || whittle_session_pos(sv->s) + nn + 72 >= sv->ctx || g.n_gen >= max_tokens) {
            free(nf);
            free(reasoning);
            break;
        }
        /* the next round starts a fresh text; this round's reasoning is kept for the reply */
        if (reasoning && *reasoning) { if (g.reasoning_done.n) sb_puts(&g.reasoning_done, "\n\n"); sb_puts(&g.reasoning_done, reasoning); }
        free(reasoning);
        g.text.n = 0;
        if (g.text.p) g.text.p[0] = 0;
        g.sent = 0;
        g.in_reasoning = g.thinking;
        g.holding_tool = 0;
        g.content_started = 0;
        g.finished_eos = 0;
        feed = nf;
        nfeed = nn;
    }
    const double dt = tg_now() - t0;
    free(ids);
    free(exempt);

    pthread_mutex_lock(&sv->mu);
    sv->serving++;
    sv->queued--;
    pthread_cond_broadcast(&sv->cv);
    pthread_mutex_unlock(&sv->mu);

    fprintf(stderr, "[tg_server] prefix cache: %d of %d prompt tokens reused (state load %.1f ms, prefix prefill %.0f ms)\n", pc_hit, n,
            t_load * 1e3, t_pre * 1e3);
    fprintf(stderr, "[tg_server] %s %d prompt + %d generated tokens (%d thinking%s) in %.2fs (%.1f tok/s decode, ttft %.3fs, %d drafted / %d accepted, of them lookup %d / %d in %d steps)%s\n",
            chat ? "chat" : "completion", n, stats.n_generated, g.n_think_total, rounds ? ", tools" : "", dt,
            stats.t_decode_s > 0 ? stats.n_generated / stats.t_decode_s : 0.0, stats.t_first_token_s,
            stats.n_drafted + stats.n_lookup_drafted, stats.n_accepted + stats.n_lookup_accepted, stats.n_lookup_drafted,
            stats.n_lookup_accepted, stats.n_lookup_steps, g.client_gone ? " [client gone]" : "");
    pthread_mutex_lock(&sv->mu);
    {
        __typeof__(sv->st) *t = &sv->st;
        t->requests++;
        t->errors += rc != 0;
        t->prompt_tokens += n;
        t->completion_tokens += stats.n_generated;
        t->reasoning_tokens += g.n_think_total;
        t->prefix_tokens += pc_hit;
        t->tool_calls += rounds + pre_calls;
        t->decode_s += stats.t_decode_s;
        t->ttft_s += stats.t_first_token_s;
        const char *cl = g.think_close ? g.think_close : "off";
        t->close_natural += !strcmp(cl, "natural");
        t->close_budget += !strcmp(cl, "budget");
        t->close_loop += !strcmp(cl, "loop");
        t->close_tool += !strcmp(cl, "tool");
        t->close_length += !strcmp(cl, "length");
        t->answer_loops += g.answer_looped;
        const int k = t->n_last++ % 20;
        t->last[k].t = (long)time(NULL);
        t->last[k].prompt = n;
        t->last[k].gen = stats.n_generated;
        t->last[k].think = g.n_think_total;
        t->last[k].hit = pc_hit;
        t->last[k].tools = rounds;
        t->last[k].ttft = stats.t_first_token_s;
        t->last[k].tps = stats.t_decode_s > 0 ? stats.n_generated / stats.t_decode_s : 0;
        snprintf(t->last[k].close, sizeof t->last[k].close, "%s", cl);
    }
    pthread_mutex_unlock(&sv->mu);
    if (rc) {
        if (!g.stream) send_error(fd, 500, "generation failed", "server_error");
        sb_free(&g.text);
        sb_free(&g.reasoning_done);
        sb_free(&trace);
        sb_free(&py_code);
        sb_free(&py_out);
        free(g.tok_end);
        free(g.seq);
        free(prompt_text);
        return;
    }
    /* what the debug view shows: prefix reuse, how thinking ended, tool time, guards */
    char dbg[768];
    int dn = snprintf(dbg, sizeof dbg, ",\"prefix_hit\":%d,\"prefix_load_ms\":%.1f,\"think_close\":\"%s\",\"tool_ms\":%.0f,\"tool_rounds\":%d,"
                              "\"answer_looped\":%d,\"pre_tools\":%d,\"trimmed_messages\":%d,\"auto_kind\":\"%s\",\"auto_effort\":\"%s\",\"stray_think\":%d", pc_hit, t_load * 1e3, g.think_close ? g.think_close : "off",
             tool_ms, rounds, g.answer_looped, pre_calls, trimmed, auto_kind ? auto_kind : "",
             auto_effort ? auto_effort : "", g.stray_think);
    /* what the request ran with: the effort that set the budget, the budget, and each phase's sampler */
    dn += snprintf(dbg + dn, sizeof dbg - (size_t)dn, ",\"effort\":\"%s\",\"thinking_budget\":%d", chat ? eff_name : "off", thinking ? pl.budget : 0);
    const whittle_sampler *ph[2] = {&pl.think, &pl.answer};
    for (int k = thinking ? 0 : 1; k < 2; k++) /* without thinking, only the answer's */
        dn += snprintf(dbg + dn, sizeof dbg - (size_t)dn,
                       ",\"sampler_%s\":{\"temperature\":%g,\"top_p\":%g,\"top_k\":%d,\"min_p\":%g,\"presence_penalty\":%g,\"repetition_penalty\":%g}",
                       k ? "answer" : "thinking", ph[k]->temperature, ph[k]->top_p, ph[k]->top_k, ph[k]->min_p, ph[k]->presence_penalty,
                       ph[k]->repetition_penalty);
    const int completion_tokens = stats.n_generated;
    const int reasoning_tokens = g.n_think_total;
    const char *finish = (g.finished_eos || g.stopped_by_stop || g.answer_looped || g.stray_think) ? "stop" : "length";

    /* split reasoning / content / tool calls */
    char *text = g.text.p ? g.text.p : (sb_puts(&g.text, ""), g.text.p);
    char *reasoning = NULL, *content = text;
    split_round(&g, &reasoning, &content);
    if (reasoning && g.reasoning_done.n) { /* earlier rounds first */
        sb_puts(&g.reasoning_done, "\n\n");
        sb_puts(&g.reasoning_done, reasoning);
        free(reasoning);
        reasoning = strdup(g.reasoning_done.p);
    }
    sbuf calls = {0};
    char *content_copy = strdup(content);
    int n_calls = chat ? parse_tool_calls(content_copy, &calls, g.id + 9) : 0;
    sbuf recovered = {0};
    if (n_calls && n_builtin && !client_tools) {
        /* a call it could not make (a tool not offered, or past the rounds): not the client's to run.
         * A small model sometimes "calls" an imagined python tool with its whole answer as the
         * argument: keep any code it wrote, as code */
        tg_json *cj = tg_json_parse(calls.p);
        for (int i = 0; cj && i < cj->n; i++) {
            tg_json *a = tg_json_parse(jstr(tg_json_get(cj->kids[i], "function"), "arguments") ? jstr(tg_json_get(cj->kids[i], "function"), "arguments") : "{}");
            for (int k = 0; a && a->type == TG_JS_OBJ && k < a->n; k++) {
                const char *v = a->kids[k]->type == TG_JS_STR ? a->kids[k]->str : NULL;
                if (v && (strchr(v, '\n') || strstr(v, "def ") || strstr(v, "class ")))
                    sb_printf(&recovered, "\n\n```python\n%s\n```", v);
            }
            tg_json_free(a);
        }
        tg_json_free(cj);
        n_calls = 0;
        calls.n = 0;
    }
    /* an answer a repeat guard stopped ends where its last complete sentence (or line) ends */
    if (g.answer_looped) {
        size_t cl = strlen(content_copy);
        while (cl && !strchr(".!?\n", content_copy[cl - 1])) cl--;
        if (cl > 40) content_copy[cl] = 0;
    }
    /* sources the model was given but did not cite: say which were consulted (true by construction) */
    char consulted[96] = "";
    /* the model ran code but its answer shows none (it put the program only in the call): show the code
     * it ran and what it printed, both the model's own */
    sbuf synth = {0};
    if (recovered.n && !strstr(content_copy, "```")) sb_puts(&synth, recovered.p);
    sb_free(&recovered);
    if (chat && py_code.n && !strstr(content_copy, "```") && !synth.n) {
        size_t on = py_out.n;
        while (on && (py_out.p[on - 1] == '\n' || py_out.p[on - 1] == ' ')) on--;
        sb_printf(&synth, "\n\n```python\n%s\n```\n\nOutput:\n\n```\n%.*s\n```", py_code.p, (int)on, py_out.p ? py_out.p : "");
    }
    if (chat && n_builtin && src_offset > 0 && !n_calls_hint(content_copy)) {
        int cites = 0, cf = 0, ci = 0, ct = 0;
        for (const char *p = content_copy; *p; p++) {
            if (code_step(&cf, &ci, &ct, *p) || *p != '[') continue;
            int k = 0;
            const char *q = p + 1;
            while (isdigit((unsigned char)*q) && q - p < 3) k = k * 10 + (*q++ - '0');
            cites += q > p + 1 && *q == ']' && k >= 1 && k <= src_offset;
        }
        if (!cites && *content_copy) {
            sbuf c = {0};
            sb_puts(&c, "\n\n*Sources consulted:* ");
            for (int k = 1; k <= src_offset && k <= 3; k++) sb_printf(&c, "%s[%d]", k > 1 ? ", " : "", k);
            snprintf(consulted, sizeof consulted, "%s", c.p);
            sb_free(&c);
        }
    }
    if (chat && n_builtin) { /* a [n] that names no returned source is invented: drop it */
        char *w = content_copy;
        int cf = 0, ci = 0, ct = 0;
        for (const char *p = content_copy; *p;) {
            if (code_step(&cf, &ci, &ct, *p)) { *w++ = *p++; continue; }
            int k = 0;
            const char *q = p + 1;
            while (p[0] == '[' && isdigit((unsigned char)*q) && q - p < 3) k = k * 10 + (*q++ - '0');
            if (p[0] == '[' && q > p + 1 && *q == ']' && q[1] != '(' && (k < 1 || k > src_offset)) {
                while (w > content_copy && w[-1] == ' ') w--;
                p = q + 1;
                continue;
            }
            *w++ = *p++;
        }
        *w = 0;
    }
    if (n_calls) finish = "tool_calls";

    if (g.stream) {
        stream_flush(&g, 1);
        sbuf b = {0};
        if (g.answer_looped || g.stray_think || g.pre_prose) { /* what streamed is not the answer (it ran past a cut, or holds
                                                                * text written before a tool result): the page replaces it */
            sbuf f = {0}, fin = {0};
            sb_puts(&fin, content_copy);
            sb_puts(&f, "\"content_final\":");
            sb_json_str(&f, fin.p ? fin.p : "", fin.n);
            stream_event(g.fd, sv, g.id, g.created, f.p);
            sb_free(&f);
            sb_free(&fin);
        }
        if (synth.n) stream_delta(&g, "content", synth.p, synth.n);
        if (consulted[0]) stream_delta(&g, "content", consulted, strlen(consulted));
        if (chat && n_builtin) { /* the sources this reply may cite: [1, src_offset] (none: 0) */
            sb_printf(&b, "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"choices\":[],\"citations\":{\"max\":%d}}",
                      g.id, g.created, src_offset);
            sse_send(&g, b.p);
            b.n = 0;
        }
        if (chat) {
            if (n_calls) {
                sb_printf(&b, "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", g.id, g.created);
                sb_json_cstr(&b, sv->name);
                sb_puts(&b, ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":");
                /* streamed tool calls carry an index each */
                tg_json *arr = tg_json_parse(calls.p);
                sb_puts(&b, "[");
                for (int i = 0; arr && i < arr->n; i++) {
                    if (i) sb_puts(&b, ",");
                    sb_printf(&b, "{\"index\":%d,", i);
                    sbuf one = {0};
                    sb_json_value(&one, arr->kids[i]);
                    sb_puts(&b, one.p + 1);
                    sb_free(&one);
                }
                sb_puts(&b, "]},\"logprobs\":null,\"finish_reason\":null}]}");
                tg_json_free(arr);
                sse_send(&g, b.p);
                b.n = 0;
            }
            sb_printf(&b, "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", g.id, g.created);
            sb_json_cstr(&b, sv->name);
            sb_printf(&b, ",\"choices\":[{\"index\":0,\"delta\":{},\"logprobs\":null,\"finish_reason\":\"%s\"}]}", finish);
        } else {
            sb_printf(&b, "{\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%ld,\"model\":", g.id, g.created);
            sb_json_cstr(&b, sv->name);
            sb_printf(&b, ",\"choices\":[{\"index\":0,\"text\":\"\",\"logprobs\":null,\"finish_reason\":\"%s\"}]}", finish);
        }
        sse_send(&g, b.p);
        if (g.include_usage) {
            b.n = 0;
            sb_printf(&b, "{\"id\":\"%s\",\"object\":\"%s\",\"created\":%ld,\"model\":", g.id,
                      chat ? "chat.completion.chunk" : "text_completion", g.created);
            sb_json_cstr(&b, sv->name);
            sb_printf(&b, ",\"choices\":[],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
                          "\"completion_tokens_details\":{\"reasoning_tokens\":%d}},"
                          "\"timings\":{\"prompt_n\":%d,\"prompt_ms\":%.3f,\"predicted_n\":%d,\"predicted_ms\":%.3f,"
                          "\"draft_n\":%d,\"draft_n_accepted\":%d,"
                          "\"draft_n_lookup\":%d,\"draft_n_lookup_accepted\":%d,\"lookup_steps\":%d,\"ttft_ms\":%.3f%s}}",
                      n, completion_tokens, n + completion_tokens, reasoning_tokens, n, stats.t_prefill_s * 1e3, completion_tokens,
                      stats.t_decode_s * 1e3, stats.n_drafted + stats.n_lookup_drafted, stats.n_accepted + stats.n_lookup_accepted,
                      stats.n_lookup_drafted, stats.n_lookup_accepted, stats.n_lookup_steps, stats.t_first_token_s * 1e3, dbg);
            sse_send(&g, b.p);
        }
        sse_send(&g, "[DONE]");
        sb_free(&b);
    } else {
        sbuf b = {0};
        if (chat) {
            sb_printf(&b, "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":", g.id, g.created);
            sb_json_cstr(&b, sv->name);
            sb_puts(&b, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
            if (n_calls && !*content_copy) sb_puts(&b, "null");
            else {
                sbuf cc2 = {0};
                sb_puts(&cc2, content_copy);
                if (synth.p) sb_puts(&cc2, synth.p);
                sb_puts(&cc2, consulted);
                sb_json_cstr(&b, cc2.p);
                sb_free(&cc2);
            }
            if (reasoning) { sb_puts(&b, ",\"reasoning_content\":"); sb_json_cstr(&b, reasoning); }
            if (n_calls) { sb_puts(&b, ",\"tool_calls\":"); sb_puts(&b, calls.p); }
            if (trace.n) { sb_puts(&b, ",\"tool_trace\":["); sb_puts(&b, trace.p); sb_puts(&b, "]"); } /* the built-in calls run */
            sb_printf(&b, "},\"logprobs\":null,\"finish_reason\":\"%s\"}]", finish);
        } else {
            sb_printf(&b, "{\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%ld,\"model\":", g.id, g.created);
            sb_json_cstr(&b, sv->name);
            sb_puts(&b, ",\"choices\":[{\"index\":0,\"text\":");
            sb_json_cstr(&b, text);
            sb_printf(&b, ",\"logprobs\":null,\"finish_reason\":\"%s\"}]", finish);
        }
        sb_printf(&b, ",\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
                      "\"completion_tokens_details\":{\"reasoning_tokens\":%d}}", n, completion_tokens, n + completion_tokens,
                  reasoning_tokens);
        /* llama.cpp's server timings, under its names, so one harness reads both servers: draft_n and
         * draft_n_accepted count every draft (MTP's and prompt lookup's, as llama.cpp's count its n-gram
         * drafts); draft_n_lookup, draft_n_lookup_accepted and lookup_steps are lookup's share. */
        sb_printf(&b, ",\"timings\":{\"prompt_n\":%d,\"prompt_ms\":%.3f,\"predicted_n\":%d,\"predicted_ms\":%.3f,"
                      "\"predicted_per_second\":%.3f,\"draft_n\":%d,\"draft_n_accepted\":%d,"
                          "\"draft_n_lookup\":%d,\"draft_n_lookup_accepted\":%d,\"lookup_steps\":%d,\"ttft_ms\":%.3f%s}}",
                  n, stats.t_prefill_s * 1e3, completion_tokens, stats.t_decode_s * 1e3,
                  stats.t_decode_s > 0 ? (completion_tokens - 1) / stats.t_decode_s : 0.0, stats.n_drafted + stats.n_lookup_drafted,
                  stats.n_accepted + stats.n_lookup_accepted, stats.n_lookup_drafted, stats.n_lookup_accepted, stats.n_lookup_steps,
                  stats.t_first_token_s * 1e3, dbg);
        send_json(fd, 200, b.p);
        sb_free(&b);
    }
    /* the conversation's next request, read ahead while the user reads this reply */
    if (prompt_text && reuse && !trimmed && !n_calls && !g.client_gone && opt_num(sv, req, "history_preread", 1) != 0) {
        sbuf fin = {0};
        sb_puts(&fin, content_copy);
        if (synth.p) sb_puts(&fin, synth.p);
        sb_puts(&fin, consulted);
        history_preread(sv, prompt_text, fin.p ? fin.p : "");
        sb_free(&fin);
    }
    free(prompt_text);
    free(content_copy);
    free(reasoning);
    sb_free(&calls);
    sb_free(&g.text);
    sb_free(&g.reasoning_done);
    sb_free(&trace);
    sb_free(&synth);
    sb_free(&py_code);
    sb_free(&py_out);
    free(g.tok_end);
    free(g.seq);
}

/* ------------------------------------------------------------ http ----- */

/* The value of header `name` (case-insensitive) in the request head [0, head_len), trimmed, into
 * out. 0 if present. */
static int header_value(const char *req, size_t head_len, const char *name, char *out, size_t cap) {
    const size_t nl = strlen(name);
    const char *p = req;
    const char *end = req + head_len;
    while (p < end) {
        const char *eol = strstr(p, "\r\n");
        if (!eol || eol > end) eol = end;
        if ((size_t)(eol - p) > nl && !strncasecmp(p, name, nl) && p[nl] == ':') {
            const char *v = p + nl + 1;
            while (v < eol && (*v == ' ' || *v == '\t')) v++;
            const char *ve = eol;
            while (ve > v && (ve[-1] == ' ' || ve[-1] == '\t')) ve--;
            size_t n = (size_t)(ve - v);
            if (n >= cap) n = cap - 1;
            memcpy(out, v, n);
            out[n] = 0;
            return 0;
        }
        p = eol + 2;
    }
    return -1;
}

/* Is the request's Content-Type's media type exactly application/json? */
static int is_json_request(const char *req, size_t head_len) {
    char ct[256];
    if (header_value(req, head_len, "content-type", ct, sizeof ct)) return 0;
    char *semi = strchr(ct, ';');
    if (semi) *semi = 0;
    size_t n = strlen(ct);
    while (n && (ct[n - 1] == ' ' || ct[n - 1] == '\t')) ct[--n] = 0;
    return !strcasecmp(ct, "application/json");
}

/* The host part of an origin (scheme://host[:port][/...]), lowercased, into out. */
static void origin_host(const char *origin, char *out, size_t cap) {
    const char *h = strstr(origin, "://");
    h = h ? h + 3 : origin;
    size_t n = 0;
    if (*h == '[') { /* IPv6 literal: keep the brackets */
        while (h[n] && h[n] != ']' && n + 2 < cap) { out[n] = h[n]; n++; }
        if (h[n] == ']') { out[n] = ']'; n++; }
    } else {
        while (h[n] && h[n] != ':' && h[n] != '/' && n + 1 < cap) { out[n] = (char)tolower((unsigned char)h[n]); n++; }
    }
    out[n] = 0;
}

typedef struct {
    int fd;
} conn;

static void *conn_main(void *arg) {
    conn *c = arg;
    const int fd = c->fd;
    free(c);
    sbuf req = {0};
    char buf[16384];
    size_t header_end = 0, content_len = 0;
    for (;;) {
        ssize_t r = recv(fd, buf, sizeof buf, 0);
        if (r <= 0) goto done;
        sb_putn(&req, buf, (size_t)r);
        if (!header_end) {
            char *he = strstr(req.p, "\r\n\r\n");
            if (he) {
                header_end = (size_t)(he - req.p) + 4;
                const char *cl = strcasestr(req.p, "\r\ncontent-length:");
                if (cl && cl < he) content_len = (size_t)strtoul(cl + 17, NULL, 10);
            }
            if (req.n > (1u << 20) && !header_end) goto done;
        }
        if (header_end && req.n >= header_end + content_len) break;
        if (content_len > (64u << 20)) goto done;
    }
    {
        char method[16] = {0}, path[512] = {0};
        sscanf(req.p, "%15s %511s", method, path);
        char *q = strchr(path, '?');
        if (q) *q = 0;
        server *sv = &g_srv;
        /* DNS rebinding guard: Host must name this server exactly: localhost, a loopback literal, the
         * bound address, the CORS origin's host, or an --allow-host name. Off-loopback binds also
         * require --api-key (main), so a rebound page cannot use the API without the token. */
        {
            char hv[256] = "", hostv[256] = "";
            header_value(req.p, header_end, "host", hv, sizeof hv);
            size_t i = 0;
            if (hv[0] == '[') { while (hv[i] && hv[i] != ']' && i + 2 < sizeof hostv) { hostv[i] = hv[i]; i++; } if (hv[i] == ']') { hostv[i] = ']'; i++; } }
            else while (hv[i] && hv[i] != ':' && i + 1 < sizeof hostv) { hostv[i] = (char)tolower((unsigned char)hv[i]); i++; }
            hostv[i] = 0;
            int ok = !strcmp(hostv, "localhost") || !strcmp(hostv, "127.0.0.1") || !strcmp(hostv, "[::1]") ||
                     (sv->host && !strcasecmp(hostv, sv->host)) || (sv->cors_host[0] && !strcmp(hostv, sv->cors_host));
            for (int a2 = 0; a2 < sv->n_allow && !ok; a2++) ok = !strcasecmp(hostv, sv->allow_hosts[a2]);
            if (!ok && sv->api_key && strcmp(sv->host, "127.0.0.1")) ok = 1; /* token-protected, off-loopback */
            if (!ok) { send_error(fd, 403, "unexpected Host header", "invalid_request_error"); goto done; }
        }
        if (!strcmp(method, "OPTIONS")) {
            if (!sv->cors_origin) { send_error(fd, 403, "cross-origin requests are not enabled (--cors-origin)", "invalid_request_error"); goto done; }
            char r[640];
            snprintf(r, sizeof r, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: %s\r\nVary: Origin\r\n"
                     "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\n"
                     "Connection: close\r\n\r\n", sv->cors_origin);
            send_all(fd, r, strlen(r));
            goto done;
        }
        if (sv->api_key) {
            char auth[512];
            int ok = 0;
            if (!header_value(req.p, header_end, "authorization", auth, sizeof auth)) {
                const char *v = auth;
                if (!strncasecmp(v, "Bearer ", 7)) v += 7;
                ok = !strcmp(v, sv->api_key); /* exact token */
            }
            if (!ok) { send_error(fd, 401, "invalid API key", "authentication_error"); goto done; }
        }
        if ((!strcmp(path, "/") || !strcmp(path, "/index.html")) && !strcmp(method, "GET")) {
            /* the bundled chat UI: same-origin, so it needs no CORS */
            char hdr[384];
            const int hn = snprintf(hdr, sizeof hdr,
                                    "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: %u\r\n"
                                    "Cache-Control: no-cache\r\nX-Content-Type-Options: nosniff\r\n"
                                    "Content-Security-Policy: default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data: blob:\r\n"
                                    "Connection: close\r\n\r\n", tg_ui_src_len);
            if (!send_all(fd, hdr, (size_t)hn)) send_all(fd, (const char *)tg_ui_src, tg_ui_src_len);
        } else if (!strcmp(path, "/health") || !strcmp(path, "/v1/health")) {
            char b[128];
            pthread_mutex_lock(&sv->mu);
            snprintf(b, sizeof b, "{\"status\":\"ok\",\"queued\":%d}", sv->queued);
            pthread_mutex_unlock(&sv->mu);
            send_json(fd, 200, b);
        } else if (!strcmp(path, "/v1/models") || !strcmp(path, "/models")) {
            sbuf b = {0};
            sb_puts(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
            sb_json_cstr(&b, sv->name);
            sb_printf(&b, ",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"literal-labs\",\"max_model_len\":%d,\"vision\":%s}]}",
                      (long)time(NULL), sv->ctx, g_vision ? "true" : "false");
            send_json(fd, 200, b.p);
            sb_free(&b);
        } else if (!strcmp(path, "/v1/stats") && !strcmp(method, "GET")) {
            sbuf b = {0};
            pthread_mutex_lock(&sv->mu);
            const __typeof__(sv->st) *t = &sv->st;
            sb_printf(&b, "{\"model\":");
            sb_json_cstr(&b, sv->name);
            sb_printf(&b, ",\"uptime_s\":%.0f,\"queued\":%d,\"requests\":%ld,\"errors\":%ld,\"prompt_tokens\":%ld,\"completion_tokens\":%ld,"
                          "\"reasoning_tokens\":%ld,\"prefix_reused_tokens\":%ld,\"tool_rounds\":%ld,\"decode_tok_s\":%.1f,\"mean_ttft_s\":%.3f,"
                          "\"think_close\":{\"natural\":%ld,\"budget\":%ld,\"loop\":%ld,\"tool\":%ld,\"length\":%ld},\"answer_loops\":%ld,"
                          "\"web_searches\":{\"total\":%ld,\"keyed_today\":%d,\"daily_cap\":%d},\"tool_cache_hits\":%ld,\"recent\":[",
                      tg_now() - t->started, sv->queued, t->requests, t->errors, t->prompt_tokens, t->completion_tokens, t->reasoning_tokens,
                      t->prefix_tokens, t->tool_calls, t->decode_s > 0 ? t->completion_tokens / t->decode_s : 0.0,
                      t->requests ? t->ttft_s / t->requests : 0.0, t->close_natural, t->close_budget, t->close_loop, t->close_tool,
                      t->close_length, t->answer_loops, tt_searches_total, tt_searches_today, tt_search_cap, tt_cache_hits);
            const int m = t->n_last < 20 ? t->n_last : 20;
            for (int i = 0; i < m; i++) {
                const int k = (t->n_last - 1 - i) % 20;
                sb_printf(&b, "%s{\"t\":%ld,\"prompt\":%d,\"generated\":%d,\"thinking\":%d,\"prefix_hit\":%d,\"tool_rounds\":%d,"
                              "\"ttft_s\":%.3f,\"tok_s\":%.1f,\"think_close\":\"%s\"}",
                          i ? "," : "", t->last[k].t, t->last[k].prompt, t->last[k].gen, t->last[k].think, t->last[k].hit, t->last[k].tools,
                          t->last[k].ttft, t->last[k].tps, t->last[k].close);
            }
            pthread_mutex_unlock(&sv->mu);
            sb_puts(&b, "]}");
            send_json(fd, 200, b.p);
            sb_free(&b);
        } else if (!strcmp(path, "/v1/config") && !strcmp(method, "GET")) {
            /* the defaults (every request field), and what this server has: model, context, MTP, tools */
            sbuf b = {0};
            sb_json_value(&b, sv->defaults);
            b.n--; /* reopen the object */
            sb_puts(&b, ",\"model\":");
            sb_json_cstr(&b, sv->name);
            sb_printf(&b, ",\"ctx\":%d,\"vision\":%s,\"vision_encoder\":\"%s\",\"mtp\":{\"greedy\":%d,\"sampled\":%d},\"tools_available\":{\"wikipedia\":true,"
                          "\"fetch_url\":true,\"calculator\":true,\"python\":%s,\"web_search\":{\"tavily\":\"%s\",\"brave\":%s,\"exa\":%s,\"searxng\":%s}}}",
                      sv->ctx, g_vision ? "true" : "false", g_vision ? whittle_vision_backend(g_vision) : "", sv->mtp_greedy, sv->mtp_sampled, access("/usr/bin/sandbox-exec", X_OK) == 0 ? "true" : "\"macOS sandbox-exec not found\"",
                      g_keys.tavily[0] ? "key" : "keyless", g_keys.brave[0] ? "true" : "false",
                      g_keys.exa[0] ? "true" : "false", g_keys.searxng[0] ? "true" : "false");
            send_json(fd, 200, b.p);
            sb_free(&b);
        } else if (!strcmp(path, "/v1/render")) {
            /* The chat template applied to a chat body (with add_generation_prompt), and its tokens. */
            if (strcmp(method, "POST")) { send_error(fd, 405, "use POST", "invalid_request_error"); goto done; }
            if (!is_json_request(req.p, header_end)) { send_error(fd, 415, "Content-Type must be application/json", "invalid_request_error"); goto done; }
            tg_json *body = tg_json_parse(req.p + header_end);
            char err[512] = {0};
            sbuf out = {0};
            double d;
            int thinking = sv->default_thinking, agp = 1;
            const tg_json *kw = body ? tg_json_get(body, "chat_template_kwargs") : NULL;
            if (kw && jhas_num(kw, "enable_thinking", &d)) thinking = d != 0;
            if (body && jhas_num(body, "add_generation_prompt", &d)) agp = d != 0;
            /* the built-in tools named in the body join its own, as /v1/chat/completions renders them */
            sbuf tj = {0};
            int nb = 0;
            const tg_json *bt = body ? opt(sv, body, "builtin_tools") : NULL, *ct = body ? tg_json_get(body, "tools") : NULL;
            sb_puts(&tj, "[");
            for (int i = 0; bt && bt->type == TG_JS_ARR && i < bt->n; i++) {
                const int ix = bt->kids[i]->type == TG_JS_STR ? tt_index(bt->kids[i]->str) : -1;
                if (ix >= 0) { sb_puts(&tj, nb++ ? "," : ""); sb_puts(&tj, TT_TOOLS[ix][1]); }
            }
            for (int i = 0; ct && ct->type == TG_JS_ARR && i < ct->n; i++) { sb_puts(&tj, nb || i ? "," : ""); sb_json_value(&tj, ct->kids[i]); }
            sb_puts(&tj, "]");
            tg_json *tools = tg_json_parse(tj.p);
            sb_free(&tj);
            const int bad = !body || render_chat(tg_json_get(body, "messages"), tools, agp, thinking, nb ? opt_str(sv, body, "tools_system") : NULL,
                                                 &out, err, sizeof err, NULL);
            tg_json_free(tools);
            if (bad) {
                send_error(fd, 400, err[0] ? err : "bad body", "invalid_request_error");
            } else {
                int32_t *ids = malloc(sizeof(int32_t) * (out.n + 16));
                const int n = tokenize(sv, &out, ids, (int)out.n + 16, err, sizeof err);
                sbuf b = {0};
                sb_puts(&b, "{\"prompt\":");
                sb_json_str(&b, out.p, out.n);
                sb_puts(&b, ",\"tokens\":[");
                for (int i = 0; i < n; i++) sb_printf(&b, "%s%d", i ? "," : "", ids[i]);
                sb_puts(&b, "]}");
                send_json(fd, 200, b.p);
                sb_free(&b);
                free(ids);
            }
            sb_free(&out);
            tg_json_free(body);
        } else if (!strcmp(path, "/v1/chat/completions") || !strcmp(path, "/v1/completions") ||
                   !strcmp(path, "/chat/completions") || !strcmp(path, "/completions")) {
            if (strcmp(method, "POST")) { send_error(fd, 405, "use POST", "invalid_request_error"); goto done; }
            /* JSON bodies only: a cross-origin page cannot send this without a CORS preflight */
            if (!is_json_request(req.p, header_end)) {
                send_error(fd, 415, "Content-Type must be application/json", "invalid_request_error");
                goto done;
            }
            tg_json *body = tg_json_parse(req.p + header_end);
            if (!body || body->type != TG_JS_OBJ) {
                send_error(fd, 400, "request body is not a JSON object", "invalid_request_error");
            } else {
                handle_generate(fd, sv, body, strstr(path, "chat") != NULL);
            }
            tg_json_free(body);
        } else {
            send_error(fd, 404, "not found", "invalid_request_error");
        }
    }
done:
    sb_free(&req);
    shutdown(fd, SHUT_RDWR);
    close(fd);
    return NULL;
}

/* --image-max-pixels / --image-min-pixels: a whole number above 0, or an error (atoi would read "abc"
 * as 0 and quietly keep the file's bound). The range against the file's bounds is checked later. */
static int parse_pixels(const char *flag, const char *v, int *out) {
    char *end = NULL;
    errno = 0;
    const long n = strtol(v, &end, 10);
    if (errno || end == v || *end || n <= 0 || n > INT_MAX) {
        fprintf(stderr, "%s %s: need a whole number of pixels above 0\n", flag, v);
        return -1;
    }
    *out = (int)n;
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
                "usage: %s <model.whittlebin> [--host 127.0.0.1] [--port 8080] [--ctx 32768] [--cpu]\n"
                "          [--mtp-greedy K] [--mtp-sampled K] [--lookup M] [--lookup-draft K] [--name NAME] [--api-key KEY]\n"
                "          [--reasoning separate|raw] [--default-thinking on|off] [--cors-origin ORIGIN]\n"
                "          [--allow-host NAME] [--vision model-vision.whittlebin] [--vision-precision f32|bf16]\n"
                "          [--image-max-pixels N] [--image-min-pixels N]   (default: the vision file's, 802816 = 784 tokens)\n"
                "          (--mtp-greedy and --mtp-sampled default to the GPU's best draft count: 2 on M4, M5 and A19 class GPUs, else 1)\n"
                "          (a non-loopback --host requires --api-key)\n",
                argv[0]);
        return 2;
    }
    signal(SIGPIPE, SIG_IGN);
    const char *path = argv[1], *host = "127.0.0.1", *name = NULL, *keys_path = NULL, *config_path = NULL, *vision_path = NULL, *vision_prec = NULL;
    int img_max_px = 0, img_min_px = 0; /* --image-max-pixels / --image-min-pixels: 0 keeps the vision file's */
    int port = 8080, ctx = 32768, cpu = 0;
    server *sv = &g_srv;
    /* -1: the device's default (whittle_engine_mtp_default: 2 drafts from Apple9 GPUs on, 1 before) */
    sv->mtp_greedy = -1;
    sv->mtp_sampled = -1;
    sv->reasoning_separate = 1;
    sv->default_thinking = 1;
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--host") && v) { host = v; i++; }
        else if (!strcmp(a, "--port") && v) { port = atoi(v); i++; }
        else if (!strcmp(a, "--ctx") && v) { ctx = atoi(v); i++; }
        else if (!strcmp(a, "--cpu")) cpu = 1;
        else if (!strcmp(a, "--mtp-greedy") && v) { sv->mtp_greedy = atoi(v); i++; }
        else if (!strcmp(a, "--mtp-sampled") && v) { sv->mtp_sampled = atoi(v); i++; }
        else if (!strcmp(a, "--lookup") && v) { sv->lookup.min_match = atoi(v); i++; }
        else if (!strcmp(a, "--lookup-draft") && v) { sv->lookup.max_draft = atoi(v); i++; }
        else if (!strcmp(a, "--name") && v) { name = v; i++; }
        else if (!strcmp(a, "--api-key") && v) { sv->api_key = v; i++; }
        else if (!strcmp(a, "--cors-origin") && v) { sv->cors_origin = v; i++; }
        else if (!strcmp(a, "--allow-host") && v) { if (sv->n_allow < 8) sv->allow_hosts[sv->n_allow++] = v; i++; }
        else if (!strcmp(a, "--reasoning") && v) { sv->reasoning_separate = strcmp(v, "raw") != 0; i++; }
        else if (!strcmp(a, "--default-thinking") && v) { sv->default_thinking = strcmp(v, "off") != 0; i++; }
        else if (!strcmp(a, "--keys") && v) { keys_path = v; i++; }
        else if (!strcmp(a, "--config") && v) { config_path = v; i++; }
        else if (!strcmp(a, "--vision") && v) { vision_path = v; i++; }
        else if (!strcmp(a, "--vision-precision") && v) { vision_prec = v; i++; }
        else if (!strcmp(a, "--image-max-pixels") && v) { if (parse_pixels(a, v, &img_max_px)) return 2; i++; }
        else if (!strcmp(a, "--image-min-pixels") && v) { if (parse_pixels(a, v, &img_min_px)) return 2; i++; }
        else { fprintf(stderr, "unknown argument %s\n", a); return 2; }
    }
    if (strcmp(host, "127.0.0.1") && strcmp(host, "localhost") && !sv->api_key) {
        fprintf(stderr, "binding %s exposes the API beyond this machine: pass --api-key too\n", host);
        return 2;
    }
    if (sv->cors_origin) origin_host(sv->cors_origin, sv->cors_host, sizeof sv->cors_host);
    /* defaults: the built-in ones, each key replaced by --config's where it has one */
    sv->defaults = tg_json_parse(DEFAULTS_JSON);
    if (!sv->defaults) { fprintf(stderr, "internal: DEFAULTS_JSON does not parse\n"); return 1; }
    if (config_path) {
        FILE *cf = fopen(config_path, "rb");
        sbuf cb = {0};
        char tmp[4096];
        size_t r;
        while (cf && (r = fread(tmp, 1, sizeof tmp, cf)) > 0) sb_putn(&cb, tmp, r);
        if (cf) fclose(cf);
        tg_json *c = cb.p ? tg_json_parse(cb.p) : NULL;
        sb_free(&cb);
        if (!c || c->type != TG_JS_OBJ) { fprintf(stderr, "--config %s: not a JSON object\n", config_path); return 2; }
        for (int i = 0; i < c->n; i++) {
            int found = 0;
            for (int j = 0; j < sv->defaults->n; j++)
                if (!strcmp(sv->defaults->keys[j], c->keys[i])) { tg_json_free(sv->defaults->kids[j]); sv->defaults->kids[j] = c->kids[i]; found = 1; }
            if (!found) js_push(sv->defaults, c->keys[i], c->kids[i]);
            c->kids[i] = NULL;
            c->keys[i] = found ? c->keys[i] : NULL;
        }
        tg_json_free(c);
    }
    if (!sv->default_thinking) { /* --default-thinking off: the default effort is "off" */
        for (int j = 0; j < sv->defaults->n; j++)
            if (!strcmp(sv->defaults->keys[j], "reasoning_effort")) { free(sv->defaults->kids[j]->str); sv->defaults->kids[j]->str = strdup("off"); }
    }
    tt_load_keys(keys_path);
    char err[512];
    const double t0 = tg_now();
    whittle_engine_options opts;
    whittle_engine_options_init(&opts);
    opts.backend = !cpu;
    sv->m = whittle_engine_open_ex(path, &opts, err, sizeof err);
    if (sv->m && vision_path) { /* images: the vision tower and the language model's multimodal RoPE */
        if (cpu) { fprintf(stderr, "--vision needs the Metal backend (not --cpu)\n"); return 2; }
        g_vision = whittle_vision_open(vision_path, err, sizeof err);
        const whittle_vision_text *vt = g_vision ? whittle_vision_text_cfg(g_vision) : NULL;
        if (!g_vision || whittle_engine_set_mrope(sv->m, vt->image_token_id, vt->mrope_section, vt->mrope_interleaved)) {
            fprintf(stderr, "--vision %s: %s\n", vision_path, g_vision ? "its text block does not fit this model" : err);
            return 2;
        }
        /* the encoder's default: bf16 where the GPU has matrix units, else float32 */
        if (vision_prec && strcmp(vision_prec, "f32") && strcmp(vision_prec, "bf16")) {
            fprintf(stderr, "--vision-precision: f32 or bf16\n");
            return 2;
        }
        if (vision_prec && whittle_vision_set_bf16(g_vision, !strcmp(vision_prec, "bf16"))) {
            fprintf(stderr, "--vision-precision bf16 needs an Apple10 GPU (M5, A19)\n");
            return 2;
        }
        if ((img_min_px || img_max_px) && whittle_vision_set_pixels(g_vision, img_min_px, img_max_px)) {
            const whittle_image_cfg *ic0 = whittle_vision_image_cfg(g_vision);
            fprintf(stderr, "--image-min-pixels / --image-max-pixels: need %d <= min <= max <= 16777216 (the file's: %d, %d)\n",
                    ic0->patch * ic0->merge * ic0->patch * ic0->merge, ic0->min_pixels, ic0->max_pixels);
            return 2;
        }
        const whittle_image_cfg *ic = whittle_vision_image_cfg(g_vision);
        const int px_tok = ic->patch * ic->merge * ic->patch * ic->merge;
        fprintf(stderr, "[tg_server] vision: %s (%s), images resized to %d-%d pixels, up to %d tokens%s\n", vision_path,
                whittle_vision_backend(g_vision), ic->min_pixels, ic->max_pixels, ic->max_pixels / px_tok,
                img_min_px || img_max_px ? " (set on the command line)" : "");
    } else if ((img_min_px || img_max_px) && !vision_path) {
        fprintf(stderr, "--image-min-pixels / --image-max-pixels need --vision\n");
        return 2;
    }
    if (sv->m) {
        const int k = whittle_engine_mtp_default(sv->m) > 0 ? whittle_engine_mtp_default(sv->m) : 1;
        if (sv->mtp_greedy < 0) sv->mtp_greedy = k;
        if (sv->mtp_sampled < 0) sv->mtp_sampled = k;
    }
    if (!sv->m) {
        char magic[8] = {0};
        FILE *f = fopen(path, "rb");
        if (f) {
            if (fread(magic, 1, sizeof magic, f) != sizeof magic) magic[0] = 0;
            fclose(f);
        }
        (void)magic;
        fprintf(stderr, "open %s: %s\n", path, err);
        return 1;
    }
    if (!cpu) whittle_engine_warm(sv->m);
    /* tokens the penalties never touch: no letter or digit in them (spaces, punctuation, markup) */
    sv->n_vocab = whittle_engine_n_vocab(sv->m);
    sv->exempt_base = calloc((size_t)sv->n_vocab / 32 + 1, 4);
    for (int id = 0; id < sv->n_vocab; id++) {
        char pb[256];
        const int pn = whittle_engine_piece_text(sv->m, id, pb, sizeof pb);
        int word = 0;
        for (int k = 0; k < pn && !word; k++) word = isalnum((unsigned char)pb[k]) || ((unsigned char)pb[k] & 0x80);
        if (!word) sv->exempt_base[id >> 5] |= 1u << (id & 31);
    }
    /* Rollback depth: MTP's verify rolls back at most its draft count and a tool-call boundary one
     * position (gen_feed), so the DeltaNet snapshot ring needs max(drafts, 1) + 1 slots, not the
     * library's 32 (~50 MB a slot; on iOS a deep ring cost ~0.5 GB a draft). Prefix-cache restores
     * go through state save/load, not the ring. WHITTLE_DELTANET_SNAP_CAP still overrides. */
    {
        int depth = sv->mtp_greedy > sv->mtp_sampled ? sv->mtp_greedy : sv->mtp_sampled;
        if (sv->lookup.min_match > 0) {  /* prompt lookup drafts up to max_draft (6 by default) */
            const int lk = sv->lookup.max_draft > 0 ? sv->lookup.max_draft : 6;
            if (lk > depth) depth = lk;
        }
        depth = (depth > 1 ? depth : 1) + 1;
        sv->s = getenv("WHITTLE_DELTANET_SNAP_CAP") ? whittle_session_new(sv->m, ctx)
                                                    : whittle_session_new_rollback(sv->m, ctx, depth);
    }
    if (!sv->s) { fprintf(stderr, "session alloc failed (ctx %d)\n", ctx); return 1; }
    {
        int32_t t1[4];
        sv->im_start = whittle_engine_tokenize(sv->m, "<|im_start|>", 0, t1, 4) == 1 ? t1[0] : -1;
        sv->pc_bytes = sv->im_start >= 0 ? whittle_session_state_bytes(sv->s) : 0;
        for (int k = 0; k < 2 && sv->pc_bytes; k++)
            if (!(sv->pc_snap[k].state = malloc(sv->pc_bytes))) sv->pc_bytes = 0;
    }
    sv->ctx = ctx;
    sv->host = host;
    if (!name) { /* the file's name without its directory or extension */
        static char base[256];
        const char *b = strrchr(path, '/');
        snprintf(base, sizeof base, "%s", b ? b + 1 : path);
        char *dot = strrchr(base, '.');
        if (dot && dot != base) *dot = 0;
        name = base;
    }
    sv->name = name;
    {
        /* Warm up: fault the weights in before the first request. Plain decoding only, so a
         * GPU problem on the MTP path (as an M5 once had) cannot keep the server from
         * listening; the pipelines MTP uses are built when the engine opens. */
        int32_t warm[4];
        const int nw = whittle_engine_tokenize(sv->m, "Hello", 0, warm, 4);
        if (nw > 0) {
            whittle_sampler g;
            whittle_sampler_greedy(&g);
            whittle_generate(sv->s, warm, nw, &g, 0, 4, NULL, NULL, NULL);
            whittle_session_reset(sv->s);
        }
    }
    pthread_mutex_init(&sv->mu, NULL);
    sv->st.started = tg_now();
    pthread_cond_init(&sv->cv, NULL);

    int ls = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof addr);
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) { fprintf(stderr, "bad host %s\n", host); return 1; }
    if (bind(ls, (struct sockaddr *)&addr, sizeof addr) || listen(ls, 64)) {
        fprintf(stderr, "bind %s:%d: %s\n", host, port, strerror(errno));
        return 1;
    }
    fprintf(stderr, "[tg_server] %s (%s) on http://%s:%d/v1 — ctx %d, MTP greedy %d / sampled %d, loaded in %.1fs\n",
            sv->name, cpu ? "cpu" : "metal", host, port, ctx, sv->mtp_greedy, sv->mtp_sampled, tg_now() - t0);
    for (;;) {
        int fd = accept(ls, NULL, NULL);
        if (fd < 0) { if (errno == EINTR) continue; perror("accept"); continue; }
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        struct timeval tv = {30, 0}; /* a stalled reader or writer gives up the connection */
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        conn *c = malloc(sizeof *c);
        c->fd = fd;
        pthread_t th;
        pthread_attr_t at;
        pthread_attr_init(&at);
        pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
        pthread_attr_setstacksize(&at, 1 << 20);
        if (pthread_create(&th, &at, conn_main, c)) { close(fd); free(c); }
        pthread_attr_destroy(&at);
    }
}
