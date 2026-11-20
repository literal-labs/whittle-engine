/* tg_tools.c — tg_server's built-in tools, run by the server's own tool loop when a chat request
 * enables them (builtin_tools). Included by tg_server.c: it shares the server's JSON reader (tg_json)
 * and string buffer (sbuf).
 *
 *   wikipedia(query)       Wikipedia's search, and the top article's lead section. No key.
 *   web_search(query)      Tavily (key, or its rate-limited keyless mode), Brave, Exa or SearXNG.
 *   fetch_url(url)         a public http(s) page as plain text, capped.
 *   calculator(expression) exact integer arithmetic where it can be, else double.
 *   python(code)           Python 3 in a macOS sandbox: no network, no files outside a scratch
 *                          folder, 10 s of CPU (and a wall-clock kill), output capped.
 *
 * HTTP goes through /usr/bin/curl with an argument vector (posix_spawn, no shell), so the server
 * needs no TLS library. Keys come from ~/.config/whittle/keys.env (KEY=value lines) or the
 * environment, and never reach a log or a response. Each tool returns text for <tool_response>:
 * numbered sources [n] with title and URL, so the model can cite them, or an error line. */
#include <ftw.h>
#include <libproc.h>
#include <math.h>
#include <netdb.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>

extern char **environ;

#define TT_UA "whittle-tg_server/1.0 (https://github.com/literal-labs/whittle-engine; local demo) curl"

typedef struct {
    char tavily[256], brave[256], exa[256], searxng[512];
} tt_keys;
static tt_keys g_keys;
/* Keyed searches today (a credit each); past the cap, Tavily's free keyless mode takes over. */
static int tt_search_day = -1, tt_searches_today, tt_search_cap = 150;
static long tt_searches_total;

static void tt_set(char *dst, size_t cap, const char *v) {
    while (*v == ' ' || *v == '"' || *v == '\'') v++;
    snprintf(dst, cap, "%s", v);
    size_t n = strlen(dst);
    while (n && (dst[n - 1] == '\n' || dst[n - 1] == '\r' || dst[n - 1] == ' ' || dst[n - 1] == '"' || dst[n - 1] == '\''))
        dst[--n] = 0;
}

/* Keys: the environment first, then the file (path NULL: ~/.config/whittle/keys.env) fills gaps. */
static void tt_load_keys(const char *path) {
    struct { const char *name; char *dst; size_t cap; } k[] = {
        {"TAVILY_API_KEY", g_keys.tavily, sizeof g_keys.tavily}, {"BRAVE_API_KEY", g_keys.brave, sizeof g_keys.brave},
        {"EXA_API_KEY", g_keys.exa, sizeof g_keys.exa}, {"SEARXNG_URL", g_keys.searxng, sizeof g_keys.searxng}};
    for (size_t i = 0; i < 4; i++) {
        const char *v = getenv(k[i].name);
        if (v && *v) tt_set(k[i].dst, k[i].cap, v);
    }
    char def[1024];
    if (!path) {
        const char *home = getenv("HOME");
        if (!home) return;
        snprintf(def, sizeof def, "%s/.config/whittle/keys.env", home);
        path = def;
    }
    FILE *f = fopen(path, "r");
    if (!f) return;
    char line[1024];
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue;
        char *eq = strchr(line, '=');
        if (!eq) continue;
        *eq = 0;
        for (size_t i = 0; i < 4; i++)
            if (!strcmp(line, k[i].name) && !k[i].dst[0]) tt_set(k[i].dst, k[i].cap, eq + 1);
    }
    fclose(f);
}

/* Run curl with argv; `body` (or NULL) on stdin; stdout into out (capped). `secret` (or NULL) is a
 * header line holding a key: it goes to curl on fd 3 (args name it as -H @/dev/fd/3), never on the
 * command line. The child inherits no other descriptor. 0 on HTTP success. */
static int tt_curl(const char *const *args, const char *body, const char *secret, sbuf *out, size_t cap) {
    int in_p[2] = {-1, -1}, out_p[2] = {-1, -1}, key_p[2] = {-1, -1};
    if (pipe(in_p) || pipe(out_p) || (secret && pipe(key_p))) {
        for (int i = 0; i < 2; i++) { if (in_p[i] >= 0) close(in_p[i]); if (out_p[i] >= 0) close(out_p[i]); if (key_p[i] >= 0) close(key_p[i]); }
        return -1;
    }
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, in_p[0], 0);
    posix_spawn_file_actions_adddup2(&fa, out_p[1], 1);
    posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0);
    if (secret) posix_spawn_file_actions_adddup2(&fa, key_p[0], 3);
    posix_spawnattr_t at;
    posix_spawnattr_init(&at);
    posix_spawnattr_setflags(&at, POSIX_SPAWN_CLOEXEC_DEFAULT); /* only 0-3 survive into curl */
    pid_t pid;
    const int rc = posix_spawn(&pid, "/usr/bin/curl", &fa, &at, (char *const *)args, environ);
    posix_spawn_file_actions_destroy(&fa);
    posix_spawnattr_destroy(&at);
    close(in_p[0]);
    close(out_p[1]);
    if (secret) {
        close(key_p[0]);
        if (!rc) { ssize_t w = write(key_p[1], secret, strlen(secret)); (void)w; }
        close(key_p[1]);
    }
    if (rc) { close(in_p[1]); close(out_p[0]); return -1; }
    if (body) {
        size_t n = strlen(body), off = 0;
        while (off < n) {
            ssize_t w = write(in_p[1], body + off, n - off);
            if (w <= 0) break;
            off += (size_t)w;
        }
    }
    close(in_p[1]);
    char buf[8192];
    ssize_t r;
    while ((r = read(out_p[0], buf, sizeof buf)) > 0)
        if (out->n < cap) sb_putn(out, buf, (size_t)r);
    close(out_p[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    return WIFEXITED(st) && WEXITSTATUS(st) == 0 ? 0 : -1;
}

static void tt_urlenc(sbuf *b, const char *s) {
    for (; *s; s++) {
        const unsigned char c = (unsigned char)*s;
        if (isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') sb_putn(b, (const char *)&c, 1);
        else sb_printf(b, "%%%02X", c);
    }
}

/* Plain text from HTML: drops script/style/head, block tags become newlines, a few entities
 * decoded, whitespace collapsed. Good enough for a model to read; not a renderer. */
static void tt_html_text(const char *h, sbuf *out, size_t cap) {
    int ws = 1;
    for (const char *p = h; *p && out->n < cap;) {
        if (*p == '<') {
            static const char *skip[] = {"script", "style", "noscript", "head", "svg", "nav", "footer", "header", "aside", "form",
                                         "button", "select", "figure", NULL};
            int skipped = 0;
            for (int i = 0; skip[i]; i++) {
                const size_t l = strlen(skip[i]);
                if (!strncasecmp(p + 1, skip[i], l) && (p[1 + l] == '>' || isspace((unsigned char)p[1 + l]))) {
                    char close_tag[16];
                    snprintf(close_tag, sizeof close_tag, "</%s", skip[i]);
                    const char *e = strcasestr(p, close_tag);
                    p = e ? e + l + 2 : p + strlen(p);
                    skipped = 1;
                    break;
                }
            }
            if (skipped) { const char *gt = strchr(p, '>'); p = gt ? gt + 1 : p + strlen(p); continue; }
            static const char *block[] = {"p", "br", "div", "li", "h1", "h2", "h3", "h4", "tr", "section", "article", "/p", "/div", "/li", "/h", NULL};
            for (int i = 0; block[i]; i++) {
                const size_t l = strlen(block[i]);
                if (!strncasecmp(p + 1, block[i], l) && !isalnum((unsigned char)p[1 + l])) {
                    if (!ws || (out->n && out->p[out->n - 1] != '\n')) { sb_puts(out, "\n"); ws = 1; }
                    break;
                }
            }
            const char *gt = strchr(p, '>');
            p = gt ? gt + 1 : p + strlen(p);
            continue;
        }
        if (*p == '&') {
            static const char *ent[][2] = {{"&amp;", "&"}, {"&lt;", "<"}, {"&gt;", ">"}, {"&quot;", "\""}, {"&#39;", "'"}, {"&nbsp;", " "}, {"&#160;", " "}, {NULL, NULL}};
            int hit = 0;
            for (int i = 0; ent[i][0]; i++)
                if (!strncmp(p, ent[i][0], strlen(ent[i][0]))) { sb_puts(out, ent[i][1]); p += strlen(ent[i][0]); hit = 1; ws = 0; break; }
            if (hit) continue;
        }
        if (isspace((unsigned char)*p)) {
            if (!ws) sb_puts(out, *p == '\n' ? "\n" : " ");
            ws = 1;
            p++;
            continue;
        }
        sb_putn(out, p, 1);
        ws = 0;
        p++;
    }
}

/* Strips <span ...> tags and decodes entities in a short string (Wikipedia's search excerpts). */
static void tt_put_clean(sbuf *b, const char *s, size_t cap) {
    sbuf t = {0};
    tt_html_text(s ? s : "", &t, cap);
    for (size_t i = 0; i < t.n; i++)
        if (t.p[i] == '\n') t.p[i] = ' ';
    if (t.p) sb_puts(b, t.p);
    sb_free(&t);
}

/* Run `prog` with argv, `body` (or NULL) on stdin, stdout (and stderr if merge) into out, capped;
 * killed after timeout_s seconds of wall time. Returns the exit status, or -1 (spawn failed, or
 * killed: then *timed_out is set). The child inherits no other descriptor. */
static int tt_run_proc(const char *prog, const char *const *args, char *const *envp, const char *cwd, const char *body, int merge,
                       sbuf *out, size_t cap, int timeout_s, size_t mem_cap, int *timed_out) {
    int in_p[2], out_p[2];
    if (pipe(in_p)) return -1;
    if (pipe(out_p)) { close(in_p[0]); close(in_p[1]); return -1; }
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, in_p[0], 0);
    posix_spawn_file_actions_adddup2(&fa, out_p[1], 1);
    if (merge) posix_spawn_file_actions_adddup2(&fa, out_p[1], 2);
    else posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0);
    if (cwd) {
        /* The deployment target, not the SDK: built with the macOS 26 SDK for an earlier macOS, the
         * non-_np call is unavailable at run time (and -Wunguarded-availability-new fails the build). */
#if defined(__MAC_OS_X_VERSION_MIN_REQUIRED) && __MAC_OS_X_VERSION_MIN_REQUIRED >= 260000
        posix_spawn_file_actions_addchdir(&fa, cwd);
#else
        posix_spawn_file_actions_addchdir_np(&fa, cwd);
#endif
    }
    posix_spawnattr_t at;
    posix_spawnattr_init(&at);
    posix_spawnattr_setflags(&at, POSIX_SPAWN_CLOEXEC_DEFAULT | POSIX_SPAWN_SETPGROUP);
    posix_spawnattr_setpgroup(&at, 0);
    pid_t pid;
    const int rc = posix_spawn(&pid, prog, &fa, &at, (char *const *)args, envp ? envp : environ);
    posix_spawn_file_actions_destroy(&fa);
    posix_spawnattr_destroy(&at);
    close(in_p[0]);
    close(out_p[1]);
    if (rc) { close(in_p[1]); close(out_p[0]); return -1; }
    if (body) { size_t n = strlen(body), off = 0; while (off < n) { ssize_t w = write(in_p[1], body + off, n - off); if (w <= 0) break; off += (size_t)w; } }
    close(in_p[1]);
    const double t_end = tg_now() + timeout_s;
    *timed_out = 0;
    char buf[8192];
    for (;;) {
        const double left = t_end - tg_now();
        if (left <= 0) { *timed_out = 1; kill(-pid, SIGKILL); break; }
        if (mem_cap) { /* macOS does not enforce RLIMIT_DATA/AS: watch the resident size instead */
            struct proc_taskinfo ti;
            if (proc_pidinfo(pid, PROC_PIDTASKINFO, 0, &ti, sizeof ti) == (int)sizeof ti && ti.pti_resident_size > mem_cap) {
                *timed_out = 2;
                kill(-pid, SIGKILL);
                break;
            }
        }
        struct pollfd pf = {out_p[0], POLLIN, 0};
        const int pr = poll(&pf, 1, mem_cap && left > 0.2 ? 200 : (int)(left * 1000) + 1);
        if (pr < 0 && errno == EINTR) continue;
        if (pr <= 0) continue;
        const ssize_t r = read(out_p[0], buf, sizeof buf);
        if (r <= 0) break;
        if (out->n < cap) sb_putn(out, buf, (size_t)r);
    }
    close(out_p[0]);
    /* output closed is not the process ended: keep the deadline (and the memory watch) until it exits */
    int st = 0;
    for (;;) {
        const pid_t w = waitpid(pid, &st, WNOHANG);
        if (w == pid || (w < 0 && errno != EINTR)) break;
        struct proc_taskinfo ti;
        if (!*timed_out && mem_cap && proc_pidinfo(pid, PROC_PIDTASKINFO, 0, &ti, sizeof ti) == (int)sizeof ti && ti.pti_resident_size > mem_cap)
            *timed_out = 2;
        if (*timed_out || tg_now() > t_end) {
            if (!*timed_out) *timed_out = 1;
            kill(-pid, SIGKILL);
            waitpid(pid, &st, 0);
            break;
        }
        usleep(50000);
    }
    return *timed_out ? -1 : WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

static int tt_rm_entry(const char *p, const struct stat *sb, int flag, struct FTW *f) {
    (void)sb; (void)flag; (void)f;
    return remove(p);
}

static const char *TT_SANDBOX =
    "(version 1)(deny default)(allow process-exec)(allow signal (target self))(allow sysctl-read)"
    "(allow mach-lookup (global-name \"com.apple.system.opendirectoryd.libinfo\"))(allow file-read-metadata)"
    "(allow file-read* (subpath \"/usr\") (subpath \"/System\") (subpath \"/Library/Developer\") (subpath \"/opt/homebrew\")"
    " (subpath \"/private/var/db/timezone\") (subpath \"/dev\") (literal \"/\") (literal \"/private\") (literal \"/etc\") (subpath \"/private/etc\"))"
    "(allow file-read* file-write* (subpath (param \"WORK\")))(allow file-write-data (literal \"/dev/null\"))(deny network*)";

/* python(code): the code runs in a fresh scratch folder under the sandbox above. */
static int tt_python(const char *code, sbuf *out) {
    const char *py = access("/opt/homebrew/bin/python3", X_OK) == 0 ? "/opt/homebrew/bin/python3" : "/usr/bin/python3";
    char dir[] = "/private/tmp/whittle-py.XXXXXX";
    if (!mkdtemp(dir)) { sb_puts(out, "Error: could not make a scratch folder."); return 0; }
    char work[64];
    snprintf(work, sizeof work, "WORK=%s", dir);
    /* the shell sets the CPU and file-size limits, then becomes python reading the code on stdin */
    char sh[256];
    snprintf(sh, sizeof sh, "ulimit -t 10; ulimit -f 20480; ulimit -n 64; exec %s -I -B -", py);
    const char *a[] = {"sandbox-exec", "-D", work, "-p", TT_SANDBOX, "/bin/sh", "-c", sh, "sh", dir, NULL};
    sbuf prog = {0};
    sb_puts(&prog, "import resource\ntry:\n    resource.setrlimit(resource.RLIMIT_DATA, (512 << 20, 512 << 20))\nexcept Exception:\n    pass\ndel resource\n");
    sb_puts(&prog, code);
    sb_puts(&prog, "\n");
    sbuf res = {0};
    int timed_out = 0;
    /* a fixed, minimal environment: nothing of the server's (keys, paths) reaches the code */
    char home[80];
    snprintf(home, sizeof home, "HOME=%s", dir);
    char *const env[] = {"PATH=/usr/bin:/bin", home, "LANG=en_GB.UTF-8", "PYTHONIOENCODING=utf-8", NULL};
    const int st = tt_run_proc("/usr/bin/sandbox-exec", a, env, dir, prog.p, 1, &res, 16000, 15, (size_t)512 << 20, &timed_out);
    nftw(dir, tt_rm_entry, 16, FTW_DEPTH | FTW_PHYS);
    sb_free(&prog);
    if (res.n > 4000) { res.n = 4000; res.p[4000] = 0; sb_puts(&res, "\n… (output truncated)"); }
    if (timed_out == 2) sb_printf(out, "%s\nError: the code used more than 512 MB of memory and was stopped.", res.p ? res.p : "");
    else if (timed_out || st == -1) sb_printf(out, "%s\nError: the code ran past its time limit (10 s) and was stopped.", res.p ? res.p : "");
    else if (st != 0) sb_printf(out, "%s\n(exit status %d)", res.p ? res.p : "", st);
    else sb_puts(out, res.n ? res.p : "(no output: print what you want to see)");
    sb_free(&res);
    return 0;
}

/* --------------------------------------------------------------- tools -- */

/* Plain text of a Wikipedia article: its lead section (intro 1) or the page's start, capped. */
static char *tt_wiki_text(const char *title, int intro, int chars) {
    sbuf su = {0}, sr = {0};
    sb_printf(&su, "https://en.wikipedia.org/w/api.php?action=query&format=json&formatversion=2&prop=extracts%s"
                   "&explaintext=1&exchars=%d&redirects=1&titles=", intro ? "&exintro=1" : "", chars);
    tt_urlenc(&su, title);
    const char *b[] = {"curl", "-sS", "-f", "--max-time", "12", "-A", TT_UA, su.p, NULL};
    tg_json *s = tt_curl(b, NULL, NULL, &sr, 1 << 20) ? NULL : tg_json_parse(sr.p ? sr.p : "");
    const tg_json *pgs = s ? tg_json_get(tg_json_get(s, "query"), "pages") : NULL;
    const char *ex = pgs && pgs->type == TG_JS_ARR && pgs->n ? jstr(pgs->kids[0], "extract") : NULL;
    char *r = ex && *ex ? strdup(ex) : NULL;
    tg_json_free(s); sb_free(&su); sb_free(&sr);
    return r;
}

/* Wikipedia: the search's top article in full lead, the next hits as one-line excerpts. When the
 * top hit is a disambiguation page ("Newcastle"), the page's first listed meaning (its primary
 * topic, "Newcastle upon Tyne") becomes the article, and the other meanings are listed. */
static int tt_wikipedia(const char *query, sbuf *out) {
    sbuf url = {0}, res = {0};
    sb_puts(&url, "https://en.wikipedia.org/w/rest.php/v1/search/page?limit=4&q=");
    tt_urlenc(&url, query);
    const char *a[] = {"curl", "-sS", "-f", "--max-time", "12", "-A", TT_UA, url.p, NULL};
    int rc = tt_curl(a, NULL, NULL, &res, 1 << 20);
    tg_json *j = rc ? NULL : tg_json_parse(res.p ? res.p : "");
    const tg_json *pages = j ? tg_json_get(j, "pages") : NULL;
    if (!pages || pages->type != TG_JS_ARR || pages->n == 0) {
        sb_printf(out, rc ? "Wikipedia did not answer." : "No Wikipedia article found for \"%s\".", query);
        tg_json_free(j); sb_free(&url); sb_free(&res);
        return 0;
    }
    int k = 0;
    char primary[256] = "";
    for (int i = 0; i < pages->n; i++) {
        const tg_json *pg = pages->kids[i];
        const char *key = jstr(pg, "key"), *title = jstr(pg, "title"), *desc = jstr(pg, "description");
        if (!key) continue;
        const int disambig = desc && strstr(desc, "same term");
        if (k == 0 && disambig) {
            /* follow the primary topic, list the rest */
            char *dt = tt_wiki_text(key, 0, 700);
            if (dt) {
                const char *line = strchr(dt, '\n');
                while (line && *line == '\n') line++;
                const size_t tl = line ? strcspn(line, ",\n") : 0;
                if (tl > 0 && tl < sizeof primary) { memcpy(primary, line, tl); primary[tl] = 0; }
                char *lead = primary[0] ? tt_wiki_text(primary, 1, 2500) : NULL;
                if (lead) {
                    char pk[256];
                    snprintf(pk, sizeof pk, "%s", primary);
                    for (char *c = pk; *c; c++) if (*c == ' ') *c = '_';
                    sb_printf(out, "[%d] %s\nhttps://en.wikipedia.org/wiki/%s\n%s\n", ++k, primary, pk, lead);
                    free(lead);
                }
                /* the other meanings: the disambiguation page's first few lines */
                sb_printf(out, "%s\"%s\" can also mean: ", k ? "\n" : "", title ? title : key);
                int listed = 0;
                for (const char *l = line; l && *l && listed < 4;) {
                    const char *e = strchr(l, '\n');
                    const size_t ll = e ? (size_t)(e - l) : strlen(l);
                    if (ll > 3 && strncmp(l, "==", 2) && strncmp(l, primary, strlen(primary)) && !strstr(l, "may also refer")) {
                        sb_printf(out, "%s%.*s", listed++ ? "; " : "", (int)(ll > 120 ? 120 : ll), l);
                    }
                    l = e ? e + 1 : NULL;
                }
                sb_puts(out, ".\n");
                free(dt);
            }
            continue;
        }
        if (disambig || (primary[0] && title && !strcmp(title, primary))) continue;
        if (k == 0) { /* the top article's whole lead section */
            char *lead = tt_wiki_text(key, 1, 2500);
            sb_printf(out, "[%d] %s%s%s\nhttps://en.wikipedia.org/wiki/%s\n", ++k, title ? title : key, desc ? " — " : "", desc ? desc : "", key);
            if (lead) sb_puts(out, lead);
            else tt_put_clean(out, jstr(pg, "excerpt"), 600);
            sb_puts(out, "\n");
            free(lead);
        } else {
            sb_printf(out, "\n[%d] %s%s%s\nhttps://en.wikipedia.org/wiki/%s\n", ++k, title ? title : key, desc ? " — " : "", desc ? desc : "", key);
            tt_put_clean(out, jstr(pg, "excerpt"), 400);
            sb_puts(out, "\n");
        }
    }
    tg_json_free(j); sb_free(&url); sb_free(&res);
    return 0;
}

static void tt_result(sbuf *out, int i, const char *title, const char *url, const char *date, const char *text) {
    sb_printf(out, "%s[%d] %s\n%s\n", i > 1 ? "\n" : "", i, title ? title : "(untitled)", url ? url : "");
    if (date && *date) sb_printf(out, "Published: %.10s\n", date);
    if (text) {
        sbuf t = {0};
        tt_html_text(text, &t, 700);
        if (t.p) sb_puts(out, t.p);
        if (t.n >= 700) sb_puts(out, "…");
        sb_puts(out, "\n");
        sb_free(&t);
    }
}

static const char *tt_provider(const char *want) {
    if (want && !strcmp(want, "brave") && g_keys.brave[0]) return "brave";
    if (want && !strcmp(want, "exa") && g_keys.exa[0]) return "exa";
    if (want && !strcmp(want, "searxng") && g_keys.searxng[0]) return "searxng";
    return "tavily"; /* with a key, or keyless */
}

static int tt_web_search(const char *query, const char *provider, int max_results, sbuf *out) {
    const char *pv = tt_provider(provider);
    if (max_results < 1 || max_results > 10) max_results = 5;
    sbuf res = {0}, url = {0}, body = {0}, hdr = {0};
    int rc;
    if (!strcmp(pv, "tavily")) {
        sb_puts(&body, "{\"query\":");
        sb_json_cstr(&body, query);
        sb_printf(&body, ",\"max_results\":%d,\"search_depth\":\"basic\",\"include_answer\":false}", max_results);
        const time_t now = time(NULL);
        struct tm tm;
        localtime_r(&now, &tm);
        if (tm.tm_yday != tt_search_day) { tt_search_day = tm.tm_yday; tt_searches_today = 0; }
        const int keyed = g_keys.tavily[0] && tt_searches_today < tt_search_cap;
        tt_searches_today += keyed;
        tt_searches_total++;
        if (keyed) sb_printf(&hdr, "Authorization: Bearer %s\n", g_keys.tavily);
        else sb_puts(&hdr, "X-Tavily-Access-Mode: keyless");
        const char *a[] = {"curl", "-sS", "-f", "--max-time", "20", "-A", TT_UA, "-H", "Content-Type: application/json", "-H",
                           keyed ? "@/dev/fd/3" : hdr.p, "--data-binary", "@-", "https://api.tavily.com/search", NULL};
        rc = tt_curl(a, body.p, keyed ? hdr.p : NULL, &res, 2 << 20);
    } else if (!strcmp(pv, "exa")) {
        sb_puts(&body, "{\"query\":");
        sb_json_cstr(&body, query);
        sb_printf(&body, ",\"numResults\":%d,\"contents\":{\"text\":{\"maxCharacters\":800}}}", max_results);
        sb_printf(&hdr, "x-api-key: %s\n", g_keys.exa);
        const char *a[] = {"curl", "-sS", "-f", "--max-time", "20", "-A", TT_UA, "-H", "Content-Type: application/json", "-H",
                           "@/dev/fd/3", "--data-binary", "@-", "https://api.exa.ai/search", NULL};
        rc = tt_curl(a, body.p, hdr.p, &res, 2 << 20);
    } else if (!strcmp(pv, "brave")) {
        sb_puts(&url, "https://api.search.brave.com/res/v1/web/search?count=");
        sb_printf(&url, "%d&q=", max_results);
        tt_urlenc(&url, query);
        sb_printf(&hdr, "X-Subscription-Token: %s\n", g_keys.brave);
        const char *a[] = {"curl", "-sS", "-f", "--compressed", "--max-time", "20", "-A", TT_UA, "-H", "Accept: application/json", "-H",
                           "@/dev/fd/3", url.p, NULL};
        rc = tt_curl(a, NULL, hdr.p, &res, 2 << 20);
    } else {
        sb_printf(&url, "%s/search?format=json&q=", g_keys.searxng);
        tt_urlenc(&url, query);
        const char *a[] = {"curl", "-sS", "-f", "--max-time", "20", "-A", TT_UA, url.p, NULL};
        rc = tt_curl(a, NULL, NULL, &res, 2 << 20);
    }
    tg_json *j = rc ? NULL : tg_json_parse(res.p ? res.p : "");
    const tg_json *arr = !j ? NULL : !strcmp(pv, "brave") ? tg_json_get(tg_json_get(j, "web"), "results") : tg_json_get(j, "results");
    int n = 0;
    for (int i = 0; arr && arr->type == TG_JS_ARR && i < arr->n && n < max_results; i++) {
        const tg_json *r = arr->kids[i];
        const char *text = jstr(r, "content");
        if (!text) text = jstr(r, "text");
        if (!text) text = jstr(r, "description");
        const char *date = jstr(r, "published_date");
        if (!date) date = jstr(r, "publishedDate");
        if (!date) date = jstr(r, "page_age");
        tt_result(out, ++n, jstr(r, "title"), jstr(r, "url"), date, text);
    }
    if (!n) sb_printf(out, rc ? "Web search (%s) failed: the search service did not answer." : "No web results for \"%s\".", rc ? pv : query);
    tg_json_free(j); sb_free(&res); sb_free(&url); sb_free(&body);
    /* the header held a key: wipe it before freeing */
    if (hdr.p) memset(hdr.p, 0, hdr.n);
    sb_free(&hdr);
    return 0;
}

/* SSRF guard. A URL is fetched only if it is http(s), names a host (no userinfo, no spaces) and every
 * address that host resolves to is public: not loopback, private (10/8, 172.16/12, 192.168/16),
 * CGNAT (100.64/10), link-local (169.254/16, fe80::/10), ULA (fc00::/7), multicast, unspecified or
 * reserved. curl is then pinned to the address checked (--resolve), so DNS cannot change between the
 * check and the fetch, and redirects are followed here, each hop checked the same way. */
static int tt_ip_public(const struct sockaddr *sa) {
    if (sa->sa_family == AF_INET) {
        const uint32_t a = ntohl(((const struct sockaddr_in *)sa)->sin_addr.s_addr);
        const unsigned o1 = a >> 24, o2 = (a >> 16) & 255;
        return !(o1 == 0 || o1 == 10 || o1 == 127 || (o1 == 169 && o2 == 254) || (o1 == 172 && o2 >= 16 && o2 < 32) ||
                 (o1 == 192 && o2 == 168) || (o1 == 100 && o2 >= 64 && o2 < 128) || (o1 == 192 && o2 == 0) || (o1 == 198 && (o2 == 18 || o2 == 19)) ||
                 o1 >= 224);
    }
    if (sa->sa_family == AF_INET6) {
        const unsigned char *b = ((const struct sockaddr_in6 *)sa)->sin6_addr.s6_addr;
        static const unsigned char zero[16] = {0};
        if (!memcmp(b, zero, 15) && (b[15] == 0 || b[15] == 1)) return 0;        /* :: and ::1 */
        /* multicast, ULA, link-local fe80::/10, site-local fec0::/10 */
        if (b[0] == 0xff || (b[0] & 0xfe) == 0xfc || (b[0] == 0xfe && (b[1] & 0x80) == 0x80)) return 0;
        /* addresses carrying an IPv4 inside are judged by it: mapped ::ffff:a.b.c.d, compatible ::a.b.c.d,
         * NAT64 64:ff9b::a.b.c.d (and 64:ff9b:1::/48), 6to4 2002:AABB:CCDD:: */
        const unsigned char *v4b = NULL;
        if (!memcmp(b, zero, 10) && ((b[10] == 0xff && b[11] == 0xff) || (b[10] == 0 && b[11] == 0))) v4b = b + 12;
        else if (b[0] == 0x00 && b[1] == 0x64 && b[2] == 0xff && b[3] == 0x9b) v4b = b + 12;
        else if (b[0] == 0x20 && b[1] == 0x02) v4b = b + 2;
        if (v4b) {
            struct sockaddr_in v4 = {0};
            v4.sin_family = AF_INET;
            memcpy(&v4.sin_addr, v4b, 4);
            return tt_ip_public((const struct sockaddr *)&v4);
        }
        return 1;
    }
    return 0;
}

/* Checks u; on success fills host, port and a --resolve pin "host:port:ip". */
static int tt_url_check(const char *u, char *host, size_t hcap, char *pin, size_t pcap) {
    const int https = !strncasecmp(u, "https://", 8);
    const char *h = https ? u + 8 : !strncasecmp(u, "http://", 7) ? u + 7 : NULL;
    if (!h || strpbrk(u, " \t\r\n\"'<>\\")) return 0;
    const size_t n = strcspn(h, "/?#");
    char auth[300];
    if (!n || n >= sizeof auth) return 0;
    memcpy(auth, h, n);
    auth[n] = 0;
    if (strchr(auth, '@') || auth[0] == '[') return 0; /* no userinfo; no IPv6 literals */
    char *colon = strchr(auth, ':');
    int port = https ? 443 : 80;
    if (colon) { *colon = 0; port = atoi(colon + 1); if (port <= 0 || port > 65535) return 0; }
    const size_t al = strlen(auth);
    /* canonical names only: "example.com." would be resolved by curl apart from the pin below */
    if (!al || al >= hcap || auth[al - 1] == '.' || strstr(auth, "..") || auth[0] == '.' || auth[0] == '-') return 0;
    for (char *c = auth; *c; c++) {
        *c = (char)tolower((unsigned char)*c);
        if (!isalnum((unsigned char)*c) && *c != '.' && *c != '-') return 0;
    }
    struct addrinfo hints = {0}, *res = NULL;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(auth, NULL, &hints, &res) || !res) return 0;
    int ok = 1;
    char ip[INET6_ADDRSTRLEN] = "";
    for (struct addrinfo *r = res; r; r = r->ai_next) {
        if (!tt_ip_public(r->ai_addr)) { ok = 0; break; }
        if (!ip[0] && r->ai_family == AF_INET)
            inet_ntop(AF_INET, &((struct sockaddr_in *)r->ai_addr)->sin_addr, ip, sizeof ip);
    }
    if (ok && !ip[0]) /* IPv6 only */
        for (struct addrinfo *r = res; r && !ip[0]; r = r->ai_next)
            if (r->ai_family == AF_INET6) {
                char v6[INET6_ADDRSTRLEN];
                inet_ntop(AF_INET6, &((struct sockaddr_in6 *)r->ai_addr)->sin6_addr, v6, sizeof v6);
                snprintf(ip, sizeof ip, "[%s]", v6);
            }
    freeaddrinfo(res);
    if (!ok || !ip[0]) return 0;
    snprintf(host, hcap, "%s", auth);
    snprintf(pin, pcap, "%s:%d:%s", auth, port, ip);
    return 1;
}

#define TT_REDIRECT_MARK "\n\x01whittle-redirect:"

static int tt_fetch_url(const char *u0, int cap_chars, sbuf *out) {
    char url[2048], host[256], pin[400];
    snprintf(url, sizeof url, "%s", u0);
    sbuf res = {0};
    int hops = 0, ok = 0;
    for (;;) {
        if (!tt_url_check(url, host, sizeof host, pin, sizeof pin)) break;
        res.n = 0;
        const char *a[] = {"curl", "-sS", "-f", "--max-redirs", "0", "--proto", "=http,https", "--compressed", "--max-time", "15",
                           "--max-filesize", "4000000", "-A", TT_UA, "--resolve", pin, "-w", TT_REDIRECT_MARK "%{redirect_url}", url, NULL};
        if (tt_curl(a, NULL, NULL, &res, 4 << 20) && !res.n) break;
        sb_puts(&res, "");
        char *mark = res.p ? strstr(res.p, TT_REDIRECT_MARK) : NULL;
        if (!mark) break;
        *mark = 0;
        const char *next = mark + strlen(TT_REDIRECT_MARK);
        if (!*next) { ok = res.p[0] != 0; break; }   /* no redirect: this is the page */
        if (++hops > 4 || strlen(next) >= sizeof url) break;
        snprintf(url, sizeof url, "%s", next);        /* follow it, checked like the first */
    }
    if (!ok) {
        sb_printf(out, "Could not fetch %s (fetch_url only reads public http(s) pages).", u0);
        sb_free(&res);
        return 0;
    }
    /* the page's own content where it marks it: <main>, else <article>, else the whole body */
    const char *from = res.p;
    char *to = NULL;
    for (int k = 0; k < 2; k++) {
        const char *open_tag = k ? "<article" : "<main", *close_tag = k ? "</article>" : "</main>";
        const char *m = strcasestr(res.p, open_tag);
        if (!m) continue;
        from = m;
        to = strcasestr(m, close_tag);
        break;
    }
    if (to) *to = 0;
    sbuf t = {0};
    tt_html_text(from, &t, (size_t)cap_chars);
    sb_printf(out, "[1] %s\n", url);
    if (t.p) sb_puts(out, t.p);
    if (t.n >= (size_t)cap_chars) sb_puts(out, "\n… (truncated)");
    sb_free(&t);
    sb_free(&res);
    return 0;
}

/* ---------------------------------------------------------- calculator -- */
/* Recursive descent over + - * / % ^ (or **), parentheses, unary minus, constants pi and e and
 * functions sqrt abs ln log log10 log2 exp sin cos tan floor ceil round. Integers stay exact in
 * __int128 while they fit; anything else is long double. */
typedef struct { long double v; __int128 i; int exact; } tt_num;
typedef struct { const char *p; const char *err; int depth; } tt_calc;

static tt_num tt_mk(long double v) {
    tt_num r = {v, 0, 0};
    if (fabsl(v) < 1e30L && v == floorl(v)) { r.i = (__int128)v; r.exact = 1; }
    return r;
}
static tt_num tt_int(__int128 i) { tt_num r = {(long double)i, i, 1}; return r; }
static tt_num tt_expr(tt_calc *c);
static void tt_ws(tt_calc *c) { while (isspace((unsigned char)*c->p)) c->p++; }

static tt_num tt_atom(tt_calc *c) {
    tt_ws(c);
    if (++c->depth > 200) { c->err = "expression nested too deeply"; return tt_mk(0); }
    if (*c->p == '(') {
        c->p++;
        tt_num v = tt_expr(c);
        tt_ws(c);
        if (*c->p == ')') c->p++; else c->err = "missing )";
        return v;
    }
    if (*c->p == '-') { c->p++; tt_num v = tt_atom(c); return v.exact ? tt_int(-v.i) : tt_mk(-v.v); }
    if (*c->p == '+') { c->p++; return tt_atom(c); }
    if (isdigit((unsigned char)*c->p) || *c->p == '.') {
        char buf[128];
        size_t n = 0;
        int frac = 0;
        while ((isdigit((unsigned char)*c->p) || *c->p == '.' || *c->p == '_' ||
                (*c->p == ',' && isdigit((unsigned char)c->p[1]) && isdigit((unsigned char)c->p[2]) && isdigit((unsigned char)c->p[3]))) && n < sizeof buf - 1) {
            if (*c->p == '.') frac = 1;
            if (*c->p != ',' && *c->p != '_') buf[n++] = *c->p;
            c->p++;
        }
        if ((*c->p == 'e' || *c->p == 'E') && n < sizeof buf - 8) { /* exponent */
            frac = 1;
            buf[n++] = *c->p++;
            while ((isdigit((unsigned char)*c->p) || *c->p == '-' || *c->p == '+') && n < sizeof buf - 2) buf[n++] = *c->p++;
        }
        buf[n] = 0;
        if (!frac && n < 37) { __int128 v = 0; for (size_t k = 0; k < n; k++) v = v * 10 + (buf[k] - '0'); return tt_int(v); }
        return tt_mk(strtold(buf, NULL));
    }
    if (isalpha((unsigned char)*c->p)) {
        char name[16];
        size_t n = 0;
        while (isalnum((unsigned char)*c->p) && n < sizeof name - 1) name[n++] = (char)tolower((unsigned char)*c->p++);
        name[n] = 0;
        if (!strcmp(name, "pi")) return tt_mk(3.14159265358979323846264338327950288L);
        if (!strcmp(name, "e")) return tt_mk(2.71828182845904523536028747135266250L);
        tt_ws(c);
        if (*c->p != '(') { c->err = "unknown name"; return tt_mk(0); }
        tt_num a = tt_atom(c);
        const long double x = a.v;
        if (!strcmp(name, "sqrt")) return tt_mk(sqrtl(x));
        if (!strcmp(name, "abs")) return a.exact ? tt_int(a.i < 0 ? -a.i : a.i) : tt_mk(fabsl(x));
        if (!strcmp(name, "ln")) return tt_mk(logl(x));
        if (!strcmp(name, "log") || !strcmp(name, "log10")) return tt_mk(log10l(x));
        if (!strcmp(name, "log2")) return tt_mk(log2l(x));
        if (!strcmp(name, "exp")) return tt_mk(expl(x));
        if (!strcmp(name, "sin")) return tt_mk(sinl(x));
        if (!strcmp(name, "cos")) return tt_mk(cosl(x));
        if (!strcmp(name, "tan")) return tt_mk(tanl(x));
        if (!strcmp(name, "floor")) return tt_mk(floorl(x));
        if (!strcmp(name, "ceil")) return tt_mk(ceill(x));
        if (!strcmp(name, "round")) return tt_mk(roundl(x));
        c->err = "unknown function";
        return tt_mk(0);
    }
    c->err = "unexpected character";
    return tt_mk(0);
}

static int tt_fits(__int128 v) { const __int128 lim = (__int128)1 << 120; return v < lim && v > -lim; }

static tt_num tt_pow(tt_calc *c) {
    tt_num b = tt_atom(c);
    tt_ws(c);
    if (*c->p == '^' || (c->p[0] == '*' && c->p[1] == '*')) {
        c->p += *c->p == '^' ? 1 : 2;
        tt_num e = tt_pow(c); /* right-associative */
        if (b.exact && e.exact && e.i >= 0 && e.i < 400) {
            __int128 r = 1;
            int ok = 1;
            for (__int128 k = 0; k < e.i && ok; k++) ok = !__builtin_mul_overflow(r, b.i, &r) && tt_fits(r);
            if (ok) return tt_int(r);
        }
        return tt_mk(powl(b.v, e.v));
    }
    return b;
}

static tt_num tt_term(tt_calc *c) {
    tt_num a = tt_pow(c);
    for (;;) {
        tt_ws(c);
        const char op = *c->p;
        if (op == '*' && c->p[1] != '*') {
            c->p++;
            tt_num b = tt_pow(c);
            __int128 pi;
            a = a.exact && b.exact && !__builtin_mul_overflow(a.i, b.i, &pi) && tt_fits(pi) ? tt_int(pi) : tt_mk(a.v * b.v);
        } else if (op == '/' || op == '%') {
            c->p++;
            tt_num b = tt_pow(c);
            if (b.v == 0) { c->err = "division by zero"; return tt_mk(0); }
            if (op == '%') a = a.exact && b.exact ? tt_int(a.i % b.i) : tt_mk(fmodl(a.v, b.v));
            else a = a.exact && b.exact && a.i % b.i == 0 ? tt_int(a.i / b.i) : tt_mk(a.v / b.v);
        } else return a;
    }
}

static tt_num tt_expr(tt_calc *c) {
    tt_num a = tt_term(c);
    for (;;) {
        tt_ws(c);
        const char op = *c->p;
        if (op != '+' && op != '-') return a;
        c->p++;
        tt_num b = tt_term(c);
        __int128 si;
        const int of = op == '+' ? __builtin_add_overflow(a.i, b.i, &si) : __builtin_sub_overflow(a.i, b.i, &si);
        a = a.exact && b.exact && !of && tt_fits(si) ? tt_int(si) : tt_mk(op == '+' ? a.v + b.v : a.v - b.v);
    }
}

static int tt_calculator(const char *expr, sbuf *out) {
    /* the usual spellings models write: × ÷ − and "x" between numbers */
    sbuf e = {0};
    for (const char *p = expr; *p; p++) {
        if (!strncmp(p, "×", 2)) { sb_puts(&e, "*"); p += 1; }
        else if (!strncmp(p, "÷", 2)) { sb_puts(&e, "/"); p += 1; }
        else if (!strncmp(p, "−", 3)) { sb_puts(&e, "-"); p += 2; }
        else if ((*p == 'x' || *p == 'X') && p > expr && (isdigit((unsigned char)p[-1]) || p[-1] == ' ') && (isdigit((unsigned char)p[1]) || p[1] == ' ')) sb_puts(&e, "*");
        else sb_putn(&e, p, 1);
    }
    tt_calc c = {e.p ? e.p : "", NULL, 0};
    tt_num v = tt_expr(&c);
    tt_ws(&c);
    if (!c.err && *c.p) c.err = "unexpected trailing input";
    if (c.err || isnan((double)v.v) || isinf((double)v.v)) {
        sb_printf(out, "Error: %s in \"%s\".", c.err ? c.err : "not a finite number", expr);
    } else if (v.exact) {
        char d[64];
        int n = 0;
        __int128 x = v.i < 0 ? -v.i : v.i;
        do { d[n++] = (char)('0' + (int)(x % 10)); x /= 10; } while (x);
        sb_printf(out, "%s = %s", expr, v.i < 0 ? "-" : "");
        while (n) sb_putn(out, &d[--n], 1);
    } else {
        sb_printf(out, "%s = %.15Lg", expr, v.v);
    }
    sb_free(&e);
    return 0;
}

/* ------------------------------------------------------------ registry -- */

static const char *TT_TOOLS[][2] = {
    {"wikipedia", "{\"type\":\"function\",\"function\":{\"name\":\"wikipedia\",\"description\":\"Look up a person, place, organisation, "
                  "thing or idea in Wikipedia. Use it for encyclopedic facts: dates, places, numbers, history.\",\"parameters\":"
                  "{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\",\"description\":\"The article to find, e.g. Newcastle upon Tyne\"}},"
                  "\"required\":[\"query\"]}}}"},
    {"web_search", "{\"type\":\"function\",\"function\":{\"name\":\"web_search\",\"description\":\"Search the web. Use it for news, recent "
                   "events, prices, weather, or anything Wikipedia would not have.\",\"parameters\":{\"type\":\"object\",\"properties\":"
                   "{\"query\":{\"type\":\"string\",\"description\":\"A short search query\"}},\"required\":[\"query\"]}}}"},
    {"fetch_url", "{\"type\":\"function\",\"function\":{\"name\":\"fetch_url\",\"description\":\"Read the text of a web page, given its URL.\","
                  "\"parameters\":{\"type\":\"object\",\"properties\":{\"url\":{\"type\":\"string\",\"description\":\"The page's full http(s) URL\"}},"
                  "\"required\":[\"url\"]}}}"},
    {"calculator", "{\"type\":\"function\",\"function\":{\"name\":\"calculator\",\"description\":\"Evaluate arithmetic exactly, e.g. 48213*7919, "
                   "2^20, sqrt(2)/3, 15% of 240 as 0.15*240.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"expression\":"
                   "{\"type\":\"string\",\"description\":\"The expression\"}},\"required\":[\"expression\"]}}}"},
    {"python", "{\"type\":\"function\",\"function\":{\"name\":\"python\",\"description\":\"Run Python 3 code in a sandbox (no network, no "
               "files outside a scratch folder, 10 seconds) and get back what it prints. Use it to test code you wrote or to compute "
               "something; print the results you need.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"code\":{\"type\":\"string\","
               "\"description\":\"The program\"}},\"required\":[\"code\"]}}}"},
};
#define TT_N_TOOLS 5

static int tt_index(const char *name) {
    for (int i = 0; i < TT_N_TOOLS; i++)
        if (name && !strcmp(name, TT_TOOLS[i][0])) return i;
    return -1;
}

/* Tool output is untrusted text spliced into the prompt: break up anything the tokenizer would read as
 * a control token or a template tag (<|...|>, <tool_call>, <tool_response>, <think>), so a web page
 * cannot end the tool turn or forge a system message; and drop invalid UTF-8 (search excerpts arrive with
 * characters cut in half, which the tokenizer refuses). */
static size_t utf8_len(const unsigned char *p, size_t left) {
    const size_t need = p[0] < 0x80 ? 1 : p[0] >= 0xC2 && p[0] < 0xE0 ? 2 : p[0] >= 0xE0 && p[0] < 0xF0 ? 3 : p[0] >= 0xF0 && p[0] < 0xF5 ? 4 : 0;
    if (!need || need > left) return 0;
    for (size_t k = 1; k < need; k++)
        if ((p[k] & 0xC0) != 0x80) return 0;
    /* no overlong forms, UTF-16 surrogates or code points past U+10FFFF */
    if ((p[0] == 0xE0 && p[1] < 0xA0) || (p[0] == 0xED && p[1] >= 0xA0) || (p[0] == 0xF0 && p[1] < 0x90) || (p[0] == 0xF4 && p[1] >= 0x90)) return 0;
    return need;
}

static void tt_sanitise(sbuf *b) {
    if (!b->p) return;
    sbuf u = {0}, o = {0};
    for (size_t i = 0; i < b->n;) { /* valid UTF-8 first, so dropping a byte cannot join a '<' to a tag */
        const size_t len = utf8_len((const unsigned char *)b->p + i, b->n - i);
        if (len) sb_putn(&u, b->p + i, len);
        i += len ? len : 1;
    }
    for (size_t i = 0; i < u.n; i++) {
        const char *p = u.p + i;
        const int ctl = p[0] == '<' && (p[1] == '|' || !strncasecmp(p + 1, "tool_", 5) || !strncasecmp(p + 1, "/tool_", 6) ||
                                        !strncasecmp(p + 1, "think", 5) || !strncasecmp(p + 1, "/think", 6) ||
                                        !strncasecmp(p + 1, "function", 8) || !strncasecmp(p + 1, "/function", 9) ||
                                        !strncasecmp(p + 1, "parameter", 9) || !strncasecmp(p + 1, "/parameter", 10));
        if (ctl) sb_puts(&o, "\xe2\x80\xb9"); /* < becomes ‹ */
        else sb_putn(&o, p, 1);
    }
    if (o.p) o.p[o.n] = 0;
    sb_free(&u);
    sb_free(b);
    *b = o;
}

/* Recent lookups (wikipedia, web_search, fetch_url), so asking again, a regenerate or the same
 * search in another chat skips the network, and the identical result text lets the prefix cache
 * reuse its prefill. Keyed by tool, normalised argument and settings; only results with sources are kept. */
#define TT_CACHE_N 64
static struct { char *key, *val; double at; } tt_cache[TT_CACHE_N];
static int tt_cache_s = 1800; /* how long a result stays fresh; 0: no cache */
static long tt_cache_hits;
static pthread_mutex_t tt_cache_mu = PTHREAD_MUTEX_INITIALIZER;

static char *tt_cache_key(int tool, const char *arg, const char *provider, int max_results, int fetch_cap) {
    sbuf k = {0};
    sb_printf(&k, "%d|%s|%d|%d|", tool, tool == 1 ? tt_provider(provider) : "", tool == 1 ? max_results : 0, tool == 2 ? fetch_cap : 0);
    if (tool == 2) { /* a page: the scheme and host in any case, without its #anchor or a final / */
        const char *path = strstr(arg, "://");
        path = path ? path + 3 : arg;
        path += strcspn(path, "/?#");
        for (const char *p = arg; p < path; p++) { const char c = (char)tolower((unsigned char)*p); sb_putn(&k, &c, 1); }
        sb_putn(&k, path, strcspn(path, "#"));
        if (k.p[k.n - 1] == '/') k.p[--k.n] = 0;
        return k.p;
    }
    int sp = 0;
    for (const char *p = arg; *p; p++) { /* case and spacing do not change a search */
        if (isspace((unsigned char)*p)) { sp = k.n > 0; continue; }
        if (sp) sb_putn(&k, " ", 1);
        sp = 0;
        const char c = (char)tolower((unsigned char)*p);
        sb_putn(&k, &c, 1);
    }
    while (k.n && strchr("?.! ", k.p[k.n - 1])) k.p[--k.n] = 0;
    return k.p;
}

static int tt_cache_get(const char *key, sbuf *out) {
    int hit = 0;
    pthread_mutex_lock(&tt_cache_mu);
    const double now = tg_now();
    for (int i = 0; i < TT_CACHE_N && !hit; i++)
        if (tt_cache[i].key && !strcmp(tt_cache[i].key, key) && now - tt_cache[i].at < tt_cache_s) {
            sb_puts(out, tt_cache[i].val);
            hit = 1;
            tt_cache_hits++;
        }
    pthread_mutex_unlock(&tt_cache_mu);
    return hit;
}

static void tt_cache_put(const char *key, const char *val) {
    pthread_mutex_lock(&tt_cache_mu);
    int slot = 0; /* the same key's, else an empty or the oldest */
    for (int i = 0; i < TT_CACHE_N; i++) {
        if (tt_cache[i].key && !strcmp(tt_cache[i].key, key)) { slot = i; break; }
        if (!tt_cache[i].key || (tt_cache[slot].key && tt_cache[i].at < tt_cache[slot].at)) slot = i;
    }
    free(tt_cache[slot].key);
    free(tt_cache[slot].val);
    tt_cache[slot].key = strdup(key);
    tt_cache[slot].val = strdup(val);
    tt_cache[slot].at = tg_now();
    pthread_mutex_unlock(&tt_cache_mu);
}

/* Run built-in tool `name` with its arguments object (JSON text); the result text into out. */
static void tt_run(const char *name, const char *args_json, const char *provider, int max_results, int fetch_cap, sbuf *out) {
    tg_json *a = tg_json_parse(args_json ? args_json : "{}");
    const char *q = a ? jstr(a, "query") : NULL;
    const int tool = tt_index(name);
    const char *carg = tool == 0 || tool == 1 ? q : tool == 2 && a ? jstr(a, "url") : NULL;
    char *ckey = tt_cache_s > 0 && carg && *carg ? tt_cache_key(tool, carg, provider, max_results, fetch_cap) : NULL;
    if (ckey && tt_cache_get(ckey, out)) {
        fprintf(stderr, "[tg_server] tool cache: %s \"%s\" from cache\n", name, carg);
        free(ckey);
        tg_json_free(a);
        return;
    }
    const size_t out0 = out->n;
    switch (tool) {
    case 0: if (q && *q) tt_wikipedia(q, out); else sb_puts(out, "Error: wikipedia needs a query."); break;
    case 1: if (q && *q) tt_web_search(q, provider, max_results, out); else sb_puts(out, "Error: web_search needs a query."); break;
    case 2: { const char *u = a ? jstr(a, "url") : NULL; if (u) tt_fetch_url(u, fetch_cap, out); else sb_puts(out, "Error: fetch_url needs a url."); break; }
    case 3: {
        const tg_json *e = a ? tg_json_get(a, "expression") : NULL;
        if (e && e->type == TG_JS_STR) tt_calculator(e->str, out);
        else if (e && e->type == TG_JS_NUM) sb_printf(out, "%.15g", e->num);
        else sb_puts(out, "Error: calculator needs an expression.");
        break;
    }
    case 4: { const char *c = a ? jstr(a, "code") : NULL; if (c && *c) tt_python(c, out); else sb_puts(out, "Error: python needs code."); break; }
    default: sb_printf(out, "Error: there is no tool called %s.", name ? name : "(none)");
    }
    tg_json_free(a);
    tt_sanitise(out);
    if (ckey && out->n > out0 && out->p[out0] == '[') tt_cache_put(ckey, out->p + out0);
    free(ckey);
}
