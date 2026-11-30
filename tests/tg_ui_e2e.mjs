#!/usr/bin/env node
/* End-to-end checks of the web app as a user sees it: headless Chrome drives the real page served by
 * a live tg_server, sends each case's prompt(s) through the composer, waits for the reply, then reads
 * the rendered page back and checks it. No npm dependencies: it speaks the Chrome DevTools Protocol
 * over Node's built-in WebSocket (Node 22 or newer). Needs Google Chrome or Chromium (--chrome PATH, else
 * $CHROME_BIN, else the macOS app, else google-chrome or chromium on PATH); the cases with tools on
 * need the network.
 *
 *   node tests/tg_ui_e2e.mjs [--base http://127.0.0.1:8080] [--out DIR] [--only id,id] [--chrome PATH] [--photos DIR]
 *
 * Per case it saves thread.html, desktop/phone × light/dark screenshots and result.json under --out
 * (default tests/ui_runs/<timestamp>), and prints one line per case. Exit status 1 if any check fails.
 *
 * Checks: no chat-template or tool markup leaked into the page; thinking collapsed once answered; the
 * expected tool chips; every [n] citation a link to a listed source and no bare [n] when sources
 * exist; no paragraph repeated; maths/code/tables/lists rendered (no raw $$, ``` or | --- |); no
 * horizontal scroll at phone width; no console errors or exceptions; an answer and metrics shown.
 * An image case (a server run with --vision) attaches a picture the page draws, through the composer's
 * own file input, and checks it shows in the user's message, before and after a reload.
 */
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, writeFileSync, rmSync } from "node:fs";
import { delimiter, join } from "node:path";
import { tmpdir } from "node:os";

const args = Object.fromEntries(process.argv.slice(2).reduce((a, x, i, all) => (x.startsWith("--") ? [...a, [x.slice(2), all[i + 1]]] : a), []));
const BASE = args.base || "http://127.0.0.1:8080";
const OUT = args.out || join(process.cwd(), "tests", "ui_runs", new Date().toISOString().replace(/[:.]/g, "-"));
// Chrome: --chrome, else $CHROME_BIN, else the macOS app, else google-chrome or chromium on PATH
const onPath = (name) => (process.env.PATH || "").split(delimiter).map((d) => join(d, name)).find((p) => existsSync(p));
const MAC_CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const CHROME = args.chrome || process.env.CHROME_BIN || (existsSync(MAC_CHROME) ? MAC_CHROME : null)
  || onPath("google-chrome") || onPath("chromium") || MAC_CHROME;
const ONLY = args.only ? new Set(args.only.split(",")) : null;
const T = ["wikipedia", "web_search", "fetch_url", "calculator"];

/* id, turns, state (localStorage "whittle:state" fields), expectations */
const CASES = [
  { id: "newcastle_tools", turns: ["Tell me about Newcastle"], state: { toolsOn: true, effort: "low" }, tools: ["wikipedia"], cites: true, panels: true },
  { id: "mul_calculator", turns: ["What's 48,213 × 7,919?"], state: { toolsOn: true, effort: "low" }, tools: ["calculator"], text: /381,?798,?747/ },
  { id: "fetch_summary", turns: ["Summarise https://en.wikipedia.org/wiki/Ternary_computer in three sentences."], state: { toolsOn: true, effort: "low" }, tools: ["fetch_url"], text: /Setun|trit|balanced ternary|base[- ]3/ },
  { id: "two_sentences", turns: ["Explain ternary weights in two sentences"], state: { toolsOn: false, effort: "low" } },
  { id: "maths", turns: ["Show the working for 17 × 23 using LaTeX, with display equations."], state: { toolsOn: false, effort: "low" }, maths: true },
  { id: "code_preset", turns: ["Write a Python function to merge two sorted lists, with a short example."], state: { toolsOn: false, preset: "code", effort: "medium" }, code: true },
  { id: "table", turns: ["Compare Python and Rust in a markdown table with four rows."], state: { toolsOn: false, effort: "low" }, table: true },
  { id: "nested_list", turns: ["Give me a numbered list of three cities, each with two bullet-point facts nested under it."], state: { toolsOn: false, effort: "low" }, lists: true },
  { id: "multiturn", turns: ["My name is Priya and I live in Leeds.", "What's my name and where do I live?"], state: { toolsOn: false, effort: "low" }, text: /Priya[\s\S]*Leeds|Leeds[\s\S]*Priya/ },
  { id: "image_attach", image: { text: "742", bg: "#ffd400", fg: "#1b3fa0" }, turns: ["What number is written in the image?", "What colour is the background?"],
    state: { toolsOn: false, effort: "low" }, page: /742/, text: /yellow/i, images: 1 },
  /* real files through the file input (--photos DIR: big.jpg, photo.heic, alpha.png, which tg_ui_e2e makes from any photo) */
  { id: "photos", files: ["big.jpg", "photo.heic", "alpha.png"], turns: ["Describe each of the three images in one short line, numbered."],
    state: { toolsOn: false, effort: "low" }, text: /^(?=[\s\S]*(beach|umbrella))(?=[\s\S]*(moon|Apollo|Times))(?=[\s\S]*(truck|trailer))/i, images: 3 },
  { id: "french", turns: ["Explique-moi la photosynthèse en deux phrases."], state: { toolsOn: false, effort: "low" } },
  { id: "spurious_tools", turns: ["write a function to reverse a linked list and then turn it into dict"], state: { toolsOn: true, preset: "code", effort: "medium" }, code: true },
];

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function cdpConnect(port) {
  for (let i = 0; i < 50; i++) {
    try {
      const r = await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: "PUT" });
      if (r.ok) return (await r.json()).webSocketDebuggerUrl;
    } catch {}
    await sleep(200);
  }
  throw new Error("Chrome did not start");
}

function client(wsUrl) {
  const ws = new WebSocket(wsUrl);
  let id = 0;
  const pending = new Map(), listeners = [];
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.id && pending.has(m.id)) { const { res, rej } = pending.get(m.id); pending.delete(m.id); m.error ? rej(new Error(m.error.message)) : res(m.result); }
    else for (const l of listeners) l(m);
  };
  return new Promise((ok) => (ws.onopen = () => ok({
    send: (method, params = {}) => new Promise((res, rej) => { const i = ++id; pending.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method, params })); }),
    on: (f) => listeners.push(f),
    close: () => ws.close(),
  })));
}

const evaluate = async (c, expr) => {
  const r = await c.send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.text + " " + (r.exceptionDetails.exception?.description || ""));
  return r.result.value;
};

/* in-page: send one turn through the composer and wait until it is answered */
const SEND = (text) => `(async () => {
  const ta = document.getElementById("input"); ta.value = ${JSON.stringify(text)};
  ta.dispatchEvent(new Event("input", { bubbles: true }));
  document.getElementById("send").click();
  const t0 = Date.now();
  await new Promise((r) => setTimeout(r, 600));
  while (Date.now() - t0 < 240000) {
    const busy = document.getElementById("send").classList.contains("stop");
    if (!busy) break;
    await new Promise((r) => setTimeout(r, 400));
  }
  return (Date.now() - t0) / 1000;
})()`;

/* in-page: draw a picture (big text on a colour), and attach it through the composer's file input */
const ATTACH = (im) => `(async () => {
  const c = document.createElement("canvas"); c.width = 640; c.height = 400;
  const g = c.getContext("2d"); g.fillStyle = ${JSON.stringify(im.bg)}; g.fillRect(0, 0, 640, 400);
  g.fillStyle = ${JSON.stringify(im.fg)}; g.font = "bold 180px sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
  g.fillText(${JSON.stringify(im.text)}, 320, 200);
  const blob = await new Promise((r) => c.toBlob(r, "image/png"));
  const dt = new DataTransfer(); dt.items.add(new File([blob], "drawn.png", { type: "image/png" }));
  const inp = document.getElementById("imageFile"); inp.files = dt.files;
  inp.dispatchEvent(new Event("change", { bubbles: true }));
  for (let i = 0; i < 50 && !document.querySelector("#atts .att"); i++) await new Promise((r) => setTimeout(r, 100));
  return { attached: document.querySelectorAll("#atts .att").length, button: !document.getElementById("attachBtn").hidden };
})()`;

/* in-page: everything the checks need, read from the rendered DOM */
const INSPECT = `(() => {
  const msgs = [...document.querySelectorAll("#thread .msg.assistant")], last = msgs[msgs.length - 1];
  const body = last ? last.querySelector(".body") : null, text = body ? body.innerText : "";
  const srcs = last ? [...last.querySelectorAll(".sources a.src")].map((a) => a.href) : [];
  const cites = body ? [...body.querySelectorAll("a.cite")].map((a) => a.href) : [];
  /* each block of text once: paragraphs, and list items that hold no paragraph of their own */
  const paras = body ? [...body.querySelectorAll("p, li")].filter((x) => x.tagName === "P" || !x.querySelector("p"))
    .map((p) => p.innerText.trim()).filter((t) => t.length > 80) : [];
  const dup = paras.filter((t, i) => paras.indexOf(t) !== i);
  const think = last ? last.querySelector("details.think") : null;
  return {
    answered: !!text.trim(), text: text.slice(0, 4000),
    page: document.getElementById("thread").innerText,
    thinkShown: !!(think && !think.hidden), thinkOpen: !!(think && !think.hidden && think.open),
    chips: last ? [...last.querySelectorAll(".tchip")].map((c) => c.innerText.replace(/\\s+/g, " ").trim()) : [],
    srcs, cites, bareCites: (text.match(/\\[\\d{1,2}\\]/g) || []).length, dup,
    maths: body ? body.querySelectorAll("math").length : 0, code: body ? body.querySelectorAll(".codeblock").length : 0,
    tables: body ? body.querySelectorAll("table").length : 0, olNested: body ? body.querySelectorAll("li ul, li ol").length : 0,
    metrics: last ? !!(last.querySelector(".speed, .stats") && last.querySelector(".speed, .stats").innerText.trim()) : false,
    error: last ? (last.querySelector(".err") || {}).innerText || "" : "",
    overflowX: document.documentElement.scrollWidth > document.documentElement.clientWidth + 1,
    userImgs: [...document.querySelectorAll("#thread .msg.user .uimgs img")].filter((i) => i.complete && i.naturalWidth > 0).length,
  };
})()`;

/* in-page: after a reload, open the newest saved chat and count the images its user messages show */
const REOPEN = `(async () => {
  const b = document.querySelector("#history .item button.open"); if (!b) return -1;
  b.click(); await new Promise((r) => setTimeout(r, 800));
  return [...document.querySelectorAll("#thread .msg.user .uimgs img")].filter((i) => i.complete && i.naturalWidth > 0).length;
})()`;

function check(cs, r, consoleErrors) {
  const fails = [];
  const leak = r.page.match(/<\/?tool_call>|<\/?think>|<\|im_|<function=|<parameter=|<\/?tool_response>/);
  if (leak) fails.push("leaked markup " + leak[0]);
  if (!r.answered) fails.push("no answer" + (r.error ? ": " + r.error : ""));
  if (r.thinkOpen) fails.push("thinking left open");
  if (!r.metrics) fails.push("no metrics line");
  if (r.dup.length) fails.push("repeated paragraph: " + r.dup[0].slice(0, 60));
  for (const t of cs.tools || []) if (!r.chips.some((c) => c.toLowerCase().includes(t.split("_")[0]) || (t === "fetch_url" && /read page/i.test(c)))) fails.push("missing tool chip " + t);
  if (cs.cites && !r.cites.length) fails.push("no citation links");
  if (r.srcs.length && r.bareCites) fails.push(r.bareCites + " citation(s) not linked to a source");
  for (const h of r.cites) if (!r.srcs.includes(h)) fails.push("citation to an unlisted source " + h);
  if (cs.text && !cs.text.test(r.text)) fails.push("expected text " + cs.text);
  if (cs.page && !cs.page.test(r.page)) fails.push("expected in the conversation " + cs.page);
  if (cs.image && !(r.att && r.att.button && r.att.attached === 1)) fails.push("image not attached through the composer " + JSON.stringify(r.att));
  if (cs.files && !(r.att && r.att.attached === cs.files.length)) fails.push("files not all attached " + JSON.stringify(r.att));
  if (cs.images != null && r.userImgs !== cs.images) fails.push(`${r.userImgs} image(s) shown in the user's messages, expected ${cs.images}`);
  if (cs.images != null && r.reopened !== cs.images) fails.push(`${r.reopened} image(s) after a reload, expected ${cs.images}`);
  if (cs.maths && !r.maths) fails.push("no rendered maths");
  if (cs.code && !r.code) fails.push("no code block");
  if (cs.table && !r.tables) fails.push("no table");
  if (cs.lists && !r.olNested) fails.push("no nested list");
  if (/\$\$|```|^\s*\|\s*-{3}/m.test(r.text)) fails.push("raw markdown or maths visible");
  if (r.overflowX) fails.push("horizontal scroll");
  for (const e of consoleErrors) fails.push("console: " + e.slice(0, 120));
  return fails;
}

async function main() {
  mkdirSync(OUT, { recursive: true });
  const profile = join(tmpdir(), "tg-ui-e2e-" + process.pid);
  const port = 9300 + (process.pid % 500);
  const chrome = spawn(CHROME, ["--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, "--no-first-run",
    "--no-default-browser-check", "--disable-extensions", "--window-size=1440,900", "about:blank"], { stdio: "ignore" });
  let failed = 0;
  try {
    const c = await client(await cdpConnect(port));
    await c.send("Page.enable");
    await c.send("Runtime.enable");
    let consoleErrors = [];
    c.on((m) => {
      if (m.method === "Runtime.exceptionThrown") consoleErrors.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text);
      if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") consoleErrors.push(m.params.args.map((a) => a.value ?? a.description).join(" "));
    });
    for (const cs of CASES) {
      if (ONLY && !ONLY.has(cs.id)) continue;
      consoleErrors = [];
      const dir = join(OUT, cs.id);
      mkdirSync(dir, { recursive: true });
      await c.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
      await c.send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "light" }] });
      await c.send("Page.navigate", { url: BASE + "/" });
      await sleep(1500);
      /* v: the page's state version; without it the page resets toolsOn to its default (on) */
      const state = Object.assign({ v: 2, tools: Object.fromEntries(T.map((t) => [t, true])), preset: "balanced" }, cs.state);
      await evaluate(c, `localStorage.clear(); localStorage.setItem("whittle:state", ${JSON.stringify(JSON.stringify(state))}); true`);
      await c.send("Page.reload");
      await sleep(2000);
      const secs = [];
      let att = null;
      if (cs.files) {
        if (!args.photos) { console.log(`${cs.id.padEnd(16)} SKIP  (needs --photos DIR)`); continue; }
        const doc = await c.send("DOM.getDocument", {});
        const node = await c.send("DOM.querySelector", { nodeId: doc.root.nodeId, selector: "#imageFile" });
        await c.send("DOM.setFileInputFiles", { nodeId: node.nodeId, files: cs.files.map((f) => join(args.photos, f)) });
        await sleep(3000);
        att = await evaluate(c, `({ attached: document.querySelectorAll("#atts .att").length, button: !document.getElementById("attachBtn").hidden })`);
        const shot = await c.send("Page.captureScreenshot", { format: "png" });
        writeFileSync(join(dir, "composer-attached.png"), Buffer.from(shot.data, "base64"));
      }
      if (cs.image) {
        att = await evaluate(c, ATTACH(cs.image));
        const shot = await c.send("Page.captureScreenshot", { format: "png" }); /* the composer holding the image */
        writeFileSync(join(dir, "composer-attached.png"), Buffer.from(shot.data, "base64"));
      }
      for (const turn of cs.turns) secs.push(await evaluate(c, SEND(turn)));
      await sleep(500);
      const r = await evaluate(c, INSPECT);
      r.att = att;
      writeFileSync(join(dir, "thread.html"), await evaluate(c, `document.getElementById("thread").outerHTML`));
      const shots = [["desktop-light", 1440, 900, "light", false], ["desktop-dark", 1440, 900, "dark", false], ["phone-light", 390, 844, "light", true], ["phone-dark", 390, 844, "dark", true]];
      let phoneOverflow = false;
      for (const [name, w, hgt, scheme, mobile] of shots) {
        await c.send("Emulation.setDeviceMetricsOverride", { width: w, height: hgt, deviceScaleFactor: mobile ? 2 : 1, mobile });
        await c.send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: scheme }] });
        await sleep(400);
        if (mobile) phoneOverflow ||= await evaluate(c, `document.documentElement.scrollWidth > document.documentElement.clientWidth + 1`);
        const shot = await c.send("Page.captureScreenshot", { format: "png" });
        writeFileSync(join(dir, name + ".png"), Buffer.from(shot.data, "base64"));
      }
      r.overflowX = r.overflowX || phoneOverflow;
      if (cs.panels) { /* the Debug panel of the reply, then the settings drawer's Server tab, on the real page */
        const dbg = await evaluate(c, `(async () => {
          const b = [...document.querySelectorAll("#thread .msg.assistant .act")].find((x) => /Debug/.test(x.textContent));
          if (!b) return { debug: null };
          b.click(); await new Promise((r) => setTimeout(r, 400));
          const d = document.querySelector("#thread .debug");
          return { debug: d ? d.innerText : null };
        })()`);
        writeFileSync(join(dir, "debug.txt"), String(dbg.debug));
        await c.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
        writeFileSync(join(dir, "debug.png"), Buffer.from((await c.send("Page.captureScreenshot", { format: "png" })).data, "base64"));
        const srv = await evaluate(c, `(async () => {
          document.getElementById("openSettings").click(); await new Promise((r) => setTimeout(r, 300));
          const t = [...document.querySelectorAll("#tabs button, #tabs [role=tab]")].find((x) => /Server/.test(x.textContent));
          if (!t) return { server: null };
          t.click(); await new Promise((r) => setTimeout(r, 1200));
          return { server: document.getElementById("pane").innerText };
        })()`);
        writeFileSync(join(dir, "server_tab.txt"), String(srv.server));
        writeFileSync(join(dir, "server_tab.png"), Buffer.from((await c.send("Page.captureScreenshot", { format: "png" })).data, "base64"));
        for (const [k, re] of [["debug", /Prompt|prefix|Thinking|Tools|MTP/], ["server", /Requests[\s\S]*Prefix cache[\s\S]*Recent requests/]])
          if (!re.test(String(k === "debug" ? dbg.debug : srv.server))) consoleErrors.push(`${k} panel missing or incomplete`);
      }
      if (cs.images != null) {
        await c.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
        await c.send("Page.reload");
        await sleep(2000);
        r.reopened = await evaluate(c, REOPEN);
      }
      const fails = check(cs, r, consoleErrors);
      failed += fails.length > 0;
      writeFileSync(join(dir, "result.json"), JSON.stringify({ id: cs.id, turns: cs.turns, seconds: secs, fails, inspect: r, consoleErrors }, null, 2));
      console.log(`${cs.id.padEnd(16)} ${fails.length ? "FAIL" : "PASS"}  ${secs.map((s) => s.toFixed(1) + "s").join(" + ")}  chips ${r.chips.length}  cites ${r.cites.length}/${r.srcs.length}` +
        (fails.length ? "\n    - " + fails.join("\n    - ") : ""));
    }
    c.close();
  } finally {
    chrome.kill();
    await sleep(300);
    try { rmSync(profile, { recursive: true, force: true }); } catch {}
  }
  console.log(`${failed ? failed + " case(s) failed" : "all passed"} · artifacts in ${OUT}`);
  process.exit(failed ? 1 : 0);
}
main().catch((e) => { console.error(e); process.exit(2); });
