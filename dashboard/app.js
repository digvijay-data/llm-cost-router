// Works in two ways: live against the gateway's API, or as a static page (GitHub Pages) from demo.json.
const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids);
  return e;
};
const usd = (v, d) => "$" + v.toLocaleString("en-US", {
  minimumFractionDigits: d ?? (v && v < 0.01 ? 5 : 2), maximumFractionDigits: d ?? (v && v < 0.01 ? 5 : 2) });
const pct = (v, d = 0) => (v * 100).toFixed(d) + "%";
const int = (v) => v.toLocaleString("en-US");
const day = (s) => new Date(s + "T00:00Z").toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });

const state = { live: false, demo: false, data: null, prompt: "", policy: "balanced" };

async function api(path, options = {}) {
  const token = sessionStorage.getItem("router-token") || "demo-key";
  const r = await fetch(path, { ...options, headers: { Authorization: "Bearer " + token, "Content-Type": "application/json" } });
  if (!r.ok) throw Object.assign(new Error((await r.json().catch(() => ({}))).error?.message || r.statusText), { status: r.status });
  return r.json();
}

function table(columns, rows) {
  const head = el("tr", {}, ...columns.map(([name, , cls]) => el("th", { textContent: name, className: cls || "", scope: "col" })));
  const body = rows.map((r) => el("tr", { className: r._class || "" },
    ...columns.map(([, get, cls]) => el("td", { textContent: get(r), className: cls || "" }))));
  return el("table", {}, el("thead", {}, head), el("tbody", {}, ...body));
}

const NS = "http://www.w3.org/2000/svg";
function svg(tag, attrs, parent, text) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  parent?.append(e);
  return e;
}
function tip(event, text) {
  const t = $("tip");
  t.hidden = !text;
  if (!text) return;
  t.textContent = text;
  const { width, height } = t.getBoundingClientRect();
  t.style.left = Math.min(Math.max(event.clientX + 14, 8), innerWidth - width - 8) + "px";
  t.style.top = Math.max(event.clientY - height - 12, 8) + "px";
}
const niceStep = (max) => {
  const p = 10 ** Math.floor(Math.log10(max / 4));
  return [1, 2, 5, 10].map((m) => m * p).find((s) => max / s <= 5);
};

// ------------------------------------------------------------------ report

function drawReport(r) {
  const t = r.totals, saved = t.baseline - t.cost;
  $("saved").textContent = usd(saved);
  $("saved-note").textContent = t.baseline
    ? `${pct(saved / t.baseline)} less: ${usd(t.cost)} instead of ${usd(t.baseline)}` : "No requests yet";
  const tiles = [
    ["Requests", int(t.requests), t.errors ? `${int(t.errors)} failed` : "none failed"],
    ["Answered from cache", t.requests ? pct(t.cache_hits / t.requests) : "0%", `${int(t.cache_hits)} calls never made`],
    ["Rescued by fallback", int(t.rescued), "answered by a second model"],
    ["Expected quality", t.quality == null ? "n/a" : t.quality.toFixed(2),
      t.baseline_quality == null ? "" : `${t.baseline_quality.toFixed(2)} if all went to the baseline`],
  ];
  $("tiles").replaceChildren(...tiles.map(([k, v, note]) =>
    el("div", {}, el("dt", { textContent: k }), el("dd", { textContent: v }, el("small", { textContent: note })))));
  drawSpend(r.by_day);

  const max = Math.max(...r.by_model.map((m) => m.requests), 1);
  $("models").replaceChildren(...[...r.by_model].sort((a, b) => b.requests - a.requests).map((m) => {
    const bar = el("i");
    bar.style.width = (m.requests / max) * 78 + "%";
    const row = el("div", { className: "bar" }, el("span", { textContent: m.key === "cache" ? "Answer cache" : m.key }),
      el("div", {}, bar, el("b", { textContent: pct(m.requests / t.requests, 1) })));
    row.onpointermove = (e) => tip(e, `${int(m.requests)} requests\npaid ${usd(m.cost)}\nbaseline ${usd(m.baseline)}`);
    row.onpointerleave = () => tip();
    return row;
  }));
}

function drawTeams(rows) {
  $("teams").replaceChildren(table([
    ["Team", (r) => r.key], ["Requests", (r) => int(r.requests), "n"], ["Paid", (r) => usd(r.cost), "n"],
    ["Baseline", (r) => usd(r.baseline), "n"], ["Saved", (r) => (r.baseline ? pct(1 - r.cost / r.baseline) : "n/a"), "n saving"],
    ["Quality", (r) => (r.quality == null ? "n/a" : `${r.quality.toFixed(2)} / ${r.baseline_quality.toFixed(2)}`), "n"],
  ], rows));
}

function drawSpend(days) {
  const box = $("spend");
  box.replaceChildren();
  $("spend-table").replaceChildren(table([["Day", (d) => day(d.key)], ["Requests", (d) => int(d.requests), "n"],
    ["Paid", (d) => usd(d.cost), "n"], ["Baseline", (d) => usd(d.baseline), "n"]], days));
  if (days.length < 2) return box.append(el("p", { className: "muted", textContent: "The chart appears after two days of traffic." }));
  const W = Math.max(box.clientWidth, 320), H = 250, L = 44, R = 96, T = 12, B = 26;
  const top = Math.max(...days.map((d) => Math.max(d.baseline, d.cost))), step = niceStep(top);
  const x = (i) => L + (i * (W - L - R)) / (days.length - 1), y = (v) => H - B - (v / top) * (H - T - B);
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Daily spend, router against baseline" }, box);
  for (let v = 0; v <= top; v += step) {
    svg("line", { class: "grid", x1: L, x2: W - R, y1: y(v), y2: y(v) }, s);
    svg("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, s, "$" + +v.toFixed(2));
  }
  const every = Math.ceil(days.length / (W < 560 ? 4 : 8));
  days.forEach((d, i) => i % every === 0 && svg("text", { x: x(i), y: H - 6, "text-anchor": "middle" }, s, day(d.key)));
  const path = (k) => days.map((d, i) => `${i ? "L" : "M"}${x(i)},${y(d[k])}`).join("");
  svg("path", { d: `${path("cost")}L${x(days.length - 1)},${y(0)}L${x(0)},${y(0)}Z`, fill: "var(--s1)", opacity: 0.1 }, s);
  const last = days.at(-1);
  for (const [k, color, name] of [["baseline", "var(--s2)", "Baseline"], ["cost", "var(--s1)", "Router"]]) {
    svg("path", { d: path(k), fill: "none", stroke: color, "stroke-width": 2, "stroke-linejoin": "round" }, s);
    svg("circle", { cx: x(days.length - 1), cy: y(last[k]), r: 4, fill: color, stroke: "var(--surface)", "stroke-width": 2 }, s);
    svg("text", { class: "strong", x: W - R + 10, y: y(last[k]) + 4 }, s, `${name} ${usd(last[k])}`);
  }
  const cross = svg("line", { class: "grid", y1: T, y2: H - B, visibility: "hidden", style: "stroke:var(--muted)" }, s);
  s.onpointermove = (e) => {
    const b = s.getBoundingClientRect(), px = ((e.clientX - b.left) / b.width) * W;
    const i = Math.min(Math.max(Math.round(((px - L) / (W - L - R)) * (days.length - 1)), 0), days.length - 1), d = days[i];
    cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i)); cross.setAttribute("visibility", "visible");
    tip(e, `${day(d.key)}, ${int(d.requests)} requests\nRouter ${usd(d.cost)}\nBaseline ${usd(d.baseline)}`);
  };
  s.onpointerleave = () => { cross.setAttribute("visibility", "hidden"); tip(); };
}

// ------------------------------------------------------------------ playground

async function route() {
  let d;
  try {
    d = state.live
      ? await api("/v1/route", { method: "POST", body: JSON.stringify({ model: "auto:" + state.policy, messages: [{ role: "user", content: state.prompt }] }) })
      : state.data.examples.find((e) => e.text === state.prompt).policies[state.policy];
  } catch (e) {
    $("verdict").textContent = e.message;
    return $("candidates").replaceChildren();
  }
  const [best] = d.candidates, base = d.candidates.find((c) => c.model === state.data.catalog.baseline);
  const times = base && best !== base ? base.expected_cost_usd / best.expected_cost_usd : 0;
  $("verdict").replaceChildren("Goes to ", el("strong", { textContent: best.model }), times >= 1.05
    ? `, about ${times < 10 ? times.toFixed(1) : int(Math.round(times))}x cheaper than ${base.model}.` : ".");
  $("candidates").replaceChildren(table([
    ["Model", (c) => c.model], ["Expected quality", (c) => c.expected_quality.toFixed(2), "n"],
    ["Expected cost", (c) => usd(c.expected_cost_usd, 5), "n"],
    ["Value minus cost", (c) => (c.expected_value_usd < 0 ? "-" : "") + usd(Math.abs(c.expected_value_usd), 5), "n"],
    ["Answer tokens", (c) => int(c.expected_output_tokens), "n"],
  ], d.candidates.map((c, i) => ({ ...c, _class: i ? "" : "pick" }))));
  document.querySelectorAll("#examples button").forEach((b) => b.setAttribute("aria-pressed", b.textContent === state.prompt));
}

function setupPlayground() {
  const examples = state.data.examples.map((e) => e.text);
  $("examples").replaceChildren(...examples.map((text) => el("button", {
    type: "button", textContent: text, onclick: () => { state.prompt = $("prompt").value = text; route(); } })));
  $("ask").hidden = !state.live;
  if (!state.live) $("ask").style.display = "none";
  $("ask").onsubmit = (e) => { e.preventDefault(); state.prompt = $("prompt").value.trim(); if (state.prompt) route(); };
  $("policy").onchange = (e) => { state.policy = e.target.value; route(); };
  state.prompt = $("prompt").value = examples[3];
  route();
}

// ------------------------------------------------------------------ benchmark and prices

function drawBenchmark(b) {
  const m = b.router_match_top, top = b.single_models[b.top_model], ci = m.quality_vs_top_ci95.map((v) => (v * 100).toFixed(1));
  $("bench-note").textContent = `Measured, not simulated: ${int(b.questions)} benchmark questions that ${Object.keys(b.single_models).length} real models answered in Stanford's HELM. `
    + `Tuned to match ${b.top_model}, the router scored ${m.quality.toFixed(3)} against ${top.quality.toFixed(3)} (difference ${ci[0]} to +${ci[1]} points, 95% interval) and cost ${pct(m.saving)} less.`;
  const box = $("bench");
  box.replaceChildren();
  const W = Math.max(box.clientWidth, 320), H = 330, L = 44, R = 24, T = 14, B = 42;
  const singles = Object.entries(b.single_models).map(([name, v]) => ({ name, ...v }));
  const x = (v) => L + ((Math.log10(v) - Math.log10(0.04)) / (Math.log10(20) - Math.log10(0.04))) * (W - L - R);
  const y = (v) => H - B - ((v - 0.45) / 0.37) * (H - T - B);
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Quality against cost for the router and for single models" }, box);
  for (const v of [0.5, 0.6, 0.7, 0.8]) {
    svg("line", { class: "grid", x1: L, x2: W - R, y1: y(v), y2: y(v) }, s);
    svg("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, s, v.toFixed(1));
  }
  for (const v of [0.1, 1, 10]) svg("text", { x: x(v), y: H - B + 18, "text-anchor": "middle" }, s, "$" + v);
  svg("text", { x: (L + W - R) / 2, y: H - 6, "text-anchor": "middle" }, s, "Cost per 1,000 questions (log scale)");
  svg("text", { x: L, y: T - 2 }, s, "Quality");
  svg("path", { d: b.frontier.router.map((p, i) => `${i ? "L" : "M"}${x(p.usd_per_1k)},${y(p.quality)}`).join(""), fill: "none", stroke: "var(--s1)", "stroke-width": 2, "stroke-linejoin": "round" }, s);
  const dot = (cx, cy, color, r, text) => {
    svg("circle", { cx, cy, r, fill: color, stroke: "var(--surface)", "stroke-width": 2 }, s);
    const hit = svg("circle", { cx, cy, r: 13, fill: "transparent" }, s);
    hit.onpointermove = (e) => tip(e, text);
    hit.onpointerleave = () => tip();
  };
  const place = { "granite-4.0-micro": [10, 14, "start"], "gpt-4.1": [0, 20, "middle"], "gemini-2.5-flash-lite": [10, 14, "start"], "deepseek-v3": [10, 12, "start"],
    "claude-sonnet-4-5": [0, 20, "middle"], "claude-haiku-4-5": [0, 20, "middle"], "gpt-4.1-mini": [9, 15, "start"] };
  for (const p of singles) {
    dot(x(p.usd_per_1k), y(p.quality), "var(--s2)", 5, `${p.name}\nquality ${p.quality.toFixed(3)}\n${usd(p.usd_per_1k)} per 1,000`);
    const [dx, dy, anchor] = place[p.name] || [10, 4, "start"];
    if (W > 620) svg("text", { x: x(p.usd_per_1k) + dx, y: y(p.quality) + dy, "text-anchor": anchor }, s, p.name);
  }
  dot(x(m.usd_per_1k), y(m.quality), "var(--s1)", 6, `Router, tuned to match ${b.top_model}\nquality ${m.quality.toFixed(3)}\n${usd(m.usd_per_1k)} per 1,000`);
  svg("text", { class: "strong", x: x(m.usd_per_1k), y: y(m.quality) - 13, "text-anchor": "middle" }, s, `Router: ${pct(m.saving)} cheaper`);
  const rows = [{ name: "Router, matching the top model", ...m }, { name: "Router, up to 1 point lower", ...b.router_1pt_drop },
    { name: "Router, up to 3 points lower", ...b.router_3pt_drop }, ...singles.reverse()];
  $("bench-table").replaceChildren(table([["Setup", (r) => r.name], ["Quality", (r) => r.quality.toFixed(3), "n"],
    ["Cost per 1,000", (r) => usd(r.usd_per_1k), "n"]], rows));
}

function drawPrices(c) {
  document.querySelectorAll(".baseline-name").forEach((e) => (e.textContent = c.baseline));
  $("upcoming").textContent = c.upcoming.length ? "Announced: " + c.upcoming.map((u) =>
    `${u.model} goes from ${usd(u.now.input)} / ${usd(u.now.output)} to ${usd(u.then.input)} / ${usd(u.then.output)} on ${day(u.from)}. The router switches to the new price on that day.`).join(" ")
    : "USD per 1M tokens, at this moment.";
  $("prices").replaceChildren(table([
    ["Model", (m) => m.id], ["Provider", (m) => m.provider + (m.enabled ? "" : " (no key set)")], ["Input", (m) => usd(m.rates.input), "n"],
    ["Cached input", (m) => usd(m.rates.cached_input, 3), "n"], ["Output", (m) => usd(m.rates.output), "n"],
    ["Quality estimate starts from", (m) => [].concat(m.profile).join(", ") + (m.lift ? ` +${m.lift}` : "")],
  ], c.models.map((m) => ({ ...m, _class: m.enabled ? "" : "off" }))));
}

// ------------------------------------------------------------------ start

async function loadLive(team) {
  return api("/api/report" + (team ? "?team=" + encodeURIComponent(team) : ""));
}

async function start() {
  const demo = await (await fetch("demo.json")).json();
  state.data = demo;
  try {
    const health = await fetch("/healthz");
    if (health.ok && (health.headers.get("content-type") || "").includes("json")) {
      state.demo = (await health.json()).demo;
      state.live = true;
    }
  } catch { /* static page */ }
  if (state.live) {
    try {
      const [report, catalog] = await Promise.all([loadLive(), api("/api/catalog")]);
      state.data = { ...demo, report, catalog };
    } catch (e) {
      if (![401, 403].includes(e.status)) throw e;
      return askToken(e.message);
    }
  }
  const d = state.data;
  $("mode").textContent = state.live && !state.demo ? "Live traffic, last 30 days"
    : "Demo: 30 days of simulated traffic from a fictional grocery company, routed by the real engine at real prices";
  $("team").append(...d.report.by_team.map((t) => el("option", { value: t.key, textContent: t.key })));
  const draw = async () => {
    const team = $("team").value;
    const r = !team ? d.report : state.live ? await loadLive(team) : d.teams[team];
    drawReport(r);
  };
  $("team").onchange = draw;
  drawPrices(d.catalog);
  drawTeams(d.report.by_team);
  await draw();
  drawBenchmark(d.benchmark);
  if (state.live && !state.demo) $("try").remove(); // needs a team key, which the admin page does not have
  else setupPlayground();
  let timer;
  addEventListener("resize", () => { clearTimeout(timer); timer = setTimeout(() => { draw(); drawBenchmark(d.benchmark); }, 150); });
}

function askToken(message) {
  const input = el("input", { type: "password", autocomplete: "off", ariaLabel: "Admin token" });
  const form = el("form", { onsubmit: (e) => { e.preventDefault(); sessionStorage.setItem("router-token", input.value); location.reload(); } },
    el("h2", { textContent: "Admin token" }), el("p", { className: "muted", textContent: `The gateway said: ${message}` }), input, " ", el("button", { textContent: "Open dashboard" }));
  document.querySelector("main").replaceChildren(el("section", {}, form));
}

start().catch((e) => { $("mode").textContent = "Could not load the dashboard: " + e.message; });
