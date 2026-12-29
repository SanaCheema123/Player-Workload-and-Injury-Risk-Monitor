"use strict";
const $ = (s, el = document) => el.querySelector(s);
const state = { source: "demo", team: null, player: null };
const LABEL = { green: "Train as planned", amber: "Ease off", red: "Rest and recover", new: "Building history" };
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

async function api(path, body) {
  const opts = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const res = await fetch(path, opts);
  let data = {};
  try { data = await res.json(); } catch (e) { /* not json */ }
  if (!res.ok) throw new Error(data.error || `request failed (${res.status})`);
  return data;
}

function mark(level) {
  return `<span class="mark ${level}"><span class="dot" aria-hidden="true"></span>${LABEL[level]}</span>`;
}

/* ---------------------------------------------------------------- tabs */
document.querySelectorAll(".tabs button").forEach(b => b.addEventListener("click", () => showTab(b.dataset.tab)));
function showTab(name) {
  document.querySelectorAll(".tabs button").forEach(b => b.setAttribute("aria-selected", b.dataset.tab === name));
  document.querySelectorAll(".tab").forEach(t => t.hidden = t.id !== `tab-${name}`);
  if (name === "results") loadResults();
  if (name === "import" || name === "log") loadClubList();
}

/* ---------------------------------------------------------------- squad */
$("#source").addEventListener("change", e => { state.source = e.target.value; state.player = null; loadTeam(); });
$("#filter").addEventListener("input", renderList);

async function loadTeam() {
  $("#players").innerHTML = `<p class="empty" style="padding:.75rem">Loading players…</p>`;
  $("#detail").innerHTML = `<p class="empty">Choose a player to see the week ahead.</p>`;
  try {
    state.team = await api(`/api/team?source=${state.source}`);
    $("#safety").textContent = state.team.safety;
    $("#asof").textContent = state.team.players.length ? `Latest logs: ${state.team.as_of}` : "";
    renderList();
    if (state.team.players.length) openPlayer(state.team.players[0].name);
    else $("#detail").innerHTML = emptySource();
  } catch (e) {
    $("#players").innerHTML = "";
    $("#detail").innerHTML = `<p class="err">${esc(e.message)}</p>`;
  }
}

function emptySource() {
  if (state.source === "club") return `<h2>No players yet</h2><p class="lead">Add a day on the Log a day tab or import a CSV file on the Import data tab. The monitor needs about four weeks of logs per player before it gives a risk level; until then it suggests a gradual build up.</p>`;
  if (state.source === "soccermon") return `<h2>SoccerMon is not downloaded yet</h2><p class="lead">Run <code>python run.py data --source soccermon</code> and then <code>python run.py train --source soccermon</code>, then reload this page.</p>`;
  return `<h2>No data yet</h2><p class="lead">Run <code>python run.py data</code> first.</p>`;
}

function renderList() {
  const team = state.team;
  if (!team) return;
  const q = $("#filter").value.trim().toLowerCase();
  const groups = { red: [], amber: [], green: [], new: [] };
  team.players.filter(p => p.name.toLowerCase().includes(q)).forEach(p => groups[p.level].push(p));
  let html = "";
  for (const level of ["red", "amber", "green", "new"]) {
    if (!groups[level].length) continue;
    html += `<div class="group">${LABEL[level]} (${groups[level].length})</div>`;
    for (const p of groups[level]) {
      html += `<button class="prow" data-name="${esc(p.name)}" aria-current="${state.player === p.name}">
        <span class="mark ${level}" title="${LABEL[level]}"><span class="dot" aria-hidden="true"></span></span>
        <span>${esc(p.name)}<small>${esc(p.reasons[0] || "Nothing unusual this week")}</small></span>
        <span class="num">${p.acwr == null ? "" : "ACWR " + p.acwr.toFixed(2)}</span></button>`;
    }
  }
  $("#players").innerHTML = html || `<p class="empty" style="padding:.75rem">No players match.</p>`;
  document.querySelectorAll(".prow").forEach(b => b.addEventListener("click", () => openPlayer(b.dataset.name)));
}

async function openPlayer(name) {
  state.player = name;
  renderList();
  try {
    const p = await api(`/api/player?source=${state.source}&name=${encodeURIComponent(name)}`);
    renderPlayer(name, p);
  } catch (e) {
    $("#detail").innerHTML = `<p class="err">${esc(e.message)}</p>`;
  }
}

function renderPlayer(name, p) {
  const s = p.series;
  const level = p.summary.level;
  const week = p.plan.map(d => {
    const caps = d.kind === "rest" ? "" :
      `<span class="cap">up to ${d.max_minutes} min</span>` + (d.max_serves == null ? "" : `<span class="cap">${d.max_serves ? "up to " + d.max_serves + " serves" : "no serving"}</span>`);
    return `<div class="court ${d.kind}"><span class="wd">${d.weekday}</span><span class="dt">${d.date.slice(5)}</span>
      <span class="kind">${esc(d.text)}</span>${caps}</div>`;
  }).join("");
  const modelName = { transformer: "time series transformer", logistic: "logistic regression", rule: "rule of thumb (no trained model yet)" }[p.model];
  const trainedOn = p.model_trained_on !== state.source ? ` trained on the ${p.model_trained_on === "demo" ? "demo club" : p.model_trained_on}` : "";
  $("#detail").innerHTML = `
    <div class="dhead"><h2>${esc(name)}</h2>${mark(level)}</div>
    <p class="headline">${esc(p.headline)}</p>
    ${p.reasons.length ? `<ul class="reasons">${p.reasons.map(r => `<li>${esc(r)}</li>`).join("")}</ul>` : `<p class="lead">Nothing unusual in the last weeks.</p>`}
    <h3>Suggested week</h3>
    <div class="week">${week}</div>
    <div class="charts">
      <div class="chart"><h4>Daily load</h4><p>Minutes times effort. Crosses mark a reported injury.</p><div id="c-load"></div></div>
      <div class="chart"><h4>Load ratio (ACWR)</h4><p>This week against the 4 week average. The band from 0.8 to 1.3 is the usual safe range.</p><div id="c-acwr"></div></div>
      <div class="chart"><h4>Wellness</h4><p>Average of the five daily answers, 1 is worst and 5 is best.</p><div id="c-well"></div></div>
      <div class="chart"><h4>Risk score</h4><p>Model score for the next 7 days. Dashed lines: ease off and rest levels.</p><div id="c-risk"></div></div>
      <div class="chart"><h4>Resting heart rate</h4><p>Beats per minute each morning.</p><div id="c-hr"></div></div>
      <div class="chart"><h4>Sleep</h4><p>Hours per night.</p><div id="c-sleep"></div></div>
    </div>
    <p class="model-note">Scored by the ${modelName}${trainedOn}. Levels: top 20% of scores is ease off, top 7% is rest and recover.</p>`;
  bars($("#c-load"), s.dates, s.load, { marks: s.injury, unit: "" });
  line($("#c-acwr"), s.dates, s.acwr, { band: [0.8, 1.3], min: 0, digits: 2 });
  line($("#c-well"), s.dates, s.wellness, { min: 1, max: 5, digits: 1 });
  line($("#c-risk"), s.dates, s.risk, { min: 0, max: 1, digits: 2, rules: p.thresholds });
  line($("#c-hr"), s.dates, s.resting_hr, { digits: 0, unit: " bpm" });
  line($("#c-sleep"), s.dates, s.sleep_hours, { min: 0, digits: 1, unit: " h" });
}

/* ---------------------------------------------------------------- charts */
const W = 520, H = 170, PAD = { l: 36, r: 10, t: 8, b: 22 };
function frame(values, opts) {
  const v = values.filter(x => x != null);
  let lo = opts.min ?? Math.min(...v), hi = opts.max ?? Math.max(...v);
  if (opts.band) hi = Math.max(hi, opts.band[1] * 1.1);
  if (opts.rules) hi = Math.max(hi, ...opts.rules.map(r => r * 1.05));
  if (!v.length) { lo = 0; hi = 1; }
  if (hi === lo) { hi = lo + 1; }
  const n = values.length;
  const x = i => PAD.l + (n <= 1 ? 0 : i * (W - PAD.l - PAD.r) / (n - 1));
  const y = val => PAD.t + (1 - (val - lo) / (hi - lo)) * (H - PAD.t - PAD.b);
  return { lo, hi, x, y, n };
}
function axes(f, dates, digits) {
  const ticks = [f.lo, (f.lo + f.hi) / 2, f.hi];
  let g = `<g class="axis">`;
  for (const t of ticks) g += `<line x1="${PAD.l}" x2="${W - PAD.r}" y1="${f.y(t)}" y2="${f.y(t)}" stroke="#e6eaef"/><text x="${PAD.l - 4}" y="${f.y(t) + 3}" text-anchor="end">${t.toFixed(digits)}</text>`;
  const step = Math.max(1, Math.floor(dates.length / 4));
  for (let i = 0; i < dates.length; i += step) g += `<text x="${f.x(i)}" y="${H - 6}" text-anchor="middle">${dates[i].slice(5)}</text>`;
  return g + `</g>`;
}
function hover(el, svg, f, dates, values, fmt) {
  const tip = $("#tip");
  const cursor = svg.querySelector(".cursor");
  svg.addEventListener("mousemove", ev => {
    const r = svg.getBoundingClientRect();
    const px = (ev.clientX - r.left) * W / r.width;
    const i = Math.max(0, Math.min(f.n - 1, Math.round((px - PAD.l) / ((W - PAD.l - PAD.r) / Math.max(1, f.n - 1)))));
    cursor.setAttribute("x1", f.x(i)); cursor.setAttribute("x2", f.x(i)); cursor.style.display = "";
    tip.hidden = false;
    tip.textContent = `${dates[i]}: ${values[i] == null ? "not logged" : fmt(values[i])}`;
    tip.style.left = `${ev.clientX + 12}px`; tip.style.top = `${ev.clientY - 30}px`;
  });
  svg.addEventListener("mouseleave", () => { tip.hidden = true; cursor.style.display = "none"; });
}
function line(el, dates, values, opts = {}) {
  if (!values.some(v => v != null)) { el.innerHTML = `<p class="empty">Not measured for this player.</p>`; return; }
  const f = frame(values, opts), d = opts.digits ?? 1;
  let path = "", pen = false;
  values.forEach((v, i) => { if (v == null) { pen = false; return; } path += `${pen ? "L" : "M"}${f.x(i).toFixed(1)},${f.y(v).toFixed(1)}`; pen = true; });
  let extra = "";
  if (opts.band) extra += `<rect x="${PAD.l}" width="${W - PAD.l - PAD.r}" y="${f.y(opts.band[1])}" height="${f.y(opts.band[0]) - f.y(opts.band[1])}" fill="#e3f1e8"/>`;
  (opts.rules || []).forEach((r, k) => extra += `<line x1="${PAD.l}" x2="${W - PAD.r}" y1="${f.y(r)}" y2="${f.y(r)}" stroke="${k ? "#b3261e" : "#a86a12"}" stroke-dasharray="4 3"/>`);
  const dots = values.map((v, i) => v == null ? "" : `<circle cx="${f.x(i)}" cy="${f.y(v)}" r="1.8" fill="#24527a"/>`).join("");
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="line chart">${extra}${axes(f, dates, d)}<path d="${path}" fill="none" stroke="#24527a" stroke-width="2" stroke-linejoin="round"/>${dots}<line class="cursor" y1="${PAD.t}" y2="${H - PAD.b}" stroke="#14202e" stroke-opacity=".35" style="display:none"/></svg>`;
  hover(el, el.querySelector("svg"), f, dates, values, v => v.toFixed(d) + (opts.unit || ""));
}
function bars(el, dates, values, opts = {}) {
  const f = frame(values.map(v => v ?? 0), { min: 0 });
  const bw = Math.max(2, (W - PAD.l - PAD.r) / values.length - 2);
  let g = "";
  values.forEach((v, i) => {
    if (!v) return;
    const top = f.y(v);
    g += `<rect x="${f.x(i) - bw / 2}" y="${top}" width="${bw}" height="${Math.max(0, f.y(0) - top)}" rx="1.5" fill="#24527a"/>`;
  });
  (opts.marks || []).forEach((m, i) => { if (m) g += `<text x="${f.x(i)}" y="${PAD.t + 10}" text-anchor="middle" fill="#b3261e" font-weight="700" font-size="13">✕</text>`; });
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="bar chart">${axes(f, dates, 0)}${g}<line class="cursor" y1="${PAD.t}" y2="${H - PAD.b}" stroke="#14202e" stroke-opacity=".35" style="display:none"/></svg>`;
  hover(el, el.querySelector("svg"), f, dates, values, v => Math.round(v) + " load");
}

/* ---------------------------------------------------------------- log and import */
$("#logform").date.value = new Date().toISOString().slice(0, 10);
$("#logform").addEventListener("submit", async ev => {
  ev.preventDefault();
  const fd = new FormData(ev.target);
  const body = {};
  for (const [k, v] of fd.entries()) body[k] = v;
  body.injury = fd.get("injury") ? 1 : 0;
  const msg = $("#logmsg");
  try {
    await api("/api/log", body);
    msg.className = "ok"; msg.textContent = `Saved ${body.player}, ${body.date}.`;
    loadClubList();
    if (state.source === "club") loadTeam();
  } catch (e) { msg.className = "err"; msg.textContent = e.message; }
});

$("#importbtn").addEventListener("click", async () => {
  const file = $("#csvfile").files[0], msg = $("#importmsg");
  if (!file) { msg.className = "err"; msg.textContent = "Choose a CSV file first."; return; }
  try {
    const text = await file.text();
    const r = await api("/api/import", { csv: text, mode: $("#replace").checked ? "replace" : "merge" });
    msg.className = "ok"; msg.textContent = `Imported ${r.rows} rows for ${r.players} players. Your club now has ${r.total} rows.`;
    loadClubList();
    if (state.source === "club") loadTeam();
  } catch (e) { msg.className = "err"; msg.textContent = e.message; }
});

async function loadClubList() {
  try {
    const t = await api("/api/team?source=club");
    $("#clubplayers").innerHTML = t.players.map(p => `<option value="${esc(p.name)}">`).join("");
    $("#clublist").innerHTML = t.players.length ? `<table><thead><tr><th>Player</th><th>Last log</th><th>Level</th><th></th></tr></thead><tbody>${t.players.map(p =>
      `<tr><td>${esc(p.name)}</td><td>${p.as_of}</td><td>${mark(p.level)}</td><td><button class="secondary" data-remove="${esc(p.name)}">Remove</button></td></tr>`).join("")}</tbody></table>` : `<p class="empty">No players yet.</p>`;
    document.querySelectorAll("[data-remove]").forEach(b => b.addEventListener("click", async () => {
      if (!confirm(`Remove all logs of ${b.dataset.remove}?`)) return;
      await api("/api/club/remove", { player: b.dataset.remove });
      loadClubList();
      if (state.source === "club") loadTeam();
    }));
  } catch (e) { $("#clublist").innerHTML = `<p class="err">${esc(e.message)}</p>`; }
}

/* ---------------------------------------------------------------- results */
async function loadResults() {
  const box = $("#results");
  try {
    const st = await api("/api/status");
    const names = { demo: "Demo club (simulated tennis players)", soccermon: "SoccerMon (real elite women's football)", club: "Your club" };
    let html = "";
    for (const [src, r] of Object.entries(st.evaluation)) {
      const rows = r.models.map(m => {
        const ci = m.auroc_ci || [null, null];
        const pct = v => v == null ? "" : Math.round(v * 100) + "%";
        return `<tr><td>${esc(m.model)}</td><td>${m.auroc == null ? "" : m.auroc.toFixed(3)}</td><td>${ci[0] == null ? "" : ci[0].toFixed(2) + " to " + ci[1].toFixed(2)}</td><td>${m.average_precision == null ? "" : m.average_precision.toFixed(3)}</td><td>${pct(m.caught_top10)}</td></tr>`;
      }).join("");
      html += `<div class="res-block"><h3 style="margin-top:0">${names[src] || src}</h3>
        <p class="lead">Tested on ${r.test_from} to ${r.test_to}: ${r.test_windows} player days from ${r.test_players} players, ${r.injury_weeks} of them followed by an injury within 7 days (${(r.base_rate * 100).toFixed(1)}%).</p>
        <table><thead><tr><th>Model</th><th>AUROC</th><th>95% range</th><th>Average precision</th><th>Injuries caught by top 10% of alerts</th></tr></thead><tbody>${rows}</tbody></table>
        <p><img src="/static/figure/${src}" alt="" style="max-width:100%" onerror="this.remove()"></p></div>`;
    }
    box.innerHTML = html || `<p class="empty">No results yet. Run <code>python run.py evaluate</code>.</p>`;
  } catch (e) { box.innerHTML = `<p class="err">${esc(e.message)}</p>`; }
}

loadTeam();
