// InkMotion studio – plain JavaScript, no framework.
const $ = (id) => document.getElementById(id);
const DRAW_KEYS = ["style", "detail", "blur", "contrast", "min_length", "simplify", "shade_levels", "hatch_spacing", "stipple_dots"];
const VIDEO_KEYS = ["format", "duration", "fps", "hold", "line_scale", "ink_color", "watermark", "signature", "supplies", "paper_texture", "skin", "hand_style", "shirt", "sleeve_color", "show_original_at_end"];

let project = null;   // current project
let job = null;       // running job
let pollTimer = null;

// ---------------------------------------------------------------- helpers
async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  const data = res.headers.get("content-type")?.includes("json") ? await res.json() : null;
  if (!res.ok) throw new Error(data?.detail || res.statusText);
  return data;
}
const postJSON = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
const fileUrl = (name) => `/api/projects/${project.id}/files/${name}?t=${Date.now()}`;
function say(text) { $("msg").textContent = text || ""; }

function readForm(keys) {
  const out = {};
  for (const k of keys) {
    const el = $(k);
    if (el.type === "checkbox") out[k] = el.checked;
    else if (el.type === "range" || el.type === "number" || k === "fps") out[k] = Number(el.value);
    else out[k] = el.value;
  }
  return out;
}
// video settings, with the "drawing hand" menu turned into show_pen + hand
function videoSettings() {
  const v = readForm(VIDEO_KEYS);
  const d = $("drawer").value;
  v.show_pen = d !== "none";
  v.natural_hand = d === "auto";
  v.hand = v.natural_hand || d === "hand" || d.startsWith("photo:");
  v.hand_photo = d.startsWith("photo:") ? d.slice(6) : "";
  return v;
}
function fillForm(values) {
  if (values && ("show_pen" in values || "hand" in values)) {
    let d = values.show_pen === false ? "none" : values.hand === false ? "pen" : "hand";
    if (d === "hand" && values.hand_photo && hands.some((h) => h.id === values.hand_photo)) d = "photo:" + values.hand_photo;
    if (d === "hand" && (values.natural_hand ?? values.natural_pencil) !== false) d = "auto";
    $("drawer").value = d;
  }
  for (const [k, v] of Object.entries(values || {})) {
    const el = $(k);
    if (!el) continue;
    if (el.type === "checkbox") el.checked = !!v; else el.value = v;
  }
  refreshOutputs();
}
const HINTS = {
  realistic: "Graphite portrait: soft blended tone plus pencil strokes along the form. Works best with a sharp photo (1000 px or more). Give it 40–90 s.",
  pencil: "Loose pencil sketch with flowing shading.",
  oil: "Oil painting: big brush strokes first, then smaller ones for detail. Give it 40–90 s.",
  paint: "Digital illustration: flat colour shapes with ink lines, background left white.",
  ballpoint: "Blue ballpoint pen on notebook paper.",
};
const DRAW_HELP = {
  detail: ["Controls which edges are traced.", "Keeps the strongest shapes.", "Includes faint lines and fine textures, even stray marks."],
  blur: ["Smooths grain before tracing.", "Leaves the image unfiltered.", "Removes more speckles but can soften fine features."],
  contrast: ["Boosts local differences between light and dark areas.", "Leaves contrast unchanged.", "Brings out faint edges and can amplify grain."],
  min_length: ["Filters short marks during tracing.", "Keeps tiny marks such as eyelashes.", "Drops more small marks for a cleaner outline."],
  simplify: ["Smooths bends along each traced line.", "Preserves tight corners and small wiggles.", "Rounds corners and softens small bends."],
  shade_levels: ["Sets how many layers of hatching build up shadows.", "One layer gives lighter shadows.", "Up to four layers deepen dark areas."],
  hatch_spacing: ["Sets the gap between shading strokes.", "Close strokes give denser, darker shading.", "Wide gaps let more paper show through."],
  stipple_dots: ["Limits how many dots can shade the image.", "Up to 1,000 dots give sparse shading.", "Up to 40,000 dots give denser shading and can take longer to draw."],
};
const STYLE_HELP = {
  realistic: "Builds soft graphite tones with fine pencil marks.",
  pencil: "Combines pencil outlines with layered shading.",
  oil: "Builds color with broad brushstrokes first, then smaller ones.",
  paint: "Paints flat areas of color and finishes with ink outlines.",
  ballpoint: "Draws in blue ink on lined paper.",
  outline: "Traces visible edges without shading.",
  ink: "Combines varied line widths with light shading in dark areas.",
  hatch: "Layers angled lines to create shadows.",
  stipple: "Uses more dots in darker areas.",
  single_line: "Joins outlines into one continuous path, including connecting lines between shapes.",
};
function drawingHelp(id, style) {
  if (id === "style") return ["Choose how the image is drawn. " + STYLE_HELP[style]];
  if (style === "oil") {
    if (id === "detail") return ["Sets the size of the final brushstrokes.", "Leaves broader marks.", "Uses smaller strokes for finer features."];
    return ["Oil painting ignores this setting. " + DRAW_HELP[id][0], ...DRAW_HELP[id].slice(1)];
  }
  if (style === "pencil" && id === "shade_levels") {
    return ["Sets how many pencil layers build up shadows.", "Uses up to four layers for lighter shading.", "Uses up to six layers. Settings 3 and 4 give the same depth."];
  }
  return DRAW_HELP[id];
}

// Keep the tooltip outside the scrolling settings panel so it cannot be clipped.
let openTip = null;
function closeTip() {
  if (openTip) openTip.hidden = true;
  openTip = null;
}
document.querySelectorAll(".draw-field label").forEach((label) => {
  const input = label.control;
  const button = document.createElement("button");
  button.type = "button";
  button.className = "draw-help";
  button.textContent = "?";
  button.setAttribute("aria-label", "Help for " + label.textContent);
  label.after(button);
  const tip = document.createElement("div");
  tip.id = input.id + "-help";
  tip.hidden = true;
  tip.className = "draw-tip";
  tip.setAttribute("role", "tooltip");
  document.body.append(tip);
  button.setAttribute("aria-describedby", tip.id);
  input.setAttribute("aria-describedby", tip.id);
  function updateTip() {
    const [text, low, high] = drawingHelp(input.id, $("style").value);
    tip.textContent = text;
    if (!low) return;
    for (const [value, explanation] of [[input.min, low], [input.max, high]]) {
      const row = document.createElement("div");
      const number = document.createElement("strong");
      number.textContent = Number(value).toLocaleString("en-US");
      row.append(number, " — " + explanation);
      tip.append(row);
    }
  }
  updateTip();
  $("style").addEventListener("input", updateTip);
  function showTip() {
    closeTip();
    updateTip();
    openTip = tip;
    tip.hidden = false;
    const rect = button.getBoundingClientRect();
    tip.style.left = Math.max(10, Math.min(rect.left - 18, innerWidth - tip.offsetWidth - 10)) + "px";
    const above = rect.top - tip.offsetHeight - 8;
    tip.style.top = (above >= 10 ? above : rect.bottom + 8) + "px";
  }
  button.addEventListener("pointerenter", (e) => { if (e.pointerType === "mouse") showTip(); });
  button.addEventListener("focus", showTip);
  button.addEventListener("click", showTip);
  function dismiss() {
    if (openTip === tip) closeTip();
  }
  button.addEventListener("pointerleave", (e) => { if (e.pointerType === "mouse") dismiss(); });
  button.addEventListener("blur", dismiss);
});
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeTip(); });
document.addEventListener("pointerdown", (e) => { if (!e.target.closest(".draw-help")) closeTip(); });
document.addEventListener("scroll", closeTip, true);
window.addEventListener("resize", closeTip);

function refreshOutputs() {
  $("styleHint").textContent = HINTS[$("style").value] || "";
  const d = $("drawer").value, hand = currentHand();
  $("skinBox").classList.toggle("hidden", d !== "hand");
  const hasSleeve = d === "hand" || d === "auto" || !!hand;
  $("handStyleBox").classList.toggle("hidden", d !== "auto");
  $("shirtBox").classList.toggle("hidden", !hasSleeve);
  $("sleeveBox").classList.toggle("hidden", !hasSleeve || $("shirt").value !== "cotton");
  $("handEdit").classList.toggle("hidden", !hand);
  if (hand) showHand(hand);
  document.querySelectorAll("output[for]").forEach((o) => (o.textContent = $(o.htmlFor).value));
  document.querySelectorAll(".style-opt").forEach((d) => d.classList.toggle("hidden", !d.dataset.style.split(" ").includes($("style").value)));
  if (project) showStats();
}

// ---------------------------------------------------------------- tabs
function showTab(name) {
  document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".pane").forEach((p) => p.classList.toggle("hidden", p.id !== "tab-" + name));
}
document.querySelectorAll(".tabs button").forEach((b) => (b.onclick = () => showTab(b.dataset.tab)));
$("rate").onchange = () => ($("video").playbackRate = Number($("rate").value));

// ---------------------------------------------------------------- project display
function showProject(p) {
  const switching = project?.id !== p.id;
  const leavingLesson = project?.tutorial && !p.tutorial;
  project = p;
  const guided = !!p.tutorial;
  $("drawingPanel").classList.toggle("hidden", guided);
  $("lessonPanel").classList.toggle("hidden", !guided);
  $("show_original_at_end").closest("label").classList.toggle("hidden", guided);
  $("duration").min = guided ? 180 : 1;
  $("duration").max = guided ? 360 : 600;
  $("durationLabel").textContent = guided ? "Length (180-360 seconds)" : "Video length (seconds)";
  if (guided) {
    $("tutorial").value = p.tutorial;
    $("lessonSteps").replaceChildren(...p.steps.map(text => {
      const item = document.createElement("li");
      item.textContent = text;
      return item;
    }));
  } else if (leavingLesson && !p.video) {
    fillForm(defaults.video_defaults);
  }
  $("projectName").textContent = `${p.name} · ${p.size?.[0]}×${p.size?.[1]}`;
  $("origImg").src = fileUrl(p.image);
  $("cmpA").src = fileUrl(p.image);
  if (p.draw) fillForm(p.draw);
  if (switching && p.video) fillForm({ ...defaults.video_defaults, ...p.video });
  $("audioName").textContent = p.audio_name ? `♪ ${p.audio_name}  ` : "";
  if (p.audio_name) {
    const x = document.createElement("button");
    x.className = "ghost small"; x.textContent = "remove";
    x.onclick = async () => showProject(await api(`/api/projects/${p.id}/audio`, { method: "DELETE" }));
    $("audioName").append(x);
  }
  const processed = !!p.stats;
  if (processed) {
    $("svgImg").src = fileUrl("drawing.png");
    $("cmpB").src = fileUrl("drawing.png");
  } else {
    $("svgImg").removeAttribute("src");
    $("cmpB").removeAttribute("src");
  }
  if (p.outputs?.preview) $("video").src = fileUrl(p.outputs.preview); else $("video").removeAttribute("src");
  $("processBtn").disabled = false;
  $("previewBtn").disabled = $("renderBtn").disabled = !processed || !!job;
  $("downloadBtn").classList.toggle("hidden", !p.outputs?.render);
  $("downloadBtn").href = `/api/projects/${p.id}/export`;
  showStats();
  loadProjects();
}

function showStats() {
  const s = project?.stats;
  const rows = [["Strokes", s ? s.strokes.toLocaleString() : "–"]];
  if (s) {
    for (const [k, n] of Object.entries(s.kinds)) rows.push([`· ${k}`, n.toLocaleString()]);
    rows.push(["Ink length", `${(s.ink_length / 1000).toFixed(1)}k px`]);
  }
  const { duration, fps } = videoSettings();
  const valid = $("duration").checkValidity() && duration > 0;
  rows.push(["Video length", valid ? formatTime(duration) : "—"]);
  rows.push(["Video frames", valid ? (duration * fps).toLocaleString() : "—"]);
  $("stats").innerHTML = rows.map(([a, b]) => `<dt>${a}</dt><dd>${b}</dd>`).join("");
}
function formatTime(seconds) {
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}

$("createTutorial").onclick = async () => {
  $("createTutorial").disabled = true;
  say("");
  try {
    const p = await postJSON("/api/tutorials/" + $("tutorial").value, {});
    showProject(p);
    showTab("drawing");
  } catch (e) { say(e.message); }
  finally { $("createTutorial").disabled = false; }
};

// ---------------------------------------------------------------- upload
async function upload(file) {
  if (!file) return;
  say("");
  const fd = new FormData();
  fd.append("image", file);
  $("projectName").textContent = "Uploading…";
  try {
    const p = await api("/api/projects", { method: "POST", body: fd });
    showProject(p);
    showTab("original");
    await processImage();
  } catch (e) { $("projectName").textContent = ""; say(e.message); }
}
$("imageInput").onchange = (e) => upload(e.target.files[0]);
const drop = $("drop");
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); upload(e.dataTransfer.files[0]); };

$("audioInput").onchange = async (e) => {
  if (!project || !e.target.files[0]) return;
  const fd = new FormData();
  fd.append("audio", e.target.files[0]);
  try { showProject(await api(`/api/projects/${project.id}/audio`, { method: "POST", body: fd })); say(""); }
  catch (err) { say(err.message); }
  e.target.value = "";
};

// ---------------------------------------------------------------- hand photos (shared by all projects)
let hands = [];
function currentHand() {
  const d = $("drawer").value;
  return d.startsWith("photo:") ? hands.find((h) => h.id === d.slice(6)) : null;
}
async function loadHands(select) {
  hands = await api("/api/hands");
  const keep = select || $("drawer").value;
  const sel = $("drawer");
  sel.querySelectorAll("option[data-photo]").forEach((o) => o.remove());
  for (const h of hands) {
    const o = document.createElement("option");
    o.value = "photo:" + h.id;
    o.textContent = "Photo hand: " + h.name;
    o.dataset.photo = "1";
    sel.insertBefore(o, sel.options[1]);
  }
  sel.value = [...sel.options].some((o) => o.value === keep) ? keep : "hand";
  refreshOutputs();
}
function showHand(h) {
  const img = $("handImg");
  const src = `/api/hands/${h.id}/image`;
  if (img.dataset.id !== h.id) { img.src = src + `?t=${Date.now()}`; img.dataset.id = h.id; }
  $("tipDot").style.left = (100 * h.tip[0] / h.size[0]) + "%";
  $("tipDot").style.top = (100 * h.tip[1] / h.size[1]) + "%";
}
$("handImg").onclick = async (e) => {
  const h = currentHand();
  if (!h) return;
  const r = e.target.getBoundingClientRect();
  const x = ((e.clientX - r.left) / r.width) * h.size[0], y = ((e.clientY - r.top) / r.height) * h.size[1];
  try { Object.assign(h, await postJSON(`/api/hands/${h.id}/tip`, { x, y })); showHand(h); }
  catch (err) { say(err.message); }
};
$("handInput").onchange = async (e) => {
  if (!e.target.files[0]) return;
  const fd = new FormData();
  fd.append("image", e.target.files[0]);
  say("Cutting out the hand…");
  try {
    const made = await api("/api/hands", { method: "POST", body: fd });
    await loadHands("photo:" + made[0].id);
    say(made.length > 1 ? `Added ${made.length} hands. Pick one in the Drawing hand menu.` : "Hand added.");
  } catch (err) { say(err.message); }
  e.target.value = "";
};
$("handDelete").onclick = async () => {
  const h = currentHand();
  if (!h || !confirm(`Delete the hand photo "${h.name}"?`)) return;
  try { await api(`/api/hands/${h.id}`, { method: "DELETE" }); await loadHands("hand"); }
  catch (err) { say(err.message); }
};

// ---------------------------------------------------------------- process / render
async function processImage() {
  if (!project) return;
  $("processBtn").disabled = true;
  $("processBtn").textContent = "Analysing… (painting styles take up to a minute)";
  say("");
  try {
    showProject(await postJSON(`/api/projects/${project.id}/process`, readForm(DRAW_KEYS)));
    showTab("drawing");
  } catch (e) { say(e.message); }
  $("processBtn").disabled = false;
  $("processBtn").textContent = "Analyse image";
}
$("processBtn").onclick = processImage;

let renderStarted = null;
async function startJob(kind) {
  say("");
  if (!$("duration").reportValidity()) return;
  try {
    job = await postJSON(`/api/projects/${project.id}/${kind}`, videoSettings());
    renderStarted = null;
    $("previewBtn").disabled = $("renderBtn").disabled = true;
    $("jobBox").classList.remove("hidden");
    $("jobEta").textContent = "";
    poll();
  } catch (e) { say(e.message); }
}
$("previewBtn").onclick = () => startJob("preview");
$("renderBtn").onclick = () => startJob("render");
$("cancelBtn").onclick = () => job && api(`/api/jobs/${job.id}/cancel`, { method: "POST" });

async function poll() {
  clearTimeout(pollTimer);
  try { job = await api(`/api/jobs/${job.id}`); } catch (e) { say(e.message); return; }
  $("bar").style.width = `${job.progress * 100}%`;
  if (job.state === "rendering") {
    renderStarted ??= performance.now();
    const elapsed = (performance.now() - renderStarted) / 1000;
    if (elapsed >= 3 && job.progress > 0 && job.progress < 1) {
      const remaining = Math.ceil(elapsed * (1 - job.progress) / job.progress);
      $("jobEta").textContent = `Estimated processing time left: ${formatTime(remaining)}`;
    } else {
      $("jobEta").textContent = job.progress === 1 ? "Finishing video…" : "";
    }
  }
  $("jobText").textContent = `${job.kind === "preview" ? "Preview" : "Final video"}: ${job.state} ${Math.round(job.progress * 100)}%`;
  if (["pending", "rendering"].includes(job.state)) { pollTimer = setTimeout(poll, 700); return; }
  const done = job;
  job = null;
  $("jobBox").classList.add("hidden");
  if (done.state === "failed") say(done.error);
  if (done.state === "cancelled") say("Cancelled.");
  if (done.project_id === project?.id) {
    showProject(await api(`/api/projects/${project.id}`));
    if (done.state === "completed") {
      showTab("preview");
      if (done.kind === "render") { $("video").src = fileUrl(done.result); }
      $("video").playbackRate = Number($("rate").value);
      $("video").play().catch(() => {});
    }
  }
}

// ---------------------------------------------------------------- project list
async function loadProjects() {
  const list = await api("/api/projects");
  $("projects").innerHTML = "";
  for (const p of list) {
    const li = document.createElement("li");
    li.className = p.id === project?.id ? "active" : "";
    li.innerHTML = `<img src="/api/projects/${p.id}/files/${p.image}"><span class="name"></span><button class="del" title="Delete">✕</button>`;
    li.querySelector(".name").textContent = p.name;
    const st = document.createElement("span");
    st.className = "status"; st.textContent = p.status;
    li.querySelector(".name").append(st);
    li.onclick = () => { say(""); showProject(p); showTab(p.stats ? "drawing" : "original"); };
    li.querySelector(".del").onclick = async (e) => {
      e.stopPropagation();
      if (!confirm(`Delete project "${p.name}"?`)) return;
      await api(`/api/projects/${p.id}`, { method: "DELETE" });
      if (project?.id === p.id) location.reload(); else loadProjects();
    };
    $("projects").append(li);
  }
}

// ---------------------------------------------------------------- theme + init
function setTheme(t) { document.documentElement.dataset.theme = t; localStorage.theme = t; }
$("themeBtn").onclick = () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
setTheme(localStorage.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));

document.querySelectorAll("input, select").forEach((el) => el.addEventListener("input", refreshOutputs));

let defaults = null;
$("resetBtn").onclick = () => {
  const style = $("style").value;
  fillForm({ ...defaults.draw_defaults, style });
  if (project) processImage();
};

(async function init() {
  const opt = await api("/api/options");
  defaults = opt;
  const groups = new Map();
  for (const [key, item] of Object.entries(opt.tutorials || {})) {
    if (!groups.has(item.group)) {
      const group = document.createElement("optgroup");
      group.label = item.group;
      groups.set(item.group, group);
      $("tutorial").append(group);
    }
    groups.get(item.group).append(new Option(item.name, key));
  }
  $("tutorialPicker").classList.toggle("hidden", !groups.size);
  fillForm(opt.draw_defaults);
  fillForm(opt.video_defaults);
  await loadHands().catch(() => {});
  loadProjects();
})();
