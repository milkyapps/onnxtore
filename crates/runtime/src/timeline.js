// The timeline of the report: what each thread, the GPU and the data moving
// between them did, and when. It reads `data.timeline` and the helpers of the
// script before it.
(() => {
"use strict";
const timeline = data.timeline;
const section = byId("timeline");
if (!timeline || !timeline.start.length) return;
section.hidden = false;

// ---- The events, from the columns the runtime wrote ----------------------------------------

const unit = timeline.unit;
const count = timeline.start.length;
const starts = new Float64Array(count);
const lengths = new Float64Array(count);
{
  let at = 0;
  for (let i = 0; i < count; i++) {
    at += timeline.start[i];
    starts[i] = at * unit;
    lengths[i] = timeline.duration[i] * unit;
  }
}
const laneOf = Uint16Array.from(timeline.lane);
const kindOf = Uint32Array.from(timeline.kind);
const noteOf = new Uint32Array(count);
const bytesOf = new Float64Array(count);
for (let j = 0; j < timeline.notes.length; j += 2) noteOf[timeline.notes[j]] = timeline.notes[j + 1];
for (let j = 0; j < timeline.bytes.length; j += 2) bytesOf[timeline.bytes[j]] = timeline.bytes[j + 1];

const kinds = timeline.kinds.map(entry => {
  const [model, op, shapes] = entry || ["", "", []];
  const operands = named(shapes).map(([name, size]) => `${name}=${size}`).join(" ");
  return { model: short(model), op, operands, text: `${short(model)} ${op} ${operands}`.toLowerCase() };
});
const bytesText = n => n >= 1e9 ? (n / 1e9).toFixed(2) + " GB" : n >= 1e6 ? (n / 1e6).toFixed(1) + " MB"
  : n >= 1e3 ? (n / 1e3).toFixed(0) + " KB" : Math.round(n) + " B";

// What a bar says of itself: a first line, and then rows of fields, each row beginning with
// what it is (the runtime writes them, see `timings.rs`).
const shaders = timeline.shaders || [];
const shaderOp = id => /^\/\/ runtime\.(\S+)/.exec(shaders[id] || "")?.[1] || "";
const summaryOf = i => noteOf[i] ? timeline.texts[noteOf[i]].split("\n", 1)[0] : "";
const rowsOf = i => noteOf[i]
  ? timeline.texts[noteOf[i]].split("\n").slice(1).map(line => line.split("\t")) : [];

// ---- What each kind of work is called, and its colour ----------------------------------------

const COLOURS = {
  "Matrix products": "#3d6df2", "Convolutions": "#7c4de8", "Copies and layout": "#12a594",
  "Reductions": "#c9a400", "Element-wise": "#59a9e8", "Bookkeeping": "#8a9099",
  "GPU call (CPU waits)": "#d6336c",
  "Plan": "#94a3b8", "Compile shaders": "#64748b", "Upload": "#f59e0b", "Allocate": "#84cc16",
  "Record": "#a855f7", "Submit": "#ec4899", "Wait for GPU": "#ef4444", "Read back": "#f97316",
  "GPU working": "#16a34a", "Model run": "#475569",
};
const LAYOUT = new Set(["permute", "slice", "cat", "take", "expand", "repeat", "update_slice", "gather_nd",
  "scatter_nd", "gather_block_quantized", "pad", "split", "reshape", "squeeze_dims", "unsqueeze_dims", "shape"]);
const REDUCTIONS = new Set(["softmax", "mean_dim", "sum_dim", "argmin", "layer_norm"]);
const BOOKKEEPING = new Set(["retain", "release", "constant", "weight", "tensor_new", "tensor_read",
  "load_weights", "full", "range"]);
const PHASES = { plan: "Plan", compile: "Compile shaders", upload: "Upload", allocate: "Allocate",
  record: "Record", submit: "Submit", wait: "Wait for GPU", read: "Read back", gpu: "GPU working" };
const categoryOf = (group, op) => {
  if (group === "models") return "Model run";
  if (group === "host" || group === "device" || group === "movement") return PHASES[op] || "Bookkeeping";
  if (op === "wgpu_run") return "GPU call (CPU waits)";
  if (op === "matmul" || op === "matmul_nbits") return "Matrix products";
  if (op === "conv" || op === "conv_transpose") return "Convolutions";
  if (LAYOUT.has(op)) return "Copies and layout";
  if (REDUCTIONS.has(op)) return "Reductions";
  if (BOOKKEEPING.has(op)) return "Bookkeeping";
  return "Element-wise";
};
const hash = text => { let h = 7; for (const c of text) h = (h * 31 + c.charCodeAt(0)) >>> 0; return h; };
const hue = text => `hsl(${hash(text) % 360} 55% 48%)`;
const isLight = colour => {
  const m = /^#(..)(..)(..)$/.exec(colour);
  if (!m) return false;
  const [r, g, b] = m.slice(1).map(h => parseInt(h, 16));
  return 0.299 * r + 0.587 * g + 0.114 * b > 165;
};

// ---- The lanes -------------------------------------------------------------------------------

const GROUPS = [["Models", "models"], ["CPU", "cpu"], ["Workers", "worker"], ["GPU host", "host"],
  ["GPU device", "device"], ["Data movement", "movement"]];
const groupOf = name => name === "Models" ? "models" : name === "CPU" ? "cpu" : name === "GPU host" ? "host"
  : name === "GPU device" ? "device" : name === "Data movement" ? "movement" : "worker";
const ranked = timeline.lanes.map((name, id) => ({
  id, name, group: groupOf(name),
  order: { models: 0, cpu: 1, host: 100, device: 101, movement: 102 }[groupOf(name)] ?? 2 + Number(name.split(" ")[1]) / 100,
}));
ranked.sort((a, b) => a.order - b.order);
const lanes = ranked.map(lane => ({
  ...lane,
  label: lane.group === "cpu" ? "CPU thread" : lane.name,
  about: {
    models: "The compiled models, each from the start of one run to its end.",
    cpu: "The thread that runs the models. Each runtime call of 1 µs or more is a bar; shorter ones are only counted, as the grey line under the lane.",
    worker: "A thread of the pool, showing its part of an operation that threads share.",
    host: "The CPU preparing work for the GPU and waiting for it: planning, uploading, allocating, recording, submitting, waiting, reading back.",
    device: "The GPU, from the submission of its work to its results being ready. It includes the GPU waking up as well as its shaders running.",
    movement: "Data going to the GPU and coming back, with its size and speed.",
  }[lane.group],
}));
const laneById = new Map(lanes.map(lane => [lane.id, lane]));
for (const lane of lanes) lane.list = [];
for (let i = 0; i < count; i++) laneById.get(laneOf[i])?.list.push(i);
let domain = data.wall;
for (const lane of lanes) {
  const n = lane.list.length;
  lane.count = n;
  lane.index = Int32Array.from(lane.list);
  lane.list = null;
  lane.maxEnd = new Float64Array(n);
  lane.row = new Uint8Array(n);
  const rowEnds = [];
  let top = -Infinity;
  for (let p = 0; p < n; p++) {
    const i = lane.index[p];
    const end = starts[i] + lengths[i];
    top = Math.max(top, end);
    lane.maxEnd[p] = top;
    // Bars whose ends and starts only touch, within the rounding of the columns,
    // share a row.
    let row = rowEnds.findIndex(until => until <= starts[i] + 2 * unit);
    if (row < 0) { row = rowEnds.length; rowEnds.push(0); }
    rowEnds[row] = end;
    lane.row[p] = Math.min(row, 5);
  }
  lane.rows = Math.max(1, Math.min(rowEnds.length, 6));
  lane.busy = lane.index.reduce((total, i) => total + lengths[i], 0);
  if (n) domain = Math.max(domain, top);
  lane.category = kinds.map(kind => categoryOf(lane.group, kind.op));
}
const small = { bin: timeline.small.bin, list: timeline.small.bins };

// What each step of a GPU call, part on a worker and move of data belongs to: the call of the
// CPU thread it began inside.
const parentOf = new Int32Array(count).fill(-1);
{
  const cpu = lanes.find(lane => lane.group === "cpu");
  const slack = 2 * unit;
  for (const lane of cpu ? lanes : []) {
    if (!["host", "device", "worker", "movement"].includes(lane.group)) continue;
    let p = 0;
    for (let q = 0; q < lane.count; q++) {
      const i = lane.index[q];
      while (p < cpu.count && starts[cpu.index[p]] + lengths[cpu.index[p]] + slack < starts[i]) p++;
      if (p < cpu.count && starts[cpu.index[p]] <= starts[i] + slack) parentOf[i] = cpu.index[p];
    }
  }
}
const busyLanes = lanes.filter(lane => lane.count);
const visible = Object.fromEntries(GROUPS.map(([, group]) => [group, true]));
const present = group => lanes.some(lane => lane.group === group && lane.count);

// ---- The page -----------------------------------------------------------------------------------

const canvas = element("canvas", { id: "tl-main", tabindex: "0", role: "img",
  "aria-label": "Timeline of the run. Scroll to zoom, drag to pan, shift and drag to measure." });
const mini = element("canvas", { id: "tl-mini", "aria-hidden": "true" });
const ctx = canvas.getContext("2d");
const mctx = mini.getContext("2d");
const colourMode = element("select", { "aria-label": "Colour by" },
  element("option", { value: "work" }, "Colour by kind of work"),
  element("option", { value: "operation" }, "Colour by operation"),
  element("option", { value: "model" }, "Colour by model"));
const search = element("input", { type: "search", placeholder: "Highlight an operation, model or shape",
  "aria-label": "Highlight" });
const button = (text, title, action) => {
  const node = element("button", { type: "button", title }, text);
  node.addEventListener("click", action);
  return node;
};
const detail = element("section", { class: "tl-detail", hidden: "" });
const arrowsMode = element("select", { "aria-label": "Arrows" },
  element("option", { value: "auto" }, "Arrows when zoomed in"),
  element("option", { value: "always" }, "Arrows always"),
  element("option", { value: "never" }, "No arrows"));
const legend = element("div", { class: "tl-legend" });
const stats = element("div", { class: "tl-stats" });
const chips = element("div", { class: "tl-chips" });
for (const [name, group] of GROUPS) {
  if (!present(group)) continue;
  const box = element("input", { type: "checkbox" });
  box.checked = true;
  box.addEventListener("change", () => { visible[group] = box.checked; resize(); });
  chips.append(element("label", {}, box, name));
}
section.append(
  element("h2", {}, "Timeline"),
  element("p", {}, "What ran where, and when. Scroll to zoom, drag to pan, and shift and drag to measure a span; " +
    "double-click a bar to zoom to it. Click a bar for what it did: the shaders it ran, the tensors it " +
    "moved and where they came from, and what called it. Arrows show what called what once there are " +
    "few enough in view. Under the lanes, the numbers are worked out for what is in view, or for the " +
    "span you measured."),
  element("div", { class: "tl-toolbar" },
    button("Fit all", "Show the whole run (0)", () => fit()),
    button("−", "Zoom out (−)", () => zoomAt(center(), 1.6)),
    button("+", "Zoom in (+)", () => zoomAt(center(), 1 / 1.6)),
    button("To measured span", "Zoom to the span measured with shift and drag", () => { if (selection) show(selection.a, selection.b); }),
    button("Clear", "Forget the measured span and the selected bar (Esc)", () => clear()),
    colourMode, arrowsMode, search),
  chips,
  element("div", { class: "tl-stage" }, canvas),
  element("div", { class: "tl-stage tl-mini" }, mini),
  detail,
  legend,
  stats);

// ---- The view ---------------------------------------------------------------------------------

const GUTTER = 118, RULER = 30, ROW = 20, HEIGHT = 16, PAD = 5, STRIP = 5, MINI = 56;
let width = 0, height = 0, ratio = 1;
let view = { a: 0, b: domain };
let selection = null;      // the span measured, { a, b }
let chosen = null;         // the bar selected, { lane, p, i }
let hover = null;          // the bar under the pointer
let pointer = null;        // the pointer's place on the canvas, { x, y }
let matches = null;        // which kinds the search finds, or null for all
let mode = "work";

const plotWidth = () => Math.max(10, width - GUTTER - 10);
const scale = () => plotWidth() / (view.b - view.a);
const timeAt = x => view.a + (x - GUTTER) / scale();
const xAt = t => GUTTER + (t - view.a) * scale();
const center = () => GUTTER + plotWidth() / 2;

const clamp = () => {
  const least = 2000, most = domain * 1.06;
  const wide = Math.min(Math.max(view.b - view.a, least), most);
  const a = Math.min(Math.max(view.a, -domain * 0.03), domain * 1.03 - wide);
  view = { a, b: a + wide };
};
const zoomAt = (x, factor) => {
  const t = timeAt(x);
  view = { a: t - (t - view.a) * factor, b: t + (view.b - t) * factor };
  changed();
};
const show = (a, b) => {
  const margin = Math.max((b - a) * 0.05, 1000);
  view = { a: a - margin, b: b + margin };
  changed();
};
const fit = () => { view = { a: -domain * 0.01, b: domain * 1.01 }; changed(); };
const clear = () => { selection = null; chosen = null; detail.hidden = true; changed(); };

let drawing = false, counting = 0;
const invalidate = () => {
  if (drawing) return;
  drawing = true;
  requestAnimationFrame(() => { drawing = false; draw(); });
};
const changed = () => {
  clamp();
  invalidate();
  clearTimeout(counting);
  counting = setTimeout(summarize, 90);
};

const shown = () => lanes.filter(lane => visible[lane.group] && lane.count);
const layout = () => {
  let y = RULER;
  for (const lane of shown()) {
    lane.y = y;
    lane.h = lane.rows * ROW + 2 * PAD + (lane.group === "cpu" ? STRIP : 0);
    y += lane.h;
  }
  return y + 6;
};

const resize = () => {
  ratio = window.devicePixelRatio || 1;
  width = canvas.parentElement.clientWidth;
  height = layout();
  for (const [node, h] of [[canvas, height], [mini, MINI]]) {
    node.width = Math.round(width * ratio);
    node.height = Math.round(h * ratio);
    node.style.height = h + "px";
  }
  density = null;
  invalidate();
};
new ResizeObserver(() => { if (canvas.parentElement.clientWidth !== width) resize(); })
  .observe(canvas.parentElement);

// ---- Colours ------------------------------------------------------------------------------------

const colours = () => {
  for (const lane of lanes) {
    lane.fill = kinds.map((kind, k) => {
      const phase = lane.group === "host" || lane.group === "device" || lane.group === "movement";
      if (mode === "model" && lane.group !== "models") return hue(kind.model);
      if (mode === "operation" && !phase && lane.group !== "models") return hue(kind.op);
      if (lane.group === "models") return mode === "work" ? COLOURS["Model run"] : hue(kind.model);
      return COLOURS[lane.category[k]] || "#8a9099";
    });
    lane.ink = lane.fill.map(fill => isLight(fill) ? "#111" : "#fff");
  }
  const used = new Map();
  if (mode === "work") {
    for (const lane of busyLanes) for (const category of new Set(lane.category)) {
      if (lane.group !== "models" || category === "Model run") used.set(category, COLOURS[category]);
    }
    legend.replaceChildren(...[...used].filter(([name]) => lanesUse(name))
      .map(([name, colour]) => element("span", {}, element("i", { style: `background:${colour}` }), name)));
  } else {
    legend.replaceChildren(element("span", {}, mode === "model"
      ? "Each model has a colour of its own." : "Each operation has a colour of its own; the GPU's work keeps its colours."));
  }
};
// Whether any event of the run is of a kind of work.
const lanesUse = name => busyLanes.some(lane => lane.index.some((i) => lane.category[kindOf[i]] === name));

// ---- Drawing --------------------------------------------------------------------------------------

const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const step = wanted => {
  const power = 10 ** Math.floor(Math.log10(wanted));
  return [1, 2, 5, 10].map(m => m * power).find(s => s >= wanted);
};
const tick = (t, size) => {
  const [divisor, suffix] = size >= 1e9 ? [1e9, " s"] : size >= 1e6 ? [1e6, " ms"] : size >= 1e3 ? [1e3, " µs"] : [1, " ns"];
  return (Math.round(t / divisor) || 0).toLocaleString("en-US") + suffix;
};

// The positions of a lane's events that can be seen between `a` and `b`.
const range = (lane, a, b) => {
  let lo = 0, hi = lane.count;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (lane.maxEnd[mid] > a) hi = mid; else lo = mid + 1; }
  const first = lo;
  hi = lane.count;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (starts[lane.index[mid]] >= b) hi = mid; else lo = mid + 1; }
  return [first, lo];
};
const label = (lane, i) => {
  const kind = kinds[kindOf[i]];
  if (lane.group === "models") return kind.model;
  if (lane.group === "movement") return `${kind.op === "read" ? "read back" : kind.op} ${bytesText(bytesOf[i])}`;
  return kind.op;
};

let density = null;
const draw = () => {
  const ink = css("--ink"), muted = css("--muted"), line = css("--line"), surface = css("--surface");
  const accent = css("--bar");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.fillStyle = surface;
  ctx.fillRect(0, 0, width, height);
  ctx.font = "11px system-ui, -apple-system, sans-serif";
  ctx.textBaseline = "alphabetic";
  const pw = plotWidth(), k = scale(), right = GUTTER + pw;
  const grid = step(90 / k);

  // The lanes' stripes.
  const rows = shown();
  rows.forEach((lane, n) => {
    if (n % 2 === 0) { ctx.fillStyle = line; ctx.globalAlpha = 0.35; ctx.fillRect(0, lane.y, width, lane.h); ctx.globalAlpha = 1; }
  });

  ctx.save();
  ctx.beginPath();
  ctx.rect(GUTTER, 0, pw + 10, height);
  ctx.clip();

  // The grid and the ruler.
  ctx.strokeStyle = line;
  ctx.fillStyle = muted;
  ctx.lineWidth = 1;
  for (let t = Math.ceil(view.a / grid) * grid; t <= view.b; t += grid) {
    const x = Math.round(xAt(t)) + 0.5;
    ctx.beginPath(); ctx.moveTo(x, RULER - 6); ctx.lineTo(x, height); ctx.stroke();
    ctx.fillText(tick(t, grid), x + 4, RULER - 10);
  }
  ctx.globalAlpha = 0.5;
  for (let t = Math.ceil(view.a / (grid / 5)) * (grid / 5); t <= view.b; t += grid / 5) {
    const x = Math.round(xAt(t)) + 0.5;
    ctx.beginPath(); ctx.moveTo(x, RULER - 3); ctx.lineTo(x, RULER); ctx.stroke();
  }
  ctx.globalAlpha = 1;

  // The events.
  const covered = new Float32Array(Math.ceil(pw) + 2);
  const longest = new Int32Array(covered.length);
  const lengthOf = new Float64Array(covered.length);
  for (const lane of rows) {
    const [first, last] = range(lane, view.a, view.b);
    covered.fill(0); lengthOf.fill(0);
    for (let p = first; p < last; p++) {
      const i = lane.index[p], k0 = kindOf[i];
      const x = xAt(starts[i]), w = lengths[i] * k;
      const y = lane.y + PAD + lane.row[p] * ROW + (ROW - HEIGHT) / 2;
      if (x > right || x + w < GUTTER) continue;
      const dim = matches && !matches[k0];
      if (w >= 1) {
        ctx.globalAlpha = dim ? 0.15 : 1;
        ctx.fillStyle = lane.fill[k0];
        ctx.fillRect(x, y, Math.max(w - (w > 3 ? 0.6 : 0), 1), HEIGHT);
        if (w > 44) {
          const from = Math.max(x, GUTTER), to = Math.min(x + w, right);
          const text = label(lane, i);
          const room = Math.floor((to - from - 8) / 6.1);
          if (room >= 3) {
            ctx.fillStyle = lane.ink[k0];
            ctx.fillText(text.length > room ? text.slice(0, room - 1) + "…" : text, from + 4, y + 12);
          }
        }
      } else {
        const column = Math.max(0, Math.floor(x - GUTTER));
        covered[column] += dim ? w * 0.15 : w;
        if (lengths[i] > lengthOf[column]) { lengthOf[column] = lengths[i]; longest[column] = i; }
      }
    }
    ctx.globalAlpha = 1;
    // What was too narrow, as one column of the colour of the longest bar there.
    for (let column = 0; column < covered.length; column++) {
      if (!covered[column]) continue;
      const i = longest[column];
      ctx.globalAlpha = 0.3 + 0.7 * Math.min(1, covered[column]);
      ctx.fillStyle = lane.fill[kindOf[i]];
      const row = rowOf(lane, i);
      ctx.fillRect(GUTTER + column, lane.y + PAD + row * ROW + (ROW - HEIGHT) / 2, 1, HEIGHT);
    }
    ctx.globalAlpha = 1;
  }

  // The calls too short to be bars, as a line under the CPU lane.
  const cpu = rows.find(lane => lane.group === "cpu");
  if (cpu) {
    // Each bin as a bar as wide as it is, as dark as the share of it the calls took.
    ctx.fillStyle = muted;
    const wide = Math.max(1, small.bin * k);
    for (let j = 0; j < small.list.length; j += 3) {
      const at = small.list[j] * small.bin;
      if (at + small.bin < view.a || at > view.b) continue;
      ctx.globalAlpha = Math.min(1, 0.12 + 2 * small.list[j + 2] / small.bin);
      ctx.fillRect(xAt(at), cpu.y + cpu.h - STRIP, wide, STRIP - 2);
    }
    ctx.globalAlpha = 1;
  }

  drawLinks();

  // What is measured, selected and under the pointer.
  if (selection) {
    const a = xAt(Math.min(selection.a, selection.b)), b = xAt(Math.max(selection.a, selection.b));
    ctx.fillStyle = accent; ctx.globalAlpha = 0.16;
    ctx.fillRect(a, RULER, Math.max(b - a, 1), height - RULER);
    ctx.globalAlpha = 1;
    ctx.strokeStyle = accent;
    for (const x of [a, b]) { ctx.beginPath(); ctx.moveTo(x + 0.5, RULER); ctx.lineTo(x + 0.5, height); ctx.stroke(); }
    const text = time(Math.abs(selection.b - selection.a)), size = ctx.measureText(text).width + 8;
    const from = Math.min(Math.max(a, GUTTER), right - size);
    ctx.fillStyle = accent; ctx.fillRect(from, 2, size, 15);
    ctx.fillStyle = "#fff"; ctx.fillText(text, from + 4, 13);
  }
  for (const [target, colour, thick] of [[chosen, ink, 2], [hover, accent, 1.5]]) {
    if (!target) continue;
    const { lane, p, i } = target;
    if (!visible[lane.group]) continue;
    const x = xAt(starts[i]), w = Math.max(lengths[i] * k, 2);
    ctx.strokeStyle = colour; ctx.lineWidth = thick;
    ctx.strokeRect(x - 0.5, lane.y + PAD + lane.row[p] * ROW + (ROW - HEIGHT) / 2 - 1.5, w + 1, HEIGHT + 3);
  }
  if (pointer && pointer.x >= GUTTER && pointer.x <= right) {
    ctx.strokeStyle = muted; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(pointer.x + 0.5, RULER); ctx.lineTo(pointer.x + 0.5, height); ctx.stroke();
    ctx.setLineDash([]);
    const text = time(timeAt(pointer.x)), size = ctx.measureText(text).width + 8;
    const x = Math.min(Math.max(pointer.x - size / 2, GUTTER), right - size);
    ctx.fillStyle = ink; ctx.fillRect(x, 2, size, 15);
    ctx.fillStyle = surface; ctx.fillText(text, x + 4, 13);
  }
  ctx.restore();

  // The names of the lanes.
  ctx.fillStyle = surface;
  ctx.fillRect(0, 0, GUTTER - 1, height);
  rows.forEach((lane, n) => {
    if (n % 2 === 0) { ctx.fillStyle = line; ctx.globalAlpha = 0.35; ctx.fillRect(0, lane.y, GUTTER - 1, lane.h); ctx.globalAlpha = 1; }
    ctx.fillStyle = ink;
    ctx.fillText(lane.label, 10, lane.y + PAD + 12);
    ctx.fillStyle = muted;
    ctx.fillText(time(lane.busy) + " busy", 10, lane.y + PAD + 26);
  });
  ctx.fillStyle = muted;
  ctx.fillText(`${time(view.b - view.a)} in view`, 10, RULER - 10);
  ctx.strokeStyle = line;
  ctx.beginPath(); ctx.moveTo(GUTTER - 0.5, 0); ctx.lineTo(GUTTER - 0.5, height); ctx.stroke();
  drawMini(ink, accent, line, surface);
};

// Where an event is among those of its lane, which are in order.
const positionOf = (lane, i) => {
  let lo = 0, hi = lane.count;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (lane.index[mid] < i) lo = mid + 1; else hi = mid; }
  return lo;
};
const rowOf = (lane, i) => lane.row[positionOf(lane, i)];
const laneOfEvent = i => laneById.get(laneOf[i]);

// ---- What calls what ----------------------------------------------------------------------------------

// Where a bar is on the canvas.
const boxOf = i => {
  const lane = laneOfEvent(i);
  return { lane, x: xAt(starts[i]), w: Math.max(lengths[i] * scale(), 1.5),
    y: lane.y + PAD + rowOf(lane, i) * ROW + (ROW - HEIGHT) / 2 };
};
const arrow = (from, to, colour, thick) => {
  if (!visible[from.lane.group] || !visible[to.lane.group]) return;
  const down = to.y > from.y, d = down ? 1 : -1;
  const x0 = Math.min(Math.max(to.x, from.x), from.x + from.w);
  const x1 = to.x + Math.min(to.w / 2, 3);
  const y0 = down ? from.y + HEIGHT : from.y, y1 = down ? to.y : to.y + HEIGHT;
  const middle = (y0 + y1) / 2;
  ctx.strokeStyle = colour; ctx.fillStyle = colour; ctx.lineWidth = thick;
  ctx.beginPath(); ctx.moveTo(x0, y0); ctx.bezierCurveTo(x0, middle, x1, middle, x1, y1 - 5 * d); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x1 - 3.5, y1 - 7 * d); ctx.lineTo(x1 + 3.5, y1 - 7 * d);
  ctx.closePath(); ctx.fill();
};

// The pairs, as [from, to, whether it is the GPU's], of what is in view, or none if there are more
// than `limit` of them, so that neither the picture nor the drawing of it is clobbered.
const linksIn = limit => {
  const found = [];
  const device = lanes.find(lane => lane.group === "device");
  for (const lane of shown()) {
    if (!["host", "device", "worker"].includes(lane.group)) continue;
    const [first, last] = range(lane, view.a, view.b);
    if (last - first > limit * 2) return null;
    for (let p = first; p < last; p++) {
      const i = lane.index[p];
      if (parentOf[i] >= 0) found.push([parentOf[i], i, 0]);
      if (found.length > limit) return null;
      const op = lane.group === "host" ? kinds[kindOf[i]].op : "";
      if (device && visible.device && (op === "submit" || op === "read")) {
        // The GPU takes up what is submitted, and hands back what it made.
        const [lo, hi] = range(device, starts[i] - 2000, starts[i] + 2000);
        for (let q = lo; q < hi; q++) {
          const j = device.index[q];
          if (op === "submit" && Math.abs(starts[j] - starts[i]) < 2000) found.push([i, j, 1]);
          if (op === "read" && Math.abs(starts[j] + lengths[j] - starts[i]) < 2000) found.push([j, i, 1]);
        }
      }
    }
  }
  return found;
};
const LINKS = { auto: 260, always: 5000, never: 0 };
const drawLinks = () => {
  const limit = LINKS[arrowsMode.value];
  const found = limit ? linksIn(limit) : null;
  ctx.globalAlpha = 0.75;
  for (const [from, to, gpu] of found || []) {
    const target = boxOf(to);
    arrow(boxOf(from), target, gpu ? css("--ink") : target.lane.fill[kindOf[to]], 1.1);
  }
  // Those of the bar selected, however far out the view is.
  if (chosen) {
    ctx.globalAlpha = 1;
    const accent = css("--bar"), i = chosen.i;
    if (parentOf[i] >= 0) arrow(boxOf(parentOf[i]), boxOf(i), accent, 2);
    for (const child of childrenOf(i)) arrow(boxOf(i), boxOf(child), accent, 2);
  }
  ctx.globalAlpha = 1;
};
// The events that began inside a call of the CPU thread, because of it.
const childrenOf = i => {
  const found = [];
  for (const lane of lanes) {
    if (!["host", "device", "worker", "movement"].includes(lane.group) || !visible[lane.group]) continue;
    const [first, last] = range(lane, starts[i] - 2000, starts[i] + lengths[i]);
    for (let p = first; p < last; p++) if (parentOf[lane.index[p]] === i) found.push(lane.index[p]);
  }
  return found.sort((a, b) => starts[a] - starts[b]);
};

// ---- The overview ----------------------------------------------------------------------------------

const MINI_ROWS = [["cpu", "CPU thread"], ["worker", "workers"], ["device", "GPU"], ["movement", "data"]];
const makeDensity = () => {
  const columns = Math.max(1, Math.floor(width - GUTTER - 10));
  const result = MINI_ROWS.map(() => new Float32Array(columns));
  for (const lane of lanes) {
    const row = MINI_ROWS.findIndex(([group]) => group === lane.group);
    if (row < 0) continue;
    const per = domain / columns;
    for (let p = 0; p < lane.count; p++) {
      const i = lane.index[p];
      let from = starts[i], to = from + lengths[i];
      const c0 = Math.min(columns - 1, Math.floor(from / per)), c1 = Math.min(columns - 1, Math.floor(to / per));
      for (let c = c0; c <= c1; c++) {
        const overlap = Math.min(to, (c + 1) * per) - Math.max(from, c * per);
        result[row][c] += Math.max(0, overlap) / per;
      }
    }
  }
  // Several workers on one row: as many as there are, at most one.
  return result;
};
const drawMini = (ink, accent, line, surface) => {
  if (!density) density = makeDensity();
  mctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  mctx.fillStyle = surface;
  mctx.fillRect(0, 0, width, MINI);
  const columns = density[0].length, rowHeight = (MINI - 8) / MINI_ROWS.length;
  mctx.font = "10px system-ui, sans-serif";
  MINI_ROWS.forEach(([group, name], row) => {
    const colour = { cpu: COLOURS["Matrix products"], worker: COLOURS["Element-wise"], device: COLOURS["GPU working"], movement: COLOURS["Upload"] }[group];
    mctx.fillStyle = css("--muted");
    mctx.fillText(name, 10, 4 + row * rowHeight + rowHeight - 3);
    mctx.fillStyle = colour;
    for (let c = 0; c < columns; c++) {
      const level = Math.min(1, density[row][c]);
      if (level < 0.02) continue;
      mctx.globalAlpha = 0.2 + 0.8 * level;
      mctx.fillRect(GUTTER + c, 4 + row * rowHeight + 1, 1, rowHeight - 2);
    }
  });
  mctx.globalAlpha = 1;
  const x0 = GUTTER + (view.a / domain) * columns, x1 = GUTTER + (view.b / domain) * columns;
  mctx.fillStyle = accent; mctx.globalAlpha = 0.14;
  mctx.fillRect(x0, 0, x1 - x0, MINI);
  mctx.globalAlpha = 1;
  mctx.strokeStyle = accent; mctx.lineWidth = 1.5;
  mctx.strokeRect(x0 + 0.5, 0.5, Math.max(x1 - x0, 2), MINI - 1);
  mctx.strokeStyle = line;
  mctx.beginPath(); mctx.moveTo(GUTTER - 0.5, 0); mctx.lineTo(GUTTER - 0.5, MINI); mctx.stroke();
};

// ---- What is under the pointer ------------------------------------------------------------------------

const barAt = (x, y) => {
  if (x < GUTTER) return null;
  const t = timeAt(x), margin = 3 / scale();
  for (const lane of shown()) {
    if (y < lane.y || y >= lane.y + lane.h) continue;
    const row = Math.floor((y - lane.y - PAD) / ROW);
    const [first, last] = range(lane, t - margin, t + margin);
    let best = null, size = -1;
    for (let p = first; p < last; p++) {
      if (lane.row[p] !== row && lane.rows > 1) continue;
      const i = lane.index[p];
      if (starts[i] > t + margin || starts[i] + lengths[i] < t - margin) continue;
      if (lengths[i] > size) { size = lengths[i]; best = { lane, p, i }; }
    }
    return best;
  }
  return null;
};
const describe = ({ lane, i }) => {
  const kind = kinds[kindOf[i]];
  const lines = [`${kind.op}  ·  ${lane.label}`];
  if (lane.group !== "models") lines.push(kind.model);
  if (kind.operands) lines.push(kind.operands.length > 120 ? kind.operands.slice(0, 117) + "…" : kind.operands);
  lines.push(`from ${time(starts[i])}  ·  ${time(lengths[i])} long`);
  if (noteOf[i]) lines.push(summaryOf(i));
  if (bytesOf[i]) {
    lines.push(`${bytesText(bytesOf[i])} moved` + (lengths[i] ? `  ·  ${(bytesOf[i] / lengths[i]).toFixed(2)} GB/s` : ""));
  }
  lines.push(lane.category[kindOf[i]]);
  if (rowsOf(i).length || parentOf[i] >= 0) lines.push("Click for details");
  return lines.join("\n");
};
const showTip = (text, x, y) => {
  tip.textContent = text;
  tip.style.display = "block";
  tip.style.left = Math.min(x + 14, innerWidth - tip.offsetWidth - 8) + "px";
  tip.style.top = Math.min(y + 14, innerHeight - tip.offsetHeight - 8) + "px";
};
const hideTip = () => { tip.style.display = "none"; };
const laneNamed = y => shown().find(lane => y >= lane.y && y < lane.y + lane.h);

// ---- Pointer and keyboard ----------------------------------------------------------------------------

let drag = null;
canvas.addEventListener("pointerdown", e => {
  if (e.button !== 0) return;
  canvas.setPointerCapture(e.pointerId);
  canvas.focus({ preventScroll: true });
  hideTip();
  const select = e.shiftKey && e.offsetX >= GUTTER;
  drag = { select, x: e.offsetX, a: view.a, b: view.b, moved: false, t: timeAt(e.offsetX) };
  if (select) selection = { a: drag.t, b: drag.t };
  canvas.classList.add(select ? "selecting" : "dragging");
});
canvas.addEventListener("pointermove", e => {
  pointer = { x: e.offsetX, y: e.offsetY };
  if (drag) {
    if (Math.abs(e.offsetX - drag.x) > 2) drag.moved = true;
    if (drag.select) {
      selection.b = timeAt(e.offsetX);
    } else {
      const shift = (e.offsetX - drag.x) / scale();
      view = { a: drag.a - shift, b: drag.b - shift };
    }
    changed();
    return;
  }
  hover = barAt(e.offsetX, e.offsetY);
  if (hover) showTip(describe(hover), e.clientX, e.clientY);
  else if (e.offsetX < GUTTER && laneNamed(e.offsetY)) showTip(laneNamed(e.offsetY).about, e.clientX, e.clientY);
  else hideTip();
  invalidate();
});
const finish = e => {
  if (!drag) return;
  canvas.classList.remove("selecting", "dragging");
  if (!drag.moved && !drag.select) {
    // A click: select the bar, or let go of it.
    chosen = barAt(e.offsetX, e.offsetY);
    showDetail(chosen);
    selection = null;
  } else if (drag.select && Math.abs(selection.b - selection.a) < 1) {
    selection = null;
  }
  drag = null;
  changed();
};
canvas.addEventListener("pointerup", finish);
canvas.addEventListener("pointercancel", finish);
canvas.addEventListener("pointerleave", () => { pointer = null; hover = null; hideTip(); invalidate(); });
canvas.addEventListener("dblclick", e => {
  const bar = barAt(e.offsetX, e.offsetY);
  if (bar) show(starts[bar.i], starts[bar.i] + lengths[bar.i]);
  else zoomAt(e.offsetX, 1 / 3);
});
canvas.addEventListener("wheel", e => {
  e.preventDefault();
  hideTip();
  if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
    const shift = (e.deltaX || e.deltaY) / scale();
    view = { a: view.a + shift, b: view.b + shift };
    changed();
  } else {
    zoomAt(e.offsetX < GUTTER ? GUTTER : e.offsetX, Math.exp(e.deltaY * (e.ctrlKey ? 0.01 : 0.0016)));
  }
}, { passive: false });
canvas.addEventListener("keydown", e => {
  const moves = { "+": () => zoomAt(center(), 1 / 1.6), "=": () => zoomAt(center(), 1 / 1.6),
    "-": () => zoomAt(center(), 1.6), "0": fit, "Escape": clear,
    "ArrowLeft": () => { const s = (view.b - view.a) * 0.2; view = { a: view.a - s, b: view.b - s }; changed(); },
    "ArrowRight": () => { const s = (view.b - view.a) * 0.2; view = { a: view.a + s, b: view.b + s }; changed(); } };
  if (moves[e.key]) { e.preventDefault(); moves[e.key](); }
});
mini.addEventListener("pointerdown", e => {
  mini.setPointerCapture(e.pointerId);
  const columns = density ? density[0].length : 1;
  const at = x => (x - GUTTER) / columns * domain;
  const wide = view.b - view.a;
  const inside = at(e.offsetX) >= view.a && at(e.offsetX) <= view.b;
  const grab = inside ? at(e.offsetX) - view.a : wide / 2;
  const move = x => { const a = at(x) - grab; view = { a, b: a + wide }; changed(); };
  if (!inside) move(e.offsetX);
  const follow = f => move(f.offsetX);
  mini.addEventListener("pointermove", follow);
  const stop = () => { mini.removeEventListener("pointermove", follow); mini.removeEventListener("pointerup", stop); };
  mini.addEventListener("pointerup", stop);
});

search.addEventListener("input", () => {
  const words = search.value.toLowerCase().split(/\s+/).filter(Boolean);
  matches = words.length ? Uint8Array.from(kinds, kind => words.every(w => kind.text.includes(w)) ? 1 : 0) : null;
  invalidate();
});
colourMode.addEventListener("change", () => { mode = colourMode.value; colours(); invalidate(); });
arrowsMode.addEventListener("change", invalidate);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", invalidate);

// ---- What a bar says of itself, once it is selected ----------------------------------------------------

// The calls of `wgpu` that each step makes, which a bar of that step lists.
const COMMANDS = {
  wgpu_run: ["runtime_wgpu_run: plans the function, then runs its dispatches in one submission"],
  plan: ["No call of wgpu: the program is read, and the shape of every result worked out."],
  compile: ["device.create_shader_module(wgsl)", "device.create_compute_pipeline(...), once for each shader, which is kept"],
  upload: ["device.create_buffer_init(STORAGE | COPY_SRC) for each tensor the GPU reads that is not there yet",
    "Weights are uploaded the first time and kept, which is what the rows below say"],
  allocate: ["device.create_buffer(STORAGE | COPY_SRC) for the result of each dispatch"],
  record: ["device.create_command_encoder()", "encoder.begin_compute_pass()",
    "for each dispatch: device.create_buffer_init(UNIFORM) for its sizes, device.create_bind_group(...), " +
      "pass.set_pipeline(...), pass.set_bind_group(0, ...), pass.dispatch_workgroups(x, y, z)",
    "for each result: device.create_buffer(MAP_READ | COPY_DST) and encoder.copy_buffer_to_buffer(...)",
    "encoder.finish()"],
  submit: ["queue.submit([commands])"],
  wait: ["buffer.map_async(Read) for each result", "device.poll(wait_indefinitely): blocks until the GPU is done"],
  read: ["buffer.get_mapped_range().to_vec() for each result, then buffer.unmap()"],
  gpu: ["The compute pass: its dispatches run in order, each after what it reads is written.",
    "The bar runs from the submission to the results being ready, so it also holds the time the GPU takes to start."],
};

const table = (heads, rows) => element("table", { class: "tl-table" },
  element("thead", {}, element("tr", {}, ...heads.map(head => element("th", { class: "text" }, head)))),
  element("tbody", {}, ...rows.map(cells =>
    element("tr", {}, ...cells.map(cell => element("td", { class: "text" }, cell))))));
const jump = (text, i) => {
  const node = element("button", { type: "button", class: "tl-link" }, text);
  node.addEventListener("click", () => select(i));
  return node;
};
// Selects an event from the panel, taking the view to it if it is out of sight.
const select = i => {
  const lane = laneOfEvent(i);
  chosen = { lane, p: positionOf(lane, i), i };
  if (starts[i] + lengths[i] < view.a || starts[i] > view.b) {
    const middle = starts[i] + lengths[i] / 2, wide = view.b - view.a;
    view = { a: middle - wide / 2, b: middle + wide / 2 };
  }
  showDetail(chosen);
  changed();
};

const shaderBox = element("div", { class: "tl-shader", hidden: "" });
const showShader = (id, workgroups) => {
  const text = shaders[id];
  const copy = button("Copy", "Copy the shader", () => navigator.clipboard?.writeText(text || ""));
  const hide = button("Hide", "", () => { shaderBox.hidden = true; });
  shaderBox.hidden = false;
  shaderBox.replaceChildren(
    element("div", { class: "tl-shader-head" },
      element("b", {}, `Shader ${id}`), shaderOp(id) ? ` · ${shaderOp(id)}` : "",
      workgroups ? ` · run in ${workgroups} workgroups` : "", copy, hide),
    element("pre", { class: "tl-wgsl" }, text ?? "(the shader was not recorded)"));
  shaderBox.scrollIntoView({ block: "nearest" });
};
const shaderLink = (id, workgroups) => {
  if (id === "-") return "none: a view, no data moves";
  const node = element("button", { type: "button", class: "tl-link" }, `shader ${id}`);
  node.addEventListener("click", () => showShader(Number(id), workgroups));
  return node;
};
const dispatchName = (rule, shader) => rule === "element-wise" ? shaderOp(Number(shader)) || rule : rule;
// What a list of dispatch rows computes, as `matmul_nbits ×7, mul ×12`.
const computes = rows => {
  const counts = new Map();
  for (const [, , shader, rule] of rows) {
    const name = dispatchName(rule, shader);
    counts.set(name, (counts.get(name) || 0) + 1);
  }
  return [...counts].sort((a, b) => b[1] - a[1]).map(([name, n]) => `${name} ×${n}`).join(", ");
};

const showDetail = bar => {
  if (!bar) { detail.hidden = true; return; }
  const { lane, i } = bar, k = kindOf[i], kind = kinds[k];
  const rows = rowsOf(i), by = tag => rows.filter(row => row[0] === tag);
  const inside = lane.group === "cpu" ? childrenOf(i) : [];
  const parts = [element("div", { class: "tl-detail-head" },
    element("h3", {}, element("i", { class: "tl-chip", style: `background:${lane.fill[k]}` }), kind.op + " ",
      element("span", { class: "tl-sub" }, `${lane.label} · ${lane.category[k]}`)),
    button("Close", "Close (Esc)", () => clear()))];
  const facts = [`from ${time(starts[i])} to ${time(starts[i] + lengths[i])}`, `${time(lengths[i])} long`];
  if (lane.group !== "models") facts.push(`model ${kind.model}`);
  if (bytesOf[i]) {
    facts.push(`${bytesText(bytesOf[i])} moved` + (lengths[i] ? `, ${(bytesOf[i] / lengths[i]).toFixed(2)} GB/s` : ""));
  }
  parts.push(element("p", {}, facts.join(" · ")));
  if (summaryOf(i)) parts.push(element("p", {}, element("b", {}, summaryOf(i))));
  if (kind.operands) parts.push(element("p", { class: "tl-mono" }, kind.operands));

  // What called it, and what it called.
  if (parentOf[i] >= 0) {
    const parent = parentOf[i];
    parts.push(element("p", {}, "Called by ", jump(`${kinds[kindOf[parent]].op} at ${time(starts[parent])}`, parent)));
  }
  if (inside.length) {
    const shownKids = inside.slice(0, 40);
    parts.push(element("h4", {}, `What it did (${inside.length} steps)`),
      element("div", { class: "tl-steps" }, ...shownKids.map(j => element("div", {},
        jump(kinds[kindOf[j]].op, j),
        ` ${laneOfEvent(j).label} · ${time(lengths[j])}`,
        summaryOf(j) ? ` · ${summaryOf(j).slice(0, 70)}` : ""))),
      ...(inside.length > shownKids.length ? [element("p", {}, `… and ${inside.length - shownKids.length} more`)] : []));
    const record = inside.find(j => kinds[kindOf[j]].op === "record" && laneOfEvent(j).group === "host");
    if (record) parts.push(element("p", {}, "It computes ", element("b", {}, computes(rowsOf(record).filter(row => row[0] === "d")))));
  }

  // The calls of wgpu it is made of.
  const commands = COMMANDS[kind.op];
  if (commands && (lane.group !== "cpu" || kind.op === "wgpu_run")) {
    parts.push(element("h4", {}, "wgpu"), element("ul", {}, ...commands.map(command => element("li", {}, command))));
  }

  for (const [, number, call, count, views] of by("p")) {
    parts.push(element("p", {}, `GPU call #${call}, program ${number}: ${count} dispatches, ${views} of them views`));
  }
  for (const [, number] of by("c")) parts.push(element("p", {}, "Compiles ", shaderLink(number)));
  const ups = by("u");
  if (ups.length) {
    const moved = ups.filter(row => !row[5].endsWith("already on the GPU")).reduce((total, row) => total + Number(row[4]), 0);
    parts.push(element("h4", {}, `The tensors the GPU reads: ${ups.length}, ${bytesText(moved)} moved`),
      table(["Argument", "Type", "Shape", "Size", "What happens", "Made by"],
        ups.map(([, arg, type, shape, size, role, source]) => [`a${arg}`, type, shape, bytesText(Number(size)), role, source])));
  }
  const allocs = by("a");
  if (allocs.length) {
    parts.push(element("h4", {}, `Buffers made for results: ${allocs.length}`),
      table(["Of dispatch", "Shape", "Size"], allocs.map(([, d, shape, size]) => [`d${d}`, shape, bytesText(Number(size))])));
  }
  const dispatches = by("d");
  if (dispatches.length) {
    parts.push(element("h4", {}, `Dispatches: ${dispatches.length}`),
      element("p", {}, computes(dispatches)),
      table(["#", "Computes", "Shader", "Workgroups", "Reads", "Result"],
        dispatches.map(([, d, shader, rule, groups, reads, shape]) =>
          [`d${d}`, dispatchName(rule, shader), shaderLink(shader, groups), groups, reads, shape])));
  }
  const back = by("r");
  if (back.length) {
    parts.push(element("h4", {}, `Results read back: ${back.length}`),
      table(["Of dispatch", "Shape", "Size"], back.map(([, d, shape, size]) => [`d${d}`, shape, bytesText(Number(size))])));
  }
  shaderBox.hidden = true;
  detail.replaceChildren(...parts, shaderBox);
  detail.hidden = false;
  detail.scrollIntoView({ block: "nearest", behavior: "smooth" });
};

// ---- The numbers of what is in view ------------------------------------------------------------------

const summarize = () => {
  const measured = !!selection && Math.abs(selection.b - selection.a) > 1;
  const a = measured ? Math.min(selection.a, selection.b) : Math.max(view.a, 0);
  const b = measured ? Math.max(selection.a, selection.b) : Math.min(view.b, domain);
  const total = Math.max(b - a, 1);
  const by = { cpu: new Map(), host: new Map(), ops: new Map() };
  const sums = { cpu: 0, workers: 0, device: 0, submissions: 0, up: 0, down: 0, moving: 0, moves: 0, calls: 0 };
  const add = (map, key, value) => map.set(key, (map.get(key) || 0) + value);
  for (const lane of busyLanes) {
    const [first, last] = range(lane, a, b);
    for (let p = first; p < last; p++) {
      const i = lane.index[p];
      const from = Math.max(starts[i], a), to = Math.min(starts[i] + lengths[i], b);
      const took = to - from;
      if (took <= 0) continue;
      const k = kindOf[i], begun = starts[i] >= a;
      switch (lane.group) {
        case "cpu":
          add(by.cpu, lane.category[k], took); sums.cpu += took;
          { const entry = by.ops.get(kinds[k].op) || { op: kinds[k].op, total: 0, calls: 0 };
            entry.total += took; entry.calls += begun ? 1 : 0; by.ops.set(kinds[k].op, entry); }
          if (begun) sums.calls++;
          break;
        case "worker": sums.workers += took; break;
        case "host": add(by.host, lane.category[k], took); break;
        case "device": sums.device += took; if (begun) sums.submissions++; break;
        case "movement": {
          const share = took / Math.max(lengths[i], 1);
          sums.moving += took; sums.moves += begun ? 1 : 0;
          if (kinds[k].op === "upload") sums.up += bytesOf[i] * share; else sums.down += bytesOf[i] * share;
          break;
        }
      }
    }
  }
  // The calls too short to be bars.
  let shortCalls = 0, shortTime = 0;
  for (let j = 0; j < small.list.length; j += 3) {
    const at = small.list[j] * small.bin;
    const share = Math.min(at + small.bin, b) - Math.max(at, a);
    if (share <= 0) continue;
    shortCalls += small.list[j + 1] * share / small.bin;
    shortTime += small.list[j + 2] * share / small.bin;
  }

  const bar = (parts, whole) => {
    const track = element("div", { class: "tl-bar" });
    for (const [name, value, colour] of parts) {
      if (value <= 0) continue;
      const piece = element("i");
      piece.style.width = 100 * value / whole + "%";
      piece.style.background = colour;
      explain(piece, `${name}\n${time(value)} · ${percent(value, whole)}`);
      track.append(piece);
    }
    return track;
  };
  const list = parts => element("div", { class: "tl-list" }, ...parts.filter(([, v]) => v > 0).map(([name, value, colour]) =>
    element("div", {}, element("i", { style: `background:${colour}` }), element("span", {}, name),
      element("b", {}, `${time(value)} · ${percent(value, total)}`))));
  const cpuParts = [...by.cpu].sort((x, y) => y[1] - x[1]).map(([name, value]) => [name, value, COLOURS[name]]);
  cpuParts.push(["Calls under 1 µs", shortTime, "#c9ccd1"]);
  const idle = Math.max(0, total - sums.cpu - shortTime);
  const hostParts = [...by.host].sort((x, y) => y[1] - x[1]).map(([name, value]) => [name, value, COLOURS[name]]);
  const hostTotal = hostParts.reduce((t, [, v]) => t + v, 0);
  const operations = [...by.ops.values()].sort((x, y) => y.total - x.total).slice(0, 8);
  const mbps = sums.moving ? (sums.up + sums.down) / sums.moving : 0;

  const card = (title, ...children) => element("section", { class: "tl-card" }, element("h3", {}, title), ...children);
  stats.replaceChildren(
    card(`${measured ? "Measured span" : "In view"}: ${time(a)} → ${time(b)}  (${time(total)})`,
      element("div", { class: "tl-facts" },
        element("div", {}, element("b", {}, whole(sums.calls)), " calls of 1 µs or more on the CPU thread, and about ",
          element("b", {}, whole(shortCalls)), " shorter ones"),
        element("div", {}, element("b", {}, whole(sums.submissions)), " submissions to the GPU",
          sums.submissions ? `, one every ${time(total / sums.submissions)}` : ""),
        element("div", {}, "The GPU holds work ", element("b", {}, percent(sums.device, total)), " of the time"),
        element("div", {}, "Worker threads busy ", element("b", {}, (sums.workers / total).toFixed(2)), " on average"))),
    card("The CPU thread",
      bar([...cpuParts, ["Idle between calls", idle, "#00000000"]], total),
      list([...cpuParts, ["Idle between calls", idle, "#e5e7eb"]])),
    card("Inside the GPU calls: what the CPU does for the GPU",
      ...(hostParts.length ? [bar(hostParts, hostTotal), list(hostParts)] : [element("p", {}, "No GPU calls here.")])),
    card("Data moved between the CPU and the GPU",
      element("div", { class: "tl-facts" },
        element("div", {}, "Up: ", element("b", {}, bytesText(sums.up)), "   Back: ", element("b", {}, bytesText(sums.down))),
        element("div", {}, "Moving takes ", element("b", {}, time(sums.moving)), " (", percent(sums.moving, total), " of the span), ",
          element("b", {}, mbps ? mbps.toFixed(2) + " GB/s" : "–"), " on average"),
        element("div", {}, whole(sums.moves), " transfers"))),
    card("The costliest operations on the CPU thread",
      operations.length ? element("table", { class: "tl-table" },
        element("thead", {}, element("tr", {}, ...["Operation", "Calls", "Time", "Of the span"].map((h, n) => element("th", n ? {} : { class: "text" }, h)))),
        element("tbody", {}, ...operations.map(row => element("tr", {},
          element("td", { class: "text" }, row.op), element("td", {}, whole(row.calls)),
          element("td", {}, time(row.total)), element("td", {}, percent(row.total, total)))))) : element("p", {}, "Nothing here.")));
  if (timeline.dropped) {
    stats.append(element("p", {}, `${whole(timeline.dropped)} calls after the first ${whole(count)} were not kept for the timeline.`));
  }
};

colours();
resize();
fit();
summarize();
})();
