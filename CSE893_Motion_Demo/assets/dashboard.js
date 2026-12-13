"use strict";

const $ = (id) => document.getElementById(id);
const activity = {
  stationary: { title: "Stationary", color: "#838eab" },
  walking: { title: "Walking", color: "#76e0bd" },
  upstairs: { title: "Upstairs", color: "#c4adff" },
  downstairs: { title: "Downstairs", color: "#ffac81" },
  cycling: { title: "Cycling", color: "#7cb9fd" },
};
const axes = ["#c1a7ff", "#67d7c6", "#ffa46f"];
const modelHints = {
  carry_universal: "Trained with bag, handheld and pocket recordings.",
  guarded_universal: "Blends two classifiers when the signal resembles wrist motion.",
  wrist_expert: "Trained only on wrist and smartwatch recordings.",
};
const placementNames = {
  backpack: "Backpack", handbag: "Handbag", hand: "Handheld", upper_pocket: "Upper pocket",
  pants_pocket: "Trouser pocket", bag: "Bag", arm: "Arm mount", pocket: "Trouser pocket", wrist: "Fixed wrist",
};
const notes = {
  self_phone: "Participant-disjoint evaluation of four activities. Backpack and handbag each have three participants. This dataset contains no cycling.",
  shl_preview: "Independent Bag evaluation on three participants. Stationary and walking are represented for all three. Cycling is represented for one participant.",
  uniud: "Independent four-activity evaluation. Each placement has ten participants.",
  pamap: "Independent wrist evaluation. Each participant is scored on the activities present in their recording.",
};
const state = { source: "pocket", file: null, recording: EXAMPLES.pocket, windows: [], time: 0,
                frame: null, lastTick: 0, request: null, chart: null };

function percent(number) {
  return (100 * number).toFixed(1) + "%";
}

function clock(seconds) {
  const s = Math.floor(seconds + 0.001);
  return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
}

function showSource(source, { preserveTime = false } = {}) {
  state.request?.abort();
  state.request = null;
  stop();
  const savedTime = preserveTime ? state.time : 0;
  state.source = source;
  const example = EXAMPLES[source];
  attach(example, example.models[$("model").value], savedTime);
  $("upload-status").textContent = "";
}

function attach(recording, windows, time = 0) {
  state.recording = recording;
  state.windows = windows;
  state.gaps = recording.trace.flatMap((point, index, trace) =>
    point && trace[index + 1] === null ? [point[0]] : []);
  state.time = Math.min(time, recording.duration);
  $("recording-title").textContent = recording.title;
  $("recording-source").textContent = recording.source;
  const link = $("recording-source");
  if (recording.url) link.href = recording.url;
  else link.removeAttribute("href");
  link.title = recording.description || "";
  $("rate").textContent = recording.sampleRate + " Hz input";
  $("windows-count").textContent = windows.length + " windows";
  $("seek").max = recording.duration;
  $("reference").disabled = !windows.some((w) => w.reference);
  $("play").disabled = false;
  $("export").disabled = false;
  document.querySelectorAll("[data-source]").forEach((button) =>
    button.setAttribute("aria-pressed", button.dataset.source === state.source));
  const labeled = windows.filter((window) => window.reference);
  if (labeled.length) {
    const correct = labeled.filter((window) => window.reference === window.label).length;
    $("agreement-title").textContent = "Matches in this recording";
    $("agreement").textContent = correct + " / " + labeled.length + " windows";
    $("agreement-detail").textContent = "Compared with the public reference labels.";
  } else {
    $("agreement-title").textContent = "Most frequent prediction";
    const counts = new Map();
    windows.forEach(({ label }) => counts.set(label, (counts.get(label) || 0) + 1));
    const [label, count] = [...counts].sort((a, b) => b[1] - a[1])[0];
    $("agreement").textContent = activity[label].title;
    $("agreement-detail").textContent = count + " of " + windows.length + " windows";
  }
  rebuildCharts();
}

function buffer(id, draw) {
  const canvas = $(id);
  const bounds = canvas.getBoundingClientRect();
  if (bounds.width === 0 || bounds.height === 0) return null;
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(bounds.width * scale);
  canvas.height = Math.round(bounds.height * scale);
  const staticLayer = document.createElement("canvas");
  staticLayer.width = canvas.width;
  staticLayer.height = canvas.height;
  const ctx = staticLayer.getContext("2d");
  ctx.scale(scale, scale);
  const width = bounds.width, height = bounds.height;
  const left = width < 400 ? 59 : 77, right = width - 13;
  const x = (time) => left + (right - left) * time / state.recording.duration;
  ctx.font = "11px system-ui, sans-serif";
  draw(ctx, x, left, right, width, height);
  return { canvas, staticLayer, x, height, scale };
}

function drawSignal(ctx, x, left, right, width, height) {
  const trace = state.recording.trace;
  const extent = trace.reduce((max, item) => item ? Math.max(max, ...item.slice(1).map(Math.abs)) : max, 10);
  const topValue = Math.ceil(extent / 10) * 10;
  const y = (value) => 9 + (height - 34) * (topValue - value) / (topValue * 2);
  ctx.fillStyle = "#a9adc4";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("m/s²", left - 10, height - 9);
  for (const value of [topValue, topValue / 2, 0, -topValue / 2, -topValue]) {
    const yy = y(value);
    ctx.beginPath();
    ctx.strokeStyle = "#32354b";
    ctx.moveTo(left, yy);
    ctx.lineTo(right, yy);
    ctx.stroke();
    ctx.fillText(String(value), left - 10, yy);
  }
  axes.forEach((color, axis) => {
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.05;
    let connected = false;
    for (const point of trace) {
      if (!point) {
        connected = false;
        continue;
      }
      const xx = x(point[0]), yy = y(point[axis + 1]);
      if (connected) ctx.lineTo(xx, yy);
      else ctx.moveTo(xx, yy);
      connected = true;
    }
    ctx.stroke();
  });
}

function drawTimeline(ctx, x, left, right, width, height) {
  const reference = $("reference").checked && !$("reference").disabled;
  const segmentEnds = state.recording.trace.flatMap((point, index, trace) =>
    point && (index === trace.length - 1 || trace[index + 1] === null) ? [point[0]] : []);
  const rows = reference ? [["Prediction", "label"], ["Reference", "reference"]] : [["Prediction", "label"]];
  rows.forEach(([label, key], row) => {
    const y = 6 + row * 25;
    ctx.fillStyle = "#25273a";
    ctx.fillRect(left, y, right - left, 18);
    ctx.fillStyle = "#a9adc4";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(label, left - 7, y + 9);
    let segment = 0;
    state.windows.forEach((window) => {
      const color = activity[window[key]]?.color;
      if (!color) return;
      while (segment < segmentEnds.length - 1 && segmentEnds[segment] < window.end) segment++;
      const start = x(window.end);
      const end = x(Math.min(segmentEnds[segment] ?? state.recording.duration, window.end + 1.5));
      ctx.fillStyle = color;
      ctx.fillRect(start, y, Math.max(1, end - start), 18);
    });
  });
  const tickCount = width < 400 ? 4 : 6;
  ctx.textBaseline = "bottom";
  for (let i = 0; i <= tickCount; i++) {
    const seconds = state.recording.duration * i / tickCount;
    ctx.textAlign = i === 0 ? "left" : (i === tickCount ? "right" : "center");
    ctx.fillStyle = "#a9adc4";
    ctx.fillText(clock(seconds), x(seconds), height - 5);
  }
}

function rebuildCharts() {
  if ($("replay").hidden) return;
  state.chart = [buffer("signal", drawSignal), buffer("timeline", drawTimeline)].filter(Boolean);
  renderTime();
}

function renderTime() {
  $("seek").value = state.time;
  $("playtime").textContent = clock(state.time) + " / " + clock(state.recording.duration);
  (state.chart || []).forEach(({ canvas, staticLayer, scale, x, height }) => {
    const ctx = canvas.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(staticLayer, 0, 0);
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.beginPath();
    ctx.strokeStyle = "#f9f6ff";
    ctx.lineWidth = 1.3;
    ctx.moveTo(x(state.time), 3);
    ctx.lineTo(x(state.time), height - 21);
    ctx.stroke();
  });
  let low = 0, high = state.windows.length;
  while (low < high) {
    const mid = (low + high) >> 1;
    if (state.windows[mid].end <= state.time) low = mid + 1;
    else high = mid;
  }
  const latest = state.windows[low - 1];
  const display = latest && state.time - latest.end <= 1.5 &&
    !state.gaps.some((gapStart) => gapStart >= latest.end && gapStart < state.time);
  $("current-activity").textContent = display ? activity[latest.label].title :
    (low ? "Between windows" : "Waiting for first window");
  $("current-activity").style.color = display ? activity[latest.label].color : "";
  const ref = display && latest.reference && $("reference").checked ?
    " · Reference: " + activity[latest.reference].title : "";
  $("current-detail").textContent = display ? "Model score " + percent(latest.score) + ref :
    (low ? "No prediction available at this time." : "A prediction appears after the first three seconds.");
}

function stop() {
  if (state.frame !== null) cancelAnimationFrame(state.frame);
  state.frame = null;
  state.lastTick = 0;
  $("play").textContent = "▶";
  $("play").setAttribute("aria-label", "Play recording");
}

function tick(now) {
  if (state.lastTick) state.time += (now - state.lastTick) * Number($("speed").value) / 1000;
  state.lastTick = now;
  if (state.time >= state.recording.duration) {
    state.time = state.recording.duration;
    stop();
  } else state.frame = requestAnimationFrame(tick);
  renderTime();
}

async function upload(file) {
  if (location.protocol === "file:") {
    $("upload-status").textContent = "To analyze a file, open the demo using Start Demo.command.";
    return;
  }
  state.request?.abort();
  const request = new AbortController();
  state.request = request;
  const model = $("model").value;
  $("upload-status").textContent = "Analyzing the recording…";
  try {
    const query = new URLSearchParams({ model, name: file.name });
    const response = await fetch("/api/analyze?" + query, { method: "POST", body: file, signal: request.signal });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "The recording could not be analyzed.");
    if (state.request !== request) return;
    stop();
    state.file = file;
    state.source = "upload";
    attach({ ...result, title: file.name, source: "Your recording · processed on this computer" }, result.windows);
    $("upload-status").textContent = "Ready to replay.";
  } catch (error) {
    if (error.name !== "AbortError" && state.request === request) {
      $("upload-status").textContent = error instanceof TypeError ?
        "Could not reach the local server. Open Start Demo.command and try again." : error.message;
      if (state.source === "upload") $("model").value = state.fileModel;
    }
  } finally {
    if (state.request === request) {
      state.request = null;
      if (state.source === "upload") state.fileModel = $("model").value;
      $("model-hint").textContent = modelHints[$("model").value];
    }
  }
}

function benchmark() {
  const dataset = $("dataset").value;
  const subset = BENCHMARKS.filter((item) => item.dataset === dataset);
  $("score-rows").replaceChildren();
  subset.filter((item) => item.model === "carry_universal").forEach((expanded) => {
    const original = subset.find((item) => item.position === expanded.position && item.model === "guarded_universal");
    const change = (expanded.accuracy - original.accuracy) * 100;
    const row = document.createElement("tr");
    const fields = [placementNames[expanded.position], expanded.participants, percent(original.accuracy),
                    percent(expanded.accuracy), (change > 0 ? "+" : "") + change.toFixed(1) + " pp",
                    expanded.macro_f1.toFixed(3)];
    fields.forEach((field, index) => {
      const cell = document.createElement(index === 0 ? "th" : "td");
      if (!index) cell.scope = "row";
      cell.textContent = field;
      if (index === 4) cell.className = change < 0 ? "loss" : "gain";
      row.append(cell);
    });
    $("score-rows").append(row);
  });
  $("evaluation-note").textContent = notes[dataset];
}

function page(results) {
  stop();
  $("replay").hidden = results;
  $("results").hidden = !results;
  for (const [id, active] of [["show-replay", !results], ["show-results", results]]) {
    $(id).classList.toggle("active", active);
    if (active) $(id).setAttribute("aria-current", "page");
    else $(id).removeAttribute("aria-current");
  }
  if (results) benchmark();
  else rebuildCharts();
}

document.querySelectorAll("[data-source]").forEach((button) =>
  button.addEventListener("click", () => showSource(button.dataset.source)));
$("file").addEventListener("change", (event) => {
  const [file] = event.target.files;
  if (file) upload(file);
  event.target.value = "";
});
$("model").addEventListener("change", () => {
  $("model-hint").textContent = modelHints[$("model").value];
  if (state.source === "upload") upload(state.file);
  else showSource(state.source, { preserveTime: true });
});
$("reference").addEventListener("change", rebuildCharts);
$("seek").addEventListener("input", () => {
  state.time = Number($("seek").value);
  renderTime();
});
$("play").addEventListener("click", () => {
  if (state.frame !== null) {
    stop();
    return;
  }
  if (state.time >= state.recording.duration) state.time = 0;
  $("play").textContent = "Ⅱ";
  $("play").setAttribute("aria-label", "Pause recording");
  state.frame = requestAnimationFrame(tick);
});
$("export").addEventListener("click", () => {
  const rows = ["window_end_s,prediction,model_score,reference", ...state.windows.map((w) =>
    [w.end.toFixed(2), w.label, w.score.toFixed(4), w.reference || ""].join(","))];
  const url = URL.createObjectURL(new Blob([rows.join("\n") + "\n"], { type: "text/csv" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = "motion-lab-predictions.csv";
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
$("fullscreen").addEventListener("click", async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch {
    $("fullscreen").title = "Use your browser’s full-screen command.";
  }
});
$("show-replay").addEventListener("click", () => page(false));
$("show-results").addEventListener("click", () => page(true));
$("dataset").addEventListener("change", benchmark);
new ResizeObserver(rebuildCharts).observe($("signal"));
Object.values(activity).forEach(({ title, color }) => {
  const item = document.createElement("span");
  item.textContent = title;
  item.style.setProperty("--dot", color);
  $("activity-legend").append(item);
});
showSource("pocket");
benchmark();
