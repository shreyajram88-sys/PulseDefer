// Plays a stored recording into the live service at real speed and draws its answers.
// The service only receives the signal; the expert labels stay in this page.

const CASES = {
  steady: ["Steady rhythm", "Ordinary beats. It should need little help."],
  ventricular: ["Mixed V beats", "It labels some V beats and asks about others."],
  fast: ["Very fast rhythm", "It mistakes this for noise, so it asks every time."],
  failure: ["Known failure", "Many S beats are called normal, with no warning."],
};
const LEVELS = [ // signal-to-noise ratio in dB
  [18, "Slight"], [12, "Light"], [6, "Medium"], [0, "Heavy"], [-6, "Extreme"],
];
const REASONS = {
  starting: "it is still warming up",
  unreadable: "the signal looks unreadable",
  unsure: "it is not sure enough",
  fast_rhythm: "the heart is too fast to call this normal",
};
const NAMES = { N: "ordinary beat", S: "S beat", V: "V beat" };
const WINDOW = 8; // seconds on screen
const TOLERANCE = 54; // samples, 150 ms, as in the evaluation
const WARM_UP = 3 * 360; // the evaluation does not count these beats either
const $ = (id) => document.getElementById(id);

let data, sockets = 0;
let current = "steady";
let run = null;
const signals = {};

async function signal(name) {
  if (!signals[name]) {
    const response = await fetch(`clips/${name}.bin`);
    if (!response.ok) throw new Error(`could not load ${name}`);
    const view = new DataView(await response.arrayBuffer());
    signals[name] = Float32Array.from({ length: view.byteLength / 2 }, (_, i) =>
      view.getInt16(2 * i, true) * data.millivolts_per_step);
  }
  return signals[name];
}

function targetGain(clip) {
  const kind = $("kind").value;
  return kind ? clip.noise_gain[kind] * 10 ** (-LEVELS[$("level").value][0] / 20) : 0;
}

async function start() {
  stop();
  const id = ++sockets;
  const clip = data.clips[current];
  $("play").textContent = "Stop";
  badge("", "Connecting", "");
  try {
    const [clean, ...noise] = await Promise.all(
      [current, "noise_bw", "noise_ma", "noise_em"].map(signal));
    if (id !== sockets) return;
    const ws = new WebSocket(new URL("stream", location.href.replace(/^http/, "ws")));
    run = {
      ws, clip, clean, noise: { bw: noise[0], ma: noise[1], em: noise[2] },
      mixed: new Float32Array(clean.length), gain: { bw: 0, ma: 0, em: 0 },
      sent: 0, begun: 0, beats: [], quality: [], checked: 0, matched: new Set(),
      auto: 0, human: 0, wrong: 0, lost: [], low: -1, high: 1, done: false,
    };
    const mine = run;
    ws.onmessage = (m) => mine === run && receive(JSON.parse(m.data));
    ws.onclose = () => mine === run && !mine.done && fail("The connection closed. Press Start to try again.");
  } catch (error) {
    if (id === sockets) fail(`Something went wrong: ${error.message}.`);
  }
  counts();
  rows();
}

function stop() {
  sockets++;
  if (run) { run.done = true; run.ws.close(); }
  $("play").textContent = "Start";
}

function fail(text) {
  stop();
  badge("", "Stopped", text);
}

function receive(event) {
  if (event.type === "hello") {
    run.begun = performance.now();
    badge("", "Listening", "The first 3 seconds always go to a human.");
    step();
  } else if (event.type === "quality") {
    run.quality.push(event);
    $("signal").textContent = event.readable
      ? "Signal: readable"
      : "Signal: UNREADABLE. Beats may be missing, so a human should look.";
    $("signal").classList.toggle("bad", !event.readable);
  } else if (event.type === "beat") {
    decide(event);
  } else if (event.type === "error") {
    fail(`The service said: ${event.message}.`);
  }
}

function decide(beat) {
  const { beats, labels } = run.clip;
  let best = -1;
  for (let i = 0; i < beats.length; i++) {
    const gap = Math.abs(beats[i] - beat.sample);
    if (gap <= TOLERANCE && !run.matched.has(i) &&
        (best < 0 || gap < Math.abs(beats[best] - beat.sample))) best = i;
  }
  if (best >= 0) run.matched.add(best);
  beat.expert = best >= 0 ? labels[best] : null;
  beat.wrong = beat.automated && best >= 0 && beat.expert !== beat.suggestion;
  run.beats.push(beat);
  run[beat.automated ? "auto" : "human"]++;
  if (beat.wrong) run.wrong++;
  const why = beat.reasons.map((r) => REASONS[r]).join(" and ");
  if (beat.wrong) {
    badge("wrong", `Labelled ${beat.suggestion}, but experts say ${beat.expert}`, "PulseDefer was sure, and wrong. No human would have been asked.");
  } else if (beat.automated) {
    badge("auto", `${beat.suggestion}: ${NAMES[beat.suggestion]}`, `Labelled by itself, ${percent(beat)} sure.`, beat.suggestion);
  } else {
    badge("human", "Ask a human", `Because ${why}.${beat.suggestion ? ` Its best guess is ${beat.suggestion}, ${percent(beat)} sure.` : ""}`);
  }
  counts();
  rows();
}

const percent = (beat) => `${(100 * beat.prob[beat.suggestion]).toFixed(1)}%`;

// A beat that was never found is a silent error, unless the signal was marked unreadable.
function findLost() {
  const { beats } = run.clip;
  while (run.checked < beats.length && beats[run.checked] + 3 * 360 < run.sent) {
    const i = run.checked++;
    const at = beats[i];
    if (at < WARM_UP || run.matched.has(i)) continue;
    // The verdict that applies is the latest one when the beat's window ends.
    const last = run.quality.filter((q) => q.time * 360 <= at + 180).at(-1);
    if (last?.readable) { run.wrong++; run.lost.push(at); counts(); }
  }
}

function badge(kind, title, text, letter) {
  $("badge-mark").className = `mark ${kind}`;
  $("badge-mark").textContent = letter ?? { human: "?", wrong: "✕" }[kind] ?? "";
  $("badge-title").textContent = title;
  $("badge-text").textContent = text;
}

function counts() {
  if (!run) return;
  $("n-auto").textContent = run.auto;
  $("n-human").textContent = run.human;
  $("n-wrong").textContent = run.wrong;
  $("n-wrong").parentElement.classList.toggle("some", run.wrong > 0);
}

function rows() {
  $("rows").replaceChildren(...(run?.beats ?? []).slice(-8).reverse().map((b) => {
    const row = document.createElement("tr");
    const why = b.wrong ? "Wrong with no warning" : b.reasons.map((r) => REASONS[r]).join(", ") || `${percent(b)} sure`;
    for (const text of [`${b.time.toFixed(1)} s`, b.automated ? `Labelled ${b.suggestion}` : "Ask a human", why, b.expert ?? "No beat here"]) {
      row.append(Object.assign(document.createElement("td"), { textContent: text }));
    }
    return row;
  }));
}

function step() {
  const mine = run;
  if (!mine || mine.done) return;
  const due = Math.min(mine.clean.length, Math.floor((performance.now() - mine.begun) * 0.36));
  // After a pause, such as a hidden tab, catch up in small messages.
  while (mine.sent + 36 <= due) {
    const from = mine.sent;
    const goal = targetGain(mine.clip);
    for (let i = from; i < from + 36; i++) {
      let value = mine.clean[i];
      for (const kind of ["bw", "ma", "em"]) {
        const aim = $("kind").value === kind ? goal : 0;
        mine.gain[kind] += (aim - mine.gain[kind]) / 90; // fade over about a second
        value += mine.gain[kind] * mine.noise[kind][i];
      }
      mine.mixed[i] = value;
    }
    mine.ws.send(mine.mixed.slice(from, from + 36));
    mine.sent += 36;
  }
  findLost();
  if (mine.sent + 36 > mine.clean.length) setTimeout(() => mine === run && finish(), 1200);
  else setTimeout(step, 50);
}

function finish() {
  if (run.done) return;
  const { auto, human, wrong } = run;
  stop();
  $("play").textContent = "Play again";
  badge("", "Recording finished", `${auto} beats labelled, ${human} sent to a human, ${wrong} wrong with no warning.`);
}

function draw() {
  requestAnimationFrame(draw);
  const canvas = $("strip");
  const ratio = devicePixelRatio || 1;
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (canvas.width !== Math.round(width * ratio)) canvas.width = Math.round(width * ratio);
  if (canvas.height !== Math.round(height * ratio)) canvas.height = Math.round(height * ratio);
  const c = canvas.getContext("2d");
  const css = getComputedStyle(document.documentElement);
  const color = (name) => probe(css, name);
  c.setTransform(ratio, 0, 0, ratio, 0, 0);
  c.clearRect(0, 0, width, height);
  const top = 44, bottom = height - 20;
  const rate = 360, end = Math.max(run?.sent ?? 0, WINDOW * rate), first = end - WINDOW * rate;
  const x = (sample) => ((sample - first) / (WINDOW * rate)) * width;

  if (run) {
    c.fillStyle = color("--shade");
    run.quality.forEach((q, k) => {
      if (q.readable) return;
      const until = run.quality[k + 1]?.time ?? run.sent / rate;
      c.fillRect(x(q.time * rate), 0, x(until * rate) - x(q.time * rate), bottom);
    });
  }
  c.font = "12px system-ui, sans-serif";
  c.textAlign = "center";
  for (let s = Math.ceil(first / rate); s <= end / rate; s++) {
    c.strokeStyle = color("--line");
    c.lineWidth = 1;
    c.beginPath(); c.moveTo(x(s * rate), top); c.lineTo(x(s * rate), bottom); c.stroke();
    c.fillStyle = color("--muted");
    if (s % 2 === 0 && x(s * rate) > 12 && x(s * rate) < width - 12) c.fillText(`${s} s`, x(s * rate), height - 5);
  }
  if (!run || run.sent < 2) return;

  let low = Infinity, high = -Infinity;
  const from = Math.max(0, first);
  for (let i = from; i < run.sent; i++) { low = Math.min(low, run.mixed[i]); high = Math.max(high, run.mixed[i]); }
  if (high - low < 0.5) { const middle = (high + low) / 2; low = middle - 0.25; high = middle + 0.25; }
  run.low += (low - run.low) * 0.15;
  run.high += (high - run.high) * 0.15;
  const y = (v) => bottom - 6 - ((v - run.low) / (run.high - run.low)) * (bottom - top - 12);
  c.save();
  c.beginPath(); c.rect(0, top - 8, width, bottom - top + 8); c.clip();
  c.strokeStyle = color("--ink");
  c.lineWidth = 1.5;
  c.lineJoin = "round";
  c.beginPath();
  for (let i = from; i < run.sent; i++) c.lineTo(x(i), y(run.mixed[i]));
  c.stroke();
  c.restore();

  const seen = run.beats.filter((b) => b.sample >= first);
  // Very fast rhythms need smaller markers to stay apart.
  const gaps = seen.slice(1).map((b, i) => x(b.sample) - x(seen[i].sample));
  const radius = Math.max(4, Math.min(11, Math.min(...gaps, 99) / 2 - 1));
  for (const b of seen) marker(c, x(b.sample), 22, radius, b.wrong ? "wrong" : b.automated ? "auto" : "human", b.suggestion, color);
  for (const at of run.lost) if (at >= first) marker(c, x(at), 22, radius, "wrong", null, color);
}

function marker(c, x, y, radius, kind, letter, color) {
  c.beginPath();
  c.arc(x, y, radius, 0, 2 * Math.PI);
  c.setLineDash(kind === "human" ? [3, 2] : []);
  c.fillStyle = kind === "human" ? color("--surface") : kind === "wrong" ? "#c42f30" : color("--auto-fill");
  c.fill();
  if (kind === "human") { c.strokeStyle = color("--muted"); c.lineWidth = 1.5; c.stroke(); }
  c.setLineDash([]);
  if (radius < 6) return;
  c.fillStyle = kind === "human" ? color("--ink") : kind === "wrong" ? "#ffffff" : color("--auto-ink");
  c.font = `700 ${Math.round(radius * 1.15)}px system-ui, sans-serif`;
  c.textBaseline = "middle";
  c.fillText({ human: "?", wrong: "✕" }[kind] ?? letter, x, y + 0.5);
  c.textBaseline = "alphabetic";
}

// Canvas cannot read light-dark(), so pick the side in use.
const dark = matchMedia("(prefers-color-scheme: dark)");
function probe(css, name) {
  const value = css.getPropertyValue(name).trim();
  const pair = value.match(/light-dark\(\s*([^,]+),\s*([^)]+)\)/);
  return pair ? pair[dark.matches ? 2 : 1].trim() : value;
}

function levelText() {
  const none = !$("kind").value;
  $("level").disabled = none;
  $("level-text").textContent = none ? "No noise" : LEVELS[$("level").value][1];
}

function choose(name) {
  stop();
  current = name;
  for (const b of $("cases").children) b.setAttribute("aria-pressed", b.dataset.name === name);
}

for (const [name, [title, text]] of Object.entries(CASES)) {
  const button = document.createElement("button");
  button.type = "button";
  button.dataset.name = name;
  button.append(
    Object.assign(document.createElement("b"), { textContent: title }),
    Object.assign(document.createElement("span"), { textContent: text }));
  button.onclick = () => { choose(name); start(); };
  $("cases").append(button);
}
$("play").onclick = () => (run && !run.done ? stop() : start());
$("kind").onchange = levelText;
$("level").oninput = levelText;
choose("steady");
levelText();
draw();
try {
  const response = await fetch("clips/clips.json");
  if (!response.ok) throw new Error("clips missing");
  data = await response.json();
} catch {
  $("play").disabled = true;
  badge("", "The examples could not be loaded", "Reload the page to try again.");
}
