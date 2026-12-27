import { AlphaQubit, fromDetectors, readB8 } from "alphaqubit-typescript";

const $ = (id) => document.getElementById(id);
const { checkpoint, detectors, labels } = JSON.parse($("samples").textContent);
const model = AlphaQubit.fromCheckpoint(checkpoint);
const bytes = Uint8Array.from(atob(detectors), (s) => s.charCodeAt(0));
const { stabilizers, onBasis } = model.code;
const tabs = [...document.querySelectorAll("nav button")];
const times = ["Round 1", "Round 2", "Round 3", "Final"];
const sites = stabilizers.map((s, i) => s.basis + i);
let selected = 1,
  shot = 13,
  bits,
  original;
const patch = $("patch"),
  history = $("history");
const slots = times.map((_, t) =>
  stabilizers.map((s, i) => {
    if (t === 1 || t === 2) return (t - 1) * 8 + 4 + i;
    const j = onBasis.indexOf(i);
    return j < 0 ? -1 : j + (t === 3 ? 20 : 0);
  }),
);

const xy = (i) => [90 + (i % 3) * 110, 90 + Math.floor(i / 3) * 110];
const fills = stabilizers.map((s) => {
  const [[x, y], [u, v]] = s.data.map(xy);
  // Boundary checks cover half-disks outside the patch.
  const shape =
    s.data.length === 4
      ? `M${x} ${y}h110v110h-110Z`
      : `M${x} ${y}A55 55 0 0 ${Number(s.row === 0 || s.col === 3)} ${u} ${v}Z`;
  const color = s.basis === "X" ? "var(--x)" : "var(--z)";
  return `<path d="${shape}" fill="${color}" fill-opacity=".17" stroke="${color}" stroke-opacity=".7" stroke-width="1.5"/>`;
});
const dots = Array.from({ length: 9 }, (_, i) => {
  const [x, y] = xy(i);
  return `<circle fill="var(--ink)" stroke="white" stroke-width="3" cx="${x}" cy="${y}" r="10"/>`;
});
patch.innerHTML = `<svg viewBox="0 0 400 400" aria-hidden="true">${fills.join("")}${dots.join("")}</svg>`;
const shapes = [...patch.querySelectorAll("path")];
const centers = [61, 145, 255, 339];
const controls = stabilizers.map((s, i) => {
  const button = document.createElement("button");
  button.innerHTML = `${s.basis}<small>${i}</small>`;
  button.style.left = centers[s.col] / 4 + "%";
  button.style.top = centers[s.row] / 4 + "%";
  button.addEventListener("click", () => toggle(selected, i));
  patch.append(button);
  return button;
});

function cell(tag, label, cls) {
  const el = document.createElement(tag);
  el.textContent = label;
  el.className = cls;
  history.append(el);
  return el;
}
cell("span", "", "");
sites.forEach((name) => cell("span", name, "head " + name[0].toLowerCase()));
const rows = times.map((time, t) => {
  const header = cell("button", time, "time");
  header.onclick = () => select(t);
  tabs[t].onclick = () => select(t);
  tabs[t].setAttribute("aria-label", time);
  const checks = slots[t].map((slot, i) => {
    if (slot < 0) {
      cell("span", "–", "absent");
      return;
    }
    const button = cell("button", "", "bit");
    button.setAttribute("aria-label", time + " " + sites[i] + " event");
    button.onclick = () => toggle(t, i);
    return button;
  });
  return { header, checks };
});
function select(t) {
  selected = t;
  $("round").textContent = times[t];
  tabs.forEach((button, i) =>
    button.setAttribute("aria-pressed", String(i === t)),
  );
  rows.forEach(({ header, checks }, j) => {
    header.classList.toggle("active", j === t);
    checks.forEach((button, i) => {
      if (!button) return;
      const slot = slots[j][i];
      button.textContent = bits[slot];
      button.setAttribute("aria-pressed", String(Boolean(bits[slot])));
      button.classList.toggle("active", j === t);
      button.classList.toggle("changed", bits[slot] !== original[slot]);
    });
  });
  controls.forEach((button, i) => {
    const slot = slots[t][i];
    const on = slot >= 0 && Boolean(bits[slot]);
    button.disabled = slot < 0;
    button.setAttribute("aria-pressed", String(on));
    button.setAttribute("aria-label", sites[i] + " event in " + times[t]);
    shapes[i].style.opacity = slot < 0 ? ".23" : "1";
    shapes[i].setAttribute("fill-opacity", on ? ".32" : ".17");
  });
}
function update() {
  const result = model.decode(fromDetectors(model.code, bits));
  const changed = bits.some((bit, i) => bit !== original[i]);
  const pct = result.probability * 100;
  $("bar").style.width = pct + "%";
  $("probability").textContent = pct.toFixed(2) + "%";
  $("state").textContent = changed ? "Edited" : "Recorded";
  $("prediction").textContent = result.flip ? "Flip" : "No flip";
  $("observed-title").textContent = changed
    ? "Original result"
    : "Observed result";
  $("observed").textContent =
    labels[(shot - 1) / 2] === "1" ? "Flip" : "No flip";
  $("reset").disabled = !changed;
  select(selected);
}
function toggle(t, i) {
  const index = slots[t][i];
  if (index < 0) return;
  bits[index] ^= 1;
  selected = t;
  update();
}
function load(id) {
  shot = id;
  $("shot").value = id;
  $("prev").disabled = id === 1;
  $("next").disabled = id === 49999;
  original = readB8(bytes, 24, (id - 1) / 2);
  bits = original.slice();
  update();
}
$("shot").onchange = () => {
  if ($("shot").reportValidity()) load($("shot").valueAsNumber);
  else $("shot").value = shot;
};
$("shot").onkeydown = (event) => {
  if (event.key === "Enter") $("shot").blur();
};
$("prev").onclick = () => load(shot - 2);
$("next").onclick = () => load(shot + 2);
$("reset").onclick = () => load(shot);
load(shot);
