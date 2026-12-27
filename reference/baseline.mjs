import assert from "node:assert/strict";
import { readdirSync } from "node:fs";
import { fitLogicalError, readLabels } from "alphaqubit-typescript";
import { loadExperiment } from "./data.mjs";

const root = process.argv[2] ?? "artifacts/data";
const groups = new Map();
for (const name of readdirSync(root)
  .filter((name) => name.startsWith("surface_code_"))
  .sort()) {
  const { layout, read } = loadExperiment(root, name);
  const actual = readLabels(read("obs_flips_actual.01").toString());
  const predicted = readLabels(
    read("obs_flips_predicted_by_tensor_network_contraction.01").toString(),
  );
  assert.equal(predicted.length, actual.length);
  const errors = actual.reduce(
    (count, label, i) => count + (predicted[i] ^ label),
    0,
  );
  const group = name.replace(/_r\d+_/, "_");
  if (!groups.has(group)) groups.set(group, []);
  groups
    .get(group)
    .push({ rounds: layout.rounds, errors, shots: actual.length });
}
for (const [distance, target] of [
  [3, 0.03028],
  [5, 0.02914],
]) {
  const fits = [];
  for (const [group, points] of groups)
    if (group.includes("_d" + distance + "_")) {
      assert.equal(points.length, 13);
      fits.push(
        fitLogicalError(points, { minRounds: 3, weighting: "binomial" }),
      );
    }
  assert.equal(fits.length, distance === 3 ? 8 : 2);
  const mean =
    fits.reduce((a, f) => a + f.logicalErrorPerRound, 0) / fits.length;
  console.log({
    distance,
    groups: fits.length,
    mean,
    published: target,
    minR2: Math.min(...fits.map((f) => f.rSquared)),
  });
  assert.ok(
    Math.abs(mean - target) < 0.000005,
    "Published rounding for the tensor-network baseline",
  );
}
