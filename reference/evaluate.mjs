import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  AlphaQubit,
  evaluate,
  readLabels,
  b8Dataset,
  toDetectors,
} from "alphaqubit-typescript";
import { loadExperiment } from "./data.mjs";

const [root = "artifacts/data", path = "examples/sycamore/model.json"] =
  process.argv.slice(2);
const data = loadExperiment(root);
const read = (file) => readFileSync("examples/sycamore/" + file);
const model = AlphaQubit.fromCheckpoint(JSON.parse(readFileSync(path, "utf8")));
const bundled = b8Dataset(
  model.code,
  3,
  read("detectors.b8"),
  readLabels(read("labels.01").toString()),
);
let i = 0;
for (const { shot, label } of data.test()) {
  const row = bundled.at(i++);
  assert.equal(label, row.label);
  assert.deepEqual(
    toDetectors(model.code, shot),
    toDetectors(model.code, row.shot),
  );
}
assert.equal(i, bundled.length);
const result = evaluate(model, bundled);
console.log(result);
if (path === "examples/sycamore/model.json") assert.equal(result.errors, 2172);
const actual = readLabels(data.read("obs_flips_actual.01").toString());
for (const method of [
  "pymatching",
  "correlated_matching",
  "tensor_network_contraction",
]) {
  const predictions = readLabels(
    data.read("obs_flips_predicted_by_" + method + ".01").toString(),
  );
  assert.equal(predictions.length, actual.length);
  let errors = 0;
  for (let i = 1; i < actual.length; i += 2)
    errors += predictions[i] ^ actual[i];
  console.log({ method, errors, errorRate: errors / result.shots });
}
