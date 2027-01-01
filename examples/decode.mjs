// Run `npm run demo` from the repository root.

import { readFileSync } from "node:fs";
import {
  AlphaQubit,
  b8Dataset,
  readLabels,
  evaluate,
} from "alphaqubit-typescript";

const read = (name) =>
  readFileSync(new URL("./sycamore/" + name, import.meta.url));
const model = AlphaQubit.fromCheckpoint(
  JSON.parse(read("model.json").toString()),
);
const data = b8Dataset(
  model.code,
  3,
  read("detectors.b8"),
  readLabels(read("labels.01").toString()),
);

const example = data.at(6);
const prediction = model.decode(example.shot);
console.log("Sycamore shot 13, distance 3, Z basis, three rounds");
console.log("Predicted flip probability", prediction.probability.toFixed(4));
console.log(
  "Predicted flip",
  prediction.flip,
  "· observed flip",
  example.label,
);
const report = evaluate(model, data);
console.log("Odd-indexed shots", report.shots);
console.log(
  "Uncorrected errors",
  report.uncorrectedErrors,
  "· decoded errors",
  report.errors,
);
console.log(
  "Logical error per shot",
  (100 * report.errorRate).toFixed(3) + "%",
);
