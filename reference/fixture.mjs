import { mkdirSync, writeFileSync } from "node:fs";
import { packB8, toDetectors } from "alphaqubit-typescript";
import { loadExperiment } from "./data.mjs";

const data = loadExperiment(process.argv[2] ?? "artifacts/data");
const rows = [],
  labels = [];
for (const { shot, label } of data.test()) {
  rows.push(toDetectors(data.layout.code, shot));
  labels.push(label);
}
const dir = process.argv[3] ?? "artifacts/fixture";
mkdirSync(dir, { recursive: true });
writeFileSync(dir + "/detectors.b8", packB8(rows));
writeFileSync(dir + "/labels.01", labels.join("\n") + "\n");
