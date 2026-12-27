import { writeFileSync } from "node:fs";
import { AlphaQubit, Trainer, evaluate } from "alphaqubit-typescript";
import { loadExperiment } from "./data.mjs";

const [root = "artifacts/data", out = "artifacts/model.json"] =
  process.argv.slice(2);
const data = loadExperiment(root);
const model = new AlphaQubit({ distance: 3, basis: "Z", seed: 5 });
const pretrain = new Trainer(model, { learningRate: 0.003 });
const validation = Array.from(data.validation());
let best = Infinity;
function validate(phase, step) {
  const { errors, crossEntropy } = evaluate(model, validation);
  console.log({ phase, step, errors, crossEntropy });
  if (crossEntropy < best) {
    best = crossEntropy;
    writeFileSync(out, JSON.stringify(model.checkpoint()) + "\n");
  }
}
console.log("Parameters", model.parameterCount);
for (let i = 1; i <= 6000; i++) {
  const scale = Math.min(1, 0.5 + i / 2000);
  const batch = Array.from({ length: 64 }, () => data.synthetic(scale));
  pretrain.trainBatch(batch, i <= 4000 ? 0.003 : 0.001);
  if (i % 500 === 0) validate("pretrain", i);
}

// Shuffle only the training portion of the even-indexed shots.
const training = Array.from(data.training());
const fineTune = new Trainer(model, { anchor: true, weightDecay: 0.08 });
let seed = 731;
for (let epoch = 1; epoch <= 6; epoch++) {
  for (let i = training.length - 1; i > 0; i--) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    const j = Math.floor(((i + 1) * seed) / 2 ** 32);
    [training[i], training[j]] = [training[j], training[i]];
  }
  for (let i = 0; i < training.length; i += 64)
    fineTune.trainBatch(
      training.slice(i, i + 64),
      epoch <= 3 ? 0.0006 : 0.0002,
    );
  validate("finetune", epoch);
}
