import {
  AlphaQubit,
  Trainer,
  evaluate,
  simulator,
} from "alphaqubit-typescript";

const model = new AlphaQubit({ distance: 3, basis: "X", seed: 13 });
const training = simulator(model.code, { seed: 23, data: 0.08 });
const validation = simulator(model.code, { seed: 53, data: 0.08 });
const heldOut = Array.from({ length: 512 }, () => validation(1));
const trainer = new Trainer(model);
console.log("Before", evaluate(model, heldOut));
for (let step = 0; step < 300; step++) {
  trainer.trainBatch(Array.from({ length: 32 }, () => training(1)));
}
const restored = AlphaQubit.fromCheckpoint(model.checkpoint());
console.log("After", evaluate(restored, heldOut));
