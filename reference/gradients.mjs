import {
  AlphaQubit,
  Trainer,
  simulator,
  fromMeasurements,
} from "alphaqubit-typescript";

// Include both a hard shot with all line labels and a soft shot with one label.
const fixtures = [];
for (const basis of ["X", "Z"]) {
  const model = new AlphaQubit({
    basis,
    seed: 142,
    width: 4,
    heads: 2,
    keySize: 3,
    widening: 3,
    layers: 2,
    biasWidth: 4,
    biasLayers: 2,
    dilations: [1, 2],
    convChannels: basis === "Z" ? 4 : 3,
    readoutWidth: 5,
    readoutWidening: 2,
  });
  const batch = [
    simulator(model.code, { seed: 73, data: 0.2 })(2),
    {
      shot: fromMeasurements(model.code, {
        rounds: [
          [0.1, 0.9, 0.7, 0.4, 0.5, 1, 0, 0.02],
          [1, 0, 0, 0, 1, 1, 1, 0],
          [0, 0.1, 0.3, 0.8, 1, 0, 0, 0.5],
        ],
        data: [0, 0, 1, 0, 0, 1, 0, 0, 0],
        leakage: [
          [0, 0, 0, 0.3, 0, 0, 0, 0.7],
          [0, 0, 0.1, 0.05, 0, 0, 0.3, 0],
          [0, 0, 0, 0, 0, 0, 0, 0],
        ],
      }),
      label: 1,
    },
  ];
  const trainer = new Trainer(model);
  const { loss } = trainer.gradients(batch);
  fixtures.push({
    basis,
    batch,
    loss,
    config: model.config,
    logits: batch.map((x) => model.decode(x.shot).logits),
    weights: Object.fromEntries(
      Array.from(model.network.params, ([name, x]) => [
        name,
        { shape: [x.rows, x.cols], values: [...x.data], gradient: [...x.grad] },
      ]),
    ),
  });
}
console.log(JSON.stringify(fixtures));
