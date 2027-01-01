# AlphaQubit evaluation and training guide

[Project overview](README.md) · [Quick start](README.md#quick-start) · [CLI quick reference](README.md#command-line) · [Features](FEATURES.md)

[Package API](#use-the-package) · [Training](#train-a-model) · [CLI](#command-line)

## Held-out results

On one distance-3, Z-basis, three-round memory experiment, the compact model reduced the error rate from **21.000% to 8.688%**. The table compares predictions on the same 25,000 odd-indexed shots from [Google Quantum AI’s public dataset](https://zenodo.org/records/6804040).

| Method | Errors | Error per shot |
| --- | ---: | ---: |
| Leave the logical result unchanged | 5,250 | 21.000% |
| Archived PyMatching predictions | 2,282 | 9.128% |
| **Included TypeScript checkpoint** | **2,172** | **8.688%** |
| Archived correlated matching predictions | 2,146 | 8.584% |
| Archived tensor-network predictions | 1,914 | 7.656% |

This is an independent implementation of the [AlphaQubit architecture](https://doi.org/10.1038/s41586-024-08148-8). The example uses one 2,246-parameter model and the patch centred at chip coordinates (3, 5). The paper reports ensembles and fits the error **per round** across durations, bases, locations and folds. The [reference guide](reference/README.md) gives the exact training split and a separate reproduction of the published tensor-network baseline.

## Use the package

Run `npm pack` in the checkout, then `npm install /path/to/alphaqubit-typescript-0.1.0.tgz` in a consuming project. Save the example as an ES module.

```js
import { readFileSync } from "node:fs";
import { AlphaQubit, fromDetectors } from "alphaqubit-typescript";

const url = new URL(import.meta.resolve("alphaqubit-typescript/sycamore.json"));
const model = AlphaQubit.fromCheckpoint(JSON.parse(readFileSync(url, "utf8")));
const bits = Uint8Array.from("010001000100000001000000", Number);
const shot = fromDetectors(model.code, bits);
const result = model.decode(shot);

console.log(result.flip, result.probability.toFixed(4)); // 1 0.8197
```

A flip of 1 means to invert the measured logical bit. The network sees only syndrome features. The observed flip stays separate for evaluation. In a browser, load the checkpoint with `JSON.parse(await file.text())` from a file picker.

For a sequence of labeled shots, use `evaluate(model, examples)`. The async form
`await evaluateStream(model, source, { signal })` accepts a cursor or an async
generator and awaits each prediction before requesting the next shot. Pass the
same signal to your source to cancel pending reads.

## Train a model

```js
import { AlphaQubit, Trainer, simulator } from "alphaqubit-typescript";

const model = new AlphaQubit({ distance: 3, basis: "X", seed: 13 });
const sample = simulator(model.code, { seed: 23, data: 0.08 });
const trainer = new Trainer(model);

for (let step = 0; step < 300; step++) {
  trainer.trainBatch(Array.from({ length: 32 }, () => sample(1)));
}

const checkpoint = JSON.stringify(model.checkpoint());
```

Run `node examples/train.mjs` after building to compare held-out loss before and after training. The [hardware training script](reference/train.mjs) pretrains on a detector error model and fine-tunes on real shots. The [model profiles](FEATURES.md#model-profiles) include the larger Sycamore and scaling configurations for research.

## Command line

```sh
node dist/cli.js demo
node dist/cli.js decode examples/sycamore/model.json 010001000100000001000000
node dist/cli.js evaluate examples/sycamore/model.json examples/sycamore/detectors.b8 examples/sycamore/labels.01 --rounds 3
node dist/cli.js train local-model.json --distance 3 --basis X --rounds 1 --steps 300 --data-error 0.08
node dist/cli.js --help
```

For your own evaluation, pair each byte-aligned detector shot in `detectors.b8` with one line in `labels.01` in the same order. Each line holds a single `0` or `1`. The reader accepts LF and CRLF endings and an optional final newline.

Installed projects can use `npx alphaqubit-ts` in place of `node dist/cli.js`. Commands print JSON for use in scripts.

## Development

```sh
npm run typecheck
npm test
npm run reference:browser
npm run reference:package
```

The [local verification guide](reference/README.md) covers numerical checks against PyTorch, raw measurement conversion with Stim and result reproduction. The [Apache 2.0 license](LICENSE) covers the implementation. [NOTICE](NOTICE) credits the public data and describes its CC BY 4.0 terms.
