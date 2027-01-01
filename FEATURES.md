# Decoder API and data formats

[Project overview](README.md) · [Quick start](README.md#quick-start) · [CLI](README.md#command-line) · [Guide](GUIDE.md)

[Surface-code layout](#surface-code-layout) · [Measurements and detectors](#measurements-and-detectors) · [Decode as rounds arrive](#decode-as-rounds-arrive) · [Model profiles](#model-profiles) · [Training and checkpoints](#training-and-checkpoints) · [File interchange](#file-interchange) · [Evaluation](#evaluation)

## Surface-code layout

`surfaceCode(distance, basis)` builds a rotated square patch with an odd distance from 3 through 101. Choose `"X"` or `"Z"`. Data sites have row-major indices on the d × d grid. Stabilizers occupy a subset of the (d + 1) × (d + 1) grid in row-major order. At (row, col), a Z check has even row + col, and an X check has odd row + col. Each interior check touches four data sites. A boundary check touches two.

`code.stabilizers[i]` exposes the position, basis and participating data sites. `code.onBasis` lists the checks determined by the initial preparation and final readout. `code.lines` lists equivalent logical observables. Z starts at the left column and X starts at the bottom row.

`parities(code, data)` returns on-basis stabilizers from the d² data readouts. `logicalObservables(code, bits)` computes binary parities for the logical lines. For nonzero initial states, XOR the initial and final logical parities to construct training labels.

## Measurements and detectors

`fromMeasurements(code, { rounds, data, initial?, leakage? })` accepts arrays or typed arrays of probabilities. Provide one vector of d² − 1 measurements per cycle, the final d² data measurements and optionally the initial on-basis parities. A probability of 0.5 represents maximum uncertainty. Optional leakage vectors have the same shape as the cycle measurements.

```js
import { surfaceCode, fromMeasurements } from "alphaqubit-typescript";

const code = surfaceCode(3, "Z");
const shot = fromMeasurements(code, {
  rounds: [
    [0, 0, 0.9, 0, 0, 0, 0, 0],
    [0, 0, 0.8, 0, 0, 0, 0, 0],
  ],
  data: [1, 0, 0, 0, 0, 0, 0, 0, 0],
});
```

The event probability for successive measurements a and b is `softXor(a, b) = a(1 − b) + (1 − a)b`. The first off-basis events are zero. The final round contains only the on-basis checks. For soft final readout studies, randomize the prepared logical state to control the information available through analogue probabilities.

`fromDetectors(code, bits)` consumes R × (d² − 1) binary detectors in this order.

| Segment | Width | Order |
| --- | ---: | --- |
| First cycle | (d² − 1) / 2 | On-basis |
| Cycles 2 through R | d² − 1 each | All stabilizers |
| Final data readout | (d² − 1) / 2 | On-basis |

The decoder integrates binary events with an all-zero reference frame. This gives the measurement convention used by the bundled checkpoint. `toDetectors(code, shot)` extracts hard events. A round trip preserves the detector bits. To retain absolute measurements, use the original measurement arrays.

## Decode as rounds arrive

```js
const stream = model.start();
for (const round of shot.rounds) stream.push(round);
const result = stream.finish(shot.final);
```

A `Round` has `measurements` and `events` vectors, with optional `leakage` and `leakageEvents`. Each stream keeps its own hidden state, previous events and cycle count. `finish` branches from the current state, so you can score a provisional final readout and continue pushing rounds. Start a fresh stream after changing the model weights.

`model.decode(shot)` runs the same computation in one call. `logit`, `probability` and `flip` refer to the first logical line. Positive logits select a flip. The `logits` array contains all d readout values. Use all-line labels when training a model to predict every line. The included checkpoint uses the first observable only. `ensemble(models, shot)` averages logits from models with a common basis and distance before applying the sigmoid.

## Model profiles

```js
import { AlphaQubit, modelConfig } from "alphaqubit-typescript";

const config = modelConfig("sycamore", { distance: 5, basis: "Z" });
const model = new AlphaQubit({ ...config, seed: 7 });
```

New instances start with seeded weights. Use `AlphaQubit.fromCheckpoint(value)` to load a trained model. The two research profiles follow the sizes in [Extended Data Fig. 8](https://pmc.ncbi.nlm.nih.gov/articles/PMC11602728/). The defaults support small CPU experiments.

| Setting | compact | sycamore | scaling |
| --- | ---: | ---: | ---: |
| State width | 8 | 320 | 256 |
| Transformer layers per round | 1 | 3 | 3 |
| Heads × key width | 2 × 4 | 4 × 32 | 4 × 32 |
| Gated block widening | 2 | 5 | 5 |
| Convolution channels | 4 | 160 | 128 |
| Dilations | 1 | 1, 1, 1 at d=3 or 1, 1, 2 at d=5 | 1, 2, 4 |
| Pair bias width and residual blocks | Off | 48 and 8 | Off |
| Readout width and residual blocks | 8 and 2 | 64 and 16 | 32 and 4 |

The embedder sums stabilizer identities with projected measurement, event and leakage features. It uses a distinct final projection and a learned vector for missing checks. Two residual blocks process each embedding. Each update adds the embedding to the state and scales by 1/√2. The shared recurrent core applies pre-normalized attention, a GELU-gated projection and residual dilated convolutions on the scattered grid. Set `biasWidth` above zero for learned spatial bias and seven temporal correlation features. The static pair projections are shared across rounds.

The readout applies a valid 2 × 2 convolution, projects channels and pools perpendicular to the logical lines. This implementation uses float64 CPU arithmetic, tanh-approximated GELU, pre-normalized residual MLPs, a learned padding vector and a cycle embedding capped at `maxCycles` (25 by default). Later cycles continue to update the recurrent state. The model accepts up to 50 million parameters and 16,777,216 entries in its largest attention score or pair feature matrix. Actual memory use depends on the full layer and round count.

## Training and checkpoints

`simulator(code, noise)` returns a seeded function of the cycle count. The phenomenological simulator tracks X and Z error frames. It distributes the data error probability uniformly over X, Y and Z and applies independent stabilizer and final readout flips. Defaults are `data=0.03`, `measurement=0.02`, `readout=0` and `seed=1`. Each sample returns `{ shot, label, labels }`. For device-specific simulations, use a fitted detector error model.

`new Trainer(model, options)` supports AdamW, LAMB and Lion via `optimizer` values `"adamw"`, `"lamb"` and `"lion"`. Defaults use AdamW, learning rate 0.003, global gradient norm clip 1, weight decay 0.00001 and auxiliary weight 0.02. Set `anchor: true` to regularize toward the model at trainer creation. The optional second argument of `trainBatch(batch, learningRate)` supports a step-dependent schedule.

Batches may mix durations. Each example supplies a binary `label` for the primary line. Optional `labels` supply all d targets, with `labels[0] === label`. Training averages binary cross-entropy over the supplied lines, then over shots. The auxiliary head predicts the next bulk measurement from the current state. `trainer.gradients(batch)` calculates the same loss and returns copied gradients in checkpoint order. Backpropagation covers all rounds, accumulating one shot at a time. Training memory grows with the longest shot.

`model.checkpoint()` returns the JSON-compatible `alphaqubit-typescript/v1` format with configuration and flat, row-major named weights. The loader validates configuration fields, parameter names, sizes and finite values. A new trainer on a restored model starts fresh optimizer moments. For identical runs use the same seeds, example order and runtime.

## File interchange

| API | Purpose |
| --- | --- |
| `readB8(bytes, width, index)` and `packB8(rows)` | Read or write [Stim b8](https://github.com/quantumlib/Stim/blob/main/doc/result_formats.md#b8) with little-endian bits and byte-aligned shots |
| `readLabels(text)` | Parse one binary observable per line in Stim 01 format |
| `b8Dataset(code, rounds, bytes, labels)` | Iterate canonical rows or call `.at(i)` for a single shot |
| `parseDEM(text)` | Read a flattened [Stim detector error model](https://github.com/quantumlib/Stim/blob/main/doc/file_format_dem_detector_error_model.md) with detector annotations, errors, graphlike separators and logical observable L0 |
| `demSampler(dem, seed)` | Return a sampler producing `{ bits, label }`. The optional sampling argument scales fault probabilities from 0 to 1 |
| `sycamoreLayout(directoryName, dem)` | Convert Google’s 2022 chip coordinates and time boundaries into a canonical permutation |
| `sycamoreDataset(layout, bytes, labels)` | Read detector rows directly from the hardware archive using that permutation |

Use Stim’s `DetectorErrorModel.flattened()` for files with loops and relative shifts. Every component joined by `^` belongs to the same sampled fault. The [hardware loader](reference/data.mjs) shows the complete input path.

## Evaluation

`evaluate(model, examples)` counts wrong logical flips, uncorrected errors and mean cross-entropy. `logicalErrorPerRound(rate, rounds)` inverts a fixed-duration fidelity decay assuming unit initial fidelity. `fitLogicalError(points, options)` fits log fidelity with an estimated intercept and returns the slope, initial fidelity, per-round rate and R². Each point contains `{ rounds, errors, shots }`. The default uses equal weights. For the 2022 Sycamore analysis use `{ minRounds: 3, weighting: "binomial" }` to weight by the inverse propagated variance of log fidelity.

CLI `decode` reads a canonical bit string, a JSON array, a measurement object or a prepared shot. `evaluate` and the training flags `--detectors` and `--labels` use canonical rows. Use `--init MODEL` to fine-tune existing weights and a fresh output path for each run.
