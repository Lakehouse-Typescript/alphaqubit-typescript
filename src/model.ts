import { modelConfig, type ModelConfig, type ModelOptions } from "./config.js";
import { Network } from "./network.js";
import { Matrix, Tape } from "./ops.js";
import {
  surfaceCode,
  type SurfaceCode,
  type Shot,
  type Round,
  type Values,
} from "./surface.js";
import { integer } from "./validation.js";

export interface Prediction {
  readonly logit: number;
  readonly probability: number;
  readonly flip: 0 | 1;
  readonly logits: readonly number[];
}

export interface Checkpoint {
  format: "alphaqubit-typescript/v1";
  config: ModelConfig;
  weights: Record<string, number[]>;
}

export function sigmoid(x: number): number {
  const e = Math.exp(-Math.abs(x));
  return x < 0 ? e / (1 + e) : 1 / (1 + e);
}

function prediction(logits: number[]): Prediction {
  if (!logits.every(Number.isFinite))
    throw new RangeError("Non-finite readout");
  const logit = logits[0];
  return {
    logit,
    probability: sigmoid(logit),
    flip: logit > 0 ? 1 : 0,
    logits,
  };
}

export interface DecoderStream {
  readonly cycles: number;
  push(round: Round): void;
  /** Score a data readout without changing the state for subsequent rounds. */
  finish(final: Round): Prediction;
}

export class AlphaQubit {
  readonly config: ModelConfig;
  readonly code: SurfaceCode;
  readonly parameterCount: number;
  /** @internal */
  readonly network: Network;
  private readonly bulkScratch = new Tape(false);
  private readonly finalScratch = new Tape(false);
  constructor(options: ModelOptions = {}) {
    this.config = modelConfig("compact", options);
    this.code = surfaceCode(this.config.distance, this.config.basis);
    this.network = new Network(this.code, this.config, options.seed ?? 1);
    this.parameterCount = this.network.size;
  }

  start(): DecoderStream {
    const net = this.network;
    const version = net.revision;
    const bias = net.biases(new Tape(false));
    const state = new Matrix(net.initial.rows, net.initial.cols, false);
    const previous = net.zeros.slice();
    // Each call copies its result into the stream's own state. Scratch space
    // can be reused even when callers interleave several independent streams.
    const bulk = this.bulkScratch,
      finalTape = this.finalScratch;
    let cycles = 0;
    const check = (t: Tape) => {
      if (net.revision !== version)
        throw new Error("Model weights changed during the stream");
      t.reset();
    };
    return {
      get cycles() {
        return cycles;
      },
      push(round) {
        check(bulk);
        const next = net.step(bulk, state, round, previous, bias);
        state.data.set(next.data);
        previous.set(round.events);
        cycles++;
      },
      finish(final) {
        check(finalTape);
        integer(cycles, "rounds");
        const last = net.step(finalTape, state, final, previous, bias, true);
        return prediction(Array.from(net.read(finalTape, last, cycles).data));
      },
    };
  }

  decode(shot: Shot): Prediction {
    const stream = this.start();
    for (const round of shot.rounds) stream.push(round);
    return stream.finish(shot.final);
  }

  checkpoint(): Checkpoint {
    const weights = Object.fromEntries(
      Array.from(this.network.params, ([name, w]) => [
        name,
        Array.from(w.data),
      ]),
    );
    return { format: "alphaqubit-typescript/v1", config: this.config, weights };
  }

  static fromCheckpoint(value: unknown): AlphaQubit {
    const cp = value as Checkpoint;
    if (
      !cp ||
      cp.format !== "alphaqubit-typescript/v1" ||
      !cp.config ||
      !cp.weights
    )
      throw new TypeError("Expected an alphaqubit-typescript/v1 checkpoint");
    for (const key of Object.keys(modelConfig()) as (keyof ModelConfig)[]) {
      if (!Object.hasOwn(cp.config, key) || cp.config[key] == null)
        throw new TypeError("Missing configuration field " + key);
    }
    const model = new AlphaQubit(cp.config);
    if (Object.keys(cp.weights).length !== model.network.params.size)
      throw new TypeError("Unexpected parameter count");
    for (const [name, w] of model.network.params) {
      const values = cp.weights[name];
      if (!Array.isArray(values) || values.length !== w.data.length)
        throw new TypeError("Invalid shape for " + name);
      for (let i = 0; i < values.length; i++) {
        if (!Number.isFinite(values[i]))
          throw new TypeError("Non-finite value in " + name);
        w.data[i] = values[i];
      }
    }
    return model;
  }
}

export function ensemble(
  models: readonly AlphaQubit[],
  shot: Shot,
): Prediction {
  integer(models.length, "model count");
  const { distance, basis } = models[0].code;
  const logits = new Array<number>(distance).fill(0);
  for (const model of models) {
    if (model.code.basis !== basis || model.code.distance !== distance)
      throw new RangeError("Ensemble layouts must match");
    const result: Values = model.decode(shot).logits;
    for (let i = 0; i < distance; i++) logits[i] += result[i] / models.length;
  }
  return prediction(logits);
}
