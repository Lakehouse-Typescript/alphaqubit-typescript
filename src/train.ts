import { type AlphaQubit, sigmoid } from "./model.js";
import { type Matrix, Tape } from "./ops.js";
import type { Example } from "./surface.js";
import { integer, probability, vector } from "./validation.js";

export interface TrainOptions {
  learningRate?: number;
  optimizer?: "adamw" | "lion" | "lamb";
  weightDecay?: number;
  clipNorm?: number;
  /** Relative weight for predicting the next round's stabilizer measurements. */
  auxiliaryWeight?: number;
  /** Penalize drift from the weights at the start of fine-tuning. */
  anchor?: boolean;
}

export interface BatchResult {
  loss: number;
  logicalLoss: number;
  auxiliaryLoss: number;
  errors: number;
  shots: number;
  gradientNorm: number;
}

export function binaryLoss(logit: number, label: number): number {
  return (
    Math.max(0, logit) - logit * label + Math.log1p(Math.exp(-Math.abs(logit)))
  );
}

function supervise(
  logits: Matrix,
  index: number,
  label: number,
  weight: number,
) {
  const x = logits.data[index];
  logits.grad[index] += (sigmoid(x) - label) * weight;
  return binaryLoss(x, label);
}

function positive(x: number, name: string) {
  if (!Number.isFinite(x) || x <= 0)
    throw new RangeError(name + " must be finite and positive");
  return x;
}

export class Trainer {
  readonly model: AlphaQubit;
  readonly options: Readonly<Required<TrainOptions>>;
  private readonly tape = new Tape(true);
  private readonly pairTape = new Tape(true);
  private readonly states;
  private iteration = 0;
  private version: number;

  constructor(model: AlphaQubit, options: TrainOptions = {}) {
    this.model = model;
    this.version = model.network.revision;
    const optimizer = options.optimizer ?? "adamw";
    if (!["adamw", "lion", "lamb"].includes(optimizer))
      throw new TypeError("Unknown optimizer");
    this.options = Object.freeze({
      optimizer,
      learningRate: positive(options.learningRate ?? 0.003, "learningRate"),
      weightDecay: probability(options.weightDecay ?? 0.00001, "weightDecay"),
      auxiliaryWeight: probability(
        options.auxiliaryWeight ?? 0.02,
        "auxiliaryWeight",
      ),
      clipNorm: positive(options.clipNorm ?? 1, "clipNorm"),
      anchor: options.anchor ?? false,
    });
    this.states = Array.from(model.network.params, ([name, param]) => ({
      param,
      decay: !name.endsWith(".bias") && !name.endsWith(".scale"),
      initial: options.anchor ? param.data.slice() : undefined,
      first: new Float64Array(param.data.length),
      second: new Float64Array(param.data.length),
    }));
  }

  get steps(): number {
    return this.iteration;
  }

  /** Compute the mean batch gradient by backpropagating through all rounds
   * of one shot at a time. The static pair embedding has a separate tape. */
  private accumulate(batch: readonly Example[]): BatchResult {
    if (this.version !== this.model.network.revision)
      throw new Error("Model was updated by another trainer");
    const shots = integer(batch.length, "batch size");
    const { network: net, code } = this.model;
    const n = code.stabilizers.length;
    const aux = this.options.auxiliaryWeight;
    for (const { param } of this.states) param.grad.fill(0);
    net.initial.grad.fill(0);
    this.pairTape.reset();
    const bias = net.biases(this.pairTape);
    let logicalLoss = 0,
      auxiliaryLoss = 0,
      errors = 0;
    const t = this.tape;
    for (const { shot, label, labels } of batch) {
      integer(label, "label", 0, 1);
      if (labels) {
        vector(labels, code.distance, "labels", true);
        if (labels[0] !== label)
          throw new RangeError("labels[0] must equal label");
      }
      const cycles = integer(shot.rounds.length, "rounds");
      t.reset();
      let state = net.initial;
      let previous: ArrayLike<number> = net.zeros;
      for (let i = 0; i < cycles; i++) {
        const round = shot.rounds[i];
        state = net.step(t, state, round, previous, bias);
        previous = round.events;
        if (aux && i + 1 < cycles) {
          const next = net.auxiliary(t, state);
          const target = shot.rounds[i + 1].measurements;
          const count = (cycles - 1) * n;
          for (let j = 0; j < n; j++)
            auxiliaryLoss +=
              supervise(next, j, target[j], aux / (shots * count)) / count;
        }
      }
      const final = net.step(t, state, shot.final, previous, bias, true);
      const logits = net.read(t, final, cycles);
      const count = labels?.length ?? 1;
      for (let i = 0; i < count; i++)
        logicalLoss +=
          supervise(logits, i, labels?.[i] ?? label, 1 / (count * shots)) /
          count;
      if (Number(logits.data[0] > 0) !== label) errors++;
      t.backward();
    }
    this.pairTape.backward();
    let norm2 = 0;
    for (const { param } of this.states)
      for (let i = 0; i < param.grad.length; i++) norm2 += param.grad[i] ** 2;
    const loss = (logicalLoss + aux * auxiliaryLoss) / shots;
    if (!Number.isFinite(norm2) || !Number.isFinite(loss))
      throw new RangeError("Non-finite loss or gradient");
    return {
      loss,
      logicalLoss: logicalLoss / shots,
      auxiliaryLoss: auxiliaryLoss / shots,
      errors,
      shots,
      gradientNorm: Math.sqrt(norm2),
    };
  }

  /** Return an independent copy of each derivative, using checkpoint names and order. */
  gradients(batch: readonly Example[]) {
    const result = this.accumulate(batch);
    const gradients = Object.fromEntries(
      Array.from(this.model.network.params, ([name, w]) => [
        name,
        w.grad.slice(),
      ]),
    );
    return { ...result, gradients };
  }

  trainBatch(
    batch: readonly Example[],
    learningRate = this.options.learningRate,
  ): BatchResult {
    positive(learningRate, "learningRate");
    const result = this.accumulate(batch);
    const { optimizer, clipNorm, weightDecay } = this.options;
    const factor = Math.min(1, clipNorm / (result.gradientNorm || 1));
    const step = ++this.iteration;
    const b1 = 0.9,
      b2 = optimizer === "lamb" ? 0.95 : optimizer === "lion" ? 0.99 : 0.999;
    const c1 = 1 / (1 - b1 ** step),
      c2 = 1 / (1 - b2 ** step);
    for (const { param, first, second, decay, initial } of this.states) {
      const x = param.data,
        update = param.grad;
      let x2 = 0,
        u2 = 0;
      for (let i = 0; i < x.length; i++) {
        const g = update[i] * factor;
        let delta: number;
        if (optimizer === "lion") {
          delta = Math.sign(b1 * first[i] + (1 - b1) * g);
          first[i] = b2 * first[i] + (1 - b2) * g;
        } else {
          first[i] = b1 * first[i] + (1 - b1) * g;
          second[i] = b2 * second[i] + (1 - b2) * g * g;
          delta = (first[i] * c1) / (Math.sqrt(second[i] * c2) + 1e-8);
        }
        if (decay) delta += weightDecay * (x[i] - (initial?.[i] ?? 0));
        update[i] = delta;
        x2 += x[i] * x[i];
        u2 += delta * delta;
      }
      const rate =
        learningRate *
        (optimizer === "lamb" && x2 && u2 ? Math.sqrt(x2 / u2) : 1);
      for (let i = 0; i < x.length; i++) x[i] -= rate * update[i];
    }
    this.model.network.changed();
    this.version = this.model.network.revision;
    return result;
  }
}
