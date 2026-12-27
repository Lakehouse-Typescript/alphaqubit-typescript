import { type Prediction } from "./model.js";
import type { Example, Shot } from "./surface.js";
import { integer, probability } from "./validation.js";
import { binaryLoss } from "./train.js";

export interface ErrorPoint {
  rounds: number;
  errors: number;
  shots: number;
}

export function logicalErrorPerRound(
  errorRate: number,
  rounds: number,
): number {
  integer(rounds, "rounds");
  probability(errorRate, "errorRate");
  if (errorRate > 0.5) throw new RangeError("Negative fidelity");
  return -0.5 * Math.expm1(Math.log1p(-2 * errorRate) / rounds);
}

export interface FitOptions {
  minRounds?: number;
  /** Propagate binomial shot noise into the variance of log fidelity. */
  weighting?: "uniform" | "binomial";
}

/** Least squares on log fidelity with a free intercept (Methods, Eq. 5). */
export function fitLogicalError(
  points: readonly ErrorPoint[],
  options: FitOptions = {},
) {
  const { minRounds = 1, weighting = "uniform" } = options;
  if (weighting !== "uniform" && weighting !== "binomial")
    throw new TypeError("Unknown fit weighting");
  integer(minRounds, "minRounds");
  const data = points
    .map(({ rounds, shots, errors }) => {
      integer(shots, "shots");
      integer(rounds, "rounds");
      integer(errors, "errors", 0, shots);
      return { rounds, shots, rate: errors / shots };
    })
    .filter((x) => x.rounds >= minRounds);
  if (data.length < 2)
    throw new RangeError("Need at least two experiment durations");
  const xy = data.map(({ rounds: x, rate, shots }) => {
    if (rate >= 0.5)
      throw new RangeError("A log fit requires positive fidelity");
    if (weighting === "binomial" && !rate)
      throw new RangeError("A binomial fit requires nonzero variance");
    const w =
      weighting === "binomial"
        ? (shots * (1 - 2 * rate) ** 2) / (4 * rate * (1 - rate))
        : 1;
    return { x, y: Math.log1p(-2 * rate), w };
  });
  const weight = xy.reduce((a, p) => a + p.w, 0);
  const mx = xy.reduce((a, p) => a + p.x * p.w, 0) / weight;
  const my = xy.reduce((a, p) => a + p.y * p.w, 0) / weight;
  let xx = 0,
    xySum = 0,
    yy = 0;
  for (const { x, y, w } of xy) {
    xx += w * (x - mx) ** 2;
    xySum += w * (x - mx) * (y - my);
    yy += w * (y - my) ** 2;
  }
  if (xy.every((point) => point.x === xy[0].x))
    throw new RangeError("Need distinct experiment durations");
  const slope = xySum / xx,
    intercept = my - slope * mx;
  if (slope > 0)
    throw new RangeError(
      "Increasing fidelity is inconsistent with a decay model",
    );
  return {
    slope,
    intercept,
    initialFidelity: Math.exp(intercept),
    logicalErrorPerRound: slope === 0 ? 0 : -0.5 * Math.expm1(slope),
    rSquared: yy ? Math.min(1, xySum ** 2 / (xx * yy)) : 1,
  };
}

class Evaluation {
  private shots = 0;
  private errors = 0;
  private flips = 0;
  private loss = 0;

  add(result: Prediction, label: number) {
    this.errors += Number(result.flip !== label);
    this.flips += label;
    this.loss += binaryLoss(result.logit, label);
    this.shots++;
  }

  result() {
    const { shots, errors, flips, loss } = this;
    integer(shots, "shots");
    return {
      shots,
      errors,
      errorRate: errors / shots,
      uncorrectedErrors: flips,
      uncorrectedRate: flips / shots,
      crossEntropy: loss / shots,
    };
  }
}

export function evaluate(
  decoder: { decode(shot: Shot): Prediction },
  examples: Iterable<Example>,
) {
  const metrics = new Evaluation();
  for (const { shot, label } of examples) {
    integer(label, "label", 0, 1);
    metrics.add(decoder.decode(shot), label);
  }
  return metrics.result();
}

/** Score one example at a time, preserving the producer's backpressure. */
export async function evaluateStream(
  decoder: { decode(shot: Shot): Prediction | PromiseLike<Prediction> },
  examples: Iterable<Example> | AsyncIterable<Example>,
  { signal }: { signal?: AbortSignal } = {},
) {
  signal?.throwIfAborted();
  const metrics = new Evaluation();
  for await (const { shot, label } of examples) {
    signal?.throwIfAborted();
    integer(label, "label", 0, 1);
    metrics.add(await decoder.decode(shot), label);
    signal?.throwIfAborted();
  }
  signal?.throwIfAborted();
  return metrics.result();
}
