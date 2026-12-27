import {
  type Example,
  type SurfaceCode,
  fromMeasurements,
  logicalObservables,
} from "./surface.js";
import { integer, probability, randomSource } from "./validation.js";

export interface Noise {
  /** Total data error probability per cycle, split equally between X, Y and Z. */
  data?: number;
  measurement?: number;
  readout?: number;
  seed?: number;
}

/** Phenomenological Pauli-frame memory experiment with independent readout flips. */
export function simulator(
  code: SurfaceCode,
  options: Noise = {},
): (rounds: number) => Example {
  const p = probability(options.data ?? 0.03, "data");
  const m = probability(options.measurement ?? 0.02, "measurement");
  const r = probability(options.readout ?? 0, "readout");
  const random = randomSource(options.seed ?? 1);
  return (time) => {
    integer(time, "rounds");
    const x = new Uint8Array(code.distance ** 2),
      z = x.slice();
    // A product state fixes only the checks in the experiment basis.
    const frame = code.stabilizers.map((s) =>
      Number(s.basis !== code.basis && random() < 0.5),
    );
    const rounds: number[][] = [];
    for (let t = 0; t < time; t++) {
      for (let i = 0; i < x.length; i++) {
        const error = random();
        if (error < p) {
          if (error < (2 * p) / 3) x[i] ^= 1;
          if (error >= p / 3) z[i] ^= 1;
        }
      }
      rounds.push(
        code.stabilizers.map((s) => {
          const flips = s.basis === "Z" ? x : z;
          return (
            s.data.reduce((v, i) => v ^ flips[i], frame[s.index]) ^
            Number(random() < m)
          );
        }),
      );
    }
    const data = (code.basis === "Z" ? x : z).map(
      (v) => v ^ Number(random() < r),
    );
    const labels = logicalObservables(code, data);
    return {
      shot: fromMeasurements(code, { rounds, data }),
      label: labels[0],
      labels,
    };
  };
}
