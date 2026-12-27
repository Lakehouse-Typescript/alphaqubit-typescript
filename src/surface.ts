import { integer, vector, probability } from "./validation.js";

export type Basis = "X" | "Z";
export type Values = ArrayLike<number>;

export interface Stabilizer {
  readonly index: number;
  readonly row: number;
  readonly col: number;
  readonly basis: Basis;
  readonly data: readonly number[];
}

export interface SurfaceCode {
  readonly distance: number;
  readonly basis: Basis;
  readonly stabilizers: readonly Stabilizer[];
  /** Indices with deterministic initial and final parities, in grid order. */
  readonly onBasis: readonly number[];
  /** Equivalent observables, starting at the left column (Z) or bottom row (X). */
  readonly lines: readonly (readonly number[])[];
}

export function surfaceCode(distance: number, basis: Basis = "Z"): SurfaceCode {
  const d = integer(distance, "distance", 3, 101);
  if (d % 2 === 0) throw new RangeError("distance must be odd");
  if (basis !== "X" && basis !== "Z")
    throw new RangeError("basis must be X or Z");
  const stabilizers: Stabilizer[] = [],
    onBasis: number[] = [];
  for (let row = 0; row <= d; row++) {
    for (let col = 0; col <= d; col++) {
      const type = (row + col) % 2 === 0 ? "Z" : "X";
      if ((row === 0 || row === d) && type === "X") continue;
      if ((col === 0 || col === d) && type === "Z") continue;
      const data: number[] = [];
      for (const r of [row - 1, row])
        for (const c of [col - 1, col])
          if (r >= 0 && r < d && c >= 0 && c < d) data.push(r * d + c);
      const index = stabilizers.length;
      if (type === basis) onBasis.push(index);
      stabilizers.push(
        Object.freeze({
          index,
          row,
          col,
          basis: type,
          data: Object.freeze(data),
        }),
      );
    }
  }
  const lines = Array.from({ length: d }, (_, i) =>
    Object.freeze(
      Array.from({ length: d }, (_, j) =>
        basis === "X" ? (d - 1 - i) * d + j : j * d + i,
      ),
    ),
  );
  return Object.freeze({
    distance: d,
    basis,
    stabilizers: Object.freeze(stabilizers),
    onBasis: Object.freeze(onBasis),
    lines: Object.freeze(lines),
  });
}

export function softXor(a: number, b: number): number {
  probability(a, "a");
  probability(b, "b");
  return a * (1 - b) + (1 - a) * b;
}

export function parities(code: SurfaceCode, data: Values): number[] {
  vector(data, code.distance ** 2, "data");
  return code.onBasis.map((i) =>
    code.stabilizers[i].data.reduce((p, j) => softXor(p, data[j]), 0),
  );
}

export function logicalObservables(code: SurfaceCode, data: Values): number[] {
  vector(data, code.distance ** 2, "data", true);
  return code.lines.map((line) => line.reduce((p, j) => p ^ data[j], 0));
}

export interface Round {
  readonly measurements: Values;
  readonly events: Values;
  readonly leakage?: Values;
  readonly leakageEvents?: Values;
}

export interface Shot {
  readonly rounds: readonly Round[];
  /** Only on-basis stabilizers are defined after data readout. */
  readonly final: Round;
}

export interface Example {
  readonly shot: Shot;
  readonly label: number;
  /** Optional labels for all d equivalent logical observables. */
  readonly labels?: Values;
}

export function validateRound(round: Round, length: number): void {
  if (!round) throw new TypeError("A syndrome round is required");
  vector(round.measurements, length, "measurements");
  vector(round.events, length, "events");
  if (round.leakage !== undefined) vector(round.leakage, length, "leakage");
  if (round.leakageEvents !== undefined)
    vector(round.leakageEvents, length, "leakageEvents");
}

export interface Measurements {
  readonly rounds: readonly Values[];
  readonly data: Values;
  readonly leakage?: readonly Values[];
  /** Initial reference parities of the prepared data, in on-basis order. */
  readonly initial?: Values;
}

export function fromMeasurements(code: SurfaceCode, input: Measurements): Shot {
  const count = code.stabilizers.length;
  integer(input.rounds.length, "rounds");
  if (input.leakage && input.leakage.length !== input.rounds.length)
    throw new RangeError("Provide one leakage vector per round");
  if (input.initial) vector(input.initial, code.onBasis.length, "initial");
  const initial = new Map(
    code.onBasis.map((s, i) => [s, input.initial?.[i] ?? 0]),
  );
  const rounds = input.rounds.map((measurements, t) => {
    vector(measurements, count, "measurements");
    const events = Array.from(measurements, (v, i) =>
      t === 0
        ? initial.has(i)
          ? softXor(v, initial.get(i)!)
          : 0
        : softXor(v, input.rounds[t - 1][i]),
    );
    const leakage = input.leakage?.[t];
    if (leakage === undefined) return { measurements, events };
    vector(leakage, count, "leakage");
    const leakageEvents = Array.from(leakage, (v, i) =>
      softXor(v, input.leakage?.[t - 1]?.[i] ?? 0),
    );
    return { measurements, events, leakage, leakageEvents };
  });
  const measurements = parities(code, input.data);
  const events = code.onBasis.map((s, i) =>
    softXor(measurements[i], rounds[rounds.length - 1].measurements[s]),
  );
  return { rounds, final: { measurements, events } };
}

/** Integrate binary detectors in the zero reference frame. The two half
 * boundaries and R-1 complete rounds give exactly R*(d²-1) bits. */
export function fromDetectors(code: SurfaceCode, bits: Values): Shot {
  const n = code.stabilizers.length;
  const time = integer(
    bits.length / n,
    "detector length divided by stabilizer count",
  );
  vector(bits, time * n, "detectors", true);
  const rounds: Round[] = [];
  let cursor = 0;
  const previous = new Array<number>(n).fill(0);
  for (let t = 0; t < time; t++) {
    const events = new Array<number>(n).fill(0);
    if (t === 0) for (const i of code.onBasis) events[i] = bits[cursor++];
    else for (let i = 0; i < n; i++) events[i] = bits[cursor++];
    for (let i = 0; i < n; i++) previous[i] ^= events[i];
    rounds.push({ events, measurements: previous.slice() });
  }
  const events = code.onBasis.map(() => bits[cursor++]);
  return {
    rounds,
    final: {
      events,
      measurements: code.onBasis.map((i, j) => previous[i] ^ events[j]),
    },
  };
}

export function toDetectors(code: SurfaceCode, shot: Shot): Uint8Array {
  const n = code.stabilizers.length;
  const bits = new Uint8Array(integer(shot.rounds.length, "rounds") * n);
  let cursor = 0;
  for (const [t, round] of shot.rounds.entries()) {
    vector(round.events, n, "events", true);
    if (t === 0) {
      for (const i of code.onBasis) bits[cursor++] = round.events[i];
      for (const s of code.stabilizers)
        if (s.basis !== code.basis && round.events[s.index] !== 0)
          throw new RangeError("First-round off-basis events must be zero");
    } else {
      bits.set(round.events, cursor);
      cursor += n;
    }
  }
  vector(shot.final.events, n / 2, "final events", true);
  bits.set(shot.final.events, cursor);
  return bits;
}
