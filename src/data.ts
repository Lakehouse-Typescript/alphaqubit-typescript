import {
  type SurfaceCode,
  type Values,
  type Example,
  fromDetectors,
  surfaceCode,
} from "./surface.js";
import { integer, probability, randomSource, vector } from "./validation.js";

/** Read one byte-aligned shot from a Stim b8 buffer, least significant bit first. */
export function readB8(
  bytes: Uint8Array,
  width: number,
  index = 0,
): Uint8Array {
  const stride = Math.ceil(integer(width, "width") / 8);
  if (bytes.length % stride) throw new RangeError("Truncated b8 shot");
  const start = integer(index, "index", 0, bytes.length / stride - 1) * stride;
  const row = new Uint8Array(width);
  for (let i = 0; i < width; i++)
    row[i] = (bytes[start + (i >> 3)] >> (i & 7)) & 1;
  return row;
}

export function packB8(rows: readonly Values[]): Uint8Array {
  if (!rows.length) return new Uint8Array();
  const width = integer(rows[0].length, "width"),
    stride = Math.ceil(width / 8);
  const bytes = new Uint8Array(rows.length * stride);
  for (const [j, row] of rows.entries()) {
    vector(row, width, "bits", true);
    for (let i = 0; i < width; i++)
      bytes[j * stride + (i >> 3)] |= row[i] << (i & 7);
  }
  return bytes;
}

export function readLabels(text: string): Uint8Array {
  // LF rows take at least two characters, except for the final label.
  const labels = new Uint8Array(Math.ceil(text.length / 2));
  let count = 0;
  for (let i = 0; i < text.length;) {
    const bit = text.charCodeAt(i++) - 48;
    if (bit !== 0 && bit !== 1)
      throw new RangeError("Expected one 0 or 1 per line");
    labels[count++] = bit;
    if (text[i] === "\r") i++;
    if (i < text.length && text[i++] !== "\n")
      throw new RangeError("Expected one 0 or 1 per line");
  }
  if (!count) throw new RangeError("Expected one 0 or 1 per line");
  return count === labels.length ? labels : labels.slice(0, count);
}

interface Mechanism {
  probability: number;
  detectors: number[];
  flip: boolean;
}

export interface DetectorErrorModel {
  readonly mechanisms: readonly Mechanism[];
  readonly detectorCount: number;
  readonly coordinates: ReadonlyMap<number, readonly number[]>;
}

/** Parse a flattened Stim detector error model for one logical observable. */
export function parseDEM(text: string): DetectorErrorModel {
  const coordinates = new Map<number, number[]>();
  const mechanisms: Mechanism[] = [];
  let detectorCount = 0;
  const detector = (s: string) => {
    const id = integer(Number(s.slice(1)), "detector id", 0, 0x7fffffff);
    detectorCount = Math.max(detectorCount, id + 1);
    return id;
  };
  for (const [i, raw] of text.split("\n").entries()) {
    const line = raw.split("#", 1)[0].trim();
    if (!line || /^logical_observable\s+L0$/.test(line)) continue;
    const loc = /^detector(?:\(([^()]+)\))?\s+(D\d+)$/.exec(line);
    if (loc) {
      const id = detector(loc[2]);
      const parts = loc[1]?.split(",") ?? [];
      if (
        parts.some((v) => !v.trim() || !Number.isFinite(Number(v))) ||
        coordinates.has(id)
      )
        throw new RangeError("Invalid detector coordinates on line " + (i + 1));
      coordinates.set(id, parts.map(Number));
      continue;
    }
    const error =
      /^error\(([+-]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][+-]?\d+)?)\)\s+(.+)$/.exec(
        line,
      );
    if (!error)
      throw new SyntaxError(
        "Expected a flattened DEM instruction on line " + (i + 1),
      );
    const detectors: number[] = [];
    let flip = false,
      separator = true;
    for (const token of error[2].split(/\s+/)) {
      if (/^D\d+$/.test(token)) detectors.push(detector(token));
      else if (token === "L0") flip = !flip;
      else if (token !== "^" || separator)
        throw new SyntaxError("Invalid DEM target on line " + (i + 1));
      separator = token === "^";
    }
    if (separator)
      throw new SyntaxError("Trailing DEM separator on line " + (i + 1));
    mechanisms.push({
      probability: probability(Number(error[1]), "error probability"),
      detectors,
      flip,
    });
  }
  integer(detectorCount, "detector count");
  return { mechanisms, detectorCount, coordinates };
}

export function demSampler(dem: DetectorErrorModel, seed = 1) {
  const random = randomSource(seed);
  return (noiseScale = 1) => {
    probability(noiseScale, "noiseScale");
    const bits = new Uint8Array(dem.detectorCount);
    let label = 0;
    // A separator describes components of the same physical fault. One
    // Bernoulli draw toggles every target, including repeated targets.
    for (const m of dem.mechanisms)
      if (random() < noiseScale * m.probability) {
        for (const i of m.detectors) bits[i] ^= 1;
        if (m.flip) label ^= 1;
      }
    return { bits, label };
  };
}

export interface SycamoreLayout {
  readonly code: SurfaceCode;
  readonly rounds: number;
  /** Source detector index at each canonical bit position. */
  readonly order: readonly number[];
  reorder(bits: Values): Uint8Array;
}

/** Rotate Google's 2022 chip coordinates into the patch frame. */
export function sycamoreLayout(
  name: string,
  dem: DetectorErrorModel,
): SycamoreLayout {
  const match = /^surface_code_b([XZ])_d(\d+)_r(\d+)_center_(\d+)_(\d+)$/.exec(
    name,
  );
  if (!match)
    throw new TypeError("Expected a Sycamore surface-code experiment name");
  const code = surfaceCode(Number(match[2]), match[1] as "X" | "Z");
  const d = code.distance,
    rounds = integer(Number(match[3]), "rounds");
  const n = code.stabilizers.length;
  if (dem.detectorCount !== rounds * n || dem.coordinates.size !== rounds * n)
    throw new RangeError("Detector count does not match the experiment");
  const sites = new Map(
    code.stabilizers.map((s) => [s.row * (d + 1) + s.col, s]),
  );
  const order = new Array<number>(n * rounds).fill(-1);
  for (const [id, coord] of dem.coordinates) {
    const [a, b, t] = coord;
    const u = a - Number(match[4]),
      v = b - Number(match[5]);
    const row = integer((u - v + d) / 2, "detector row", 0, d),
      col = integer((u + v + d) / 2, "detector column", 0, d);
    integer(t, "detector time", 0, rounds);
    const s = sites.get(row * (d + 1) + col);
    if (!s) throw new RangeError("Detector lies outside the patch");
    const boundary = t === 0 || t === rounds;
    const slot = boundary ? code.onBasis.indexOf(s.index) : s.index;
    if (slot < 0) throw new RangeError("Off-basis detector at time boundary");
    const index = (t === 0 ? 0 : t * n - n / 2) + slot;
    if (order[index] !== -1)
      throw new RangeError("Duplicate detector coordinates");
    order[index] = id;
  }
  Object.freeze(order);
  return {
    code,
    rounds,
    order,
    reorder(bits) {
      vector(bits, order.length, "detectors", true);
      return Uint8Array.from(order, (i) => bits[i]);
    },
  };
}

export function sycamoreDataset(
  layout: SycamoreLayout,
  bytes: Uint8Array,
  labels: Uint8Array,
) {
  return dataset(
    layout.code,
    layout.order.length,
    bytes,
    labels,
    layout.reorder,
  );
}

/** Random-access dataset for canonical b8 detectors and one observable per shot. */
export function b8Dataset(
  code: SurfaceCode,
  rounds: number,
  bytes: Uint8Array,
  labels: Uint8Array,
) {
  return dataset(
    code,
    integer(rounds, "rounds") * code.stabilizers.length,
    bytes,
    labels,
  );
}

function dataset(
  code: SurfaceCode,
  width: number,
  bytes: Uint8Array,
  labels: Uint8Array,
  reorder?: (bits: Values) => Uint8Array,
) {
  if (bytes.length !== labels.length * Math.ceil(width / 8))
    throw new RangeError("Shot and label counts differ");
  vector(labels, labels.length, "labels", true);
  return {
    length: labels.length,
    at(index: number): Example {
      const bits = readB8(bytes, width, index);
      return {
        shot: fromDetectors(code, reorder ? reorder(bits) : bits),
        label: labels[index],
      };
    },
    *[Symbol.iterator](): IterableIterator<Example> {
      for (let i = 0; i < labels.length; i++) yield this.at(i);
    },
  };
}

export type { Mechanism as DetectorMechanism };
