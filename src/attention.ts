import {
  add,
  gather,
  linear,
  residual,
  type Matrix,
  type Parameter,
  type Tape,
} from "./ops.js";
import type { SurfaceCode, Values } from "./surface.js";

/** Static pair features can be computed once for all shots in a batch. */
export function pairEmbedding(
  p: Parameter,
  code: SurfaceCode,
  width: number,
  depth: number,
) {
  const d = code.distance,
    side = d + 1,
    span = 2 * d + 1;
  const indices: number[][] = Array.from({ length: 5 }, () => []);
  for (const a of code.stabilizers)
    for (const b of code.stabilizers) {
      const dr = a.row - b.row,
        dc = a.col - b.col;
      indices[0].push(a.row * side + a.col);
      indices[1].push(b.row * side + b.col);
      indices[2].push((dr + d) * span + dc + d);
      indices[3].push(Math.abs(dr) + Math.abs(dc));
      indices[4].push(Number(a.basis === b.basis));
    }
  const tables = [side ** 2, side ** 2, span ** 2, span, 2].map((count, i) =>
    p("pairs.table" + i, count, width, 0.2),
  );
  const blocks = Array.from({ length: depth }, (_, i) =>
    residual(p, "pairs.block" + i, width, width, false, 0.25),
  );
  return (t: Tape) => {
    let z = gather(t, tables[0], indices[0]);
    for (let i = 1; i < tables.length; i++)
      z = add(t, z, gather(t, tables[i], indices[i]));
    for (const block of blocks) z = block(t, z);
    return z;
  };
}

export function correlations(
  t: Tape,
  events: Values,
  previous: Values,
): Matrix {
  const n = events.length;
  const x = t.alloc(n * n, 7);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      const k = (i * n + j) * 7;
      x.data[k] = events[i] * events[j];
      x.data[k + 1] = events[i] * previous[j];
      x.data[k + 2] = previous[i] * events[j];
      x.data[k + 3] = previous[i] * previous[j];
      if (i === j) {
        x.data[k + 4] = x.data[k];
        x.data[k + 5] = x.data[k + 1];
        x.data[k + 6] = x.data[k + 3];
      }
    }
  return x;
}

export function multiHead(
  p: Parameter,
  name: string,
  width: number,
  heads: number,
  keySize: number,
  biasWidth: number,
) {
  const keys = heads * keySize,
    channels = width / heads;
  const query = linear(p, name + ".q", width, keys);
  const key = linear(p, name + ".k", width, keys);
  const value = linear(p, name + ".v", width, width);
  const output = linear(p, name + ".out", width, width, 0.4);
  const spatial = biasWidth
    ? linear(p, name + ".spatial", biasWidth, heads, 1, false)
    : undefined;
  const temporal = biasWidth
    ? linear(p, name + ".temporal", 7, heads, 1, false)
    : undefined;
  return {
    spatial,
    apply(t: Tape, x: Matrix, constant?: Matrix, indicators?: Matrix) {
      const bias =
        constant && temporal && indicators
          ? add(t, constant, temporal(t, indicators))
          : undefined;
      const q = query(t, x),
        k = key(t, x),
        v = value(t, x);
      const n = x.rows,
        y = t.alloc(n, width);
      const probs = t.alloc(n * heads, n).data;
      const scale = 1 / Math.sqrt(keySize);
      for (let i = 0; i < n; i++)
        for (let h = 0; h < heads; h++) {
          const qi = i * keys + h * keySize,
            yi = i * width + h * channels,
            a = (i * heads + h) * n;
          let max = -Infinity;
          for (let j = 0; j < n; j++) {
            let dot = bias ? bias.data[(i * n + j) * heads + h] : 0;
            const kj = j * keys + h * keySize;
            for (let f = 0; f < keySize; f++)
              dot += q.data[qi + f] * k.data[kj + f];
            probs[a + j] = dot * scale;
            max = Math.max(max, probs[a + j]);
          }
          let sum = 0;
          for (let j = 0; j < n; j++)
            sum += probs[a + j] = Math.exp(probs[a + j] - max);
          for (let j = 0; j < n; j++) {
            const prob = (probs[a + j] /= sum);
            const vj = j * width + h * channels;
            for (let f = 0; f < channels; f++)
              y.data[yi + f] += prob * v.data[vj + f];
          }
        }
      if (t.training)
        t.record(() => {
          for (let i = 0; i < n; i++)
            for (let h = 0; h < heads; h++) {
              const qi = i * keys + h * keySize,
                yi = i * width + h * channels,
                a = (i * heads + h) * n;
              for (let j = 0; j < n; j++) {
                const prob = probs[a + j],
                  vj = j * width + h * channels,
                  kj = j * keys + h * keySize;
                // Softmax subtracts the attention-weighted mean upstream gradient.
                let dot = 0;
                for (let f = 0; f < channels; f++) {
                  const g = y.grad[yi + f];
                  dot += g * (v.data[vj + f] - y.data[yi + f]);
                  v.grad[vj + f] += prob * g;
                }
                const g = dot * prob * scale;
                if (bias) bias.grad[(i * n + j) * heads + h] += g;
                for (let f = 0; f < keySize; f++) {
                  q.grad[qi + f] += g * k.data[kj + f];
                  k.grad[kj + f] += g * q.data[qi + f];
                }
              }
            }
        });
      return output(t, y);
    },
  };
}
