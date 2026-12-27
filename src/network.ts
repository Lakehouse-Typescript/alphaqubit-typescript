import {
  add,
  convolution,
  gather,
  gelu,
  layerNorm,
  linear,
  Matrix,
  meanPool,
  residual,
  Tape,
  type Parameter,
} from "./ops.js";
import { correlations, multiHead, pairEmbedding } from "./attention.js";
import type { ModelConfig } from "./config.js";
import {
  type Round,
  type SurfaceCode,
  type Values,
  validateRound,
} from "./surface.js";
import { randomSource } from "./validation.js";

function transformer(
  p: Parameter,
  cfg: ModelConfig,
  grid: number[],
  positions: number[],
  layer: number,
) {
  const { width: c, convChannels, heads, keySize, biasWidth, widening } = cfg;
  const prefix = "layer" + layer;
  const norm = layerNorm(p, prefix + ".norm", c);
  const attention = multiHead(
    p,
    prefix + ".attention",
    c,
    heads,
    keySize,
    biasWidth,
  );
  const dense = residual(p, prefix + ".dense", c, (c * widening) / 2, true);
  const padding = cfg.dilations.length
    ? p(prefix + ".padding", 1, c, 0.1)
    : undefined;
  const convs = cfg.dilations.map((d, i) => {
    const name = prefix + ".conv" + i;
    const pre = layerNorm(p, name + ".norm", c);
    const conv = convolution(p, name, cfg.distance + 1, c, convChannels, 3, d);
    const project =
      convChannels === c
        ? undefined
        : linear(p, name + ".project", convChannels, c, 0.5);
    return (t: Tape, x: Matrix) => {
      const branch = gelu(t, conv(t, pre(t, x)));
      return add(t, x, project ? project(t, branch) : branch);
    };
  });
  return {
    spatial: attention.spatial,
    apply(t: Tape, x: Matrix, bias?: Matrix, events?: Matrix) {
      const update = attention.apply(t, norm(t, x), bias, events);
      let z = dense(t, add(t, x, update));
      if (!convs.length) return z;
      z = gather(t, z, grid, padding);
      for (const convolve of convs) z = convolve(t, z);
      return gather(t, z, positions);
    },
  };
}

function embedder(p: Parameter, code: SurfaceCode, width: number) {
  const n = code.stabilizers.length;
  const position = p("embed.position", n, width, 0.35);
  const bulk = linear(p, "embed.bulk", 4, width, 2);
  const final = linear(p, "embed.final", 4, width, 2);
  const missing = p("embed.missing", 1, width, 0.35);
  const indices = new Int32Array(n).fill(-1);
  code.onBasis.forEach((index, i) => (indices[index] = i));
  const first = residual(p, "embed.block0", width, width);
  const second = residual(p, "embed.block1", width, width);
  return (t: Tape, round: Round, last: boolean) => {
    const count = last ? n / 2 : n;
    validateRound(round, count);
    const features = t.alloc(count, 4);
    for (let i = 0; i < count; i++) {
      features.data[i * 4] = round.measurements[i];
      features.data[i * 4 + 1] = round.events[i];
      features.data[i * 4 + 2] = round.leakage?.[i] ?? 0;
      features.data[i * 4 + 3] = round.leakageEvents?.[i] ?? 0;
    }
    const z = last
      ? gather(t, final(t, features), indices, missing)
      : bulk(t, features);
    return second(t, first(t, add(t, z, position)));
  };
}

function readout(p: Parameter, cfg: ModelConfig, grid: number[]) {
  const { width: c, distance: d, readoutWidth: r, maxCycles } = cfg;
  const padding = p("readout.padding", 1, c, 0.1);
  const combine = convolution(p, "readout.conv", d + 1, c, c, 2);
  const project = linear(p, "readout.project", c, r);
  const duration = p("readout.cycle", maxCycles, r, 0.05);
  const blocks = Array.from({ length: cfg.readoutLayers }, (_, i) =>
    residual(p, "readout.block" + i, r, r * cfg.readoutWidening, false, 0.4),
  );
  const output = linear(p, "readout.out", r, 1, 0.5);
  return (t: Tape, x: Matrix, cycles: number) => {
    const data = project(t, combine(t, gather(t, x, grid, padding)));
    // Pool transverse to the logical strings, as in the paper's Methods.
    const pooled = meanPool(t, data, d, cfg.basis === "Z");
    const ids = new Array<number>(d).fill(Math.min(cycles, maxCycles) - 1);
    let z = add(t, pooled, gather(t, duration, ids));
    for (const block of blocks) z = block(t, z);
    return output(t, z);
  };
}

export type Bias = (Matrix | undefined)[];

export class Network {
  readonly params = new Map<string, Matrix>();
  readonly initial: Matrix;
  readonly zeros: Float64Array;
  readonly read;
  readonly auxiliary;
  private readonly embed;
  private readonly pairs;
  private readonly layers;
  private readonly code: SurfaceCode;
  private cachedBias: Bias | undefined;
  revision = 0;
  size = 0;

  constructor(code: SurfaceCode, cfg: ModelConfig, seed: number) {
    this.code = code;
    const rand = randomSource(seed);
    const p: Parameter = (name, rows, cols, scale = 0) => {
      this.size += rows * cols;
      if (this.size > 50_000_000)
        throw new RangeError("Model exceeds the CPU parameter limit");
      const x = new Matrix(rows, cols);
      if (scale)
        for (let i = 0; i < x.data.length; i++)
          x.data[i] = (rand() * 2 - 1) * Math.sqrt(3) * scale;
      this.params.set(name, x);
      return x;
    };
    const side = cfg.distance + 1;
    const positions = code.stabilizers.map((s) => s.row * side + s.col);
    const grid = new Array<number>(side ** 2).fill(-1);
    for (const [i, index] of positions.entries()) grid[index] = i;
    this.zeros = new Float64Array(positions.length);
    this.initial = new Matrix(positions.length, cfg.width);
    this.embed = embedder(p, code, cfg.width);
    if (cfg.biasWidth)
      this.pairs = pairEmbedding(p, code, cfg.biasWidth, cfg.biasLayers);
    this.layers = Array.from({ length: cfg.layers }, (_, i) =>
      transformer(p, cfg, grid, positions, i),
    );
    this.read = readout(p, cfg, grid);
    this.auxiliary = linear(p, "next", cfg.width, 1);
  }

  changed() {
    this.revision++;
    this.cachedBias = undefined;
  }

  biases(t: Tape): Bias {
    if (!t.training && this.cachedBias) return this.cachedBias;
    const pairs = this.pairs?.(t);
    const result = this.layers.map((layer) =>
      pairs ? layer.spatial!(t, pairs) : undefined,
    );
    if (!t.training) this.cachedBias = result;
    return result;
  }

  step(
    t: Tape,
    state: Matrix,
    round: Round,
    previous: Values,
    bias: Bias,
    last = false,
  ): Matrix {
    let x = add(t, state, this.embed(t, round, last), Math.SQRT1_2);
    let indicators: Matrix | undefined;
    if (this.pairs) {
      let events = round.events;
      if (last) {
        const all = new Float64Array(this.zeros.length);
        this.code.onBasis.forEach((s, i) => (all[s] = events[i]));
        events = all;
      }
      indicators = correlations(t, events, previous);
    }
    for (const [i, layer] of this.layers.entries())
      x = layer.apply(t, x, bias[i], indicators);
    return x;
  }
}
