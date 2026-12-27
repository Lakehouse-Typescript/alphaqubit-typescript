// Row-major matrices. Only parameter gradients persist across shots in a batch.
export class Matrix {
  readonly data: Float64Array;
  readonly grad: Float64Array;
  constructor(
    readonly rows: number,
    readonly cols: number,
    training = true,
  ) {
    this.data = new Float64Array(rows * cols);
    this.grad = new Float64Array(training ? rows * cols : 0);
  }
}

export type Parameter = (
  name: string,
  rows: number,
  cols: number,
  scale?: number,
) => Matrix;
export type Layer = (t: Tape, input: Matrix) => Matrix;

export class Tape {
  private readonly pool: Matrix[] = [];
  private readonly steps: (() => void)[] = [];
  private cursor = 0;
  constructor(readonly training: boolean) {}

  alloc(rows: number, cols: number): Matrix {
    let result = this.pool[this.cursor];
    if (!result || result.rows !== rows || result.cols !== cols) {
      result = new Matrix(rows, cols, this.training);
      this.pool[this.cursor] = result;
    } else {
      result.data.fill(0);
      result.grad.fill(0);
    }
    this.cursor++;
    return result;
  }

  record(step: () => void) {
    this.steps.push(step);
  }

  backward() {
    for (let i = this.steps.length - 1; i >= 0; i--) this.steps[i]();
  }

  reset() {
    this.cursor = 0;
    this.steps.length = 0;
  }
}

export function add(t: Tape, a: Matrix, b: Matrix, scale = 1): Matrix {
  const y = t.alloc(a.rows, a.cols);
  for (let i = 0; i < y.data.length; i++)
    y.data[i] = (a.data[i] + b.data[i]) * scale;
  if (t.training)
    t.record(() => {
      for (let i = 0; i < y.data.length; i++) {
        const g = y.grad[i] * scale;
        a.grad[i] += g;
        b.grad[i] += g;
      }
    });
  return y;
}

// The same gather serves embedding lookup, grid scatter (a padding row for
// absent checks), and extraction of the stabilizers from the dense grid.
export function gather(
  t: Tape,
  x: Matrix,
  indices: ArrayLike<number>,
  padding?: Matrix,
): Matrix {
  const c = x.cols,
    y = t.alloc(indices.length, c);
  for (let row = 0; row < indices.length; row++) {
    const i = indices[row];
    if (i < 0) {
      if (padding) y.data.set(padding.data, row * c);
    } else for (let j = 0; j < c; j++) y.data[row * c + j] = x.data[i * c + j];
  }
  if (t.training)
    t.record(() => {
      for (let row = 0; row < indices.length; row++) {
        const i = indices[row];
        if (i < 0) {
          if (padding)
            for (let j = 0; j < c; j++) padding.grad[j] += y.grad[row * c + j];
        } else
          for (let j = 0; j < c; j++) x.grad[i * c + j] += y.grad[row * c + j];
      }
    });
  return y;
}

export function linear(
  p: Parameter,
  name: string,
  input: number,
  output: number,
  gain = 1,
  bias = true,
): Layer {
  const w = p(name + ".weight", input, output, gain / Math.sqrt(input));
  const b = bias ? p(name + ".bias", 1, output) : undefined;
  return (t, x) => {
    const y = t.alloc(x.rows, output);
    for (let i = 0; i < x.rows; i++) {
      const base = i * output;
      if (b) y.data.set(b.data, base);
      for (let j = 0; j < input; j++) {
        const v = x.data[i * input + j];
        for (let k = 0; k < output; k++)
          y.data[base + k] += v * w.data[j * output + k];
      }
    }
    if (t.training)
      t.record(() => {
        for (let i = 0; i < x.rows; i++) {
          const base = i * output;
          if (b) for (let k = 0; k < output; k++) b.grad[k] += y.grad[base + k];
          for (let j = 0; j < input; j++) {
            const v = x.data[i * input + j];
            let dx = 0;
            for (let k = 0; k < output; k++) {
              const g = y.grad[base + k];
              w.grad[j * output + k] += v * g;
              dx += g * w.data[j * output + k];
            }
            x.grad[i * input + j] += dx;
          }
        }
      });
    return y;
  };
}

export function layerNorm(p: Parameter, name: string, c: number): Layer {
  const scale = p(name + ".scale", 1, c),
    bias = p(name + ".bias", 1, c);
  scale.data.fill(1);
  return (t, x) => {
    const y = t.alloc(x.rows, c);
    const z = t.alloc(x.rows, c),
      inv = t.alloc(x.rows, 1).data;
    for (let i = 0; i < x.rows; i++) {
      const a = i * c;
      let mean = 0,
        variance = 0;
      for (let j = a; j < a + c; j++) mean += x.data[j];
      mean /= c;
      for (let j = a; j < a + c; j++) variance += (x.data[j] - mean) ** 2;
      inv[i] = 1 / Math.sqrt(variance / c + 1e-5);
      for (let j = 0; j < c; j++) {
        z.data[a + j] = (x.data[a + j] - mean) * inv[i];
        y.data[a + j] = scale.data[j] * z.data[a + j] + bias.data[j];
      }
    }
    if (t.training)
      t.record(() => {
        for (let i = 0; i < x.rows; i++) {
          let sum = 0,
            dot = 0;
          const a = i * c;
          for (let j = 0; j < c; j++) {
            const g = y.grad[a + j],
              v = z.data[a + j];
            scale.grad[j] += v * g;
            bias.grad[j] += g;
            sum += g * scale.data[j];
            dot += g * scale.data[j] * v;
          }
          for (let j = 0; j < c; j++)
            x.grad[a + j] +=
              inv[i] *
              (y.grad[a + j] * scale.data[j] - (sum + z.data[a + j] * dot) / c);
        }
      });
    return y;
  };
}

/** Tanh approximation of GELU, optionally multiplied by the other half of each row. */
export function gelu(t: Tape, x: Matrix, gated = false): Matrix {
  const c = gated ? x.cols / 2 : x.cols;
  const y = t.alloc(x.rows, c);
  const slope = t.training ? t.alloc(x.rows, c).data : undefined;
  const value = t.training && gated ? t.alloc(x.rows, c).data : undefined;
  const s = Math.sqrt(2 / Math.PI);
  for (let i = 0; i < x.rows; i++)
    for (let j = 0; j < c; j++) {
      const a = i * x.cols + j,
        b = i * c + j,
        v = x.data[a],
        u = 0.044715 * v * v;
      const h = Math.tanh(s * v * (1 + u)),
        f = 0.5 * v * (1 + h);
      y.data[b] = gated ? f * x.data[a + c] : f;
      if (slope) slope[b] = 0.5 * (1 + h + v * (1 - h * h) * s * (1 + 3 * u));
      if (value) value[b] = f;
    }
  if (slope)
    t.record(() => {
      for (let i = 0; i < x.rows; i++)
        for (let j = 0; j < c; j++) {
          const a = i * x.cols + j,
            b = i * c + j;
          x.grad[a] += y.grad[b] * slope[b] * (gated ? x.data[a + c] : 1);
          if (value) x.grad[a + c] += y.grad[b] * value[b];
        }
    });
  return y;
}

export function residual(
  p: Parameter,
  name: string,
  c: number,
  hidden: number,
  gated = false,
  gain = 0.5,
): Layer {
  const norm = layerNorm(p, name + ".norm", c);
  const expand = linear(p, name + ".in", c, gated ? hidden * 2 : hidden);
  const project = linear(p, name + ".out", hidden, c, gain);
  return (t, x) => add(t, x, project(t, gelu(t, expand(t, norm(t, x)), gated)));
}

/** Cross-correlation in NHWC order. A 2x2 valid kernel maps checks to data.
 * A 3x3 kernel uses zero extension so the residual path preserves shape. */
export function convolution(
  p: Parameter,
  name: string,
  side: number,
  input: number,
  output: number,
  kernel: 2 | 3,
  dilation = 1,
): Layer {
  const edge = kernel === 2 ? side - 1 : side;
  const count = edge * edge;
  const w = p(
    name + ".weight",
    kernel * kernel * input,
    output,
    1 / Math.sqrt(kernel * kernel * input),
  );
  const b = p(name + ".bias", 1, output);
  const offsets: number[] = [];
  const center = kernel === 3 ? 1 : 0;
  for (let i = 0; i < count; i++)
    for (let u = 0; u < kernel; u++)
      for (let v = 0; v < kernel; v++) {
        const r = Math.floor(i / edge) + (u - center) * dilation,
          c = (i % edge) + (v - center) * dilation;
        if (r >= 0 && r < side && c >= 0 && c < side)
          offsets.push(
            i * output,
            (r * side + c) * input,
            (u * kernel + v) * input * output,
          );
      }
  return (t, x) => {
    const y = t.alloc(count, output);
    for (let i = 0; i < count; i++) y.data.set(b.data, i * output);
    for (let a = 0; a < offsets.length; a += 3) {
      const dst = offsets[a],
        src = offsets[a + 1],
        base = offsets[a + 2];
      for (let j = 0; j < input; j++) {
        const v = x.data[src + j];
        for (let k = 0; k < output; k++)
          y.data[dst + k] += v * w.data[base + j * output + k];
      }
    }
    if (t.training)
      t.record(() => {
        for (let i = 0; i < count; i++)
          for (let k = 0; k < output; k++) b.grad[k] += y.grad[i * output + k];
        for (let a = 0; a < offsets.length; a += 3) {
          const dst = offsets[a],
            src = offsets[a + 1],
            base = offsets[a + 2];
          for (let j = 0; j < input; j++) {
            let dx = 0;
            const v = x.data[src + j];
            for (let k = 0; k < output; k++) {
              const g = y.grad[dst + k];
              dx += g * w.data[base + j * output + k];
              w.grad[base + j * output + k] += g * v;
            }
            x.grad[src + j] += dx;
          }
        }
      });
    return y;
  };
}

export function meanPool(
  t: Tape,
  x: Matrix,
  side: number,
  acrossColumns: boolean,
): Matrix {
  const y = t.alloc(side, x.cols);
  for (let i = 0; i < x.rows; i++) {
    const row = acrossColumns ? Math.floor(i / side) : i % side;
    for (let j = 0; j < x.cols; j++)
      y.data[row * x.cols + j] += x.data[i * x.cols + j] / side;
  }
  if (t.training)
    t.record(() => {
      for (let i = 0; i < x.rows; i++) {
        const row = acrossColumns ? Math.floor(i / side) : i % side;
        for (let j = 0; j < x.cols; j++)
          x.grad[i * x.cols + j] += y.grad[row * x.cols + j] / side;
      }
    });
  return y;
}
