export function integer(
  value: number,
  name: string,
  min = 1,
  max = Number.MAX_SAFE_INTEGER,
): number {
  if (!Number.isSafeInteger(value) || value < min || value > max)
    throw new RangeError(`${name} must be an integer in [${min}, ${max}]`);
  return value;
}

export function probability(value: number, name: string): number {
  if (!(Number.isFinite(value) && value >= 0 && value <= 1))
    throw new RangeError(`${name} must be a probability in [0, 1]`);
  return value;
}

export function vector(
  values: ArrayLike<number>,
  length: number,
  name: string,
  binary = false,
): void {
  if (!values || values.length !== length)
    throw new RangeError(`${name} must have length ${length}`);
  for (let i = 0; i < length; i++) {
    const v = values[i];
    if (v === 0 || v === 1) continue;
    if (binary) throw new RangeError(`${name}[${i}] must be 0 or 1`);
    probability(v, `${name}[${i}]`);
  }
}

// Mulberry32 gives reproducible samples in Node and the browser.
export function randomSource(seed: number): () => number {
  let state = integer(seed, "seed", 0, 0xffffffff);
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let x = Math.imul(state ^ (state >>> 15), 1 | state);
    x ^= x + Math.imul(x ^ (x >>> 7), 61 | x);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}
