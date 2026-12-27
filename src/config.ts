import { type Basis, surfaceCode } from "./surface.js";
import { integer } from "./validation.js";

export interface ModelConfig {
  distance: number;
  basis: Basis;
  width: number;
  layers: number;
  heads: number;
  keySize: number;
  widening: number;
  dilations: readonly number[];
  convChannels: number;
  biasWidth: number;
  biasLayers: number;
  readoutWidth: number;
  readoutLayers: number;
  readoutWidening: number;
  /** Last learned duration index. Longer experiments share this embedding. */
  maxCycles: number;
}

export type ModelOptions = Partial<ModelConfig> & { seed?: number };

/** Sizes from Extended Data Fig. 8. The compact profile keeps the same operators. */
export function modelConfig(
  profile: "compact" | "sycamore" | "scaling" = "compact",
  options: Partial<ModelConfig> = {},
): ModelConfig {
  if (!["compact", "sycamore", "scaling"].includes(profile))
    throw new RangeError("Unknown model profile");
  const small = profile === "compact",
    sycamore = profile === "sycamore";
  const {
    distance = 3,
    basis = "Z",
    width = small ? 8 : sycamore ? 320 : 256,
    heads = small ? 2 : 4,
  } = options;
  const code = surfaceCode(distance, basis);
  integer(width, "width", 2, 2048);
  integer(heads, "heads", 1, width);
  if (width % heads !== 0) throw new RangeError("heads must divide width");
  const widening = integer(
    options.widening ?? (small ? 2 : 5),
    "widening",
    1,
    16,
  );
  if ((widening * width) % 2 !== 0)
    throw new RangeError("widening times width must be even");
  const dilations =
    options.dilations ??
    (small ? [1] : sycamore ? [1, 1, distance === 3 ? 1 : 2] : [1, 2, 4]);
  if (!Array.isArray(dilations) || dilations.length > 16)
    throw new RangeError("Expected up to 16 dilations");
  for (const d of dilations) integer(d, "dilation", 1, 128);
  const biasWidth = integer(
    options.biasWidth ?? (sycamore ? 48 : 0),
    "biasWidth",
    0,
    256,
  );
  // The all-pairs tables are allocated before the first round.
  const pairs = code.stabilizers.length ** 2;
  if (pairs * Math.max(heads, biasWidth) > 16_777_216)
    throw new RangeError("Attention matrix exceeds the CPU allocation limit");
  return Object.freeze({
    distance,
    basis,
    width,
    heads,
    widening,
    layers: integer(options.layers ?? (small ? 1 : 3), "layers", 1, 32),
    keySize: integer(
      options.keySize ?? (small ? width / heads : 32),
      "keySize",
      1,
      1024,
    ),
    dilations: Object.freeze([...dilations]),
    convChannels: integer(
      options.convChannels ?? Math.floor(width / 2),
      "convChannels",
      1,
      2048,
    ),
    biasWidth,
    biasLayers: integer(
      options.biasLayers ?? (sycamore ? 8 : 1),
      "biasLayers",
      0,
      32,
    ),
    readoutWidth: integer(
      options.readoutWidth ?? (small ? width : sycamore ? 64 : 32),
      "readoutWidth",
      2,
      2048,
    ),
    readoutLayers: integer(
      options.readoutLayers ?? (small ? 2 : sycamore ? 16 : 4),
      "readoutLayers",
      0,
      64,
    ),
    readoutWidening: integer(
      options.readoutWidening ?? (profile === "scaling" ? 2 : 1),
      "readoutWidening",
      1,
      16,
    ),
    maxCycles: integer(options.maxCycles ?? 25, "maxCycles", 1, 100000),
  });
}
