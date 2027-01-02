import type { Values } from "./surface.js";
import { integer, vector } from "./validation.js";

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
