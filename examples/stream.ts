import {
  AlphaQubit,
  fromDetectors,
  type Checkpoint,
} from "alphaqubit-typescript";

export function decodeMemory(checkpoint: Checkpoint, detectors: Uint8Array) {
  const model = AlphaQubit.fromCheckpoint(checkpoint);
  const shot = fromDetectors(model.code, detectors);
  const stream = model.start();
  for (const round of shot.rounds) stream.push(round);
  return stream.finish(shot.final);
}
