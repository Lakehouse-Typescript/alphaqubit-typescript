# AlphaQubit TypeScript — Surface-code quantum error correction

Decode rotated surface-code measurements in Node.js or a browser. This independent implementation of [AlphaQubit](https://doi.org/10.1038/s41586-024-08148-8) uses a recurrent transformer to predict whether to flip a measured logical bit.

## Decode a real shot

Use Node.js 20+ in the checkout. The [demo](examples/decode.mjs) reads a compact [checkpoint](examples/sycamore/model.json) trained on public Sycamore data.

```sh
npm ci
npm run demo
npm run inspector
```

The demo evaluates 25,000 held-out shots from one distance-3, Z-basis, three-round experiment. The checkpoint correctly predicts whether to flip the logical bit on 22,828 shots, for **91.312% accuracy** on this split.

Open `artifacts/sycamore.html` to explore the same data offline. Select shot 13, toggle a stabilizer event and watch the probability change. Choose **Restore shot** to return to the recorded data.

A predicted flip of `1` means to invert the measured logical bit. The [package example](GUIDE.md#use-the-package) shows how to read the prediction and its probability from a detector sequence.

[Evaluation and training](GUIDE.md) · [Streaming example](examples/stream.ts) · [Reference checks](reference/README.md) · [Data credits](NOTICE)

[API and formats](FEATURES.md) · [Apache 2.0](LICENSE)
