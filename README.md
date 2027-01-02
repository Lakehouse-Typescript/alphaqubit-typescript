# AlphaQubit TypeScript - Decode surface codes for quantum error correction

Given a sequence of rotated surface-code measurements, should you flip the logical bit? This independent implementation of [AlphaQubit](https://doi.org/10.1038/s41586-024-08148-8) uses a recurrent transformer to estimate the probability of a flip in Node.js or a browser.

Node.js 20+ · [Quick start](#quick-start) · [Install from source](#install-from-source) · [CLI](#command-line) · [Features](https://github.com/Lakehouse-Typescript/alphaqubit-typescript/blob/main/FEATURES.md) · [Guide](https://github.com/Lakehouse-Typescript/alphaqubit-typescript/blob/main/GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE)

<a id="decode-a-real-shot"></a>

## Quick start

Try the [decoder](examples/decode.mjs) on public Sycamore data. Run these commands at the repository root to load the bundled [checkpoint](examples/sycamore/model.json) and build an offline inspector.

```sh
npm ci
npm run demo
npm run inspector
```

For shot 13, the model gives a flip probability of `0.8197`. It predicts `1` (invert the measured logical bit), matching the observed flip.

The model gets 22,828 of 25,000 held-out shots right. That’s **91.312% accuracy** on this split of the three-round, distance-3 experiment in the Z basis.

Open `artifacts/sycamore.html` to explore the same data offline. Select shot 13, toggle a stabilizer event and watch the probability change. Choose **Restore shot** to return to the recorded data.

The [package example](GUIDE.md#use-the-package) shows how to read the prediction and its probability from a detector sequence.

## Command line

After `npm run build`, use `node dist/cli.js --help` for options or `node dist/cli.js --version` to check the version. The installed command is `alphaqubit-ts`.

Run `node dist/cli.js inspect examples/sycamore/model.json` to check the distance, basis and model width. Use the same checkpoint as the [decoder](examples/decode.mjs) when comparing individual shots.

[Evaluation and training](GUIDE.md) · [Streaming example](examples/stream.ts) · [Reference checks](reference/README.md) · [Data credits](NOTICE)

## Install from source

### Run the local CLI

After `npm install` and `npm run build` in the repository root, use these commands to see the options and version for `alphaqubit-ts`.

```sh
npm run --silent cli -- --help
npm run --silent cli -- --version
```

### Test the npm archive

Pack the checkout and install the archive in a temporary project. The final command prints the version of `alphaqubit-ts` from that project.

```sh
npm install
app=$(mktemp -d)
npm pack --silent --pack-destination "$app"
npm --prefix "$app" install "$app"/*.tgz
"$app/node_modules/.bin/alphaqubit-ts" --version
```
