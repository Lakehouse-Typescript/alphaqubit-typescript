# Local verification and reproduction

[Project overview](../README.md) · [Quick start](../README.md#quick-start) · [CLI](../README.md#command-line) · [Features](../FEATURES.md) · [Guide](../GUIDE.md)

[Hardware data](#hardware-data) · [Training the example](#training-the-example) · [Published baseline](#published-baseline) · [Independent numerical checks](#independent-numerical-checks) · [Sources](#sources)

Run from a source checkout after `npm ci` and `npm run build`. The tests and bundled demo run offline. The full archive and Python comparisons are separate local checks.

| Command | What it checks |
| --- | --- |
| `npm test` | Geometry, boundary conventions, deterministic simulation, binary formats, model gradients, learning, streaming, checkpoints and CLI |
| `npm run coverage` | Local coverage of compiled modules |
| `npm run demo` | All 25,000 held-out rows with the included checkpoint |
| `npm run reference:browser` | Offline inference, toggling, reset and navigation in Chrome at widths from 320 to 1,280 pixels. Set `CHROME` for a custom executable |
| `npm run reference:package` | Pack, install offline into a temporary project, compile the TypeScript consumer, resolve the checkpoint and run the CLI and example |
| `python reference/check.py` | Independent PyTorch forward pass and automatic differentiation for both bases |
| `python reference/verify-stim.py` | Recompute all archived surface-code detectors and labels from hardware measurements and sweep bits |
| `node reference/baseline.mjs` | Reproduce the 2023 tensor-network fit from the archived predictions |
| `node reference/evaluate.mjs` | Check the bundled detector order, labels, model error count and three archived decoders on the same fold |

## Hardware data

Use the [Google Quantum AI dataset on Zenodo](https://zenodo.org/records/6804040), version 1. The download is about 315 MB. These commands extract just the surface-code experiments.

```sh
mkdir -p artifacts/data
curl -fL -C - https://zenodo.org/records/6804040/files/google_qec3v5_experiment_data.zip -o artifacts/sycamore.zip
echo 'a7fd8b481c3087090093106382dc217d  artifacts/sycamore.zip' | md5sum -c -
unzip -q artifacts/sycamore.zip 'surface_code*/*' -d artifacts/data
node reference/evaluate.mjs
node reference/baseline.mjs
```

The reference scripts accept a different extracted root as the first argument. `node reference/fixture.mjs artifacts/data artifacts/fixture` rebuilds the two held-out files. Each row of `detectors.b8` occupies three bytes in canonical order. The corresponding line of `labels.01` is the observed flip. Bundled row i corresponds to hardware shot 2i + 1, counting from zero.

## Training the example

```sh
node reference/train.mjs artifacts/data artifacts/model.json
node reference/evaluate.mjs artifacts/data artifacts/model.json
cmp artifacts/model.json examples/sycamore/model.json
```

The experiment is `surface_code_bZ_d3_r03_center_3_5`. The recipe uses detector events and measurements obtained by integrating them in a zero reference frame. Both training phases use the first logical line, a next-measurement auxiliary loss with weight 0.02 and global norm clipping at 1.

1. Initialize the compact network with seed 5. Draw 384,000 simulated examples from `pij_from_even_for_odd.dem` with seed 1701. Ramp the error probability scale from 0.5005 to 1 over 1,000 steps. Train with AdamW in batches of 64, using 0.003 for the first 4,000 steps and 0.001 for the next 2,000.
2. Fine-tune on the first 19,880 even-indexed shots. Shuffle with seed 731. Use six epochs with batches of up to 64. The learning rate is 0.0006 for three epochs and 0.0002 for three more. Weight decay of 0.08 pulls weights toward the pretrained parameters.
3. Evaluate cross-entropy on the remaining 5,120 even-indexed shots every 500 pretraining steps and after each fine-tuning epoch. Keep the lowest validation loss. In the recorded run the sixth epoch won, with validation loss 0.196316.
4. Score the selected checkpoint on 25,000 odd-indexed shots. The included model made 2,172 errors at mean cross-entropy 0.206711. Compare all decoders on these same indices using `reference/evaluate.mjs`.

The fitted pretraining distribution uses the entire even fold, including the validation subset. The odd fold stays separate from pretraining, updates and checkpoint selection. Training and inference run locally in TypeScript. Reference results used Node.js 24.16.0 on x86-64 Linux.

## Published baseline

The [2023 Sycamore paper](https://doi.org/10.1038/s41586-022-05434-1) and its supplement, section III, describe the fit. For each basis and patch, combine all 50,000 shots at each duration, start at three rounds and fit a straight line to log fidelity. For measured error fraction p and N shots, the propagated variance of log fidelity is `4p(1−p) / [N(1−2p)²]`. Use its reciprocal as the weight. Convert the fitted slope to a per-round probability, then average the probabilities across groups.

| Distance | Groups | Computed error per round | Published |
| --- | ---: | ---: | ---: |
| 3 | 8 | 3.027911% | 3.028% |
| 5 | 2 | 2.914055% | 2.914% |

This check uses the tensor-network predictions supplied by the experimenters and validates the analysis pipeline. The TypeScript checkpoint has its own single-duration evaluation above.

## Independent numerical checks

Use a separate Python environment for these optional checks. The verified runtime used Python 3.12, PyTorch 2.16.0 CPU, NumPy 2.5.5 and Stim 1.16.0.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy stim
python reference/check.py
python reference/verify-stim.py artifacts/data
```

The PyTorch check rebuilds the network using tensor operations, automatic differentiation and independent convolution and normalization kernels. It compares every line logit, the combined loss and 4,306 scalar gradients across two parameter sets with absolute and relative tolerance 1e−10. Both use spatial and temporal attention bias, multiple recurrent rounds, hard and soft measurements, and leakage channels. This measures agreement between two implementations of this package’s equations.

The Stim check uses the original ideal circuits and raw readouts for all 130 experiments. It compares every detector and observable in 6.5 million shots, validates the stored permutation against circuit coordinates, and checks the supports of the final stabilizers and primary logical line.

## Sources

- Bausch et al., [Learning high-accuracy error decoding for quantum processors](https://pmc.ncbi.nlm.nih.gov/articles/PMC11602728/), Nature (2024). See Methods, Extended Data Figs. 4 and 8, and [supplementary algorithms 1–5](https://pmc-oa-opendata.s3.amazonaws.com/PMC11602728.1/41586_2024_8148_MOESM1_ESM.pdf).
- Google Quantum AI, [Suppressing quantum errors by scaling a surface code logical qubit](https://pmc.ncbi.nlm.nih.gov/articles/PMC9946823/), Nature (2023). See [supplementary section III](https://pmc-oa-opendata.s3.amazonaws.com/PMC9946823.1/41586_2022_5434_MOESM1_ESM.pdf).
- Stim [result formats](https://github.com/quantumlib/Stim/blob/main/doc/result_formats.md) and [detector error models](https://github.com/quantumlib/Stim/blob/main/doc/file_format_dem_detector_error_model.md).
