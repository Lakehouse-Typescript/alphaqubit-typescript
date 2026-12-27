import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const run = (args, input) =>
  execFileSync(process.execPath, ["dist/cli.js", ...args], {
    input,
    encoding: "utf8",
    stdio: "pipe",
  });
const json = (args, input) => JSON.parse(run(args, input));
const model = "examples/sycamore/model.json";

test("decode accepts stdin, measurement files and detector bits", () => {
  assert.match(run(["--help"]), /alphaqubit-ts/);
  const sample = json(["demo"]);
  assert.equal(sample.flip, 1);
  assert.equal(json(["inspect", model]).parameters, 2246);
  assert.equal(json(["decode", model, sample.detectors]).logit, sample.logit);
  assert.equal(
    json(["decode", model, "-"], sample.detectors + "\n").logit,
    sample.logit,
  );
  const clean = JSON.stringify({
    rounds: [Array(8).fill(0)],
    data: Array(9).fill(0),
  });
  assert.equal(
    json(["decode", model, "-"], clean).logit,
    json(["decode", model, "00000000"]).logit,
  );
  assert.throws(() => run(["decode", model, "10"]), /length/);
  assert.throws(() => run(["inspect", model, "--bad"]));
  assert.throws(() => run(["missing"]));
});

test("train, fine-tune, evaluate, protect the existing file and fit a curve", () => {
  const dir = mkdtempSync(join(tmpdir(), "alpha-test-"));
  try {
    const out = join(dir, "weights.json"),
      det = join(dir, "shots.b8"),
      labels = join(dir, "labels.01");
    writeFileSync(det, Uint8Array.of(0, 1, 3, 0));
    writeFileSync(labels, "0\n0\n1\n0\n");
    const args = [
      "train",
      out,
      "--steps",
      "2",
      "--batch",
      "4",
      "--rounds",
      "1",
    ];
    assert.equal(json(args).examples, 8);
    const bytes = readFileSync(out);
    assert.throws(() => run(args), /EEXIST/);
    assert.deepEqual(readFileSync(out), bytes);
    const next = join(dir, "fine.json");
    assert.equal(
      json([
        "train",
        next,
        "--init",
        out,
        "--detectors",
        det,
        "--labels",
        labels,
        "--steps",
        "2",
        "--rounds",
        "1",
      ]).steps,
      2,
    );
    assert.equal(
      json(["evaluate", next, det, labels, "--rounds", "1"]).shots,
      4,
    );
    const fit = json(
      ["fit", "-", "--binomial"],
      JSON.stringify([
        { rounds: 3, errors: 10, shots: 100 },
        { rounds: 5, errors: 20, shots: 100 },
      ]),
    );
    assert.ok(fit.logicalErrorPerRound > 0);
    assert.throws(() => run(["train", out, "--steps", "-1"]));
    assert.throws(() => run(["train", out, "--labels", labels]));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
