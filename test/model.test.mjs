import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  AlphaQubit,
  modelConfig,
  Trainer,
  ensemble,
  simulator,
  evaluate,
  evaluateStream,
  b8Dataset,
  readLabels,
  fromDetectors,
} from "alphaqubit-typescript";
const fixture = (name) =>
  readFileSync(new URL("../examples/sycamore/" + name, import.meta.url));
const trained = () =>
  AlphaQubit.fromCheckpoint(JSON.parse(fixture("model.json")));
const bits = (s) => Uint8Array.from(s, Number);

test("the demo checkpoint scores previously unseen Sycamore detector rows", () => {
  const model = trained();
  const ds = b8Dataset(
    model.code,
    3,
    fixture("detectors.b8"),
    readLabels(fixture("labels.01").toString()),
  );
  assert.equal(ds.length, 25000);
  assert.equal(model.parameterCount, 2246);
  const x = ds.at(6);
  const result = model.decode(x.shot);
  assert.equal(x.label, 1);
  assert.equal(result.flip, x.label);
  assert.ok(Math.abs(result.probability - 0.8196898419451384) < 1e-10);
  assert.equal(
    model.decode(fromDetectors(model.code, new Uint8Array(24))).flip,
    0,
  );
  const subset = evaluate(
    model,
    Array.from({ length: 512 }, (_, i) => ds.at(i)),
  );
  assert.ok(subset.errorRate < subset.uncorrectedRate);
  assert.throws(() => evaluate(model, []));
});

test("streaming supports intermediate readouts, mutable input buffers and interleaved shots", () => {
  const model = new AlphaQubit({
    width: 6,
    layers: 2,
    dilations: [1, 2],
    biasWidth: 4,
    seed: 42,
  });
  const simulate = simulator(model.code, { data: 0.16, seed: 82 });
  const a = simulate(4).shot,
    b = simulate(3).shot;
  const sa = model.start(),
    sb = model.start();
  assert.throws(() => sa.finish(a.final));
  for (let i = 0; i < 4; i++) {
    const round = structuredClone(a.rounds[i]);
    sa.push(round);
    round.events.fill(0);
    round.measurements.fill(0);
    if (i < 3) sb.push(b.rounds[i]);
    assert.deepEqual(
      sa.finish(a.final),
      model.decode({ ...a, rounds: a.rounds.slice(0, i + 1) }),
    );
  }
  assert.equal(sa.cycles, 4);
  assert.deepEqual(sb.finish(b.final), model.decode(b));
  assert.deepEqual(sa.finish(a.final), model.decode(a));
  assert.throws(() => sa.push({ measurements: [], events: [] }));
  assert.equal(sa.cycles, 4);
  const trainer = new Trainer(model);
  trainer.trainBatch([simulate(1)]);
  assert.throws(() => sa.finish(a.final), /changed/);
});

test("duration embeddings saturate while the recurrent state keeps advancing", () => {
  const model = new AlphaQubit({ maxCycles: 2 });
  const {
    rounds: [round],
    final,
  } = fromDetectors(model.code, new Uint8Array(8));
  const stream = model.start();
  for (let i = 0; i < 1000; i++) stream.push(round);
  assert.equal(stream.cycles, 1000);
  assert.ok(Number.isFinite(stream.finish(final).logit));
});

test("paper size profiles match the published layer settings", () => {
  const sycamore = modelConfig("sycamore", { distance: 5 });
  assert.deepEqual(
    [
      sycamore.width,
      sycamore.layers,
      sycamore.heads,
      sycamore.keySize,
      sycamore.convChannels,
      sycamore.widening,
      sycamore.biasWidth,
      sycamore.biasLayers,
      sycamore.readoutLayers,
    ],
    [320, 3, 4, 32, 160, 5, 48, 8, 16],
  );
  assert.deepEqual(sycamore.dilations, [1, 1, 2]);
  assert.deepEqual(modelConfig("sycamore").dilations, [1, 1, 1]);
  const scaling = modelConfig("scaling", { distance: 11 });
  assert.deepEqual(
    [
      scaling.width,
      scaling.convChannels,
      scaling.biasWidth,
      scaling.readoutLayers,
    ],
    [256, 128, 0, 4],
  );
  assert.deepEqual(scaling.dilations, [1, 2, 4]);
  for (const o of [
    { heads: 3 },
    { distance: 2 },
    { width: 3, heads: 1, widening: 3 },
    { dilations: [0] },
    { keySize: NaN },
    { layers: 0 },
    { maxCycles: 0 },
  ])
    assert.throws(() => new AlphaQubit(o));
  assert.throws(() => modelConfig("invalid"));
  assert.throws(() => modelConfig("sycamore", { distance: 51 }), /allocation/);
});

test("checkpoints are detached, validated and portable across JSON round trips", () => {
  const m = trained(),
    x = fromDetectors(m.code, bits("010001000100000001000000"));
  const cp = m.checkpoint();
  const clone = AlphaQubit.fromCheckpoint(JSON.parse(JSON.stringify(cp)));
  assert.deepEqual(clone.decode(x), m.decode(x));
  const key = "embed.position";
  cp.weights[key][0] = Infinity;
  assert.deepEqual(clone.decode(x), m.decode(x));
  assert.throws(() => AlphaQubit.fromCheckpoint(cp), /Non-finite/);
  cp.weights[key].pop();
  assert.throws(() => AlphaQubit.fromCheckpoint(cp), /shape/);
  delete cp.weights[key];
  assert.throws(() => AlphaQubit.fromCheckpoint(cp), /count/);
  assert.throws(
    () => AlphaQubit.fromCheckpoint({ ...cp, config: {} }),
    /Missing/,
  );
  assert.throws(() => AlphaQubit.fromCheckpoint(null));
  assert.throws(() => AlphaQubit.fromCheckpoint({ ...cp, format: "v2" }));
});

test("ensemble averages logits and rejects mixed codes", () => {
  const a = trained(),
    b = new AlphaQubit({ seed: 2 });
  const shot = simulator(a.code, { seed: 18 })(3).shot;
  const avg = ensemble([a, b], shot);
  assert.equal(avg.logit, (a.decode(shot).logit + b.decode(shot).logit) / 2);
  assert.equal(avg.flip, Number(avg.logit > 0));
  assert.throws(() => ensemble([], shot));
  assert.throws(() => ensemble([a, new AlphaQubit({ basis: "X" })], shot));
});

test("backpropagation through time agrees with central differences across the whole network", () => {
  const model = new AlphaQubit({
    width: 4,
    biasWidth: 3,
    readoutWidth: 4,
    heads: 2,
    dilations: [1, 2],
    seed: 628,
  });
  const simulatorStep = simulator(model.code, { seed: 18, data: 0.15 });
  const batch = [simulatorStep(2), simulatorStep(3)];
  const { gradients } = new Trainer(model).gradients(batch);
  const cp = model.checkpoint();
  const loss = () =>
    new Trainer(AlphaQubit.fromCheckpoint(cp)).gradients(batch).loss;
  for (const [name, g] of Object.entries(gradients)) {
    // The largest entry avoids zero-only coordinates such as unused cycle rows.
    let j = 0;
    for (let i = 1; i < g.length; i++)
      if (Math.abs(g[i]) > Math.abs(g[j])) j = i;
    const w = cp.weights[name],
      v = w[j],
      epsilon = 1e-5;
    w[j] = v + epsilon;
    const plus = loss();
    w[j] = v - epsilon;
    const minus = loss();
    w[j] = v;
    const numerical = (plus - minus) / (2 * epsilon);
    assert.ok(
      Math.abs(g[j] - numerical) < 1e-6 * (1 + Math.abs(g[j])),
      name + " " + g[j] + " vs " + numerical,
    );
  }
});

test("all optimizers update the recurrent core and reject stale trainer state", () => {
  for (const optimizer of ["lion", "lamb", "adamw"]) {
    const model = new AlphaQubit({ seed: 5, biasWidth: 4 });
    const trainer = new Trainer(model, {
      optimizer,
      anchor: true,
      clipNorm: 0.1,
    });
    const old = new Trainer(model);
    const before = model.checkpoint();
    const batch = Array.from({ length: 3 }, () => simulator(model.code)(3));
    const result = trainer.trainBatch(batch);
    assert.equal(trainer.steps, 1);
    assert.ok(result.gradientNorm > 0);
    assert.notDeepEqual(
      before.weights["layer0.attention.q.weight"],
      model.checkpoint().weights["layer0.attention.q.weight"],
    );
    assert.notDeepEqual(
      before.weights["pairs.table0"],
      model.checkpoint().weights["pairs.table0"],
    );
    assert.throws(() => old.trainBatch(batch), /another trainer/);
    assert.ok(Number.isFinite(model.decode(batch[0].shot).logit));
  }
});

test("failed batches leave model and optimizer state intact", () => {
  const m = new AlphaQubit(),
    t = new Trainer(m),
    x = simulator(m.code)(1);
  const cp = m.checkpoint();
  for (const bad of [
    [],
    [{ ...x, label: 2 }],
    [{ ...x, labels: [0] }],
    [{ ...x, label: x.label ^ 1 }],
    [{ shot: { ...x.shot, rounds: [] }, label: 0 }],
  ]) {
    assert.throws(() => t.trainBatch(bad));
  }
  assert.throws(() => t.trainBatch([x], -1));
  assert.throws(() => new Trainer(m, { optimizer: "invalid" }));
  assert.throws(() => new Trainer(m, { learningRate: NaN }));
  assert.deepEqual(m.checkpoint(), cp);
  assert.equal(t.steps, 0);
});

test("seeded training learns a held-out one-round memory experiment", () => {
  const model = new AlphaQubit({ distance: 3, basis: "X", seed: 13 });
  const training = simulator(model.code, { seed: 23, data: 0.08 });
  const validation = simulator(model.code, { seed: 53, data: 0.08 });
  const heldOut = Array.from({ length: 512 }, () => validation(1));
  const trainer = new Trainer(model);
  const before = evaluate(model, heldOut);
  for (let step = 0; step < 300; step++)
    trainer.trainBatch(Array.from({ length: 32 }, () => training(1)));
  const after = evaluate(model, heldOut);
  assert.ok(after.crossEntropy < before.crossEntropy / 2);
  assert.ok(after.errorRate < after.uncorrectedRate);
});

test("stream evaluation matches synchronous scores and awaits each decoder", async () => {
  const model = trained();
  const sample = simulator(model.code, { seed: 71, data: 0.08 });
  const examples = [sample(1), sample(2), sample(3)];
  let decoded = 0;
  async function* stream() {
    for (const [index, example] of examples.entries()) {
      assert.equal(index, decoded);
      yield example;
    }
  }
  const decoder = {
    async decode(shot) {
      await Promise.resolve();
      decoded++;
      return model.decode(shot);
    },
  };
  assert.deepEqual(
    await evaluateStream(decoder, stream()),
    evaluate(model, examples),
  );
  assert.equal(decoded, 3);
  await assert.rejects(evaluateStream(decoder, []), /shots/);
  await assert.rejects(evaluateStream(decoder, [{ label: 2 }]), /label/);
  assert.equal(decoded, 3);
});

test("cancelled evaluation closes the active source and skips the next read", async () => {
  const controller = new AbortController();
  const reason = new Error("preview complete");
  let opened = 0,
    closed = 0;
  async function* examples() {
    opened++;
    try {
      yield { shot: {}, label: 1 };
      assert.fail("requested another example");
    } finally {
      closed++;
    }
  }
  const decoder = {
    decode() {
      controller.abort(reason);
      return { flip: 1, logit: 2 };
    },
  };
  for (let i = 0; i < 2; i++) {
    await assert.rejects(
      evaluateStream(decoder, examples(), controller),
      (e) => e === reason,
    );
  }
  assert.equal(opened, 1);
  assert.equal(closed, 1);
});
