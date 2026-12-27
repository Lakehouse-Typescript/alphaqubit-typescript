import test from "node:test";
import assert from "node:assert/strict";
import {
  surfaceCode,
  packB8,
  readB8,
  readLabels,
  parseDEM,
  demSampler,
  sycamoreLayout,
  sycamoreDataset,
  b8Dataset,
  toDetectors,
  fitLogicalError,
  logicalErrorPerRound,
} from "alphaqubit-typescript";

test("Stim b8 uses little-endian, independently padded shot rows", () => {
  const rows = [
    Uint8Array.of(1, 1, 0, 0, 0, 1, 0, 1, 1),
    Uint8Array.of(0, 0, 0, 0, 1, 0, 1, 0, 0),
  ];
  const buffer = packB8(rows);
  assert.deepEqual(buffer, Uint8Array.of(163, 1, 80, 0));
  assert.deepEqual(readB8(buffer, 9), rows[0]);
  assert.deepEqual(readB8(buffer, 9, 1), rows[1]);
  assert.deepEqual(packB8([]), new Uint8Array());
  assert.throws(() => packB8([[0], [0, 1]]));
  assert.throws(() => readB8(buffer, 17), /Truncated/);
  assert.throws(() => readB8(buffer, 9, 2));
  assert.deepEqual(readLabels("0\r\n1\r\n0"), Uint8Array.of(0, 1, 0));
  for (const s of ["", "2", "0 1", "00\n", "0\n\n1"])
    assert.throws(() => readLabels(s));
});

test("large label files keep shot order across mixed line endings", () => {
  const text = "1\r\n0\n".repeat(50000);
  const labels = readLabels(text + "1");
  assert.equal(labels.length, 100001);
  assert.deepEqual(labels.slice(-3), Uint8Array.of(1, 0, 1));
  assert.equal(readLabels(text).length, 100000);
  assert.throws(() => readLabels(text + "0\r1"), RangeError);
  assert.throws(() => readLabels(text + "2"), RangeError);
});

test("each DEM mechanism has one draw shared by graphlike components", () => {
  const dem = parseDEM(`# deterministic example
 error(1) D0 D1 ^ D1 D2 L0
 error(0.0e-2) L0 D2
 detector(1, -2.5, 0) D4
 logical_observable L0`);
  assert.equal(dem.detectorCount, 5);
  assert.deepEqual(dem.coordinates.get(4), [1, -2.5, 0]);
  const sample = demSampler(dem, 5);
  assert.deepEqual(sample(), { bits: Uint8Array.of(1, 0, 1, 0, 0), label: 1 });
  assert.deepEqual(sample(0), { bits: new Uint8Array(5), label: 0 });
  const correlated = demSampler(parseDEM("error(.4) D0 ^ D1 L0"));
  const outcomes = new Set();
  for (let i = 0; i < 100; i++) {
    const { bits, label } = correlated();
    outcomes.add(label);
    assert.equal(bits[0], label);
    assert.equal(bits[1], label);
  }
  assert.equal(outcomes.size, 2);
  for (const invalid of [
    "",
    "error(1.01) D9",
    "error(0.1) D0 L1",
    "error(1) D0 ^",
    "error(0) ^ D0",
    "repeat 2 {",
    "shift_detectors 2",
    "detector(1, ) D4",
    "detector D0\ndetector D0",
  ])
    assert.throws(() => parseDEM(invalid));
});

test("Sycamore chip coordinates map to boundary slots in canonical grid order", () => {
  const name = "surface_code_bZ_d3_r01_center_3_5";
  const coords = [
    [2, 5],
    [4, 3],
    [2, 7],
    [4, 5],
  ];
  const lines = [0, 1].flatMap((t) =>
    coords.map(([r, c], i) => `detector(${r}, ${c}, ${t}) D${4 * t + i}`),
  );
  const dem = parseDEM(lines.join("\n"));
  const layout = sycamoreLayout(name, dem);
  assert.deepEqual(layout.order, [2, 0, 3, 1, 6, 4, 7, 5]);
  const data = sycamoreDataset(
    layout,
    Uint8Array.of(4, 0),
    Uint8Array.of(1, 0),
  );
  assert.equal(data.length, 2);
  assert.equal(data.at(0).label, 1);
  assert.equal(toDetectors(layout.code, data.at(0).shot).join(""), "10000000");
  assert.deepEqual(
    [...data].map((x) => x.label),
    [1, 0],
  );
  assert.throws(() => sycamoreLayout("wrong", dem));
  assert.throws(() => sycamoreLayout(name.replace("r01", "r03"), dem));
  assert.throws(() =>
    sycamoreLayout(
      name,
      parseDEM(lines.join("\n").replace("2, 5, 0", "4, 3, 0")),
    ),
  );
  assert.throws(() =>
    sycamoreDataset(layout, new Uint8Array(), Uint8Array.of(0)),
  );
  assert.throws(() =>
    b8Dataset(surfaceCode(3), 1, Uint8Array.of(0), Uint8Array.of(4)),
  );
});

test("fidelity inversion and fits recover a known decay with a free intercept", () => {
  const points = [
    { rounds: 1, errors: 2, shots: 10 },
    { rounds: 3, errors: 100, shots: 1000 },
    { rounds: 5, errors: 244, shots: 1000 },
    { rounds: 7, errors: 33616, shots: 100000 },
  ];
  for (const weighting of ["binomial", "uniform"]) {
    const fit = fitLogicalError(points, { minRounds: 3, weighting });
    assert.ok(Math.abs(fit.logicalErrorPerRound - 0.1) < 1e-12);
    assert.ok(Math.abs(fit.rSquared - 1) < 1e-12);
    assert.ok(Math.abs(fit.initialFidelity - 1.5625) < 1e-12);
  }
  assert.ok(Math.abs(logicalErrorPerRound(0.244, 3) - 0.1) < 1e-12);
  assert.equal(logicalErrorPerRound(0.5, 3), 0.5);
  assert.throws(() => logicalErrorPerRound(0.51, 10));
  assert.throws(() => fitLogicalError(points.slice(0, 1)));
  assert.throws(
    () =>
      fitLogicalError([
        { rounds: 2, errors: 3, shots: 10 },
        { rounds: 4, errors: 1, shots: 10 },
      ]),
    /Increasing/,
  );
  assert.equal(
    fitLogicalError([
      { rounds: 2, errors: 0, shots: 10 },
      { rounds: 4, errors: 0, shots: 10 },
    ]).logicalErrorPerRound,
    0,
  );
  assert.throws(() => fitLogicalError([points[0], points[0]]));
  assert.throws(() =>
    fitLogicalError([...points, { rounds: 9, shots: 2, errors: 1 }]),
  );
  assert.throws(() =>
    fitLogicalError([...points, { rounds: 9, shots: 2, errors: 0 }], {
      weighting: "binomial",
    }),
  );
});
