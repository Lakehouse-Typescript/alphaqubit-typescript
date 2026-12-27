import test from "node:test";
import assert from "node:assert/strict";
import {
  surfaceCode,
  logicalObservables,
  parities,
  fromMeasurements,
  fromDetectors,
  toDetectors,
  simulator,
  softXor,
} from "alphaqubit-typescript";

test("rotated checks commute and every logical line has the correct intersections", () => {
  for (const d of [3, 5, 7, 9, 11])
    for (const basis of ["X", "Z"]) {
      const code = surfaceCode(d, basis);
      const { stabilizers, lines, onBasis } = code;
      assert.equal(stabilizers.length, d * d - 1);
      assert.equal(onBasis.length, (d * d - 1) / 2);
      assert.equal(
        new Set(stabilizers.map((s) => s.row * (d + 1) + s.col)).size,
        d * d - 1,
      );
      assert.equal(
        stabilizers.filter((s) => s.data.length === 2).length,
        2 * (d - 1),
      );
      assert.equal(
        stabilizers.filter((s) => s.data.length === 4).length,
        (d - 1) ** 2,
      );
      for (const s of stabilizers) {
        assert.ok(onBasis.includes(s.index) === (s.basis === basis));
        for (const b of stabilizers)
          if (s.basis !== b.basis)
            assert.equal(
              s.data.filter((i) => b.data.includes(i)).length % 2,
              0,
            );
        if (s.basis !== basis)
          for (const line of lines)
            assert.equal(s.data.filter((i) => line.includes(i)).length % 2, 0);
      }
      for (const a of lines)
        for (const b of surfaceCode(d, basis === "X" ? "Z" : "X").lines)
          assert.equal(a.filter((i) => b.includes(i)).length, 1);
    }
  assert.deepEqual(surfaceCode(3).lines[0], [0, 3, 6]);
  assert.deepEqual(surfaceCode(3, "X").lines[0], [6, 7, 8]);
});

test("an undetectable logical string flips each equivalent observable", () => {
  for (const basis of ["X", "Z"]) {
    const code = surfaceCode(5, basis);
    const data = new Uint8Array(25);
    for (const site of surfaceCode(5, basis === "X" ? "Z" : "X").lines[2])
      data[site] = 1;
    assert.deepEqual(parities(code, data), Array(12).fill(0));
    assert.deepEqual(logicalObservables(code, data), Array(5).fill(1));
  }
});

test("initial and final boundary events use only on-basis checks", () => {
  const code = surfaceCode(3);
  assert.deepEqual(code.onBasis, [0, 2, 5, 7]);
  const a = [1, 1, 0, 1, 0, 0, 0, 1],
    b = [0, 0, 1, 1, 0, 1, 0, 0];
  const data = [1, 0, 0, 0, 0, 0, 0, 0, 0];
  const shot = fromMeasurements(code, {
    rounds: [a, b],
    data,
    initial: [1, 0, 0, 0],
  });
  assert.deepEqual(shot.rounds[0].events, [0, 0, 0, 0, 0, 0, 0, 1]);
  assert.deepEqual(shot.final.measurements, [0, 1, 0, 0]);
  assert.deepEqual(shot.final.events, [0, 0, 1, 0]);
  assert.equal(toDetectors(code, shot).join(""), "0001111001010010");
  const integrated = fromDetectors(code, toDetectors(code, shot));
  assert.deepEqual(integrated.rounds[0].measurements, [0, 0, 0, 0, 0, 0, 0, 1]);
  assert.deepEqual(toDetectors(code, integrated), toDetectors(code, shot));
});

test("uncertain measurements and leakage propagate through soft XOR", () => {
  const code = surfaceCode(3);
  assert.equal(softXor(0.3, 0.5), 0.5);
  const shot = fromMeasurements(code, {
    rounds: [Array(8).fill(0.25), Array(8).fill(0.75)],
    data: Array(9).fill(0.25),
    leakage: [Array(8).fill(0.25), Array(8).fill(0.5)],
  });
  assert.equal(shot.rounds[1].events[0], 0.625);
  assert.equal(shot.rounds[0].events[1], 0);
  assert.equal(shot.rounds[1].leakageEvents[0], 0.5);
  assert.equal(shot.final.measurements[0], 0.375);
  assert.equal(shot.final.measurements[1], 0.46875);
  assert.throws(() => toDetectors(code, shot), /0 or 1/);
});

test("seeded Pauli frames reproduce clean memory and readout faults in both bases", () => {
  for (const basis of ["X", "Z"]) {
    const code = surfaceCode(3, basis);
    const clean = simulator(code, { data: 0, measurement: 0 })(5);
    assert.equal(clean.label, 0);
    assert.deepEqual(toDetectors(code, clean.shot), new Uint8Array(40));
    const flip = simulator(code, { data: 0, measurement: 0, readout: 1 })(1);
    assert.deepEqual(flip.labels, [1, 1, 1]);
    const a = simulator(code, { seed: 0 }),
      b = simulator(code, { seed: 0 });
    for (let i = 0; i < 12; i++) {
      const x = a(i + 1);
      assert.deepEqual(x, b(i + 1));
      const bits = toDetectors(code, x.shot);
      assert.deepEqual(toDetectors(code, fromDetectors(code, bits)), bits);
    }
  }
});

test("reject invalid distances, bases, samples and probabilities", () => {
  for (const d of [1, 2, 4, 3.5, NaN, Infinity])
    assert.throws(() => surfaceCode(d));
  assert.throws(() => surfaceCode(3, "Y"));
  const code = surfaceCode(3);
  for (const p of [-0.1, 1.1, NaN, Infinity, "0.2"])
    assert.throws(() => softXor(1, p));
  assert.throws(() => simulator(code, { seed: -1 }));
  assert.throws(() => simulator(code, { readout: 2 }));
  assert.throws(() => simulator(code)(0));
  assert.throws(() => fromMeasurements(code, { rounds: [], data: [] }));
  assert.throws(() => fromMeasurements(code, { rounds: [[0]], data: [] }));
  assert.throws(() =>
    fromMeasurements(code, {
      rounds: [Array(8).fill(0)],
      data: [],
      leakage: [],
    }),
  );
  for (const row of [[], [1], Array(8).fill(0.1)])
    assert.throws(() => fromDetectors(code, row));
  const shot = fromDetectors(code, new Uint8Array(8));
  shot.rounds[0].events[1] = 1;
  assert.throws(() => toDetectors(code, shot), /off-basis/);
});
