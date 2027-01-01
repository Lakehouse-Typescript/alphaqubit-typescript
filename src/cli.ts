#!/usr/bin/env node
import { createRequire } from "node:module";
import { readFileSync, writeFileSync } from "node:fs";
import { parseArgs } from "node:util";
import {
  AlphaQubit,
  Trainer,
  fromDetectors,
  fromMeasurements,
  simulator,
  readLabels,
  b8Dataset,
  evaluate,
  fitLogicalError,
  logicalErrorPerRound,
  type Shot,
  type Measurements,
} from "./index.js";
import { integer, randomSource } from "./validation.js";

const help = `alphaqubit-ts: rotated surface-code memory experiments

Usage: alphaqubit-ts <command> [arguments] [options]

  demo
  inspect MODEL
  decode MODEL BITS|SHOT.json|-
  evaluate MODEL DETECTORS.b8 LABELS.01 --rounds N
  fit POINTS.json [--min-rounds N] [--binomial]
  train OUTPUT [--distance N] [--basis X|Z] [--rounds N] [--seed N]
        [--steps N] [--batch N] [--rate P] [--init MODEL]
        [--data-error P] [--measurement-error P] [--readout-error P]
        [--detectors DETECTORS.b8 --labels LABELS.01]

BITS and b8 rows use canonical detector order. A shot JSON file contains
rounds and final, or measurement rounds and data. Use - for standard input.
Training defaults to seeded simulation. OUTPUT is created exclusively.

  -h, --help  Show this help
  --version   Print the installed version

Example:
  alphaqubit-ts demo`;

function read(path: string) {
  return readFileSync(path === "-" ? 0 : path, "utf8");
}
function load(path: string) {
  return AlphaQubit.fromCheckpoint(JSON.parse(read(path)));
}
function input(model: AlphaQubit, argument: string): Shot {
  const raw = /^[01]+$/.test(argument) ? argument : read(argument).trim();
  if (/^[01]+$/.test(raw))
    return fromDetectors(model.code, Uint8Array.from(raw, Number));
  const value = JSON.parse(raw);
  if (Array.isArray(value)) return fromDetectors(model.code, value);
  if (!value || !Array.isArray(value.rounds))
    throw new TypeError("Expected a shot or detector bits");
  return value.data !== undefined
    ? fromMeasurements(model.code, value as Measurements)
    : (value as Shot);
}

const usage: Record<string, { args: number; flags: string[] }> = {
  demo: { args: 0, flags: [] },
  inspect: { args: 1, flags: [] },
  decode: { args: 2, flags: [] },
  evaluate: { args: 3, flags: ["rounds"] },
  fit: { args: 1, flags: ["min-rounds", "binomial"] },
  train: {
    args: 1,
    flags: [
      "distance",
      "basis",
      "rounds",
      "seed",
      "steps",
      "batch",
      "rate",
      "init",
      "data-error",
      "measurement-error",
      "readout-error",
      "detectors",
      "labels",
    ],
  },
};

function main(args: string[]) {
  if (args.length === 1 && args[0] === "--version") {
    const { version } = createRequire(import.meta.url)("../package.json") as { version: string };
    return version;
  }
  const command = args.shift();
  if (
    !command ||
    command === "help" ||
    command === "--help" ||
    command === "-h" ||
    args.includes("--help")
  )
    return help;
  if (!Object.hasOwn(usage, command))
    throw new Error(`Unknown command: ${command}. Run alphaqubit-ts --help`);
  const spec = usage[command];
  const { values, positionals: files } = parseArgs({
    args,
    allowPositionals: true,
    strict: true,
    options: Object.fromEntries(
      spec.flags.map((key) => [
        key,
        { type: key === "binomial" ? "boolean" : "string" },
      ]),
    ),
  });
  if (files.length !== spec.args)
    throw new Error(
      "Wrong number of arguments for " + command + ". Run alphaqubit-ts --help",
    );
  const number = (key: string, fallback?: number) => {
    const value = values[key];
    if (value === undefined && fallback !== undefined) return fallback;
    if (
      typeof value !== "string" ||
      value.trim() === "" ||
      !Number.isFinite(Number(value))
    )
      throw new RangeError("Expected a number for --" + key);
    return Number(value);
  };
  const count = (key: string, fallback?: number) =>
    integer(number(key, fallback), key);
  if (command === "demo") {
    const path = new URL("../examples/sycamore/model.json", import.meta.url);
    const model = AlphaQubit.fromCheckpoint(
      JSON.parse(readFileSync(path, "utf8")),
    );
    const detectors = "010001000100000001000000";
    return {
      detectors,
      ...model.decode(input(model, detectors)),
      observedFlip: 1,
    };
  }
  if (command === "fit")
    return fitLogicalError(JSON.parse(read(files[0])), {
      minRounds: count("min-rounds", 1),
      weighting: values.binomial ? "binomial" : "uniform",
    });
  if (command === "train") {
    const seed = integer(number("seed", 1), "seed", 0, 0xffffffff);
    const basis = values.basis ?? "Z";
    if (basis !== "X" && basis !== "Z")
      throw new TypeError("basis must be X or Z");
    if (
      values.init &&
      (values.basis !== undefined || values.distance !== undefined)
    )
      throw new Error("--init sets the basis and distance");
    const model = values.init
      ? load(String(values.init))
      : new AlphaQubit({ basis, distance: count("distance", 3), seed });
    const steps = count("steps", 200),
      batch = count("batch", 32),
      rounds = count("rounds", 3);
    const trainer = new Trainer(model, {
      learningRate: number("rate", 0.003),
      anchor: Boolean(values.init),
    });
    const draw = randomSource(seed);
    let sample;
    if (values.detectors !== undefined || values.labels !== undefined) {
      if (!values.detectors || !values.labels)
        throw new Error("Provide both --detectors and --labels");
      if (
        ["data-error", "measurement-error", "readout-error"].some(
          (key) => values[key] !== undefined,
        )
      )
        throw new Error("Noise flags apply to simulation");
      const data = b8Dataset(
        model.code,
        rounds,
        readFileSync(String(values.detectors)),
        readLabels(read(String(values.labels))),
      );
      sample = () => data.at(Math.floor(draw() * data.length));
    } else {
      const generate = simulator(model.code, {
        seed,
        data: number("data-error", 0.03),
        measurement: number("measurement-error", 0.02),
        readout: number("readout-error", 0),
      });
      sample = () => generate(rounds);
    }
    let lastBatch;
    for (let i = 0; i < steps; i++)
      lastBatch = trainer.trainBatch(Array.from({ length: batch }, sample));
    writeFileSync(files[0], JSON.stringify(model.checkpoint()) + "\n", {
      flag: "wx",
    });
    return {
      path: files[0],
      steps,
      examples: steps * batch,
      parameters: model.parameterCount,
      lastBatch,
    };
  }
  const model = load(files[0]);
  if (command === "inspect")
    return { config: model.config, parameters: model.parameterCount };
  if (command === "decode") return model.decode(input(model, files[1]));
  const rounds = count("rounds");
  const rows = b8Dataset(
    model.code,
    rounds,
    readFileSync(files[1]),
    readLabels(read(files[2])),
  );
  const scores = evaluate(model, rows);
  return {
    ...scores,
    rounds,
    logicalErrorPerRound:
      scores.errorRate <= 0.5
        ? logicalErrorPerRound(scores.errorRate, rounds)
        : null,
  };
}

try {
  const result = main(process.argv.slice(2));
  console.log(
    typeof result === "string" ? result : JSON.stringify(result, null, 2),
  );
} catch (error) {
  console.error(error instanceof Error ? error.message : String(error));
  process.exitCode = 1;
}
