import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import {
  copyFileSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const dir = mkdtempSync(join(tmpdir(), "alphaqubit-consumer-"));
const run = (cmd, args, cwd = dir) =>
  execFileSync(cmd, args, { cwd, encoding: "utf8", timeout: 60000 });
try {
  const [pack] = JSON.parse(
    run("npm", ["pack", "--silent", "--json", "--pack-destination", dir], root),
  );
  const names = new Set(pack.files.map((f) => f.path));
  for (const name of [
    "LICENSE",
    "NOTICE",
    "dist/index.js",
    "dist/index.d.ts",
    "dist/cli.js",
    "examples/sycamore/model.json",
    "examples/sycamore/detectors.b8",
    "examples/sycamore/labels.01",
  ])
    assert.ok(names.has(name), name);
  for (const file of ["README.md", "FEATURES.md"]) {
    const doc = readFileSync(join(root, file), "utf8");
    for (const [, link] of doc.matchAll(/\]\(([^)]+)\)/g))
      if (!/^(?:https?:|#)/.test(link))
        assert.ok(names.has(link.split("#")[0]), link);
  }
  assert.ok(!pack.files.some((f) => f.path.startsWith("artifacts/")));
  writeFileSync(
    join(dir, "package.json"),
    JSON.stringify({ type: "module", private: true }),
  );
  run("npm", [
    "install",
    "--offline",
    "--ignore-scripts",
    "--no-fund",
    "--no-audit",
    "./" + pack.filename,
  ]);
  copyFileSync(join(root, "examples/stream.ts"), join(dir, "stream.ts"));
  run(join(root, "node_modules/.bin/tsc"), [
    "--target",
    "ES2022",
    "--module",
    "NodeNext",
    "--strict",
    "stream.ts",
  ]);
  const bin = join(dir, "node_modules/.bin/alphaqubit-ts");
  const expected = JSON.parse(run(bin, ["demo"]));
  assert.equal(expected.flip, 1);
  writeFileSync(
    join(dir, "predict.mjs"),
    `
    import {decodeMemory} from "./stream.js"
    import {readFileSync} from "node:fs"
    const checkpoint=JSON.parse(readFileSync(new URL(import.meta.resolve("alphaqubit-typescript/sycamore.json"))))
    console.log(decodeMemory(checkpoint,Uint8Array.from("${expected.detectors}",Number)).probability)
  `,
  );
  assert.equal(
    Number(run(process.execPath, ["predict.mjs"])),
    expected.probability,
  );
  assert.match(
    run(process.execPath, [
      "node_modules/alphaqubit-typescript/examples/decode.mjs",
    ]),
    /decoded errors 2172/,
  );
  console.log(
    pack.filename,
    pack.size,
    "bytes, offline installation, declarations, CLI, checkpoint and demo passed",
  );
} finally {
  rmSync(dir, { recursive: true, force: true });
}
