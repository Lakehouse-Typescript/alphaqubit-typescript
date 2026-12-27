import { readFile, writeFile, mkdir } from "node:fs/promises";
import { build } from "esbuild";

const bundle = await build({
  entryPoints: ["scripts/view.mjs"],
  bundle: true,
  format: "esm",
  write: false,
  minify: true,
  target: "es2022",
});
const read = (name) => readFile("examples/sycamore/" + name);
const payload = {
  checkpoint: JSON.parse(await read("model.json")),
  detectors: (await read("detectors.b8")).toString("base64"),
  labels: (await read("labels.01")).toString().replaceAll("\n", ""),
};
const html = await readFile("scripts/inspector.html", "utf8");
const credits =
  (await readFile("NOTICE", "utf8")) +
  "\n" +
  (await readFile("LICENSE", "utf8"));
const script = `<script id="samples" type="application/json">${JSON.stringify(payload).replaceAll("<", "\\u003c")}</script>
<script type="module">${bundle.outputFiles[0].text}</script>
<script type="text/plain" id="credits">${credits}</script>`;
await mkdir("artifacts", { recursive: true });
await writeFile(
  "artifacts/sycamore.html",
  html.replace("<!-- bundle -->", () => script),
);
console.log("Open artifacts/sycamore.html in a browser");
