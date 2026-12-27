import { readFileSync } from "node:fs";
import { join } from "node:path";
import {
  demSampler,
  fromDetectors,
  parseDEM,
  readLabels,
  sycamoreDataset,
  sycamoreLayout,
} from "alphaqubit-typescript";

export const experiment = "surface_code_bZ_d3_r03_center_3_5";

export function loadExperiment(root, name = experiment) {
  const read = (file) => readFileSync(join(root, name, file));
  const dem = parseDEM(read("pij_from_even_for_odd.dem").toString());
  const layout = sycamoreLayout(name, dem);
  const dataset = sycamoreDataset(
    layout,
    read("detection_events.b8"),
    readLabels(read("obs_flips_actual.01").toString()),
  );
  if (dataset.length !== 50000) throw Error("Expected 50,000 Sycamore shots");
  function* split(offset, count) {
    for (let i = 0; i < count; i++) yield dataset.at(offset + 2 * i);
  }
  const sample = demSampler(dem, 1701);
  return {
    layout,
    dataset,
    read,
    synthetic(scale) {
      const { bits, label } = sample(scale);
      return { shot: fromDetectors(layout.code, layout.reorder(bits)), label };
    },
    training: () => split(0, 19880),
    validation: () => split(2 * 19880, 5120),
    test: () => split(1, 25000),
  };
}
