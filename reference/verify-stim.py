"""Check each 2022 Sycamore surface-code record against the raw readouts."""
from pathlib import Path
import sys
import subprocess
import json
import numpy as np
import stim

root = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/data")
layouts = json.loads(subprocess.check_output(["node", "--input-type=module", "-e", """
import {loadExperiment} from "./reference/data.mjs"
import {readdirSync} from "node:fs"
const root=process.argv[1],out={}
for(const name of readdirSync(root).filter(n=>n.startsWith('surface_code_'))){
  out[name]=loadExperiment(root,name).layout
}
console.log(JSON.stringify(out))
""", str(root)]))
total = 0
for name, layout in layouts.items():
    path = root / name
    circuit = stim.Circuit.from_file(path / "circuit_ideal.stim")
    samples = np.fromfile(path / "measurements.b8", dtype=np.uint8).reshape(50000, -1)
    sweep = np.fromfile(path / "sweep.b8", dtype=np.uint8).reshape(50000, -1)
    det, obs = circuit.compile_m2d_converter().convert(
        measurements=samples, sweep_bits=sweep, separate_observables=True, bit_packed=True)
    np.testing.assert_array_equal(det.ravel(), np.fromfile(path / "detection_events.b8", dtype=np.uint8))
    np.testing.assert_array_equal(obs.ravel(), np.loadtxt(path / "obs_flips_actual.01", dtype=np.uint8))
    total += len(det)
    # Recover the grid axes from the diamond's data coordinates. Validate
    # every detector against its circuit annotation and every final parity
    # against the actual referenced data qubits.
    coords = circuit.get_final_qubit_coordinates()
    data = [op for op in circuit if op.name == "M"][-1].targets_copy()
    xy = [coords[q.value] for q in data]
    d = layout["code"]["distance"]
    u0 = min(x-y for x, y in xy)
    v0 = min(x+y for x, y in xy)
    order = [int((x-y-u0)/2)*d+int((x+y-v0)/2) for x, y in xy]
    checks = layout["code"]["stabilizers"]
    on = layout["code"]["onBasis"]
    detector_coords = circuit.get_detector_coordinates()
    annotations = [op for op in circuit if op.name == "DETECTOR"]
    pos = 0
    for t in range(layout["rounds"] + 1):
        for i in on if t in (0, layout["rounds"]) else range(len(checks)):
            source = layout["order"][pos]
            a, b, time = detector_coords[source]
            assert (a-b-u0+1, a+b-v0+1, time) == (2*checks[i]["row"], 2*checks[i]["col"], t)
            if t == layout["rounds"]:
                support = sorted(order[q.value] for q in annotations[source].targets_copy() if q.value >= -d*d)
                assert support == checks[i]["data"]
            pos += 1
    observable = [op for op in circuit if op.name == "OBSERVABLE_INCLUDE"][-1]
    assert sorted(order[q.value] for q in observable.targets_copy()) == layout["code"]["lines"][0]
assert total == 6_500_000
print(len(layouts), "layouts and", total, "measurement records verified with Stim", stim.__version__)
