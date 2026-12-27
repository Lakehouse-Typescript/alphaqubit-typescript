"""Independent CPU reference using PyTorch convolutions and automatic differentiation."""
import json
import math
import subprocess
from pathlib import Path

import torch
from torch.nn import functional as F

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)


def check(case):
    cfg = case["config"]
    d, c, h, k = (cfg[key] for key in ("distance", "width", "heads", "keySize"))
    side, n = d + 1, d * d - 1
    weight = {key: torch.tensor(item["values"], dtype=torch.float64).reshape(item["shape"]).requires_grad_()
              for key, item in case["weights"].items()}

    def affine(x, name):
        return x @ weight[name + ".weight"] + weight.get(name + ".bias", 0)

    def norm(x, name):
        return F.layer_norm(x, [x.shape[-1]], weight[name + ".scale"][0], weight[name + ".bias"][0])

    def gelu(x):
        return F.gelu(x, approximate="tanh")

    def block(x, name, gated=False):
        a = affine(norm(x, name + ".norm"), name + ".in")
        if gated:
            left, right = a.chunk(2, dim=-1)
            a = gelu(left) * right
        else:
            a = gelu(a)
        return x + affine(a, name + ".out")

    # Explicit 3x3 patch in the order used for the input arrays.
    sites = torch.tensor([[0, 2], [1, 0], [1, 1], [1, 2], [2, 1], [2, 2], [2, 3], [3, 1]])
    rows, cols = sites.T
    on = (rows + cols) % 2 == int(case["basis"] == "X")

    def scatter(x, name):
        grid = weight[name + ".padding"].expand(side, side, c).clone()
        grid[rows, cols] = x
        return grid

    def conv(x, name, size=3, dilation=1):
        filters = weight[name + ".weight"].reshape(size, size, c, -1).permute(3, 2, 0, 1)
        return F.conv2d(x.permute(2, 0, 1), filters, weight[name + ".bias"][0],
                        padding=dilation if size == 3 else 0, dilation=dilation).permute(1, 2, 0)

    a = rows * side + cols
    dr, dc = (sites[:, None] - sites[None, :]).permute(2, 0, 1)
    indices = [a[:, None], a[None, :], (dr + d) * (2*d + 1) + dc + d,
               dr.abs() + dc.abs(), (on[:, None] == on[None, :]).long()]
    pairs = sum(weight[f"pairs.table{i}"][ids] for i, ids in enumerate(indices))
    for i in range(cfg["biasLayers"]):
        pairs = block(pairs, f"pairs.block{i}")

    def step(state, previous, measurement, last):
        features = torch.tensor([measurement.get(key, [0] * len(measurement["events"]))
                                 for key in ("measurements", "events", "leakage", "leakageEvents")],
                                dtype=torch.float64).T
        if last:
            z = weight["embed.missing"].expand(n, c).clone()
            z[on] = affine(features, "embed.final")
            events = torch.zeros(n)
            events[on] = features[:, 1]
        else:
            z = affine(features, "embed.bulk")
            events = features[:, 1]
        z = block(block(z + weight["embed.position"], "embed.block0"), "embed.block1")
        state = (state + z) / math.sqrt(2)
        products = [torch.outer(x, y) for x in (events, previous) for y in (events, previous)]
        diagonals = [torch.diag(torch.diagonal(products[i])) for i in (0, 1, 3)]
        indicators = torch.stack(products + diagonals, dim=-1)
        for i in range(cfg["layers"]):
            name = f"layer{i}"
            x = norm(state, name + ".norm")
            att = name + ".attention"
            q, key, v = [affine(x, att + suffix).reshape(n, h, -1).transpose(0, 1)
                         for suffix in (".q", ".k", ".v")]
            bias = affine(pairs, att + ".spatial") + affine(indicators, att + ".temporal")
            scores = (q @ key.transpose(1, 2) + bias.permute(2, 0, 1)) / math.sqrt(k)
            heads = (scores.softmax(-1) @ v).transpose(0, 1).reshape(n, c)
            state = block(state + affine(heads, att + ".out"), name + ".dense", True)
            grid = scatter(state, name)
            for j, dilation in enumerate(cfg["dilations"]):
                layer = name + f".conv{j}"
                delta = gelu(conv(norm(grid, layer + ".norm"), layer, dilation=dilation))
                if delta.shape[-1] != c:
                    delta = affine(delta, layer + ".project")
                grid = grid + delta
            state = grid[rows, cols]
        return state, events

    losses = []
    for sample, expected in zip(case["batch"], case["logits"]):
        state, previous = torch.zeros(n, c), torch.zeros(n)
        rounds = sample["shot"]["rounds"]
        auxiliary = []
        for j, measurement in enumerate(rounds):
            state, previous = step(state, previous, measurement, False)
            if j+1 < len(rounds):
                target = torch.tensor(rounds[j+1]["measurements"], dtype=torch.float64)
                auxiliary.append(F.binary_cross_entropy_with_logits(affine(state, "next")[:, 0], target))
        state, _ = step(state, previous, sample["shot"]["final"], True)
        data = conv(scatter(state, "readout"), "readout.conv", size=2)
        x = affine(data, "readout.project").mean(dim=1 if case["basis"] == "Z" else 0)
        x = x + weight["readout.cycle"][len(rounds)-1]
        for i in range(cfg["readoutLayers"]):
            x = block(x, f"readout.block{i}")
        logits = affine(x, "readout.out")[:, 0]
        torch.testing.assert_close(logits, torch.tensor(expected), atol=1e-10, rtol=1e-10)
        labels = torch.tensor(sample.get("labels", [sample["label"]]), dtype=torch.float64)
        losses.append(F.binary_cross_entropy_with_logits(logits[:len(labels)], labels)
                      + 0.02 * torch.stack(auxiliary).mean())
    loss = torch.stack(losses).mean()
    torch.testing.assert_close(loss, torch.tensor(case["loss"]), atol=1e-10, rtol=1e-10)
    loss.backward()
    worst = 0
    for key, w in weight.items():
        expected = torch.tensor(case["weights"][key]["gradient"], dtype=torch.float64).reshape_as(w)
        torch.testing.assert_close(w.grad, expected, atol=1e-10, rtol=1e-10, msg=key)
        worst = max(worst, (w.grad-expected).abs().max().item())
    print(case["basis"], sum(t.numel() for t in weight.values()), "gradients, largest absolute difference", worst)


if __name__ == "__main__":
    fixtures = json.loads(subprocess.check_output(["node", Path(__file__).with_name("gradients.mjs")]))
    for fixture in fixtures:
        check(fixture)
