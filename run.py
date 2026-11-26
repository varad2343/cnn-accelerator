"""Train, quantise, export, simulate the Verilog accelerator and check it against the integer model."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from model import load, train, forward, forward_int, quantise, accuracy

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"


def hex_file(name, values, bits):
    mask = (1 << bits) - 1
    (BUILD / name).write_text("".join(f"{int(v) & mask:x}\n" for v in np.ravel(values)))


def experiments():
    """Accuracy over five training seeds and several word lengths."""
    results = {"seeds": [], "bits": {b: [] for b in (3, 4, 5, 6, 8)}}
    for seed in range(5):
        x, y, tx, ty = load(seed)
        p = train(x, y, seed=seed)
        results["seeds"].append(accuracy(forward(p, tx)[0], ty))
        for b in results["bits"]:
            results["bits"][b].append(accuracy(forward_int(quantise(p, x, b), tx), ty))
    return results


def simulate():
    x, y, tx, ty = load(0)
    p = train(x, y, seed=0)
    q = quantise(p, x)
    BUILD.mkdir(exist_ok=True)
    hex_file("wc.hex", q["wc"], 8)
    hex_file("bc.hex", q["bc"], 32)
    hex_file("wd.hex", q["wd"], 8)
    hex_file("bd.hex", q["bd"], 32)
    scores = forward_int(q, tx)
    assert np.abs(scores).max() < 2 ** 31
    hex_file("pixels.hex", tx, 5)
    hex_file("scores.hex", scores, 32)
    hex_file("labels.hex", ty, 4)
    (BUILD / "params.vh").write_text(f"localparam SHIFT = {q['shift']};\n")
    (BUILD / "count.vh").write_text(f"localparam COUNT = {len(ty)};\n")
    subprocess.run(["iverilog", "-g2001", "-I", BUILD, "-o", BUILD / "sim.vvp", ROOT / "rtl" / "cnn.v",
                    ROOT / "tb" / "tb_cnn.v"], check=True)
    out = subprocess.run(["vvp", "sim.vvp"], cwd=BUILD, check=True, capture_output=True, text=True).stdout
    print(out)
    summary = {"test_images": len(ty), "float_accuracy": accuracy(forward(p, tx)[0], ty),
               "int8_accuracy": accuracy(scores, ty),
               "parameters": int(sum(v.size for v in p.values()))}
    line = next(l for l in out.splitlines() if l.startswith("images")).split()
    summary |= {"rtl_correct": int(line[3]), "cycles_per_image": int(line[5])}
    print(summary)
    if "ALL TESTS PASSED" not in out or summary["rtl_correct"] != round(summary["int8_accuracy"] * len(ty)):
        sys.exit("FAILED")
    return summary


if __name__ == "__main__":
    summary = simulate()
    if "--experiments" in sys.argv:
        (ROOT / "results").mkdir(exist_ok=True)
        data = {"rtl": summary} | experiments()
        (ROOT / "results" / "results.json").write_text(json.dumps(data, indent=1))
        print("float", np.mean(data["seeds"]), np.std(data["seeds"]))
        for b, v in data["bits"].items():
            print(b, "bits", np.mean(v), np.std(v))
