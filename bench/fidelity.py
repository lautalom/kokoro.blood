import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "tools")]

import compare_audio
import reference

STOCK_RAND, STOCK_RANDN_LIKE = torch.rand, torch.randn_like


def use_noise(shared):
    torch.rand = reference.contract_rand if shared else STOCK_RAND
    torch.randn_like = reference.contract_randn_like if shared else STOCK_RANDN_LIKE


def speak(model, rows, voice, shared_noise):
    use_noise(shared_noise)
    return [model.forward_with_tokens(torch.tensor([ids]), voice[row])[0].numpy().astype(np.float64) for row, *ids in rows]


def summarize(label, references, candidates):
    pairs = [(a, b) for a, b in zip(references, candidates) if len(a) == len(b)]
    correlations = [compare_audio.correlation(a, b) for a, b in pairs]
    distances = [compare_audio.log_mel_distance_db(a, b) for a, b in pairs]
    print(
        f"{label:34s} compared {len(pairs)}/{len(references)}  "
        f"correlation median {np.median(correlations):.4f} min {min(correlations):.4f}  "
        f"log-mel dB median {np.median(distances):.2f} max {max(distances):.2f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine_dev_binary")
    parser.add_argument("--rows", type=Path, default=reference.DEV / "ref" / "batch60.txt")
    arguments = parser.parse_args()
    rows = [[int(n) for n in line.split()] for line in arguments.rows.read_text().splitlines()]
    voice = torch.from_numpy(np.load(reference.MODEL / "voices-v1.0.bin")["af_heart"])
    exact = reference.load(False)
    torch.manual_seed(0)
    same_noise = speak(exact, rows, voice, True)
    stock_a = speak(exact, rows, voice, False)
    stock_b = speak(exact, rows, voice, False)
    with tempfile.TemporaryDirectory() as folder:
        weights = str(reference.DEV / "weights.bin")
        command = [arguments.engine_dev_binary, weights, "af_heart", str(arguments.rows), f"{folder}/o", "1", "1"]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        ours = [np.fromfile(f"{folder}/o.{i}.f32", dtype="<f4").astype(np.float64) for i in range(len(rows))]
    summarize("ours vs PyTorch, same noise", same_noise, ours)
    summarize("PyTorch vs PyTorch, stock noise", stock_a, stock_b)
    summarize("ours vs PyTorch, stock noise", stock_a, ours)


if __name__ == "__main__":
    with torch.no_grad():
        main()
