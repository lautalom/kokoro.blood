import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import remove_weight_norm

from kokoro.model import KModel

DEV = Path(__file__).resolve().parents[2] / ".kokoro-dev"
MODEL = DEV / "model"
SENTENCE = "ðə kwˈɪk bɹˈWn fˈɑks ʤˈʌmps ˌOvəɹ ðə lˈAzi dˈɔɡ, ænd ðˈɛn ɪt ɹˈʌnz əwˈA."
CLAUSES = [
    "ɪt wʌz ɐ bɹˈIt kˈOld dˈA ɪn ˈAᵊpɹəl, ænd ðə klˈɑks wɜɹ stɹˈIkɪŋ θˌɜɹtˈin",
    "wˈɪnstən smˈɪθ, hɪz ʧˈɪn nˈʌzᵊld ˌɪntu hɪz bɹˈɛst ɪn ɐn ˈɛfəɹt tu əskˈAp ðə vˈIl wˈɪnd",
    "slˈɪpt kwˈɪkli θɹu ðə ɡlˈæs dˈɔɹz ʌv vˈɪktəɹi mˈænʃənz",
    "ðO nˌɑt kwˈɪkli ənˈʌf tu pɹəvˈɛnt ɐ swˈɜɹl ʌv ɡɹˈɪɾi dˈʌst fɹʌm ˈɛntəɹɪŋ əlˈɔŋ wɪð hˌɪm",
    "ðə hˈɔlwˌA smˈɛlt ʌv bˈYld kˈæbɪʤ ænd ˈOld ɹˈæɡ mˈæts",
    "æt wˈʌn ˈɛnd ʌv ɪt ɐ kˈʌləɹd pˈOstəɹ hæd bɪn tˈækt tu ðə wˈɔl",
    "ɪt dəpˈɪktᵊd sˈɪmpli ɐn ənˈɔɹməs fˈAs",
]
FIXTURES = {
    "tiny": "hˈI.",
    "short": "həlˈO wˈɜɹld, ðɪs ɪz kəkˈɔɹO.",
    "sentence": SENTENCE,
    "long": "; ".join(CLAUSES) + ".",
}
BATCH_SIZE = 60
SPEEDS = [0.25, 0.7, 1.5, 4.0]
MASK = np.uint64(0xFFFFFFFF)


def bits(stream, index):
    z = (index.astype(np.uint64) + np.uint64(0x9E3779B9 * (stream + 1) & 0xFFFFFFFF)) & MASK
    z ^= z >> np.uint64(16)
    z = (z * np.uint64(0x21F0AAAD)) & MASK
    z ^= z >> np.uint64(15)
    z = (z * np.uint64(0x735A2D97)) & MASK
    return z ^ (z >> np.uint64(15))


def uniform(stream, index):
    return ((bits(stream, index) >> np.uint64(8)).astype(np.float64) + 0.5) / 2.0**24


def normal(stream, index):
    radius = np.sqrt(-2 * np.log(uniform(stream, 2 * index)))
    return radius * np.cos(2 * np.pi * uniform(stream, 2 * index + 1))


def contract_rand(*shape, device=None):
    assert shape == (1, 9)
    return torch.from_numpy(uniform(0, np.arange(9)).astype(np.float32))[None]


def contract_randn_like(x):
    if x.shape[-1] == 1:
        return torch.zeros_like(x)
    assert x.shape[0] == 1 and x.shape[2] == 9
    values = normal(1, np.arange(x.shape[1] * 9)).reshape(x.shape)
    return torch.from_numpy(values).to(x.dtype)


def sum_what_the_exporter_sums(model):
    pairs = [
        (getattr(m, f"bias_ih_l0{side}"), getattr(m, f"bias_hh_l0{side}"))
        for m in model.modules()
        if isinstance(m, torch.nn.LSTM)
        for side in ("", "_reverse")
    ]
    embeddings = model.bert.embeddings
    pairs.append((embeddings.position_embeddings.weight, embeddings.token_type_embeddings.weight[:1]))
    for kept, folded in pairs:
        kept.data += folded.data
        folded.data.zero_()


def load(fp16):
    model = KModel(repo_id="hexgrad/Kokoro-82M", config=str(MODEL / "config.json"), model=str(MODEL / "kokoro-v1_0.pth")).eval()
    for module in model.modules():
        if hasattr(module, "weight_g"):
            remove_weight_norm(module)
    if fp16:
        sum_what_the_exporter_sums(model)
        for p in model.parameters():
            p.data = p.data.half().float()
    return model


def probes(model):
    gen = model.decoder.generator
    yield "bert", model.bert_encoder
    yield "dur_enc", model.predictor.text_encoder
    yield "dur_lstm", model.predictor.lstm
    yield "dur_logits", model.predictor.duration_proj
    yield "text", model.text_encoder
    yield "pros_lstm", model.predictor.shared
    yield "f0", model.predictor.F0_proj
    yield "energy", model.predictor.N_proj
    yield "dec0", model.decoder.encode
    for i, block in enumerate(model.decoder.decode):
        yield f"dec{i + 1}", block
    yield "source", gen.m_source
    for i in range(2):
        yield f"noise{i}", gen.noise_res[i]
        yield f"up{i}", gen.ups[i]
    for i, block in enumerate(gen.resblocks):
        yield f"res{i}", block
    yield "post", gen.conv_post


def run(model, ids, style, speed=1):
    seen = {}

    def keep(name):
        def hook(_, __, out):
            out = out[0] if isinstance(out, tuple) else out
            seen[name] = out.detach().squeeze(0).numpy().copy()
        return hook

    hooks = [m.register_forward_hook(keep(n)) for n, m in probes(model)]
    audio, durations = model.forward_with_tokens(torch.tensor([ids]), style, speed)
    for h in hooks:
        h.remove()
    return audio.numpy(), durations.reshape(-1).numpy(), seen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=DEV / "ref")
    p.add_argument("--voice", default="af_heart")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True)
    torch.rand, torch.randn_like = contract_rand, contract_randn_like
    voice = torch.from_numpy(np.load(MODEL / "voices-v1.0.bin")[args.voice])
    exact, rounded = load(False), load(True)
    lines = []
    for name, phonemes in FIXTURES.items():
        ids = [0, *(exact.vocab[c] for c in phonemes if c in exact.vocab), 0]
        row = len(phonemes) - 1
        audio, durations, seen = run(exact, ids, voice[row])
        half_audio, half_durations, _ = run(rounded, ids, voice[row].half().float())
        lines.append(" ".join(map(str, [row, *ids])))
        (args.out / f"{name}.txt").write_text(lines[-1] + "\n")
        np.savez(args.out / f"{name}.npz", audio=audio, durations=durations, fp16_audio=half_audio, fp16_durations=half_durations, **seen)
        for speed in SPEEDS:
            changed, changed_durations, _ = run(rounded, ids, voice[row].half().float(), speed)
            np.savez(args.out / f"{name}@{speed}.npz", audio=changed, durations=changed_durations)
        flips = int((durations != half_durations).sum())
        print(f"{name}: {len(ids)} tokens, {durations.sum()} frames, {len(audio)} samples, durations changed by fp16 weights: {flips}")
    (args.out / "mixed.txt").write_text("\n".join(lines) + "\n")
    spoken = [*CLAUSES, SENTENCE]
    batch = [spoken[i % len(spoken)][i // len(spoken):] + "." for i in range(BATCH_SIZE)]
    rows = [[len(p) - 1, 0, *(exact.vocab[c] for c in p if c in exact.vocab), 0] for p in batch]
    (args.out / "batch60.txt").write_text("".join(" ".join(map(str, r)) + "\n" for r in rows))


if __name__ == "__main__":
    main()
