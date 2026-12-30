import argparse
import importlib.util
import struct
import zlib
from pathlib import Path

import numpy as np
import torch

DEV = Path(__file__).resolve().parents[2] / ".kokoro-dev"
TOOLS = Path(__file__).resolve().parent
MAGIC = b"KOKOROB1"
VERSION = 1
HEADER_BYTES = 64
ENTRY_BYTES = 128
DATA_ALIGN = 64
PAGE_BYTES = 16384
DTYPES = {np.dtype("<f2"): 0, np.dtype("<f4"): 1, np.dtype("u1"): 2, np.dtype("<u4"): 3}
HIDDEN = 512
CHANNEL_BLOCK = 32


def f16(t):
    a = t.detach().cpu().numpy().astype(np.float64).astype("<f2")
    assert np.isfinite(a).all(), "a weight does not fit in fp16"
    return np.ascontiguousarray(a)


def load_state(path):
    raw = torch.load(path, map_location="cpu", weights_only=True)
    sd = {}
    for module, tensors in raw.items():
        for key, value in tensors.items():
            sd[f"{module}.{key.removeprefix('module.')}"] = value
    for g_name in [k for k in sd if k.endswith("weight_g")]:
        stem = g_name.removesuffix("_g")
        v = sd.pop(stem + "_v")
        g = sd.pop(g_name)
        sd[stem] = torch._weight_norm(v, g, 0)
    return sd


def block_padded(t, *axes):
    pads = [0, 0] * t.ndim
    for axis in axes:
        pads[2 * (t.ndim - 1 - axis) + 1] = -t.shape[axis] % CHANNEL_BLOCK
    return torch.nn.functional.pad(t, pads)


def taps_first(conv_weight):
    return block_padded(conv_weight.permute(2, 1, 0), 1, 2)


def strided_as_taps(conv_weight, stride):
    out_ch, in_ch, k = conv_weight.shape
    taps = -(-k // stride)
    padded = torch.zeros(out_ch, in_ch, taps * stride)
    padded[:, :, :k] = conv_weight
    return padded.permute(2, 1, 0).reshape(taps, stride * in_ch, out_ch)


def transposed_as_taps(weight, stride):
    in_ch, out_ch, k = weight.shape
    assert k == 2 * stride
    by_phase = weight.permute(2, 0, 1).reshape(2, stride, in_ch, out_ch)
    return by_phase.permute(0, 2, 1, 3).reshape(2, in_ch, stride * out_ch).flip(0)


class Styles:
    def __init__(self):
        self.weights = []
        self.biases = []

    def add(self, weight, bias):
        self.weights.append(block_padded(weight, 0))
        self.biases.append(block_padded(bias, 0))

    def add_scale_and_shift(self, weight, bias):
        for w, b in zip(weight.chunk(2), bias.chunk(2)):
            self.add(w, b)

    def entries(self, name):
        yield f"{name}.w", f16(torch.cat(self.weights, 0).T[None])
        yield f"{name}.b", f16(torch.cat(self.biases, 0))


def model_entries(sd):
    prosody, timbre = Styles(), Styles()

    def dense(name, src):
        yield f"{name}.w", f16(taps_first(sd[src + ".weight"][:, :, None]))
        yield f"{name}.b", f16(block_padded(sd[src + ".bias"], 0))

    def conv(name, src, bias=True):
        yield f"{name}.w", f16(taps_first(sd[src + ".weight"]))
        if bias:
            yield f"{name}.b", f16(block_padded(sd[src + ".bias"], 0))

    def lstm(name, src, styled):
        both = lambda key: torch.cat([sd[f"{src}.{key}_l0"], sd[f"{src}.{key}_l0_reverse"]], 0)
        weight = both("weight_ih")
        bias = both("bias_ih") + both("bias_hh")
        yield f"{name}.in.w", f16(weight[:, :HIDDEN].T[None])
        if styled:
            prosody.add(weight[:, HIDDEN:], bias)
        else:
            yield f"{name}.in.b", f16(bias)
        rec = torch.stack([sd[f"{src}.weight_hh_l0"], sd[f"{src}.weight_hh_l0_reverse"]])
        yield f"{name}.rec", f16(rec.reshape(2, 4, 256, 256).permute(0, 2, 3, 1))

    def style(styles, src):
        styles.add_scale_and_shift(sd[src + ".weight"], sd[src + ".bias"])

    def adain_block(name, src, styles):
        style(styles, f"{src}.norm1.fc")
        style(styles, f"{src}.norm2.fc")
        yield from conv(f"{name}.conv1", f"{src}.conv1")
        yield from conv(f"{name}.conv2", f"{src}.conv2")
        if f"{src}.conv1x1.weight" in sd:
            yield from conv(f"{name}.skip", f"{src}.conv1x1", bias=False)
        if f"{src}.pool.weight" in sd:
            yield f"{name}.pool.w", f16(block_padded(sd[f"{src}.pool.weight"][:, 0, :], 0))
            yield f"{name}.pool.b", f16(block_padded(sd[f"{src}.pool.bias"], 0))

    def snake_block(name, src):
        for i in range(3):
            for half in (1, 2):
                style(timbre, f"{src}.adain{half}.{i}.fc")
                yield from conv(f"{name}.{i}.conv{half}", f"{src}.convs{half}.{i}")
                yield f"{name}.{i}.alpha{half}", f16(sd[f"{src}.alpha{half}.{i}"].reshape(-1))

    emb = "bert.embeddings"
    yield "bert.word", f16(sd[f"{emb}.word_embeddings.weight"])
    position = sd[f"{emb}.position_embeddings.weight"] + sd[f"{emb}.token_type_embeddings.weight"][0]
    yield "bert.position", f16(position)
    yield "bert.embnorm.g", f16(sd[f"{emb}.LayerNorm.weight"])
    yield "bert.embnorm.b", f16(sd[f"{emb}.LayerNorm.bias"])
    yield from dense("bert.map", "bert.encoder.embedding_hidden_mapping_in")
    layer = "bert.encoder.albert_layer_groups.0.albert_layers.0"
    qkv = [sd[f"{layer}.attention.{n}.weight"] for n in ("query", "key", "value")]
    yield "bert.qkv.w", f16(torch.cat(qkv, 0).T[None])
    yield "bert.qkv.b", f16(torch.cat([sd[f"{layer}.attention.{n}.bias"] for n in ("query", "key", "value")]))
    yield from dense("bert.attn_out", f"{layer}.attention.dense")
    yield "bert.attn_norm.g", f16(sd[f"{layer}.attention.LayerNorm.weight"])
    yield "bert.attn_norm.b", f16(sd[f"{layer}.attention.LayerNorm.bias"])
    yield from dense("bert.ffn", f"{layer}.ffn")
    yield from dense("bert.ffn_out", f"{layer}.ffn_output")
    yield "bert.ffn_norm.g", f16(sd[f"{layer}.full_layer_layer_norm.weight"])
    yield "bert.ffn_norm.b", f16(sd[f"{layer}.full_layer_layer_norm.bias"])
    yield from dense("bert_out", "bert_encoder")

    for i in range(3):
        yield from lstm(f"dur.lstm{i}", f"predictor.text_encoder.lstms.{2 * i}", True)
        style(prosody, f"predictor.text_encoder.lstms.{2 * i + 1}.fc")
    yield from lstm("dur.lstm3", "predictor.lstm", True)
    yield from dense("dur.proj", "predictor.duration_proj.linear_layer")
    yield from lstm("pros.lstm", "predictor.shared", True)
    for curve in ("F0", "N"):
        for i in range(3):
            yield from adain_block(f"{curve}.{i}", f"predictor.{curve}.{i}", prosody)
        yield from conv(f"{curve}.proj", f"predictor.{curve}_proj")
        yield f"{curve}.down.w", f16(sd[f"decoder.{curve}_conv.weight"].reshape(-1))
        yield f"{curve}.down.b", f16(sd[f"decoder.{curve}_conv.bias"])

    yield "text.embed", f16(sd["text_encoder.embedding.weight"])
    for i in range(3):
        yield from conv(f"text.conv{i}", f"text_encoder.cnn.{i}.0")
        yield f"text.norm{i}.g", f16(sd[f"text_encoder.cnn.{i}.1.gamma"])
        yield f"text.norm{i}.b", f16(sd[f"text_encoder.cnn.{i}.1.beta"])
    yield from lstm("text.lstm", "text_encoder.lstm", False)

    yield from conv("dec.asr", "decoder.asr_res.0")
    yield from adain_block("dec.0", "decoder.encode", timbre)
    for i in range(4):
        yield from adain_block(f"dec.{i + 1}", f"decoder.decode.{i}", timbre)
    gen = "decoder.generator"
    yield "gen.source.w", f16(sd[f"{gen}.m_source.l_linear.weight"].reshape(-1))
    yield "gen.source.b", f16(sd[f"{gen}.m_source.l_linear.bias"])
    for i, (stride, noise_stride) in enumerate([(10, 6), (6, 1)]):
        yield f"gen.noise{i}.w", f16(strided_as_taps(sd[f"{gen}.noise_convs.{i}.weight"], noise_stride))
        yield f"gen.noise{i}.b", f16(sd[f"{gen}.noise_convs.{i}.bias"])
        yield from snake_block(f"gen.noise_res{i}", f"{gen}.noise_res.{i}")
        yield f"gen.up{i}.w", f16(transposed_as_taps(sd[f"{gen}.ups.{i}.weight"], stride))
        yield f"gen.up{i}.b", f16(sd[f"{gen}.ups.{i}.bias"].repeat(stride))
        for j in range(3):
            yield from snake_block(f"gen.res{3 * i + j}", f"{gen}.resblocks.{3 * i + j}")
    yield from conv("gen.post", f"{gen}.conv_post")
    yield from prosody.entries("style.prosody")
    yield from timbre.entries("style.timbre")


def voice_entries(voices_path, heart_path, names):
    voices = np.load(voices_path)
    heart = torch.load(heart_path, weights_only=True).numpy()
    assert np.array_equal(voices["af_heart"], heart), "af_heart differs between voices-v1.0.bin and af_heart.pt"
    print("af_heart in voices-v1.0.bin equals af_heart.pt")
    for name in names or sorted(n for n in voices.files if n[:2] in ("af", "am")):
        yield f"voice.{name}", f16(torch.from_numpy(voices[name][:, 0, :]))


def lexicon_entry():
    path = TOOLS / "lexicon.py"
    if not path.exists():
        print("tools/lexicon.py is missing: g2p.lexicon is NOT in this file")
        return
    spec = importlib.util.spec_from_file_location("lexicon", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield "g2p.lexicon", np.frombuffer(module.build_lexicon(), dtype="u1")


def write_container(path, entries):
    up = lambda n, a: (n + a - 1) // a * a
    index_bytes = len(entries) * ENTRY_BYTES
    offset = up(HEADER_BYTES + index_bytes, DATA_ALIGN)
    index, blobs = [], []
    for name, array in entries:
        encoded = name.encode()
        assert len(encoded) < 64 and array.ndim <= 4, name
        data = array.tobytes()
        dims = list(array.shape) + [1] * (4 - array.ndim)
        row = struct.pack("<64s6I2QI", encoded, DTYPES[array.dtype], array.ndim, *dims, offset, len(data), zlib.crc32(data))
        index.append(row.ljust(ENTRY_BYTES, b"\0"))
        blobs.append((offset, data))
        offset = up(offset + len(data), DATA_ALIGN)
    file_bytes = up(offset, PAGE_BYTES)
    index = b"".join(index)
    header = struct.pack("<8sIIQQQI", MAGIC, VERSION, len(entries), HEADER_BYTES, index_bytes, file_bytes, zlib.crc32(index))
    partial = path.with_suffix(".partial")
    with open(partial, "wb") as f:
        f.write(header.ljust(HEADER_BYTES, b"\0") + index)
        for at, data in blobs:
            f.seek(at)
            f.write(data)
        f.truncate(file_bytes)
    partial.replace(path)
    return file_bytes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=DEV / "weights.bin")
    p.add_argument("--voices", nargs="*")
    args = p.parse_args()
    model = DEV / "model"
    entries = [
        *model_entries(load_state(model / "kokoro-v1_0.pth")),
        *voice_entries(model / "voices-v1.0.bin", model / "voices/af_heart.pt", args.voices),
        *lexicon_entry(),
    ]
    assert len({n for n, _ in entries}) == len(entries)
    size = write_container(args.out, entries)
    print(f"wrote {args.out}: {len(entries)} entries, {size} bytes")


if __name__ == "__main__":
    main()
