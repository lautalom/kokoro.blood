import struct
from pathlib import Path

PCM = 1
IEEE_FLOAT = 3


def describe(path):
    data = Path(path).read_bytes()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"{path}: not a WAV file")
    position, layout = 12, None
    while position + 8 <= len(data):
        name, size = struct.unpack_from("<4sI", data, position)
        body = position + 8
        if name == b"fmt ":
            encoding, channels, rate, _, _, bits = struct.unpack_from("<HHIIHH", data, body)
            layout = {"encoding": encoding, "channels": channels, "rate": rate, "bits": bits}
        elif name == b"data":
            if layout is None:
                raise ValueError(f"{path}: data chunk before fmt chunk")
            if (layout["encoding"], layout["bits"]) not in {(PCM, 16), (IEEE_FLOAT, 32)}:
                raise ValueError(f"{path}: unsupported sample format {layout}")
            if body + size > len(data):
                raise ValueError(f"{path}: header claims {size} data bytes, file holds {len(data) - body}")
            frames = size // (layout["channels"] * layout["bits"] // 8)
            return layout | {"frames": frames, "payload": data[body : body + size]}
        position = body + size + size % 2
    raise ValueError(f"{path}: no data chunk")
