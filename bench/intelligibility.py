import argparse
import json
import os
import re
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

MODEL = Path(__file__).resolve().parents[2] / ".kokoro-dev/model-stt/faster-whisper-small.en"


def word_edits(expected, heard):
    row = list(range(len(heard) + 1))
    for i, word in enumerate(expected, 1):
        diagonal, row[0] = row[0], i
        for j, other in enumerate(heard, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (word != other))
    return row[-1]


def join_digits_split_by_punctuation(text):
    return re.sub(r"(?<=\d) (?=\d)", "", text)


def score(normalize, expected_text, heard_text):
    expected, heard = (
        join_digits_split_by_punctuation(normalize(text)).split() for text in (expected_text, heard_text)
    )
    edits = word_edits(expected, heard)
    return {"wer": edits / len(expected), "word_edits": edits, "expected_words": len(expected)}


def transcribe(model, path):
    segments, _ = model.transcribe(
        str(path), language="en", beam_size=5, temperature=0, condition_on_previous_text=False
    )
    return " ".join(segment.text.strip() for segment in segments)


def main():
    from faster_whisper import WhisperModel
    from whisper_normalizer.english import EnglishTextNormalizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("wavs", nargs="+", type=Path)
    arguments = parser.parse_args()
    normalize = EnglishTextNormalizer()
    expected = arguments.text.read_text(encoding="utf-8")
    model = WhisperModel(str(MODEL), device="cpu", compute_type="int8", cpu_threads=4)
    for path in arguments.wavs:
        heard = transcribe(model, path)
        print(json.dumps({"file": path.name, **score(normalize, expected, heard), "heard": heard}), flush=True)


if __name__ == "__main__":
    main()
