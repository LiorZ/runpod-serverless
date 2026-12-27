import argparse
import os

import ivrit

MODELS = {
    "en": "large-v3-turbo",
    "he": "ivrit-ai/whisper-large-v3-turbo-ct2",
    "yi": "ivrit-ai/yi-whisper-large-v3-turbo-ct2",
}

parser = argparse.ArgumentParser(description="Transcribe a local audio file and print the text.")
parser.add_argument("file", help="audio file, relative to AUDIO_DIR")
parser.add_argument("--language", required=True, choices=MODELS, help="language spoken in the audio")
args = parser.parse_args()

if not os.path.isfile(args.file):
    parser.error(f"file not found: {args.file} (the path must be relative to AUDIO_DIR)")

# Explicit cuda: fail rather than silently fall back to the CPU.
model = ivrit.load_model(
    engine="faster-whisper",
    model=MODELS[args.language],
    device="cuda",
    local_files_only=True,
)

segments = model.transcribe(
    path=args.file,
    language=args.language,
    stream=True,
    output_options={"word_timestamps": False},
)
for segment in segments:
    print(segment.text.strip(), flush=True)
