"""Render a repeatable, non-destructive listening-test bundle."""
import argparse
import json
import shutil
from pathlib import Path

from world_voice import WorldProfile, process_world_wav


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    profiles = Path(__file__).resolve().parents[1] / "profiles"
    if not args.source.is_file() or args.source.suffix.lower() != ".wav":
        parser.error("Provide an existing WAV recording")
    args.destination.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.source, args.destination / "00-original.wav")
    for index, name in enumerate(("world-neutral", "world-female-warm",
                                  "world-female-clear", "world-storyteller",
                                  "world-stable-neutral", "world-stable-female-warm",
                                  "world-stable-female-clear"), 1):
        recipe = profiles / (name + ".json")
        profile = WorldProfile(**json.loads(recipe.read_text(encoding="utf-8")))
        process_world_wav(args.source, args.destination / f"{index:02d}-{name}.wav", profile)
        shutil.copyfile(recipe, args.destination / recipe.name)


if __name__ == "__main__":
    main()
