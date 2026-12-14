"""Minimal command-line adapter; select engine from the JSON recipe."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Render dialogue using a reusable voice profile.")
    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument("--profile", required=True)
    args = parser.parse_args()
    try:
        recipe = json.loads(Path(args.profile).read_text(encoding="utf-8"))
        if not isinstance(recipe, dict):
            raise ValueError("Profile must be a JSON object")
        engine = recipe.get("engine", "dsp")
        if engine == "world":
            from world_voice import WorldProfile, process_world_wav
            result = process_world_wav(args.source, args.destination, WorldProfile(**recipe))
        elif engine == "dsp":
            from audio_core import VoiceProfile, process_wav
            recipe.pop("engine", None)
            result = process_wav(args.source, args.destination, VoiceProfile(**recipe))
        else:
            raise ValueError(f"Unknown engine: {engine}")
    except (OSError, ValueError, TypeError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Audio Assistant: {exc}\n")
    print(result)


if __name__ == "__main__":
    main()
