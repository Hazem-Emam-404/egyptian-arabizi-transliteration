"""Command-line demo for Egyptian Arabizi -> Egyptian Arabic transliteration."""

import argparse
import sys

from demo_engine import init_models, transliterate


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    p = argparse.ArgumentParser(description="CLI Demo: Egyptian Arabizi -> Egyptian Arabic")
    p.add_argument("text", nargs="*", help="Arabizi sentence (leave empty for interactive loop)")
    p.add_argument("--models-dir", default=None)
    p.add_argument("--mode", choices=["ensemble", "fast"], default="ensemble")
    p.add_argument("--beam", type=int, default=8)
    args = p.parse_args()

    meta = init_models(args.models_dir)
    print(f"[READY] {meta['device']} | {meta['total_params_m']}M params | loaded in {meta['load_sec']}s\n", flush=True)

    if args.text:
        res = transliterate(" ".join(args.text), mode=args.mode, beam_size=args.beam)
        print(f"Franco : {res['input']}")
        print(f"Arabic : {res['output']}")
        print(f"Info   : {res['mode_label']} ({res['elapsed_sec']}s)")
        return

    print("Type Egyptian Arabizi and press Enter (type 'quit' to exit).\n")
    while True:
        try:
            line = input("Franco > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line.lower() in {"quit", "exit", "q"}:
            break
        res = transliterate(line, mode=args.mode, beam_size=args.beam)
        print(f"Arabic > {res['output']}  [{res['elapsed_sec']}s]\n")


if __name__ == "__main__":
    main()
