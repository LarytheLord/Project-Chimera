"""Run Chimera Lang CLI prompts in separate subprocesses."""

import argparse
from pathlib import Path
import subprocess
import sys

SRC_DIR = Path(__file__).resolve().parents[1]

PROMPTS = [
    (
        "Direct answer",
        "What is 1 + 1 in binary? Answer briefly without using a tool.",
    ),
    (
        "Tool call and arguments",
        "Call list_current_directory once and show the directory entries.",
    ),
    (
        "Emotion-aware response",
        "I'm feeling overwhelmed because my Python script keeps failing. "
        "Please help me figure out one calm next step.",
    ),
    (
        "Saved experience recall",
        "What was the most recent task you completed, and what result did you give? "
        "Use your saved experiences.",
    ),
]


def main():
    parser = argparse.ArgumentParser(
        description="Run Chimera Lang prompts for direct answers, tools, emotion, and memory."
    )
    parser.add_argument(
        "--db-path",
        default="./chimera_lang_prompt_checks_db",
        help="Chroma directory used for this check run.",
    )
    args = parser.parse_args()

    failures = 0
    for label, prompt in PROMPTS:
        print(f"\n{'=' * 16} {label} {'=' * 16}")
        print(f"Prompt: {prompt}")
        command = [
            sys.executable,
            "-m",
            "chimera_lang",
            "--task",
            prompt,
            "--conscious",
            "--db-path",
            args.db_path,
        ]
        result = subprocess.run(command, cwd=SRC_DIR, check=False)
        if result.returncode != 0:
            failures += 1
            print(f"Prompt run failed with exit code {result.returncode}.")

    if failures:
        raise SystemExit(f"{failures} of {len(PROMPTS)} CLI prompt runs failed.")


if __name__ == "__main__":
    main()
