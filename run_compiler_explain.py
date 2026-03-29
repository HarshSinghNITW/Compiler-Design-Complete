"""
Integration script: run GCC on a C file, parse the diagnostics,
and print human-readable explanations for each error.
"""

from __future__ import annotations

import sys

from explain import Explainer
from gcc_runner import parse_gcc_errors, run_gcc


def should_show_diagnostic(error: dict) -> bool:
    if error.get("kind") == "error":
        return True

    if error.get("kind") == "warning":
        message = (error.get("message") or "").lower()
        if "makes integer from pointer without a cast" in message:
            return True

    return False


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python run_compiler_explain.py <file.c>")
        sys.exit(1)

    source_file = sys.argv[1]

    stdout, stderr, returncode = run_gcc(source_file)
    errors = parse_gcc_errors(stderr, source_file)

    if not errors:
        if returncode == 0:
            print("No compiler errors found.")
        else:
            print("GCC did not report any parseable errors.")
            if stderr.strip():
                print(stderr.strip())
        return

    explainer = Explainer()

    print("--- GCC reported the following. Human-readable explanations:\n")

    shown = 0
    for error in errors:
        if not should_show_diagnostic(error):
            continue

        file_name = error.get("file") or source_file
        line = error.get("line")
        col = error.get("col")

        if line is not None and col is not None:
            print(f"{file_name}:{line}:{col}:")
        elif line is not None:
            print(f"{file_name}:{line}:")
        else:
            print(f"{file_name}:")

        print(f"  GCC: {error['raw']}")
        print(f"  Explanation: {explainer.explain(error['raw'])}")
        print()
        shown += 1

    if shown == 0:
        print("No compiler errors found.")


if __name__ == "__main__":
    main()
