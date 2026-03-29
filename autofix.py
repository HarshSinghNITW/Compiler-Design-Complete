"""
Auto-Fix Suggestion Engine for GCC Compiler Errors.
Project 71: Compiler Error Explanation Using NLP.

Reads the original C source code and generates concrete before/after
code diffs for common compiler errors like missing semicolons, missing
#include headers, missing braces, and uninitialized variables.
"""

from __future__ import annotations
import re
from pathlib import Path


class AutoFixer:
    """Generates auto-fix suggestions with before/after code diffs."""

    def suggest_fix(self, error: dict, source_lines: list[str]) -> dict | None:
        """
        Given a parsed GCC error dict and the source code lines,
        return a fix suggestion dict with:
          - description: what the fix does
          - line: which line to fix (1-indexed)
          - before: original code snippet
          - after: fixed code snippet
          - diff_type: 'modify' | 'insert'
        Returns None if no fix can be suggested.
        """
        message = (error.get("message") or error.get("raw", "")).lower()
        raw     = (error.get("raw") or "").lower()
        err_line = error.get("line")  # 1-indexed

        # Try each fixer in priority order
        fixers = [
            self._fix_missing_semicolon,
            self._fix_missing_include,
            self._fix_missing_brace,
            self._fix_uninitialized_variable,
            self._fix_format_specifier,
        ]

        for fixer in fixers:
            result = fixer(message, raw, err_line, source_lines)
            if result:
                return result

        return None

    # ─── Individual Fixers ────────────────────────────────────────────────

    def _fix_missing_semicolon(self, message, raw, err_line, source_lines):
        """Fix: expected ';' before ..."""
        if "expected ';'" not in message and "expected ';'" not in raw:
            return None

        if err_line is None or err_line < 1 or err_line > len(source_lines):
            return None

        # The error is ON this line, but the semicolon is missing from the line ABOVE
        fix_line = err_line - 1 if err_line > 1 else err_line
        original = source_lines[fix_line - 1]  # 0-indexed

        # Don't add semicolon if the line already ends with one, or is a preprocessor directive
        stripped = original.rstrip()
        if stripped.endswith(';') or stripped.endswith('{') or stripped.endswith('}') or stripped.startswith('#'):
            # Try the error line itself
            fix_line = err_line
            original = source_lines[fix_line - 1]
            stripped = original.rstrip()
            if stripped.endswith(';') or stripped.endswith('{') or stripped.endswith('}') or stripped.startswith('#'):
                return None

        fixed = stripped + ";\n"

        return {
            "description": f"Add missing semicolon at end of line {fix_line}",
            "line": fix_line,
            "before": original.rstrip('\n'),
            "after": fixed.rstrip('\n'),
            "diff_type": "modify",
        }

    def _fix_missing_include(self, message, raw, err_line, source_lines):
        """Fix: undeclared printf/scanf/malloc/strlen/strcpy etc."""
        include_map = {
            "printf": "#include <stdio.h>",
            "scanf": "#include <stdio.h>",
            "fprintf": "#include <stdio.h>",
            "sprintf": "#include <stdio.h>",
            "malloc": "#include <stdlib.h>",
            "calloc": "#include <stdlib.h>",
            "realloc": "#include <stdlib.h>",
            "free": "#include <stdlib.h>",
            "exit": "#include <stdlib.h>",
            "null": "#include <stdlib.h>",
            "strlen": "#include <string.h>",
            "strcpy": "#include <string.h>",
            "strcmp": "#include <string.h>",
            "strcat": "#include <string.h>",
            "memcpy": "#include <string.h>",
            "memset": "#include <string.h>",
            "sqrt": "#include <math.h>",
            "pow": "#include <math.h>",
            "abs": "#include <math.h>",
        }

        needed_include = None
        for func_name, header in include_map.items():
            if func_name in message or func_name in raw:
                # Check if this include already exists
                source_text = "\n".join(source_lines).lower()
                if header.lower() not in source_text:
                    needed_include = header
                    break

        if not needed_include:
            return None

        # Find the best insertion point (after existing #include lines, or line 1)
        insert_after = 0
        for i, line in enumerate(source_lines):
            if line.strip().startswith("#include"):
                insert_after = i + 1

        return {
            "description": f"Add missing header: {needed_include}",
            "line": insert_after + 1,  # 1-indexed
            "before": "(no line)",
            "after": needed_include,
            "diff_type": "insert",
        }

    def _fix_missing_brace(self, message, raw, err_line, source_lines):
        """Fix: expected '}' at end of input / expected declaration at end of input."""
        if "expected '}' at end of input" not in message and \
           "expected declaration or statement at end of input" not in message:
            return None

        # The fix is to add a '}' at the end of the file
        last_line = len(source_lines)
        return {
            "description": "Add missing closing brace '}' at end of file",
            "line": last_line + 1,
            "before": "(end of file)",
            "after": "}",
            "diff_type": "insert",
        }

    def _fix_uninitialized_variable(self, message, raw, err_line, source_lines):
        """Fix: 'x' is used uninitialized."""
        m = re.search(r"'(\w+)'\s+is used uninitialized", message) or \
            re.search(r"'(\w+)'\s+is used uninitialized", raw)
        if not m:
            return None

        var_name = m.group(1)

        # Search backwards from the error line to find the declaration
        if err_line is None:
            return None

        for i in range(err_line - 1, max(err_line - 15, -1), -1):
            if i < 0 or i >= len(source_lines):
                continue
            line = source_lines[i].strip()
            # Match common C declarations: int x; float y; char z; etc.
            decl_pattern = re.compile(
                rf'\b(int|float|double|char|long|short|unsigned)\s+(\*?\s*{re.escape(var_name)})\s*;'
            )
            dm = decl_pattern.search(line)
            if dm:
                original = source_lines[i].rstrip('\n')
                fixed = original.replace(f"{var_name};", f"{var_name} = 0;")
                return {
                    "description": f"Initialize variable '{var_name}' to 0",
                    "line": i + 1,  # 1-indexed
                    "before": original,
                    "after": fixed,
                    "diff_type": "modify",
                }

        return {
            "description": f"Initialize variable '{var_name}' when declaring it (e.g., int {var_name} = 0;)",
            "line": err_line,
            "before": source_lines[err_line - 1].rstrip('\n') if err_line <= len(source_lines) else "",
            "after": f"    int {var_name} = 0;  /* initialized */",
            "diff_type": "modify",
        }

    def _fix_format_specifier(self, message, raw, err_line, source_lines):
        """Fix: format '%d' expects 'int' but got 'char *' etc."""
        if "format " not in message or "expects" not in message:
            return None

        if err_line is None or err_line < 1 or err_line > len(source_lines):
            return None

        original = source_lines[err_line - 1].rstrip('\n')

        # Detect %d used with string -> suggest %s
        if "%d" in message and "char *" in message:
            fixed = original.replace("%d", "%s")
            return {
                "description": "Change format specifier from %d to %s for string argument",
                "line": err_line,
                "before": original,
                "after": fixed,
                "diff_type": "modify",
            }
        # Detect %s used with int -> suggest %d
        elif "%s" in message and "int" in message:
            fixed = original.replace("%s", "%d")
            return {
                "description": "Change format specifier from %s to %d for integer argument",
                "line": err_line,
                "before": original,
                "after": fixed,
                "diff_type": "modify",
            }

        return None


def get_fixes_for_file(source_path: str, errors: list[dict]) -> list[dict]:
    """
    Given a C source file path and a list of parsed GCC errors,
    return a list of suggested fixes with before/after diffs.
    """
    path = Path(source_path)
    if not path.exists():
        return []

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        source_lines = f.readlines()

    fixer = AutoFixer()
    fixes = []
    for error in errors:
        fix = fixer.suggest_fix(error, source_lines)
        if fix:
            fixes.append(fix)

    return fixes


if __name__ == "__main__":
    import sys
    from gcc_runner import parse_gcc_errors, run_gcc

    if len(sys.argv) < 2:
        print("Usage: python autofix.py <file.c>")
        sys.exit(1)

    source = sys.argv[1]
    _, stderr, _ = run_gcc(source)
    errors = parse_gcc_errors(stderr, source)

    fixes = get_fixes_for_file(source, errors)
    if not fixes:
        print("No auto-fixes available.")
    else:
        for i, fix in enumerate(fixes, 1):
            print(f"\n--- Fix #{i}: {fix['description']} (line {fix['line']}) ---")
            if fix["diff_type"] == "modify":
                print(f"  BEFORE: {fix['before']}")
                print(f"  AFTER:  {fix['after']}")
            else:
                print(f"  INSERT: {fix['after']}")
