"""Explain GCC errors using rule-based lookup and trained ML models.
Project 71: Integrate with compiler diagnostics -> human-readable output.
Week 8: Lookup and pattern-based explanations. Transformer part added.
"""

from __future__ import annotations
import json
import os
import re
from pathlib import Path


def load_rule_fallback(data_path: str = "data/errors_dataset.json") -> dict[str, str]:
    """Load (gcc_error_substring -> human_explanation) from JSON dataset."""
    path = Path(__file__).resolve().parent / data_path
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    mapping = {}
    for r in rows:
        raw = r["gcc_error"].strip().lower()
        key = raw.replace("error: ", "").strip()
        mapping[key] = r["human_explanation"]
    return mapping


def normalize_gcc_message(raw_line: str) -> str:
    """Extract the 'error: message' part for lookup."""
    m = re.search(r"error:\s*(.+)", raw_line, re.IGNORECASE)
    if m:
        return m.group(1).strip().lower()
    m = re.search(r"warning:\s*(.+)", raw_line, re.IGNORECASE)
    if m:
        return m.group(1).strip().lower()
    return raw_line.strip().lower()


def _normalize_quotes_for_lookup(msg: str) -> str:
    """
    Normalize some quoted identifiers to improve rule-map matching.
    We keep this conservative to avoid incorrect matches (e.g. 'printf' is special).
    """
    def repl(m: re.Match) -> str:
        inner = m.group(1)
        if inner.lower() == "printf":
            return f"'{inner}'"
        return "'<id>'"

    return re.sub(r"'([^']+)'", repl, msg)


def _pattern_explain(msg: str) -> str | None:
    """
    Lightweight pattern-based explanations.
    This is intentionally small/simple (good for viva) and covers common GCC wordings.
    """
    m = re.search(r"variable\s+'([^']+)'\s+set but not used", msg)
    if m:
        name = m.group(1)
        return (
            f"The variable '{name}' is declared and assigned a value, but never used afterward. "
            f"Either use the variable in your code or remove it if it's not needed."
        )

    m = re.search(r"'([^']+)'\s+undeclared\s+\(first use in this function\)", msg)
    if m:
        name = m.group(1)
        if name.lower() == "printf":
            return "printf is used but the compiler doesn't see its declaration. Add #include <stdio.h> at the top of the file."
        return (
            f"You used '{name}' before declaring it. Declare it first, e.g. int {name}; "
            "before using it."
        )

    if "makes integer from pointer without a cast" in msg:
        return (
            "You are assigning a pointer or string value to an integer variable. "
            "This is a type mismatch. Use a variable of the correct type, or assign an actual integer value."
        )

    if "assignment to" in msg and "from" in msg and "makes integer from pointer without a cast" in msg:
        return (
            "The assignment uses incompatible types. Here, a string or pointer value is being stored in an integer variable. "
            "Change the variable type or assign a proper integer."
        )

    m = re.search(r"stray\s+'([^']+)'\s+in program", msg)
    if m:
        ch = m.group(1)
        return (
            f"You typed an invalid character {repr(ch)}. Remove it or replace it with a valid C operator/symbol "
            "(like +, -, *, /, =, ;)."
        )

    if "expected '}' at end of input" in msg:
        return "The program is missing a closing brace '}'. Add '}' to match the opening '{'."
    if "expected declaration or statement at end of input" in msg:
        return "The program is missing a closing brace '}'. Add '}' at the end to match the opening '{' in a function or block."


    if "expected ')'" in msg:
        return "A closing parenthesis ')' is missing. Every '(' must have a matching ')' in conditions and function calls."

    if "expected ';' at end of declaration" in msg:
        return "Variable declarations must end with a semicolon. Add ';' after the variable name."
    if re.search(r"expected\s+';'\s+before\s+.+\s+token", msg):
        return "A semicolon ';' is missing before this part. Add ';' at the end of the previous statement."
    if "expected ';' before numeric constant" in msg:
        return "A semicolon ';' is missing (or an invalid symbol is in the expression). Check the previous statement and ensure operators are valid."

    if msg.startswith("expected ") and " before " in msg and ("'asm'" in msg or "'__attribute__'" in msg):
        return (
            "This usually happens when a declaration line is incomplete. Most commonly you forgot a ';' after a variable declaration, "
            "or you wrote a statement where the compiler expected a declaration."
        )

    return None


def rule_based_explain(raw_line: str, rule_map: dict[str, str]) -> str:
    """Match GCC line to a rule and return human explanation, or generic message."""
    key = normalize_gcc_message(raw_line)
    if not key:
        return "The compiler reported an error. Check the line and fix the syntax."

    pat = _pattern_explain(key)
    if pat:
        return pat

    norm_key = _normalize_quotes_for_lookup(key)
    for rule_key, explanation in rule_map.items():
        norm_rule = _normalize_quotes_for_lookup(rule_key)
        if norm_rule in norm_key or norm_key in norm_rule:
            return explanation
    return (
        "The compiler reported: \"" + key + "\". "
        "Fix the syntax or type as indicated (e.g. add semicolons, fix brackets, declare variables)."
    )


class Explainer:
    """Hybrid Explainer: Tries to use the trained NLP model, falls back to rules if it fails."""

    def __init__(self, data_path: str = "data/errors_dataset.json", model_dir: str = "model_compiler_explain"):
        self.rule_map = load_rule_fallback(data_path)
        self.model = None
        self.tokenizer = None
        
        try:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            self.device = "cpu"

        model_path = Path(__file__).resolve().parent / model_dir
        if model_path.exists():
            try:
                from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
                self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
                self.model = AutoModelForSeq2SeqLM.from_pretrained(str(model_path)).to(self.device)
                print(f"[+] Successfully loaded NLP Transformer from {model_dir}")
            except Exception as e:
                print(f"[-] Failed to load Transformer model: {e}. Falling back to rules.")
        else:
            print(f"[*] AI Model not found at '{model_dir}'. Falling back to rule-based pattern matching.")
            print(f"[*] Pro tip: Run 'python generate_dataset.py' and 'python train.py' to get the A++ AI!")

    def _ai_output_is_good(self, ai_text: str, original_error: str) -> bool:
        """Check if the AI output looks reasonable (confidence gate)."""
        if not ai_text or len(ai_text.strip()) < 30:
            return False
        # Check for at least one meaningful keyword
        quality_keywords = [
            "error", "fix", "add", "remove", "check", "change", "use",
            "missing", "variable", "function", "type", "semicolon",
            "include", "brace", "pointer", "memory", "declaration",
            "syntax", "warning", "security", "vulnerability",
        ]
        lower = ai_text.lower()
        if not any(kw in lower for kw in quality_keywords):
            return False
        return True

    def explain(self, gcc_error_line: str) -> str:
        """Explain a GCC error using AI NLP with confidence gate, fallback to rule-based."""
        if self.model and self.tokenizer:
            try:
                prompt = "explain gcc error: " + gcc_error_line.strip()
                inputs = self.tokenizer(prompt, return_tensors="pt", max_length=128, truncation=True).to(self.device)
                outputs = self.model.generate(**inputs, max_new_tokens=256)
                ai_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

                if self._ai_output_is_good(ai_text, gcc_error_line):
                    return ai_text
                else:
                    # AI output was low quality — silently fall back to rules
                    return rule_based_explain(gcc_error_line, self.rule_map)
            except Exception:
                return rule_based_explain(gcc_error_line, self.rule_map)
        else:
            return rule_based_explain(gcc_error_line, self.rule_map)


def main():
    import sys
    explainer = Explainer()
    if len(sys.argv) > 1:
        line = " ".join(sys.argv[1:])
    else:
        line = "error: expected ';' before '}' token"
    print(explainer.explain(line))


if __name__ == "__main__":
    main()
