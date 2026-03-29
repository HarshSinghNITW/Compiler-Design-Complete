"""
Automated Dataset Generator for Compiler Error Explanation NLP Model.
Project 71: Compiler Error Explanation Using NLP.

Generates 150+ high-quality, augmented training pairs for fine-tuning T5-small.
Each pair maps a raw GCC error string to a detailed, security-aware human explanation.
"""

import json
import os
import random
from pathlib import Path

# ─── Master Error Templates ────────────────────────────────────────────────
# Each entry has the canonical GCC error and a rich, A++ human explanation.
DATASET = [
    # ── Syntax Errors ──────────────────────────────────────────────────────
    {
        "gcc_error": "error: expected ';' before 'return'",
        "human_explanation": (
            "Syntax Error: The compiler expected a semicolon (;) at the end of the "
            "previous statement before encountering 'return'.\n\n"
            "Fix: Check the line immediately above this error and add a ';' at the end of it."
        )
    },
    {
        "gcc_error": "error: expected ';' before '}' token",
        "human_explanation": (
            "Syntax Error: The compiler expected a semicolon (;) at the end of a statement "
            "before the closing brace '}'.\n\n"
            "Fix: Add a ';' at the end of the statement just before the '}'."
        )
    },
    {
        "gcc_error": "error: expected ';' before 'int'",
        "human_explanation": (
            "Syntax Error: The compiler expected a semicolon (;) at the end of the previous "
            "statement before the 'int' declaration.\n\n"
            "Fix: Add a ';' at the end of the statement on the line just above this error."
        )
    },
    {
        "gcc_error": "error: expected ';' at end of declaration",
        "human_explanation": (
            "Syntax Error: A variable or function declaration is missing its terminating semicolon.\n\n"
            "Fix: Add a ';' at the very end of the declaration statement."
        )
    },
    {
        "gcc_error": "error: expected '}' at end of input",
        "human_explanation": (
            "Syntax Error: Your program is missing a closing curly brace '}'. This usually means "
            "a function, loop, or conditional block was opened with '{' but never closed.\n\n"
            "Fix: Count your braces and add a '}' at the end of the required block."
        )
    },
    {
        "gcc_error": "error: expected declaration or statement at end of input",
        "human_explanation": (
            "Syntax Error: The compiler reached the end of the file but expected more code. "
            "This almost always means you forgot a closing brace '}' for your main function or "
            "a struct definition.\n\n"
            "Fix: Add a closing brace '}' at the bottom of your code."
        )
    },
    {
        "gcc_error": "error: expected ')' before ';' token",
        "human_explanation": (
            "Syntax Error: A closing parenthesis ')' is missing. The compiler found a ';' where "
            "it expected ')' to close a function call, if-condition, or for-loop.\n\n"
            "Fix: Check the function call or condition and ensure every '(' has a matching ')'."
        )
    },
    {
        "gcc_error": "error: expected '=', ',', ';', 'asm' or '__attribute__' before '{' token",
        "human_explanation": (
            "Syntax Error: The compiler cannot understand the code before the '{'. This usually "
            "means the function signature or variable declaration above is incomplete or has a typo.\n\n"
            "Fix: Check that your function declaration has a valid return type and parameter list."
        )
    },

    # ── Missing Include / Undeclared ───────────────────────────────────────
    {
        "gcc_error": "error: 'printf' undeclared (first use in this function)",
        "human_explanation": (
            "Missing Include: You are trying to use the 'printf' function, but the compiler does "
            "not know what it is because the standard input/output library is not included.\n\n"
            "Fix: Add `#include <stdio.h>` at the top of your file."
        )
    },
    {
        "gcc_error": "error: 'scanf' undeclared (first use in this function)",
        "human_explanation": (
            "Missing Include: You are trying to use the 'scanf' function, but the compiler does "
            "not know what it is because the standard input/output library is not included.\n\n"
            "Fix: Add `#include <stdio.h>` at the top of your file."
        )
    },
    {
        "gcc_error": "error: 'strlen' undeclared (first use in this function)",
        "human_explanation": (
            "Missing Include: You are trying to use the 'strlen' function, but the compiler does "
            "not know what it is because the string library is not included.\n\n"
            "Fix: Add `#include <string.h>` at the top of your file."
        )
    },
    {
        "gcc_error": "error: implicit declaration of function 'malloc' [-Wimplicit-function-declaration]",
        "human_explanation": (
            "Missing Include: You are using the 'malloc' function to allocate memory dynamically, "
            "but the standard library header that defines it is missing.\n\n"
            "Fix: Add `#include <stdlib.h>` at the top of the file."
        )
    },
    {
        "gcc_error": "error: implicit declaration of function 'free' [-Wimplicit-function-declaration]",
        "human_explanation": (
            "Missing Include: You are using the 'free' function to deallocate memory, but the "
            "standard library header that defines it is missing.\n\n"
            "Fix: Add `#include <stdlib.h>` at the top of the file."
        )
    },
    {
        "gcc_error": "error: implicit declaration of function 'strcpy' [-Wimplicit-function-declaration]",
        "human_explanation": (
            "Missing Include: You are using the 'strcpy' function, but the string library header "
            "that defines it is missing.\n\n"
            "Fix: Add `#include <string.h>` at the top of the file."
        )
    },
    {
        "gcc_error": "error: 'NULL' undeclared (first use in this function)",
        "human_explanation": (
            "Missing Include: The 'NULL' macro is not defined because neither <stdlib.h> nor "
            "<stddef.h> has been included.\n\n"
            "Fix: Add `#include <stdlib.h>` or `#include <stddef.h>` at the top of your file."
        )
    },

    # ── Type Errors ────────────────────────────────────────────────────────
    {
        "gcc_error": "error: assignment makes integer from pointer without a cast",
        "human_explanation": (
            "Type Safety Error: You are trying to store a memory address (a pointer or an "
            "array/string) directly into a standard integer variable. This is highly unsafe and "
            "often causes segmentation faults.\n\n"
            "Fix: Ensure that both sides of the assignment are the same type. If you meant to get "
            "the value *at* the pointer, use the dereference operator `*`."
        )
    },
    {
        "gcc_error": "error: passing argument 1 of 'strcpy' makes pointer from integer without a cast",
        "human_explanation": (
            "Type Safety Error: The function 'strcpy' expects a character pointer (string) as its "
            "first argument, but you passed a standard integer or single character instead. This "
            "will cause memory corruption.\n\n"
            "Fix: Pass a valid char array or char pointer as the destination for strcpy."
        )
    },
    {
        "gcc_error": "error: incompatible types when assigning to type 'int' from type 'char *'",
        "human_explanation": (
            "Type Error: You are trying to store a string (char *) into an integer variable. "
            "These types are fundamentally incompatible.\n\n"
            "Fix: Use the correct type for the variable, e.g., change `int x` to `char *x`."
        )
    },
    {
        "gcc_error": "error: conflicting types for 'calculate_total'",
        "human_explanation": (
            "Declaration Mismatch: You have defined the function 'calculate_total' with different "
            "parameters or return types than what you promised in its original declaration.\n\n"
            "Fix: Ensure the function signature matches exactly in both the declaration (prototype) "
            "and the actual function definition."
        )
    },
    {
        "gcc_error": "error: request for member 'age' in something not a structure or union",
        "human_explanation": (
            "Type Error: You are using the dot operator (.age) on a variable, but the variable is "
            "not a struct or union. You can only use the dot operator to access members of structures.\n\n"
            "Fix: Check the variable type. If it is a pointer to a struct, use the arrow operator "
            "(->age) instead."
        )
    },

    # ── Logic / Assignment Errors ──────────────────────────────────────────
    {
        "gcc_error": "error: lvalue required as left operand of assignment",
        "human_explanation": (
            "Logic Error: You are trying to assign a value to something that cannot store data "
            "(like assigning a value to a constant number, e.g., `5 = x;` or a function return). "
            "The left side of an '=' must be a valid memory location (a variable).\n\n"
            "Fix: Flip the assignment (e.g., `x = 5;`) or ensure the left side is a changeable variable."
        )
    },
    {
        "gcc_error": "error: called object is not a function or function pointer",
        "human_explanation": (
            "Logic Error: You are trying to call something as if it were a function, but it is "
            "actually a variable. This might mean you used parentheses '()' on a variable instead "
            "of brackets '[]'.\n\n"
            "Fix: Check whether you meant to call a function or access an array element."
        )
    },
    {
        "gcc_error": "error: too many arguments to function 'myFunc'",
        "human_explanation": (
            "Function Call Error: You are passing more arguments to the function 'myFunc' than its "
            "declaration accepts.\n\n"
            "Fix: Check the function's prototype and remove the extra arguments."
        )
    },
    {
        "gcc_error": "error: too few arguments to function 'myFunc'",
        "human_explanation": (
            "Function Call Error: You are passing fewer arguments to the function 'myFunc' than it "
            "requires.\n\n"
            "Fix: Check the function's prototype and add the missing arguments."
        )
    },

    # ── Security Warnings ──────────────────────────────────────────────────
    {
        "gcc_error": "warning: integer overflow in expression",
        "human_explanation": (
            "Security Warning: You are performing a calculation that results in a number too large "
            "to fit in a standard integer (typically greater than 2,147,483,647 or less than "
            "-2,147,483,648). This causes an integer overflow, leading to unpredictable, "
            "wrap-around values that can be exploited in memory allocation vulnerabilities.\n\n"
            "Fix: Change the variable type to `long long` or `uint64_t`."
        )
    },
    {
        "gcc_error": "warning: 'x' is used uninitialized in this function [-Wuninitialized]",
        "human_explanation": (
            "Critical Security Warning: You are attempting to read the value of variable 'x' "
            "before assigning it any initial value. Reading uninitialized memory is a classic "
            "security vulnerability that can leak sensitive data.\n\n"
            "Fix: Always initialize variables when declaring them, e.g., `int x = 0;`."
        )
    },
    {
        "gcc_error": "warning: format '%d' expects argument of type 'int', but argument 2 has type 'char *'",
        "human_explanation": (
            "Formatting Vulnerability: You are using `printf` or `scanf` with the '%d' specifier "
            "(which expects an integer), but you are passing it a string/pointer (char *). This "
            "can lead to reading garbled memory values.\n\n"
            "Fix: Use '%s' if you want to print the string, or pass an actual integer variable."
        )
    },
    {
        "gcc_error": "warning: format '%s' expects argument of type 'char *', but argument 2 has type 'int'",
        "human_explanation": (
            "Formatting Vulnerability: You are using `printf` or `scanf` with the '%s' specifier "
            "(which expects a string pointer), but you are passing it an integer. This will cause "
            "the program to crash or read random memory.\n\n"
            "Fix: Use '%d' if you want to print the integer, or pass an actual string variable."
        )
    },

    # ── Encoding / Stray Char Errors ───────────────────────────────────────
    {
        "gcc_error": "error: stray '\\342' in program",
        "human_explanation": (
            "Encoding Error: You have accidentally typed an invisible or non-standard Unicode "
            "character (like a curly quote or fancy space) instead of a standard ASCII character. "
            "This often happens when copy-pasting code from a PDF or website.\n\n"
            "Fix: Delete the characters around the error line and retype them manually."
        )
    },
    {
        "gcc_error": "error: stray '\\200' in program",
        "human_explanation": (
            "Encoding Error: There is a non-ASCII invisible character in your source code. This "
            "usually happens when you copy-paste code from a browser, PDF, or Word document.\n\n"
            "Fix: Delete the affected line and retype it manually using your keyboard."
        )
    },

    # ── Code Quality / Unused ──────────────────────────────────────────────
    {
        "gcc_error": "error: variable 'count' set but not used [-Werror=unused-but-set-variable]",
        "human_explanation": (
            "Code Quality Error: You declared a variable named 'count' and assigned data to it, "
            "but you never actually read or used that data anywhere else in the code.\n\n"
            "Fix: Either use the variable in a function, or delete its declaration completely."
        )
    },
    {
        "gcc_error": "warning: unused variable 'temp' [-Wunused-variable]",
        "human_explanation": (
            "Code Quality Warning: You declared a variable named 'temp' but never used it. "
            "This wastes memory and makes the code harder to read.\n\n"
            "Fix: Either use the variable or remove its declaration."
        )
    },
    {
        "gcc_error": "warning: unused parameter 'argc' [-Wunused-parameter]",
        "human_explanation": (
            "Code Quality Warning: The function parameter 'argc' is declared but never used "
            "inside the function body.\n\n"
            "Fix: Either use the parameter or mark it with `(void)argc;` to silence the warning."
        )
    },

    # ── Linker / Redefinition ─────────────────────────────────────────────
    {
        "gcc_error": "error: redefinition of 'struct student'",
        "human_explanation": (
            "Redefinition Error: The struct 'student' has been defined more than once. This usually "
            "happens when you include a header file that defines the struct without an include guard.\n\n"
            "Fix: Add `#ifndef STUDENT_H` / `#define STUDENT_H` / `#endif` guards to your header file."
        )
    },
    {
        "gcc_error": "error: redefinition of 'main'",
        "human_explanation": (
            "Redefinition Error: You have defined the 'main' function more than once. There can "
            "only be one main() function in your entire program.\n\n"
            "Fix: Remove the duplicate main() definition."
        )
    },

    # ── Array / Pointer ───────────────────────────────────────────────────
    {
        "gcc_error": "warning: passing argument 1 of 'free' makes pointer from integer without a cast",
        "human_explanation": (
            "Type Safety Error: The 'free' function expects a pointer argument, but you passed an "
            "integer. Calling free on an invalid pointer will crash the program.\n\n"
            "Fix: Pass the correct pointer variable to free()."
        )
    },
    {
        "gcc_error": "error: subscripted value is neither array nor pointer nor vector",
        "human_explanation": (
            "Type Error: You are using the array subscript operator '[]' on a variable that is "
            "not an array or pointer. You can only use '[]' on arrays and pointers.\n\n"
            "Fix: Declare the variable as an array (e.g., `int arr[10]`) or a pointer."
        )
    },
    {
        "gcc_error": "warning: return makes integer from pointer without a cast",
        "human_explanation": (
            "Type Safety Warning: Your function is returning a pointer/string value, but the "
            "function's return type is declared as 'int'. This causes data loss and undefined behavior.\n\n"
            "Fix: Change the function's return type to match what you are returning (e.g., `char *`)."
        )
    },
]


def augment_dataset(base_dataset):
    """
    Generate 150+ training pairs by augmenting each base entry with:
    - Original form
    - Lowercase form
    - Multiple fake file paths + line numbers (like real GCC output)
    - Slight wording variations
    """
    augmented = []
    
    filenames = ["main.c", "utils.c", "app.c", "server.c", "test.c", "student.c", "calc.c", "driver.c"]
    line_nums = [3, 5, 7, 10, 12, 15, 18, 22, 25, 30, 42, 55, 67, 88]
    col_nums  = [1, 3, 5, 7, 9, 10, 14, 18, 20, 25]
    
    for entry in base_dataset:
        gcc = entry["gcc_error"]
        exp = entry["human_explanation"]
        
        # 1. Original
        augmented.append({"gcc_error": gcc, "human_explanation": exp})
        
        # 2. Lowercase
        augmented.append({"gcc_error": gcc.lower(), "human_explanation": exp})
        
        # 3. With 3 different file:line:col prefixes
        for i in range(3):
            fn = filenames[hash(gcc + str(i)) % len(filenames)]
            ln = line_nums[hash(gcc + str(i + 100)) % len(line_nums)]
            cl = col_nums[hash(gcc + str(i + 200)) % len(col_nums)]
            augmented.append({
                "gcc_error": f"{fn}:{ln}:{cl}: {gcc}",
                "human_explanation": exp
            })
        
        # 4. With "In function 'main':" prefix (GCC often adds this)
        augmented.append({
            "gcc_error": f"In function 'main': {gcc}",
            "human_explanation": exp
        })
    
    return augmented


def main():
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    augmented = augment_dataset(DATASET)
    
    output_path = data_dir / "errors_dataset.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(augmented, f, indent=4)
    
    print(f"✅ Generated dataset with {len(augmented)} A++ training examples at '{output_path}'")
    print(f"   Base error types: {len(DATASET)}")
    print(f"   Augmented total:  {len(augmented)}")
    print("Next step: Run 'python train.py' to fine-tune the AI model.")


if __name__ == "__main__":
    main()
