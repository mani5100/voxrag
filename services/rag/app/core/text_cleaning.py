"""Light repair of characters a PDF font could not map to Unicode.

Some PDFs embed fonts whose punctuation glyphs have no Unicode mapping; text extraction then
yields U+FFFD (the replacement character, shown as `�`) in their place, e.g. "nine �9� hours" for
"nine (9) hours". The lost character can't be read from the file, but the surrounding text
usually makes it obvious. This module applies a few conservative, context-based rules and then
drops whatever `�` is left. It doesn't touch any other text: no case changes, no Unicode
normalization, no whitespace reflow beyond what the loaders already do.
"""

import re

RC = "�"  # replacement character

# Order matters: the specific patterns run before the general "inside a word" one.
_RULES: list[tuple[re.Pattern[str], str]] = [
    # "nine �9� hours", "�Group 2�" -> "(9)", "(Group 2)": a short token wrapped on both sides,
    # starting after whitespace / line start and ending before whitespace / punctuation / line end
    # (or another lost character: "�DC��" was "(DC):").
    (re.compile(rf"(?<!\S){RC}([^\s{RC}][^{RC}\n]{{0,20}}?){RC}(?=[\s.,;:!?){RC}]|$)", re.M), r"(\1)"),
    # "�7th)", "�No. of Days)" -> "(": an opener whose closing parenthesis did survive.
    (re.compile(rf"(?<!\S){RC}(?=[^\s{RC}][^{RC}()\n]{{0,25}}\))"), "("),
    # "1�00 PM", "10�00 AM" -> "1:00 PM": clock times only.
    (re.compile(rf"\b(\d{{1,2}}){RC}(\d{{2}})(?=\s*(?:[AaPp]\.?[Mm]\b))"), r"\1:\2"),
    # "b�  Attendance", "**b�  Procedure" -> "b)": a single-letter list marker.
    (re.compile(rf"(^|[\s*(])([a-z]){RC}(?=\s)", re.M), r"\1\2)"),
    # "Manager � HR", "0 � 8 years" -> " - ": a dash between spaces.
    (re.compile(rf"(?<=\S) {RC} (?=\S)"), " - "),
    # "Out�Patient", "G�IV", "3�6 months" -> "-": a hyphen inside a word or range.
    (re.compile(rf"(?<=\w){RC}(?=\w)"), "-"),
]

# C0 control characters other than tab, newline and carriage return: never meaningful in text.
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def repair_unmapped_glyphs(text: str) -> str:
    """Restore `( ) : -` lost as U+FFFD where the context makes them clear; drop the rest."""
    if RC not in text:
        return text
    for pattern, replacement in _RULES:
        text = pattern.sub(replacement, text)
    return text.replace(RC, "")


def remove_control_chars(text: str) -> str:
    return _CONTROL.sub("", text)
