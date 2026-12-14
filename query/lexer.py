"""Lexer for the query language.

Design choice: a hand-written, single-pass scanner that walks the input one
character at a time and emits a flat list of tokens. Keywords are matched
case-insensitively after an identifier is read, so FIND, find and Find are
all the same keyword.

Alternative: a regex-based tokenizer (one big alternation) or a lexer
generator such as PLY. Those are shorter to write, but error messages are
worse and the behaviour is harder to explain line by line. The grammar is
small, so a hand-written scanner costs little code and gives exact error
positions.
"""
from __future__ import annotations

from dataclasses import dataclass

KEYWORDS = {
    "EXPLAIN", "ANALYZE", "FIND", "GET", "WHERE", "AND", "SIMILAR", "TO", "LIMIT",
    "USING", "BETWEEN", "CONTAINS", "TRUE", "FALSE", "ID",
}

# Two-character operators must be tried before one-character ones.
TWO_CHAR_OPS = {"!=", "<>", "<=", ">="}
ONE_CHAR_OPS = {"=", "<", ">"}
PUNCT = {",": "COMMA", "[": "LBRACKET", "]": "RBRACKET", ";": "SEMI",
         "(": "LPAREN", ")": "RPAREN"}


class QuerySyntaxError(Exception):
    """Raised by the lexer and parser. pos is a 0-based character offset."""

    def __init__(self, message: str, pos: int | None = None, text: str | None = None):
        self.pos = pos
        self.text = text
        super().__init__(message)

    def pretty(self) -> str:
        if self.pos is None or self.text is None:
            return f"syntax error: {self}"
        caret = " " * self.pos + "^"
        return f"syntax error: {self}\n  {self.text}\n  {caret}"


@dataclass(frozen=True)
class Token:
    kind: str      # KEYWORD, IDENT, STRING, NUMBER, OP, COMMA, LBRACKET, ..., EOF
    value: object  # keyword name (upper case), identifier text, str, int/float, or op text
    pos: int

    def __repr__(self) -> str:
        return f"{self.kind}({self.value!r}@{self.pos})"


def tokenize(text: str) -> list[Token]:
    tokens: list[Token] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "-" and i + 1 < n and text[i + 1] == "-":      # -- comment to end of line
            while i < n and text[i] != "\n":
                i += 1
            continue
        start = i
        if ch.isalpha() or ch == "_":
            while i < n and (text[i].isalnum() or text[i] in "_."):
                i += 1
            word = text[start:i]
            up = word.upper()
            if up in KEYWORDS:
                tokens.append(Token("KEYWORD", up, start))
            else:
                tokens.append(Token("IDENT", word, start))
            continue
        if ch.isdigit() or (ch in "+-." and i + 1 < n and (text[i + 1].isdigit() or text[i + 1] == ".")):
            i += 1
            while i < n and (text[i].isdigit() or text[i] in ".eE" or
                             (text[i] in "+-" and text[i - 1] in "eE")):
                i += 1
            raw = text[start:i]
            try:
                value: object = int(raw)
            except ValueError:
                try:
                    value = float(raw)
                except ValueError:
                    raise QuerySyntaxError(f"bad number {raw!r}", start, text) from None
            tokens.append(Token("NUMBER", value, start))
            continue
        if ch in "'\"":
            quote = ch
            i += 1
            buf = []
            while True:
                if i >= n:
                    raise QuerySyntaxError("unterminated string", start, text)
                c = text[i]
                if c == "\\" and i + 1 < n:          # \' or \\ escapes
                    buf.append(text[i + 1])
                    i += 2
                    continue
                if c == quote:
                    if i + 1 < n and text[i + 1] == quote:   # SQL style '' escape
                        buf.append(quote)
                        i += 2
                        continue
                    i += 1
                    break
                buf.append(c)
                i += 1
            tokens.append(Token("STRING", "".join(buf), start))
            continue
        two = text[i:i + 2]
        if two in TWO_CHAR_OPS:
            tokens.append(Token("OP", "!=" if two == "<>" else two, start))
            i += 2
            continue
        if ch in ONE_CHAR_OPS:
            tokens.append(Token("OP", ch, start))
            i += 1
            continue
        if ch in PUNCT:
            tokens.append(Token(PUNCT[ch], ch, start))
            i += 1
            continue
        raise QuerySyntaxError(f"unexpected character {ch!r}", start, text)
    tokens.append(Token("EOF", None, n))
    return tokens
