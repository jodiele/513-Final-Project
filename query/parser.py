"""Recursive descent parser for the query language (see query/GRAMMAR.md).

Design choice: one method per grammar rule (statement, find, predicate,
target, ...), each consuming tokens from the lexer and returning AST nodes.
The grammar is LL(1): one token of lookahead always decides which rule
applies, so there is no backtracking.

Clauses after FIND (WHERE, SIMILAR TO, LIMIT, USING) may appear in any
order but each at most once. This is friendlier in the REPL and costs one
loop instead of a fixed sequence.

Alternative: a parser generator (Lark, PLY) driven by a grammar file. It is
less hand code, but the spec asks us to build the engine pieces ourselves,
and a generated parser is harder to step through when defending it. For a
grammar this small, recursive descent is the standard choice.
"""
from __future__ import annotations

import os
from typing import Any

from .ast import HINTS, FindQuery, GetQuery, Predicate, Query, SimilarTo
from .lexer import QuerySyntaxError, Token, tokenize

_TYPE_WORDS = {
    "IMAGE": "image", "IMAGES": "image",
    "AUDIO": "audio", "AUDIOS": "audio", "CLIP": "audio", "CLIPS": "audio",
    "OBJECT": "object", "OBJECTS": "object",
    "SEGMENT": "segment", "SEGMENTS": "segment",
}

# A SIMILAR TO string is treated as a file path when it names an existing
# file or ends in a media extension; otherwise it is free text.
_MEDIA_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".wav", ".mp3", ".flac", ".ogg")


class Parser:
    def __init__(self, text: str):
        self.text = text
        self.tokens = tokenize(text)
        self.i = 0

    # ---- token helpers --------------------------------------------------
    @property
    def tok(self) -> Token:
        return self.tokens[self.i]

    def advance(self) -> Token:
        t = self.tokens[self.i]
        self.i += 1
        return t

    def at_keyword(self, *words: str) -> bool:
        return self.tok.kind == "KEYWORD" and self.tok.value in words

    def expect_keyword(self, word: str) -> Token:
        if not self.at_keyword(word):
            self.error(f"expected {word}")
        return self.advance()

    def expect(self, kind: str, what: str | None = None) -> Token:
        if self.tok.kind != kind:
            self.error(f"expected {what or kind}")
        return self.advance()

    def error(self, msg: str) -> None:
        t = self.tok
        found = "end of input" if t.kind == "EOF" else repr(t.value)
        raise QuerySyntaxError(f"{msg}, found {found}", t.pos, self.text)

    # ---- grammar rules --------------------------------------------------
    def parse(self) -> Query:
        """statement := [EXPLAIN [ANALYZE]] (find | get) [';'] EOF"""
        explain = analyze = False
        if self.at_keyword("EXPLAIN"):
            self.advance()
            explain = True
            if self.at_keyword("ANALYZE"):
                self.advance()
                analyze = True
        if self.at_keyword("FIND"):
            q: Query = self.parse_find(explain, analyze)
        elif self.at_keyword("GET"):
            q = self.parse_get(explain, analyze)
        else:
            self.error("expected FIND or GET")
        if self.tok.kind == "SEMI":
            self.advance()
        if self.tok.kind != "EOF":
            self.error("unexpected trailing input")
        return q

    def parse_get(self, explain: bool, analyze: bool) -> GetQuery:
        """get := GET [ID] integer [USING hints]"""
        self.expect_keyword("GET")
        if self.at_keyword("ID"):
            self.advance()
        t = self.expect("NUMBER", "an object id")
        if not isinstance(t.value, int) or t.value < 0:
            raise QuerySyntaxError("object id must be a non-negative integer", t.pos, self.text)
        hints: tuple[str, ...] = ()
        if self.at_keyword("USING"):
            hints = self.parse_hints()
        return GetQuery(object_id=t.value, hints=hints, explain=explain and not analyze,
                        analyze=analyze)

    def parse_find(self, explain: bool, analyze: bool) -> FindQuery:
        """find := FIND type {where | similar | limit | using}"""
        self.expect_keyword("FIND")
        t = self.tok
        word = str(t.value).upper() if t.kind in ("IDENT", "KEYWORD") else None
        if word not in _TYPE_WORDS:
            self.error("expected IMAGE, AUDIO, OBJECT or SEGMENT")
        self.advance()
        media_type = _TYPE_WORDS[word]

        preds: tuple[Predicate, ...] = ()
        similar = None
        limit = None
        hints: tuple[str, ...] = ()
        seen: set[str] = set()
        while self.tok.kind == "KEYWORD" and self.tok.value in ("WHERE", "SIMILAR", "LIMIT", "USING"):
            clause = self.tok.value
            if clause in seen:
                self.error(f"duplicate {clause} clause")
            seen.add(clause)
            if clause == "WHERE":
                self.advance()
                preds = self.parse_condition()
            elif clause == "SIMILAR":
                self.advance()
                self.expect_keyword("TO")
                similar = self.parse_target()
            elif clause == "LIMIT":
                self.advance()
                lt = self.expect("NUMBER", "a LIMIT count")
                if not isinstance(lt.value, int) or lt.value <= 0:
                    raise QuerySyntaxError("LIMIT must be a positive integer", lt.pos, self.text)
                limit = lt.value
            else:
                hints = self.parse_hints()
        return FindQuery(media_type=media_type, predicates=preds, similar=similar, limit=limit,
                         hints=hints, explain=explain and not analyze, analyze=analyze)

    def parse_condition(self) -> tuple[Predicate, ...]:
        """condition := predicate {AND predicate}"""
        preds = [self.parse_predicate()]
        while self.at_keyword("AND"):
            self.advance()
            preds.append(self.parse_predicate())
        return tuple(preds)

    def parse_predicate(self) -> Predicate:
        """predicate := attr op literal | attr BETWEEN literal AND literal
                      | attr CONTAINS string | '(' predicate ')'"""
        if self.tok.kind == "LPAREN":
            self.advance()
            p = self.parse_predicate()
            self.expect("RPAREN", "')'")
            return p
        t = self.tok
        if t.kind == "IDENT":
            attr = str(t.value)
        elif t.kind == "KEYWORD" and t.value == "ID":     # allow WHERE id = 5
            attr = "object_id"
        else:
            self.error("expected an attribute name")
        self.advance()
        attr = _normalise_attr(attr)

        if self.at_keyword("BETWEEN"):
            self.advance()
            lo = self.parse_literal()
            self.expect_keyword("AND")
            hi = self.parse_literal()
            return Predicate(attr, "BETWEEN", lo, hi)
        if self.at_keyword("CONTAINS"):
            self.advance()
            s = self.expect("STRING", "a quoted string after CONTAINS")
            return Predicate(attr, "CONTAINS", s.value)
        if self.tok.kind == "OP":
            op = str(self.advance().value)
            return Predicate(attr, op, self.parse_literal())
        self.error("expected a comparison operator, BETWEEN or CONTAINS")
        raise AssertionError  # unreachable

    def parse_literal(self) -> Any:
        """literal := string | number | TRUE | FALSE"""
        t = self.tok
        if t.kind in ("STRING", "NUMBER"):
            self.advance()
            return t.value
        if self.at_keyword("TRUE", "FALSE"):
            self.advance()
            return t.value == "TRUE"
        if t.kind == "IDENT":            # bare word, e.g. category = dog
            self.advance()
            return t.value
        self.error("expected a value")

    def parse_target(self) -> SimilarTo:
        """target := string | '[' number {',' number} ']' | ID integer"""
        t = self.tok
        if t.kind == "STRING":
            self.advance()
            s = str(t.value)
            kind = "path" if (os.path.isfile(s) or s.lower().endswith(_MEDIA_EXTS)) else "text"
            return SimilarTo(kind, s)
        if t.kind == "LBRACKET":
            self.advance()
            nums = [self._number()]
            while self.tok.kind == "COMMA":
                self.advance()
                nums.append(self._number())
            self.expect("RBRACKET", "']'")
            return SimilarTo("vector", tuple(float(x) for x in nums))
        if self.at_keyword("ID"):
            self.advance()
            n = self.expect("NUMBER", "an object id")
            return SimilarTo("id", int(n.value))
        self.error("expected a quoted path or text, a [vector], or ID <n>")
        raise AssertionError

    def _number(self) -> float:
        return self.expect("NUMBER", "a number").value  # type: ignore[return-value]

    def parse_hints(self) -> tuple[str, ...]:
        """using := USING hint {',' hint}"""
        self.expect_keyword("USING")
        hints = [self._hint()]
        while self.tok.kind == "COMMA":
            self.advance()
            hints.append(self._hint())
        return tuple(hints)

    def _hint(self) -> str:
        t = self.tok
        word = str(t.value).upper() if t.kind in ("IDENT", "KEYWORD") else ""
        if word not in HINTS:
            self.error("expected a hint (" + ", ".join(HINTS) + ")")
        self.advance()
        return word


def _normalise_attr(attr: str) -> str:
    """metadata.category and category mean the same attribute; id means object_id."""
    low = attr.lower()
    if low.startswith("metadata."):
        low = low[len("metadata."):]
    if low == "id":
        return "object_id"
    if low == "type":
        return "media_type"
    return low


def parse(text: str) -> Query:
    return Parser(text).parse()
