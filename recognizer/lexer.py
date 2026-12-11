"""Лексический анализ варианта 26 методом конечного автомата."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import Enum, IntEnum
from pathlib import Path
from string import ascii_letters
import sys


class Table(IntEnum):
    WORDS = 1
    DELIMITERS = 2
    NUMBERS = 3
    IDENTIFIERS = 4


class TokenKind(Enum):
    WORD = "word"
    DELIMITER = "delimiter"
    INTEGER = "integer"
    REAL = "real"
    IDENTIFIER = "identifier"


@dataclass(frozen=True)
class Token:
    kind: TokenKind
    text: str
    line: int
    column: int
    table: Table
    index: int

    @property
    def code(self) -> tuple[int, int]:
        """Вернуть пару (номер таблицы, номер записи)."""
        return int(self.table), self.index


@dataclass(frozen=True)
class ScanResult:
    tokens: tuple[Token, ...]
    numbers: tuple[str, ...]
    identifiers: tuple[str, ...]

    def tables(self) -> dict[Table, tuple[str, ...]]:
        """Вернуть таблицы, записи в каждой пронумерованы с единицы."""
        return {
            Table.WORDS: WORDS,
            Table.DELIMITERS: DELIMITERS,
            Table.NUMBERS: self.numbers,
            Table.IDENTIFIERS: self.identifiers,
        }


class LexicalError(ValueError):
    """Ошибка сканирования с координатами начала лексемы."""

    def __init__(self, message: str, line: int, column: int) -> None:
        self.line = line
        self.column = column
        super().__init__(f"Строка {line}, столбец {column}: {message}")


WORDS = (
    "begin",
    "end",
    "if",
    "else",
    "for",
    "to",
    "step",
    "next",
    "while",
    "readln",
    "writeln",
    "true",
    "false",
    "NE",
    "EQ",
    "LT",
    "LE",
    "GT",
    "GE",
    "plus",
    "min",
    "or",
    "mult",
    "div",
    "and",
)
DELIMITERS = ("{", "}", "%", "!", "$", ",", ";", ":", ":=", "(", ")", "~")

_WORD_INDEX = {word: index for index, word in enumerate(WORDS, 1)}
_DELIMITER_INDEX = {sign: index for index, sign in enumerate(DELIMITERS, 1)}
_LETTERS = frozenset(ascii_letters)
_DIGITS = "0123456789"
_HEX = _DIGITS + "abcdef"
_NAME_CHARACTERS = _LETTERS | frozenset(_DIGITS)
_NUMBER_CHARACTERS = _NAME_CHARACTERS | {"."}

# На каждой дуге перечислены входные символы и следующее состояние.
# Регистр буквенных суффиксов и E для чисел приводится к нижнему.
_HEX_TRANSITIONS = ((_HEX, "HEX_BODY"), ("h", "INT_END"))

_NUMBER_EDGES = {
    "START": (
        ("01", "BIN_DIGITS"),
        ("234567", "OCT_DIGITS"),
        ("89", "DEC_DIGITS"),
        (".", "DOT"),
    ),
    "BIN_DIGITS": (
        ("01", "BIN_DIGITS"),
        ("234567", "OCT_DIGITS"),
        ("89", "DEC_DIGITS"),
        ("bd", "INT_OR_HEX"),
        ("acf", "HEX_BODY"),
        ("ho", "INT_END"),
        ("e", "EXP_OR_HEX"),
        (".", "DOT"),
    ),
    "OCT_DIGITS": (
        ("01234567", "OCT_DIGITS"),
        ("89", "DEC_DIGITS"),
        ("d", "INT_OR_HEX"),
        ("abcf", "HEX_BODY"),
        ("ho", "INT_END"),
        ("e", "EXP_OR_HEX"),
        (".", "DOT"),
    ),
    "DEC_DIGITS": (
        (_DIGITS, "DEC_DIGITS"),
        ("d", "INT_OR_HEX"),
        ("abcf", "HEX_BODY"),
        ("h", "INT_END"),
        ("e", "EXP_OR_HEX"),
        (".", "DOT"),
    ),
    "INT_OR_HEX": _HEX_TRANSITIONS,
    "HEX_BODY": _HEX_TRANSITIONS,
    "INT_END": (),
    "EXP_OR_HEX": (
        (_DIGITS, "EXP_DIGITS_OR_HEX"),
        ("abcdef", "HEX_BODY"),
        ("h", "INT_END"),
        ("+-", "EXP_SIGN"),
    ),
    "EXP_DIGITS_OR_HEX": (
        (_DIGITS, "EXP_DIGITS_OR_HEX"),
        ("abcdef", "HEX_BODY"),
        ("h", "INT_END"),
    ),
    "DOT": ((_DIGITS, "FRACTION"),),
    "FRACTION": ((_DIGITS, "FRACTION"), ("e", "EXPONENT")),
    "EXPONENT": ((_DIGITS, "EXP_DIGITS"), ("+-", "EXP_SIGN")),
    "EXP_SIGN": ((_DIGITS, "EXP_DIGITS"),),
    "EXP_DIGITS": ((_DIGITS, "EXP_DIGITS"),),
}

_NUMBER_TRANSITIONS: dict[str, dict[str, str]] = {}
for state, edges in _NUMBER_EDGES.items():
    transitions = {}
    for symbols, target in edges:
        for symbol in symbols:
            transitions[symbol] = target
    _NUMBER_TRANSITIONS[state] = transitions

_NUMBER_KINDS = {
    "BIN_DIGITS": TokenKind.INTEGER,
    "OCT_DIGITS": TokenKind.INTEGER,
    "DEC_DIGITS": TokenKind.INTEGER,
    "INT_OR_HEX": TokenKind.INTEGER,
    "INT_END": TokenKind.INTEGER,
    "EXP_DIGITS_OR_HEX": TokenKind.REAL,
    "FRACTION": TokenKind.REAL,
    "EXP_DIGITS": TokenKind.REAL,
}


class _Scanner:
    def __init__(self, source: str) -> None:
        self.source = source
        self.position = 0
        self.line = 1
        self.column = 1
        self.numbers: dict[str, int] = {}
        self.identifiers: dict[str, int] = {}

    def _peek(self) -> str:
        return self.source[self.position : self.position + 1]

    def _advance(self) -> str:
        character = self.source[self.position]
        self.position += 1
        if character == "\r":
            self.line += 1
            self.column = 1
        elif character == "\n":
            if self.position < 2 or self.source[self.position - 2] != "\r":
                self.line += 1
            self.column = 1
        else:
            self.column += 1
        return character

    def _word(self, start: int, line: int, column: int) -> Token:
        while self._peek() in _NAME_CHARACTERS:
            self._advance()
        text = self.source[start : self.position]
        word_index = _WORD_INDEX.get(text)
        if word_index is not None:
            return Token(TokenKind.WORD, text, line, column, Table.WORDS, word_index)
        index = self.identifiers.setdefault(text, len(self.identifiers) + 1)
        return Token(TokenKind.IDENTIFIER, text, line, column, Table.IDENTIFIERS, index)

    def _number(self, start: int, line: int, column: int) -> Token:
        state = "START"
        while True:
            target = _NUMBER_TRANSITIONS[state].get(self._peek().lower())
            if target is None:
                break
            self._advance()
            state = target

        kind = _NUMBER_KINDS.get(state)
        if kind is None or self._peek() in _NUMBER_CHARACTERS:
            while self._peek() in _NUMBER_CHARACTERS:
                self._advance()
            text = self.source[start : self.position]
            raise LexicalError(f"недопустимая запись числа {text!r}", line, column)
        text = self.source[start : self.position]
        index = self.numbers.setdefault(text, len(self.numbers) + 1)
        return Token(kind, text, line, column, Table.NUMBERS, index)

    def _comment(self, line: int, column: int) -> None:
        self._advance()
        self._advance()
        after_star = False
        while self._peek():
            character = self._advance()
            if after_star and character == "/":
                return
            after_star = character == "*"
        raise LexicalError("незакрытый комментарий", line, column)

    def _delimiter(self, line: int, column: int) -> Token:
        text = self._advance()
        if text == ":" and self._peek() == "=":
            text += self._advance()
        index = _DELIMITER_INDEX.get(text)
        if index is None:
            raise LexicalError(f"недопустимый символ {text!r}", line, column)
        return Token(TokenKind.DELIMITER, text, line, column, Table.DELIMITERS, index)

    def run(self) -> ScanResult:
        tokens = []
        while character := self._peek():
            start, line, column = self.position, self.line, self.column
            if character.isspace():
                self._advance()
            elif character in _LETTERS:
                tokens.append(self._word(start, line, column))
            elif character in _DIGITS or character == ".":
                tokens.append(self._number(start, line, column))
            elif self.source.startswith("/*", start):
                self._comment(line, column)
            else:
                tokens.append(self._delimiter(line, column))
        return ScanResult(tuple(tokens), tuple(self.numbers), tuple(self.identifiers))


def scan(source: str) -> ScanResult:
    """Сканировать текст программы, сохраняя коды и координаты лексем."""
    return _Scanner(source).run()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Лексический анализ программы варианта 26."
    )
    parser.add_argument("source", type=Path, help="файл исходной программы в UTF-8")
    parser.add_argument("--tables", action="store_true", help="вывести таблицы лексем")
    args = parser.parse_args(argv)
    try:
        result = scan(args.source.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, LexicalError) as error:
        print(error, file=sys.stderr)
        return 1

    print(
        " ".join(
            f"({table},{index})"
            for table, index in (token.code for token in result.tokens)
        )
    )
    if args.tables:
        for table, entries in result.tables().items():
            print(f"\nТаблица {int(table)}")
            for index, text in enumerate(entries, 1):
                print(f"{index}\t{text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
