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
    """Одна лексема. line и column указывают на её первый символ."""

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


# Порядок записей задаёт второе число в коде лексемы.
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

# Нумерация во всех четырёх таблицах начинается с единицы.
_WORD_INDEX = {word: i for i, word in enumerate(WORDS, 1)}
_DELIMITER_INDEX = {sign: i for i, sign in enumerate(DELIMITERS, 1)}


def _index(table: dict[str, int], text: str) -> int:
    """Найти номер или добавить новую запись в конец таблицы."""
    if text not in table:
        table[text] = len(table) + 1
    return table[text]


_DIGITS = "0123456789"
_NAME_CHARS = set(ascii_letters + _DIGITS)
_NUMBER_CHARS = _NAME_CHARS | {"."}
_HEX = _DIGITS + "abcdef"
_HEX_TRANSITIONS = {_HEX: "HEX_BODY", "h": "INT_END"}

# Автомат чисел. Внутри состояния каждой группе символов задан переход.
# Пока читаем цифры, помним, годятся ли они для основания 2, 8 или 10.
_NUMBER_EDGES: dict[str, dict[str, str]] = {
    "START": {
        "01": "BIN_DIGITS",
        "234567": "OCT_DIGITS",
        "89": "DEC_DIGITS",
        ".": "DOT",
    },
    "BIN_DIGITS": {
        "01": "BIN_DIGITS",
        "234567": "OCT_DIGITS",
        "89": "DEC_DIGITS",
        "bd": "INT_OR_HEX",
        "acf": "HEX_BODY",
        "ho": "INT_END",
        "e": "EXP_OR_HEX",
        ".": "DOT",
    },
    "OCT_DIGITS": {
        "01234567": "OCT_DIGITS",
        "89": "DEC_DIGITS",
        "d": "INT_OR_HEX",
        "abcf": "HEX_BODY",
        "ho": "INT_END",
        "e": "EXP_OR_HEX",
        ".": "DOT",
    },
    "DEC_DIGITS": {
        _DIGITS: "DEC_DIGITS",
        "d": "INT_OR_HEX",
        "abcf": "HEX_BODY",
        "h": "INT_END",
        "e": "EXP_OR_HEX",
        ".": "DOT",
    },
    # 101B уже целое, но 101BH тоже допустимо.
    "INT_OR_HEX": _HEX_TRANSITIONS,
    "HEX_BODY": _HEX_TRANSITIONS,
    "INT_END": {},
    # В 1E2 буква E задаёт порядок, в 1E2H это цифра.
    "EXP_OR_HEX": {
        _DIGITS: "EXP_DIGITS_OR_HEX",
        "+-": "EXP_SIGN",
        "abcdef": "HEX_BODY",
        "h": "INT_END",
    },
    "EXP_DIGITS_OR_HEX": {
        _DIGITS: "EXP_DIGITS_OR_HEX",
        "abcdef": "HEX_BODY",
        "h": "INT_END",
    },
    "DOT": {_DIGITS: "FRACTION"},
    "FRACTION": {_DIGITS: "FRACTION", "e": "EXPONENT"},
    "EXPONENT": {_DIGITS: "EXP_DIGITS", "+-": "EXP_SIGN"},
    "EXP_SIGN": {_DIGITS: "EXP_DIGITS"},
    "EXP_DIGITS": {_DIGITS: "EXP_DIGITS"},
}

# Остановиться без ошибки можно только в принимающем состоянии.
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


def _next_state(state: str, char: str) -> str | None:
    if not char:
        return None
    char = char.lower()
    for symbols, target in _NUMBER_EDGES[state].items():
        if char in symbols:
            return target
    return None


def scan(source: str) -> ScanResult:
    """Разбить текст на лексемы, сохранив их коды и координаты."""
    return _Scanner(source).run()


class _Scanner:
    def __init__(self, source: str) -> None:
        # В Windows перевод строки состоит из двух символов, но строка одна.
        self.source = source.replace("\r\n", "\n").replace("\r", "\n")
        self.position = 0
        self.line = 1
        self.column = 1
        self.numbers: dict[str, int] = {}
        self.identifiers: dict[str, int] = {}

    def run(self) -> ScanResult:
        # Начальное состояние H. Первый символ определяет вид лексемы.
        tokens = []
        while self.position < len(self.source):
            char = self._peek()
            if char.isspace():
                self._advance()
            elif char in ascii_letters:
                tokens.append(self._word())
            elif char in _DIGITS or char == ".":
                tokens.append(self._number())
            elif self.source.startswith("/*", self.position):
                self._comment()
            else:
                tokens.append(self._delimiter())

        return ScanResult(tuple(tokens), tuple(self.numbers), tuple(self.identifiers))

    def _peek(self) -> str:
        """Посмотреть текущий символ, не сдвигая позицию."""
        if self.position == len(self.source):
            return ""
        return self.source[self.position]

    def _advance(self) -> str:
        char = self.source[self.position]
        self.position += 1
        if char == "\n":
            self.line += 1
            self.column = 1
        else:
            self.column += 1
        return char

    def _word(self) -> Token:
        start = self.position
        column = self.column
        # Сначала читаем имя целиком, чтобы отличить if от if2.
        while self._peek() in _NAME_CHARS:
            self._advance()
        text = self.source[start : self.position]
        if text in _WORD_INDEX:
            return Token(
                TokenKind.WORD,
                text,
                self.line,
                column,
                Table.WORDS,
                _WORD_INDEX[text],
            )
        return Token(
            TokenKind.IDENTIFIER,
            text,
            self.line,
            column,
            Table.IDENTIFIERS,
            _index(self.identifiers, text),
        )

    def _number(self) -> Token:
        start = self.position
        column = self.column
        state = "START"
        while True:
            target = _next_state(state, self._peek())
            if target is None:
                break
            self._advance()
            state = target

        # В 8O ошибка относится ко всей записи, хотя 8 само по себе целое.
        kind = _NUMBER_KINDS.get(state)
        if kind is None or self._peek() in _NUMBER_CHARS:
            while self._peek() in _NUMBER_CHARS:
                self._advance()
            text = self.source[start : self.position]
            raise LexicalError(f"недопустимая запись числа {text!r}", self.line, column)
        text = self.source[start : self.position]
        return Token(
            kind,
            text,
            self.line,
            column,
            Table.NUMBERS,
            _index(self.numbers, text),
        )

    def _comment(self) -> None:
        line, column = self.line, self.column
        self._advance()  # /
        self._advance()  # *
        while self._peek():
            char = self._advance()
            if char == "*" and self._peek() == "/":
                self._advance()
                return
        raise LexicalError("незакрытый комментарий", line, column)

    def _delimiter(self) -> Token:
        column = self.column
        text = self._advance()
        if text == ":" and self._peek() == "=":
            text += self._advance()
        if text not in _DELIMITER_INDEX:
            raise LexicalError(f"недопустимый символ {text!r}", self.line, column)
        return Token(
            TokenKind.DELIMITER,
            text,
            self.line,
            column,
            Table.DELIMITERS,
            _DELIMITER_INDEX[text],
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Лексический анализ программы варианта 26."
    )
    parser.add_argument("source", type=Path, help="программа в UTF-8")
    parser.add_argument("--tables", action="store_true", help="вывести таблицы лексем")
    args = parser.parse_args(argv)
    try:
        result = scan(args.source.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, LexicalError) as error:
        print(error, file=sys.stderr)
        return 1

    codes = []
    for token in result.tokens:
        table, index = token.code
        codes.append(f"({table},{index})")
    print(" ".join(codes))

    if args.tables:
        for table, entries in result.tables().items():
            print(f"\nТаблица {int(table)}")
            for index, text in enumerate(entries, 1):
                print(f"{index}\t{text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
