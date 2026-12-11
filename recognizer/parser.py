"""Синтаксический анализ варианта 26 методом рекурсивного спуска."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import sys

from .lexer import LexicalError, Token, TokenKind, scan


@dataclass(frozen=True)
class SyntaxNode:
    """Нетерминал БНФ с упорядоченными потомками. Пустой узел обозначает ε."""

    rule: str
    children: tuple[SyntaxNode | Token, ...] = ()

    def node(self, index: int) -> SyntaxNode:
        child = self.children[index]
        if isinstance(child, SyntaxNode):
            return child
        raise TypeError(f"Правило {self.rule}: на позиции {index} ожидался SyntaxNode")

    def token(self, index: int) -> Token:
        child = self.children[index]
        if isinstance(child, Token):
            return child
        raise TypeError(f"Правило {self.rule}: на позиции {index} ожидался Token")


class SyntacticError(ValueError):
    """Ошибка разбора с координатами лексемы или указанием конца ввода."""

    def __init__(self, expected: str, token: Token | None) -> None:
        self.token = token
        if token is None:
            message = f"Конец ввода. Ожидали {expected}."
        else:
            message = (
                f"Строка {token.line}, столбец {token.column}: "
                f"ожидали {expected}, получено {token.text!r}."
            )
        super().__init__(message)


class NestingError(ValueError):
    """Глубина вложенности превысила доступную глубину рекурсии Python."""


def _continuation(
    rule: str, groups: Sequence[tuple[SyntaxNode | Token, ...]]
) -> SyntaxNode:
    """Развернуть прочитанный список в праворекурсивные узлы БНФ."""
    node = SyntaxNode(rule)
    for group in reversed(groups):
        node = SyntaxNode(rule, (*group, node))
    return node


_RELATIONS = ("NE", "EQ", "LT", "LE", "GT", "GE")
_ADDITIONS = ("plus", "min", "or")
_MULTIPLICATIONS = ("mult", "div", "and")


class _Parser:
    def __init__(self, tokens: Sequence[Token]) -> None:
        self.tokens = tokens
        self.position = 0

    def _peek(self, offset: int = 0) -> Token | None:
        index = self.position + offset
        return self.tokens[index] if index < len(self.tokens) else None

    def _at(self, *texts: str) -> bool:
        token = self._peek()
        return token is not None and token.text in texts

    def _take(self) -> Token:
        token = self._peek()
        if token is None:
            raise SyntacticError("лексему", None)
        self.position += 1
        return token

    def _expect(self, *texts: str) -> Token:
        if not self._at(*texts):
            raise SyntacticError(
                " или ".join(repr(text) for text in texts), self._peek()
            )
        return self._take()

    def _identifier(self) -> Token:
        token = self._peek()
        if token is None or token.kind is not TokenKind.IDENTIFIER:
            raise SyntacticError("идентификатор", token)
        return self._take()

    def program(self) -> SyntaxNode:
        opening = self._expect("{")
        first = self._element()
        separator = self._expect(";")
        groups = []
        while self._peek() is not None and not self._at("}"):
            groups.append((self._element(), self._expect(";")))
        closing = self._expect("}")
        if self._peek() is not None:
            raise SyntacticError("конец программы", self._peek())
        return SyntaxNode(
            "программа",
            (
                opening,
                first,
                separator,
                _continuation("продолжение_программы", groups),
                closing,
            ),
        )

    def _element(self) -> SyntaxNode:
        token, following = self._peek(), self._peek(1)
        if (
            token is not None
            and token.kind is TokenKind.IDENTIFIER
            and following is not None
            and following.text in (":", ",")
        ):
            child = self._declaration()
        else:
            child = self._operator()
        return SyntaxNode("элемент", (child,))

    def _declaration(self) -> SyntaxNode:
        identifiers = self._identifier_list()
        colon = self._expect(":")
        kind = SyntaxNode("тип", (self._expect("%", "!", "$"),))
        return SyntaxNode("объявление", (identifiers, colon, kind))

    def _identifier_list(self) -> SyntaxNode:
        first = self._identifier()
        groups = []
        while self._at(","):
            groups.append((self._take(), self._identifier()))
        return SyntaxNode(
            "список_имён", (first, _continuation("продолжение_имён", groups))
        )

    def _operator(self) -> SyntaxNode:
        token = self._peek()
        if token is None:
            raise SyntacticError("оператор", None)
        if token.kind is TokenKind.IDENTIFIER:
            return SyntaxNode("оператор", (self._assignment(),))
        rules = {
            "begin": self._block,
            "if": self._if,
            "for": self._for,
            "while": self._while,
            "readln": self._input,
            "writeln": self._output,
        }
        handler = rules.get(token.text)
        if handler is None:
            raise SyntacticError("оператор", token)
        return SyntaxNode("оператор", (handler(),))

    def _block(self) -> SyntaxNode:
        begin = self._expect("begin")
        first = self._operator()
        groups = []
        while self._at(";"):
            groups.append((self._take(), self._operator()))
        end = self._expect("end")
        return SyntaxNode(
            "блок", (begin, first, _continuation("продолжение_блока", groups), end)
        )

    def _assignment(self) -> SyntaxNode:
        return SyntaxNode(
            "присваивание", (self._identifier(), self._expect(":="), self._expression())
        )

    def _if(self) -> SyntaxNode:
        keyword = self._expect("if")
        opening = self._expect("(")
        condition = self._expression()
        closing = self._expect(")")
        body = self._operator()
        # Вложенный if уже разобрал свою ветвь else до возврата сюда.
        alternative = (self._take(), self._operator()) if self._at("else") else ()
        return SyntaxNode(
            "условный",
            (
                keyword,
                opening,
                condition,
                closing,
                body,
                SyntaxNode("ветвь_else", alternative),
            ),
        )

    def _for(self) -> SyntaxNode:
        keyword = self._expect("for")
        initial = self._assignment()
        to = self._expect("to")
        limit = self._expression()
        step = (self._take(), self._expression()) if self._at("step") else ()
        body = self._operator()
        end = self._expect("next")
        return SyntaxNode(
            "цикл_for",
            (keyword, initial, to, limit, SyntaxNode("шаг_for", step), body, end),
        )

    def _while(self) -> SyntaxNode:
        return SyntaxNode(
            "цикл_while",
            (
                self._expect("while"),
                self._expect("("),
                self._expression(),
                self._expect(")"),
                self._operator(),
            ),
        )

    def _input(self) -> SyntaxNode:
        return SyntaxNode("ввод", (self._expect("readln"), self._identifier_list()))

    def _output(self) -> SyntaxNode:
        keyword = self._expect("writeln")
        first = self._expression()
        groups = []
        while self._at(","):
            groups.append((self._take(), self._expression()))
        return SyntaxNode(
            "вывод", (keyword, first, _continuation("продолжение_вывода", groups))
        )

    def _expression(self) -> SyntaxNode:
        first = self._operand()
        groups = []
        while self._at(*_RELATIONS):
            operator = SyntaxNode("отношение", (self._take(),))
            groups.append((operator, self._operand()))
        tail = _continuation("продолжение_отношений", groups)
        return SyntaxNode("выражение", (first, tail))

    def _operand(self) -> SyntaxNode:
        first = self._summand()
        groups = []
        while self._at(*_ADDITIONS):
            operator = SyntaxNode("сложение", (self._take(),))
            groups.append((operator, self._summand()))
        tail = _continuation("продолжение_сложения", groups)
        return SyntaxNode("операнд", (first, tail))

    def _summand(self) -> SyntaxNode:
        first = self._factor()
        groups = []
        while self._at(*_MULTIPLICATIONS):
            operator = SyntaxNode("умножение", (self._take(),))
            groups.append((operator, self._factor()))
        tail = _continuation("продолжение_умножения", groups)
        return SyntaxNode("слагаемое", (first, tail))

    def _factor(self) -> SyntaxNode:
        token = self._peek()
        if token is None:
            raise SyntacticError("множитель", None)
        if token.kind is TokenKind.IDENTIFIER:
            children = (self._take(),)
        elif token.kind in (TokenKind.INTEGER, TokenKind.REAL):
            children = (SyntaxNode("число", (self._take(),)),)
        elif token.text in ("true", "false"):
            children = (SyntaxNode("логическая_константа", (self._take(),)),)
        elif token.text == "~":
            children = (self._take(), self._factor())
        elif token.text == "(":
            children = (self._take(), self._expression(), self._expect(")"))
        else:
            raise SyntacticError("множитель", token)
        return SyntaxNode("множитель", children)


def parse(tokens: Sequence[Token]) -> SyntaxNode:
    """Проверить весь поток лексем и вернуть дерево разбора по БНФ."""
    try:
        return _Parser(tokens).program()
    except RecursionError as error:
        raise NestingError(
            "Слишком глубокая вложенность для рекурсивного разбора."
        ) from error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Синтаксический анализ программы варианта 26."
    )
    parser.add_argument("source", type=Path, help="файл исходной программы в UTF-8")
    args = parser.parse_args(argv)
    try:
        parse(scan(args.source.read_text(encoding="utf-8-sig")).tokens)
    except (OSError, UnicodeError, LexicalError, SyntacticError, NestingError) as error:
        print(error, file=sys.stderr)
        return 1

    print("Синтаксис корректен.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
