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
    """Узел БНФ хранит потомков по порядку. Пустой узел означает ε."""

    rule: str
    children: tuple[SyntaxNode | Token, ...] = ()

    def node(self, index: int) -> SyntaxNode:
        child = self.children[index]
        if isinstance(child, SyntaxNode):
            return child
        raise TypeError(f"{self.rule}[{index}]: ожидался SyntaxNode")

    def token(self, index: int) -> Token:
        child = self.children[index]
        if isinstance(child, Token):
            return child
        raise TypeError(f"{self.rule}[{index}]: ожидался Token")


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


def parse(tokens: Sequence[Token]) -> SyntaxNode:
    """Разобрать программу от первой лексемы до конца и вернуть дерево."""
    try:
        return _Parser(tokens).program()
    except RecursionError as error:
        raise NestingError(
            "Слишком глубокая вложенность для рекурсивного разбора."
        ) from error


def _continuation(
    rule: str, groups: Sequence[tuple[SyntaxNode | Token, ...]]
) -> SyntaxNode:
    """Построить продолжение по БНФ без рекурсии на каждом повторе."""
    # Для a, b, c сначала строим пустой хвост, затем (, c, ε) и (, b, хвост).
    tail = SyntaxNode(rule)
    for group in reversed(groups):
        tail = SyntaxNode(rule, group + (tail,))
    return tail


_RELATIONS = ("NE", "EQ", "LT", "LE", "GT", "GE")
_ADDITIONS = ("plus", "min", "or")
_MULTIPLICATIONS = ("mult", "div", "and")


class _Parser:
    def __init__(self, tokens: Sequence[Token]) -> None:
        self.tokens = tokens
        self.position = 0

    def _peek(self, offset: int = 0) -> Token | None:
        """Посмотреть текущую или следующую лексему без сдвига."""
        index = self.position + offset
        if index >= len(self.tokens):
            return None
        return self.tokens[index]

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
            expected = " или ".join(repr(text) for text in texts)
            raise SyntacticError(expected, self._peek())
        return self._take()

    def _identifier(self) -> Token:
        token = self._peek()
        if token is None or token.kind != TokenKind.IDENTIFIER:
            raise SyntacticError("идентификатор", token)
        return self._take()

    def program(self) -> SyntaxNode:
        # Программа содержит хотя бы один элемент. После каждого нужен ";".
        opening = self._expect("{")
        first = self._element()
        separator = self._expect(";")
        groups = []
        while self._peek() is not None and not self._at("}"):
            element = self._element()
            groups.append((element, self._expect(";")))
        closing = self._expect("}")
        if self._peek() is not None:
            raise SyntacticError("конец программы", self._peek())

        tail = _continuation("продолжение_программы", groups)
        children = (opening, first, separator, tail, closing)
        return SyntaxNode("программа", children)

    def _element(self) -> SyntaxNode:
        # И объявление x : %, и присваивание x := 1 начинаются с имени.
        token = self._peek()
        following = self._peek(1)
        is_name = token is not None and token.kind == TokenKind.IDENTIFIER
        if is_name and following and following.text in (":", ","):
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
        tail = _continuation("продолжение_имён", groups)
        return SyntaxNode("список_имён", (first, tail))

    def _operator(self) -> SyntaxNode:
        token = self._peek()
        if token is None:
            raise SyntacticError("оператор", None)

        if token.kind == TokenKind.IDENTIFIER:
            child = self._assignment()
        elif token.text == "begin":
            child = self._block()
        elif token.text == "if":
            child = self._if()
        elif token.text == "for":
            child = self._for()
        elif token.text == "while":
            child = self._while()
        elif token.text == "readln":
            child = self._input()
        elif token.text == "writeln":
            child = self._output()
        else:
            raise SyntacticError("оператор", token)
        return SyntaxNode("оператор", (child,))

    def _block(self) -> SyntaxNode:
        # В блоке ";" разделяет операторы. Перед end его ставить нельзя.
        begin = self._expect("begin")
        first = self._operator()
        groups = []
        while self._at(";"):
            groups.append((self._take(), self._operator()))
        end = self._expect("end")
        tail = _continuation("продолжение_блока", groups)
        return SyntaxNode("блок", (begin, first, tail, end))

    def _assignment(self) -> SyntaxNode:
        name = self._identifier()
        sign = self._expect(":=")
        expression = self._expression()
        return SyntaxNode("присваивание", (name, sign, expression))

    def _if(self) -> SyntaxNode:
        keyword = self._expect("if")
        opening = self._expect("(")
        condition = self._expression()
        closing = self._expect(")")
        body = self._operator()
        # Вложенный if первым забирает свой else.
        alternative = SyntaxNode("ветвь_else")
        if self._at("else"):
            keyword_else = self._take()
            branch = self._operator()
            alternative = SyntaxNode("ветвь_else", (keyword_else, branch))
        children = (keyword, opening, condition, closing, body, alternative)
        return SyntaxNode("условный", children)

    def _for(self) -> SyntaxNode:
        keyword = self._expect("for")
        initial = self._assignment()
        to = self._expect("to")
        limit = self._expression()
        step = SyntaxNode("шаг_for")
        if self._at("step"):
            step = SyntaxNode("шаг_for", (self._take(), self._expression()))
        body = self._operator()
        end = self._expect("next")
        children = (keyword, initial, to, limit, step, body, end)
        return SyntaxNode("цикл_for", children)

    def _while(self) -> SyntaxNode:
        keyword = self._expect("while")
        opening = self._expect("(")
        condition = self._expression()
        closing = self._expect(")")
        body = self._operator()
        children = (keyword, opening, condition, closing, body)
        return SyntaxNode("цикл_while", children)

    def _input(self) -> SyntaxNode:
        keyword = self._expect("readln")
        return SyntaxNode("ввод", (keyword, self._identifier_list()))

    def _output(self) -> SyntaxNode:
        keyword = self._expect("writeln")
        first = self._expression()
        groups = []
        while self._at(","):
            groups.append((self._take(), self._expression()))
        tail = _continuation("продолжение_вывода", groups)
        return SyntaxNode("вывод", (keyword, first, tail))

    # Отношения → сложение → умножение → множитель. Приоритет растёт.
    # В 1 plus 2 mult 3 вызов _summand() целиком прочитает 2 mult 3.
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
        children: tuple[SyntaxNode | Token, ...]
        if token.kind == TokenKind.IDENTIFIER:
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Синтаксический анализ программы варианта 26."
    )
    parser.add_argument("source", type=Path, help="программа в UTF-8")
    args = parser.parse_args(argv)
    try:
        source = args.source.read_text(encoding="utf-8-sig")
        tokens = scan(source).tokens
        parse(tokens)
    except (OSError, UnicodeError) as error:
        print(error, file=sys.stderr)
        return 1
    except (LexicalError, SyntacticError, NestingError) as error:
        print(error, file=sys.stderr)
        return 1

    print("Синтаксис корректен.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
