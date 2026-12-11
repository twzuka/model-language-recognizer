"""Контекстные проверки программы варианта 26."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import sys

from .lexer import LexicalError, Token, TokenKind, scan
from .parser import NestingError, SyntaxNode, SyntacticError, parse


class ValueType(Enum):
    INTEGER = "%"
    REAL = "!"
    BOOLEAN = "$"


INTEGER = ValueType.INTEGER
REAL = ValueType.REAL
BOOLEAN = ValueType.BOOLEAN

_NUMERIC_TYPES = (INTEGER, REAL)

BINARY_OPERATIONS: dict[tuple[str, ValueType, ValueType], ValueType] = {}
for operator in ("plus", "min", "mult", "div", "NE", "EQ", "LT", "LE", "GT", "GE"):
    for left in _NUMERIC_TYPES:
        for right in _NUMERIC_TYPES:
            if operator in ("plus", "min", "mult"):
                result_type = INTEGER if left is INTEGER and right is INTEGER else REAL
            elif operator == "div":
                result_type = REAL
            else:
                result_type = BOOLEAN
            BINARY_OPERATIONS[operator, left, right] = result_type

for operator in ("NE", "EQ", "or", "and"):
    BINARY_OPERATIONS[operator, BOOLEAN, BOOLEAN] = BOOLEAN


@dataclass(frozen=True)
class Declaration:
    token: Token
    value_type: ValueType


@dataclass(frozen=True)
class StackStep:
    action: str
    stack: tuple[str, ...]


@dataclass(frozen=True)
class SemanticResult:
    identifiers: tuple[Declaration, ...]
    steps: tuple[StackStep, ...]


class SemanticError(ValueError):
    """Нарушение контекстного условия с координатами лексемы."""

    def __init__(self, token: Token, message: str) -> None:
        self.token = token
        super().__init__(f"Строка {token.line}, столбец {token.column}: {message}")


def _groups(node: SyntaxNode) -> Iterator[SyntaxNode]:
    """Последний потомок каждого звена ведёт к продолжению списка."""
    while node.children:
        yield node
        node = node.node(-1)


def _names(node: SyntaxNode) -> Iterator[Token]:
    yield node.token(0)
    for group in _groups(node.node(1)):
        yield group.token(1)


class _Analyzer:
    def __init__(self, trace: bool) -> None:
        self.trace = trace
        self.identifiers: dict[str, Declaration] = {}
        self.stack: list[ValueType | Token] = []
        self.steps: list[StackStep] = []

    def run(self, tree: SyntaxNode) -> SemanticResult:
        element = tree.node(1)
        tail = tree.node(3)
        self._element(element)
        for group in _groups(tail):
            self._element(group.node(0))
        return SemanticResult(tuple(self.identifiers.values()), tuple(self.steps))

    def _element(self, node: SyntaxNode) -> None:
        item = node.node(0)
        if item.rule == "объявление":
            self._declare(item)
        else:
            self._operator(item)

    def _declare(self, node: SyntaxNode) -> None:
        names = node.node(0)
        kind = node.node(2)
        value_type = ValueType(kind.token(0).text)
        for token in _names(names):
            if token.text in self.identifiers:
                raise SemanticError(
                    token, f"повторное объявление переменной {token.text!r}"
                )
            self.identifiers[token.text] = Declaration(token, value_type)

    def _type_of(self, token: Token) -> ValueType:
        declaration = self.identifiers.get(token.text)
        if declaration is None:
            raise SemanticError(token, f"переменная {token.text!r} не объявлена")
        return declaration.value_type

    def _operator(self, node: SyntaxNode) -> None:
        item = node.node(0)
        handlers = {
            "блок": self._block,
            "присваивание": self._assignment,
            "условный": self._if,
            "цикл_for": self._for,
            "цикл_while": self._while,
            "ввод": self._input,
            "вывод": self._output,
        }
        handlers[item.rule](item)

    def _block(self, node: SyntaxNode) -> None:
        first = node.node(1)
        tail = node.node(2)
        self._operator(first)
        for group in _groups(tail):
            self._operator(group.node(1))

    def _assignment(self, node: SyntaxNode) -> None:
        variable = node.token(0)
        operator = node.token(1)
        expression = node.node(2)
        target = self._type_of(variable)
        actual = self._expression_type(expression)
        if actual is not target and (target, actual) != (REAL, INTEGER):
            raise SemanticError(
                operator,
                f"нельзя присвоить значение типа {actual.value} переменной "
                f"{variable.text!r} типа {target.value}",
            )

    def _check_condition(self, keyword: Token, expression: SyntaxNode) -> None:
        actual = self._expression_type(expression)
        if actual is not BOOLEAN:
            raise SemanticError(
                keyword,
                f"условие {keyword.text!r} должно иметь логический тип $, получен тип {actual.value}",
            )

    def _if(self, node: SyntaxNode) -> None:
        keyword = node.token(0)
        condition = node.node(2)
        body = node.node(4)
        alternative = node.node(5)
        self._check_condition(keyword, condition)
        self._operator(body)
        if alternative.children:
            self._operator(alternative.node(1))

    def _while(self, node: SyntaxNode) -> None:
        keyword = node.token(0)
        condition = node.node(2)
        body = node.node(4)
        self._check_condition(keyword, condition)
        self._operator(body)

    def _for(self, node: SyntaxNode) -> None:
        initial = node.node(1)
        to = node.token(2)
        limit = node.node(3)
        step = node.node(4)
        body = node.node(5)
        counter = initial.token(0)
        if self._type_of(counter) is not INTEGER:
            raise SemanticError(
                counter, f"счётчик цикла {counter.text!r} должен иметь целый тип %"
            )
        self._assignment(initial)
        self._check_integer(to, limit, "граница цикла")
        if step.children:
            keyword = step.token(0)
            expression = step.node(1)
            self._check_integer(keyword, expression, "шаг цикла")
        self._operator(body)

    def _check_integer(
        self, token: Token, expression: SyntaxNode, subject: str
    ) -> None:
        actual = self._expression_type(expression)
        if actual is not INTEGER:
            raise SemanticError(
                token, f"{subject} требует целый тип %, получен тип {actual.value}"
            )

    def _input(self, node: SyntaxNode) -> None:
        names = node.node(1)
        for token in _names(names):
            self._type_of(token)

    def _output(self, node: SyntaxNode) -> None:
        first = node.node(1)
        tail = node.node(2)
        self._expression_type(first)
        for group in _groups(tail):
            self._expression_type(group.node(1))

    def _record(self, action: str) -> None:
        if self.trace:
            values = (
                item.value if isinstance(item, ValueType) else item.text
                for item in self.stack
            )
            self.steps.append(StackStep(action, tuple(values)))

    def _expression_type(self, node: SyntaxNode) -> ValueType:
        self._record("Начало выражения")
        self._push_expression(node)
        value_type = self._pop_type()
        self._record(f"Тип выражения {value_type.value} снят со стека")
        return value_type

    def _push_expression(self, node: SyntaxNode) -> None:
        if node.rule == "множитель":
            self._factor(node)
            return
        first = node.node(0)
        tail = node.node(1)
        self._push_expression(first)
        for group in _groups(tail):
            token = group.node(0).token(0)
            term = group.node(1)
            self.stack.append(token)
            self._record(f"Записать операцию {token.text}")
            self._push_expression(term)
            self._reduce_binary()

    def _factor(self, node: SyntaxNode) -> None:
        first = node.children[0]
        if isinstance(first, SyntaxNode):
            token = first.token(0)
            if first.rule == "логическая_константа":
                value_type = BOOLEAN
            else:
                value_type = INTEGER if token.kind is TokenKind.INTEGER else REAL
        elif first.text == "(":
            self._push_expression(node.node(1))
            return
        elif first.text == "~":
            self.stack.append(first)
            self._record("Записать операцию ~")
            self._push_expression(node.node(1))
            operand = self._pop_type()
            self.stack.pop()
            if operand is not BOOLEAN:
                raise SemanticError(
                    first, f"операция '~' требует тип $, получен тип {operand.value}"
                )
            self.stack.append(BOOLEAN)
            self._record("Свернуть ~ $ → $")
            return
        else:
            token = first
            value_type = self._type_of(token)
        self.stack.append(value_type)
        self._record(f"Записать тип {token.text}: {value_type.value}")

    def _pop_type(self) -> ValueType:
        item = self.stack.pop()
        if isinstance(item, ValueType):
            return item
        raise TypeError("В стеке ожидался тип операнда")

    def _reduce_binary(self) -> None:
        right = self._pop_type()
        operator = self.stack.pop()
        if not isinstance(operator, Token):
            raise TypeError("В стеке ожидался знак операции")
        left = self._pop_type()
        result = BINARY_OPERATIONS.get((operator.text, left, right))
        if result is None:
            raise SemanticError(
                operator,
                f"операция {operator.text!r} не определена для типов {left.value} и {right.value}",
            )
        self.stack.append(result)
        self._record(
            f"Свернуть {left.value} {operator.text} {right.value} → {result.value}"
        )


def analyze(tree: SyntaxNode, *, trace: bool = False) -> SemanticResult:
    """Проверить дерево программы и вернуть объявления и, по запросу, шаги стека."""
    try:
        return _Analyzer(trace).run(tree)
    except RecursionError as error:
        raise NestingError(
            "Слишком глубокая вложенность для семантического анализа."
        ) from error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m recognizer",
        description="Распознаватель модельного языка, вариант 26.",
    )
    parser.add_argument("source", type=Path, help="файл исходной программы в UTF-8")
    parser.add_argument(
        "--tables", action="store_true", help="вывести таблицы семантического анализа"
    )
    parser.add_argument(
        "--trace", action="store_true", help="вывести шаги работы стека типов"
    )
    args = parser.parse_args(argv)
    try:
        source = args.source.read_text(encoding="utf-8-sig")
        tokens = scan(source).tokens
        tree = parse(tokens)
        result = analyze(tree, trace=args.trace)
    except (OSError, UnicodeError) as error:
        print(f"Ошибка чтения файла. {error}", file=sys.stderr)
        return 1
    except (LexicalError, SyntacticError, SemanticError, NestingError) as error:
        heading = {
            LexicalError: "Лексическая ошибка",
            SyntacticError: "Синтаксическая ошибка",
            SemanticError: "Семантическая ошибка",
            NestingError: "Ограничение анализа",
        }[type(error)]
        print(f"{heading}. {error}", file=sys.stderr)
        return 1

    print("Программа прошла семантическую проверку.")
    if args.tables:
        print("\nТаблица идентификаторов\nНомер\tИмя\tОписан\tТип")
        for entry in result.identifiers:
            print(
                f"{entry.token.index}\t{entry.token.text}\t1\t{entry.value_type.value}"
            )
        print("\nТаблица двуместных операций\nОперация\tТип 1\tТип 2\tРезультат")
        for (operator, left, right), value_type in BINARY_OPERATIONS.items():
            print(f"{operator}\t{left.value}\t{right.value}\t{value_type.value}")
    if args.trace:
        print("\nСтек типов (дно → вершина)")
        for step in result.steps:
            print(f"{step.action}: [{', '.join(step.stack)}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
