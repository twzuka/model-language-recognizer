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
_NUMERIC_PAIRS = tuple((left, right) for left in _NUMERIC_TYPES for right in _NUMERIC_TYPES)

# Таблица двуместных операций: (операция, левый тип, правый тип) → тип результата.
BINARY_OPERATIONS = {
    **{
        (operator, left, right): INTEGER if left is INTEGER and right is INTEGER else REAL
        for operator in ("plus", "min", "mult")
        for left, right in _NUMERIC_PAIRS
    },
    **{("div", left, right): REAL for left, right in _NUMERIC_PAIRS},
    **{
        (operator, left, right): BOOLEAN
        for operator in ("NE", "EQ", "LT", "LE", "GT", "GE")
        for left, right in _NUMERIC_PAIRS
    },
    **{(operator, BOOLEAN, BOOLEAN): BOOLEAN for operator in ("NE", "EQ", "or", "and")},
}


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


def _groups(node: SyntaxNode) -> Iterator[tuple[SyntaxNode | Token, ...]]:
    """Обойти продолжение списка из БНФ слева направо."""
    while node.children:
        yield node.children[:-1]
        node = node.children[-1]


def _names(node: SyntaxNode) -> Iterator[Token]:
    first, tail = node.children
    yield first
    for _, name in _groups(tail):
        yield name


class _Analyzer:
    def __init__(self, trace: bool) -> None:
        self.trace = trace
        self.identifiers: dict[str, Declaration] = {}
        self.stack: list[ValueType | Token] = []
        self.steps: list[StackStep] = []

    def run(self, tree: SyntaxNode) -> SemanticResult:
        _, element, _, tail, _ = tree.children
        self._element(element)
        for element, _ in _groups(tail):
            self._element(element)
        return SemanticResult(tuple(self.identifiers.values()), tuple(self.steps))

    def _element(self, node: SyntaxNode) -> None:
        item, = node.children
        if item.rule == "объявление":
            self._declare(item)
        else:
            self._operator(item)

    def _declare(self, node: SyntaxNode) -> None:
        names, _, kind = node.children
        value_type = ValueType(kind.children[0].text)
        for token in _names(names):
            if token.text in self.identifiers:
                raise SemanticError(token, f"повторное объявление переменной {token.text!r}")
            self.identifiers[token.text] = Declaration(token, value_type)

    def _type_of(self, token: Token) -> ValueType:
        declaration = self.identifiers.get(token.text)
        if declaration is None:
            raise SemanticError(token, f"переменная {token.text!r} не объявлена")
        return declaration.value_type

    def _operator(self, node: SyntaxNode) -> None:
        item, = node.children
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
        _, first, tail, _ = node.children
        self._operator(first)
        for _, operator in _groups(tail):
            self._operator(operator)

    def _assignment(self, node: SyntaxNode) -> None:
        variable, operator, expression = node.children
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
        keyword, _, condition, _, body, alternative = node.children
        self._check_condition(keyword, condition)
        self._operator(body)
        if alternative.children:
            self._operator(alternative.children[1])

    def _while(self, node: SyntaxNode) -> None:
        keyword, _, condition, _, body = node.children
        self._check_condition(keyword, condition)
        self._operator(body)

    def _for(self, node: SyntaxNode) -> None:
        _, initial, to, limit, step, body, _ = node.children
        counter = initial.children[0]
        if self._type_of(counter) is not INTEGER:
            raise SemanticError(
                counter, f"счётчик цикла {counter.text!r} должен иметь целый тип %"
            )
        self._assignment(initial)
        self._check_integer(to, limit, "граница цикла")
        if step.children:
            keyword, expression = step.children
            self._check_integer(keyword, expression, "шаг цикла")
        self._operator(body)

    def _check_integer(self, token: Token, expression: SyntaxNode, subject: str) -> None:
        actual = self._expression_type(expression)
        if actual is not INTEGER:
            raise SemanticError(token, f"{subject} требует целый тип %, получен тип {actual.value}")

    def _input(self, node: SyntaxNode) -> None:
        _, names = node.children
        for token in _names(names):
            self._type_of(token)

    def _output(self, node: SyntaxNode) -> None:
        _, first, tail = node.children
        self._expression_type(first)
        for _, expression in _groups(tail):
            self._expression_type(expression)

    def _record(self, action: str) -> None:
        if self.trace:
            values = (item.value if isinstance(item, ValueType) else item.text for item in self.stack)
            self.steps.append(StackStep(action, tuple(values)))

    def _expression_type(self, node: SyntaxNode) -> ValueType:
        self._record("Начало выражения")
        self._push_expression(node)
        value_type = self.stack.pop()
        self._record(f"Тип выражения {value_type.value} снят со стека")
        return value_type

    def _push_expression(self, node: SyntaxNode) -> None:
        if node.rule == "множитель":
            self._factor(node)
            return
        first, tail = node.children
        self._push_expression(first)
        for operation, term in _groups(tail):
            token = operation.children[0]
            self.stack.append(token)
            self._record(f"Записать операцию {token.text}")
            self._push_expression(term)
            self._reduce_binary()

    def _factor(self, node: SyntaxNode) -> None:
        first = node.children[0]
        if isinstance(first, SyntaxNode):
            token = first.children[0]
            if first.rule == "логическая_константа":
                value_type = BOOLEAN
            else:
                value_type = INTEGER if token.kind is TokenKind.INTEGER else REAL
        elif first.text == "(":
            self._push_expression(node.children[1])
            return
        elif first.text == "~":
            self.stack.append(first)
            self._record("Записать операцию ~")
            self._push_expression(node.children[1])
            operand = self.stack.pop()
            self.stack.pop()
            if operand is not BOOLEAN:
                raise SemanticError(first, f"операция '~' требует тип $, получен тип {operand.value}")
            self.stack.append(BOOLEAN)
            self._record("Свернуть ~ $ → $")
            return
        else:
            token = first
            value_type = self._type_of(token)
        self.stack.append(value_type)
        self._record(f"Записать тип {token.text}: {value_type.value}")

    def _reduce_binary(self) -> None:
        right = self.stack.pop()
        operator = self.stack.pop()
        left = self.stack.pop()
        result = BINARY_OPERATIONS.get((operator.text, left, right))
        if result is None:
            raise SemanticError(
                operator, f"операция {operator.text!r} не определена для типов {left.value} и {right.value}"
            )
        self.stack.append(result)
        self._record(f"Свернуть {left.value} {operator.text} {right.value} → {result.value}")


def analyze(tree: SyntaxNode, *, trace: bool = False) -> SemanticResult:
    """Проверить дерево программы и вернуть объявления и, по запросу, шаги стека."""
    try:
        return _Analyzer(trace).run(tree)
    except RecursionError as error:
        raise NestingError("Слишком глубокая вложенность для семантического анализа.") from error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m recognizer",
        description="Распознаватель модельного языка, вариант 26.",
    )
    parser.add_argument("source", type=Path, help="файл исходной программы в UTF-8")
    parser.add_argument("--tables", action="store_true", help="вывести таблицы семантического анализа")
    parser.add_argument("--trace", action="store_true", help="вывести шаги работы стека типов")
    args = parser.parse_args(argv)
    try:
        source = args.source.read_text(encoding="utf-8-sig")
        result = analyze(parse(scan(source).tokens), trace=args.trace)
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
            print(f"{entry.token.index}\t{entry.token.text}\t1\t{entry.value_type.value}")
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
