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

# В таблице ключ состоит из операции и двух типов. Пропуск означает ошибку.
BINARY_OPERATIONS: dict[tuple[str, ValueType, ValueType], ValueType] = {}

for op in ("plus", "min", "mult", "div"):
    # Деление двух целых тоже даёт действительное число.
    int_pair_result = REAL if op == "div" else INTEGER
    BINARY_OPERATIONS[op, INTEGER, INTEGER] = int_pair_result
    BINARY_OPERATIONS[op, INTEGER, REAL] = REAL
    BINARY_OPERATIONS[op, REAL, INTEGER] = REAL
    BINARY_OPERATIONS[op, REAL, REAL] = REAL

for op in ("NE", "EQ", "LT", "LE", "GT", "GE"):
    BINARY_OPERATIONS[op, INTEGER, INTEGER] = BOOLEAN
    BINARY_OPERATIONS[op, INTEGER, REAL] = BOOLEAN
    BINARY_OPERATIONS[op, REAL, INTEGER] = BOOLEAN
    BINARY_OPERATIONS[op, REAL, REAL] = BOOLEAN

for op in ("NE", "EQ", "or", "and"):
    BINARY_OPERATIONS[op, BOOLEAN, BOOLEAN] = BOOLEAN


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
        position = f"Строка {token.line}, столбец {token.column}"
        super().__init__(f"{position}: {message}")


def analyze(tree: SyntaxNode, *, trace: bool = False) -> SemanticResult:
    """Вернуть объявления и, если trace=True, шаги проверки типов."""
    try:
        return _Analyzer(trace).run(tree)
    except RecursionError as error:
        raise NestingError(
            "Слишком глубокая вложенность для семантического анализа."
        ) from error


def _groups(node: SyntaxNode) -> Iterator[SyntaxNode]:
    """Последний потомок ведёт к продолжению. Узел ε завершает список."""
    while node.children:
        yield node
        node = node.node(-1)


def _names(node: SyntaxNode) -> Iterator[Token]:
    # Первое имя стоит отдельно. В каждом продолжении перед именем запятая.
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
        # Идём по порядку, чтобы имя нельзя было использовать до объявления.
        self._element(tree.node(1))
        for group in _groups(tree.node(3)):
            self._element(group.node(0))
        declarations = tuple(self.identifiers.values())
        return SemanticResult(declarations, tuple(self.steps))

    def _element(self, node: SyntaxNode) -> None:
        item = node.node(0)
        if item.rule == "объявление":
            self._declare(item)
        else:
            self._operator(item)

    def _declare(self, node: SyntaxNode) -> None:
        # Потомки объявления по БНФ: список имён, двоеточие, тип.
        names = node.node(0)
        kind = node.node(2)
        value_type = ValueType(kind.token(0).text)
        for token in _names(names):
            if token.text in self.identifiers:
                raise SemanticError(
                    token,
                f"повторное объявление переменной {token.text!r}"
                )
            self.identifiers[token.text] = Declaration(token, value_type)

    def _type_of(self, token: Token) -> ValueType:
        declaration = self.identifiers.get(token.text)
        if declaration is None:
            message = f"переменная {token.text!r} не объявлена"
            raise SemanticError(token, message)
        return declaration.value_type

    def _operator(self, node: SyntaxNode) -> None:
        item = node.node(0)
        if item.rule == "блок":
            self._block(item)
        elif item.rule == "присваивание":
            self._assignment(item)
        elif item.rule in ("условный", "цикл_while"):
            self._conditional(item)
        elif item.rule == "цикл_for":
            self._for(item)
        elif item.rule == "ввод":
            self._input(item)
        elif item.rule == "вывод":
            self._output(item)
        else:
            raise ValueError(f"Неизвестный оператор: {item.rule}")

    def _block(self, node: SyntaxNode) -> None:
        first = node.node(1)
        tail = node.node(2)
        self._operator(first)
        for group in _groups(tail):
            self._operator(group.node(1))

    def _assignment(self, node: SyntaxNode) -> None:
        # В том же порядке, что в _assignment парсера: имя, :=, выражение.
        variable = node.token(0)
        operator = node.token(1)
        expression = node.node(2)
        target = self._type_of(variable)
        actual = self._expression_type(expression)
        if target == actual:
            return
        # Целое можно записать в действительную переменную.
        if target == REAL and actual == INTEGER:
            return
        raise SemanticError(
            operator,
            f"нельзя присвоить значение типа {actual.value} переменной "
            f"{variable.text!r} типа {target.value}",
        )

    def _conditional(self, node: SyntaxNode) -> None:
        # У if и while общее начало: ключевое слово, (, условие, ), тело.
        keyword = node.token(0)
        condition = node.node(2)
        body = node.node(4)
        actual = self._expression_type(condition)
        if actual != BOOLEAN:
            raise SemanticError(
                keyword,
                f"условие {keyword.text!r} должно иметь логический тип $, "
                f"получен тип {actual.value}",
            )
        self._operator(body)
        if keyword.text == "if":
            alternative = node.node(5)
            if alternative.children:
                self._operator(alternative.node(1))

    def _for(self, node: SyntaxNode) -> None:
        initial = node.node(1)
        to = node.token(2)
        limit = node.node(3)
        step = node.node(4)
        body = node.node(5)
        counter = initial.token(0)
        if self._type_of(counter) != INTEGER:
            raise SemanticError(
                counter,
                f"счётчик цикла {counter.text!r} должен иметь целый тип %"
            )
        # Счётчик целый, поэтому присваивание проверит и начальное значение.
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
        if actual != INTEGER:
            raise SemanticError(
                token,
                f"{subject} требует целый тип %, получен тип {actual.value}"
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
        if not self.trace:
            return
        values = []
        for item in self.stack:
            if isinstance(item, ValueType):
                values.append(item.value)
            else:
                values.append(item.text)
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
        # В дереве уже учтён приоритет. Сначала обходим левую часть,
        # затем кладём знак и обходим правую часть до свёртки.
        first = node.node(0)
        tail = node.node(1)
        self._push_expression(first)
        for group in _groups(tail):
            operator = group.node(0).token(0)
            self.stack.append(operator)
            self._record(f"Записать операцию {operator.text}")
            self._push_expression(group.node(1))
            self._reduce_binary()

    def _factor(self, node: SyntaxNode) -> None:
        first = node.children[0]
        if isinstance(first, SyntaxNode):
            # В дереве число и логическая константа имеют свой узел.
            token = first.token(0)
            if first.rule == "логическая_константа":
                value_type = BOOLEAN
            elif token.kind == TokenKind.INTEGER:
                value_type = INTEGER
            else:
                value_type = REAL
        elif first.text == "(":
            self._push_expression(node.node(1))
            return
        elif first.text == "~":
            self._negation(first, node.node(1))
            return
        else:
            token = first
            value_type = self._type_of(token)

        self.stack.append(value_type)
        self._record(f"Записать тип {token.text}: {value_type.value}")

    def _negation(self, operator: Token, factor: SyntaxNode) -> None:
        self.stack.append(operator)
        self._record("Записать операцию ~")
        self._push_expression(factor)
        operand = self._pop_type()
        self.stack.pop()  # снимаем знак ~
        if operand != BOOLEAN:
            raise SemanticError(
                operator,
                f"операция '~' требует тип $, получен тип {operand.value}"
            )
        self.stack.append(BOOLEAN)
        self._record("Свернуть ~ $ → $")

    def _pop_type(self) -> ValueType:
        item = self.stack.pop()
        if isinstance(item, ValueType):
            return item
        raise TypeError("В стеке ожидался тип операнда")

    def _reduce_binary(self) -> None:
        # Вершина справа. Например, [%, plus, %, mult, %] → [%, plus, %].
        right = self._pop_type()
        operator = self.stack.pop()
        if not isinstance(operator, Token):
            raise TypeError("В стеке ожидался знак операции")
        left = self._pop_type()
        result = BINARY_OPERATIONS.get((operator.text, left, right))
        if result is None:
            raise SemanticError(
                operator,
                f"операция {operator.text!r} не определена для типов "
                f"{left.value} и {right.value}",
            )
        self.stack.append(result)
        operation = f"{left.value} {operator.text} {right.value}"
        self._record(f"Свернуть {operation} → {result.value}")


def _print_tables(result: SemanticResult) -> None:
    print("\nТаблица идентификаторов\nНомер\tИмя\tОписан\tТип")
    for entry in result.identifiers:
        token = entry.token
        print(f"{token.index}\t{token.text}\t1\t{entry.value_type.value}")

    print("\nТаблица двуместных операций\nОперация\tТип 1\tТип 2\tРезультат")
    for (op, left, right), kind in BINARY_OPERATIONS.items():
        print(f"{op}\t{left.value}\t{right.value}\t{kind.value}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m recognizer",
        description="Распознаватель модельного языка, вариант 26.",
    )
    parser.add_argument("source", type=Path, help="программа в UTF-8")
    parser.add_argument(
        "--tables", action="store_true", help="таблицы имён и операций"
    )
    parser.add_argument(
        "--trace", action="store_true", help="показать стек типов"
    )
    args = parser.parse_args(argv)
    try:
        source = args.source.read_text(encoding="utf-8-sig")
        # Три этапа идут по порядку. Ошибка останавливает проверку.
        tokens = scan(source).tokens
        tree = parse(tokens)
        result = analyze(tree, trace=args.trace)
    except (OSError, UnicodeError) as error:
        print(f"Ошибка чтения файла. {error}", file=sys.stderr)
        return 1
    except LexicalError as error:
        print(f"Лексическая ошибка. {error}", file=sys.stderr)
        return 1
    except SyntacticError as error:
        print(f"Синтаксическая ошибка. {error}", file=sys.stderr)
        return 1
    except SemanticError as error:
        print(f"Семантическая ошибка. {error}", file=sys.stderr)
        return 1
    except NestingError as error:
        print(f"Ограничение анализа. {error}", file=sys.stderr)
        return 1

    print("Программа прошла семантическую проверку.")
    if args.tables:
        _print_tables(result)
    if args.trace:
        print("\nСтек типов (дно → вершина)")
        for step in result.steps:
            print(f"{step.action}: [{', '.join(step.stack)}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
