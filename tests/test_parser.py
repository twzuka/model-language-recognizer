from pathlib import Path
import subprocess
import sys

import pytest

from recognizer.lexer import Token, scan
from recognizer.parser import NestingError, SyntaxNode, SyntacticError, parse

ROOT = Path(__file__).resolve().parents[1]


def parse_text(source):
    return parse(scan(source).tokens)


def visit(tree):
    nodes = [tree]
    while nodes:
        item = nodes.pop()
        yield item
        if isinstance(item, SyntaxNode):
            nodes.extend(reversed(item.children))


@pytest.mark.parametrize(
    "filename",
    [
        "01_area.txt",
        "02_numbers.txt",
        "03_compare.txt",
        "04_for.txt",
        "05_countdown.txt",
    ],
)
def test_all_coursework_programs_parse(filename):
    text = (ROOT / "examples" / filename).read_text(encoding="utf-8")
    tokens = scan(text).tokens
    tree = parse(tokens)

    assert tree.rule == "программа"
    assert tuple(item for item in visit(tree) if isinstance(item, Token)) == tokens


@pytest.mark.parametrize(
    "text",
    [
        "{ x, y : %; z : !; b : $; x := 1; y : !; }",
        "{ writeln (1 plus 2), ~~true; }",
        "{ readln a, b, c; }",
        "{ begin begin x := 3 end; writeln x end; }",
        "{ if (true) begin writeln 1; writeln 2 end else writeln 3; }",
        "{ for i := a to b x := i next; }",
        "{ for i := 0 to (n plus 1) step k begin writeln i end next; }",
        "{ while (~flag) for i := 0 to n writeln i next; }",
        "{ writeln a LT b LT c, a min b plus c; }",
        "{ writeln 3; } /* комментарий после программы */",
    ],
)
def test_recognizes_valid_program_forms(text):
    assert parse_text(text).rule == "программа"


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("writeln 1;", "writeln"),
        ("{}", "}"),
        ("{ ; }", ";"),
        ("{ x : %;; x := 1; }", ";"),
        ("{ x : % x := 1; }", "x"),
        ("{ x, : %; }", ":"),
        ("{ x : true; }", "true"),
        ("{ x : %; x : 2; }", "2"),
        ("{ x := ; }", ";"),
        ("{ writeln 1 }", "}"),
        ("{ begin end; }", "end"),
        ("{ begin writeln 1; end; }", "end"),
        ("{ begin local : % end; }", ":"),
        ("{ if true writeln 1; }", "true"),
        ("{ if (true then writeln 1; }", "then"),
        ("{ if (true) then writeln 1; }", "writeln"),
        ("{ if (true) writeln 1; else writeln 2; }", "else"),
        ("{ else writeln 1; }", "else"),
        ("{ while (true) do writeln 1; }", "writeln"),
        ("{ for i := 1 to 3 writeln i; }", ";"),
        ("{ for i := 1 to 3 step writeln i next; }", "writeln"),
        ("{ for i := 1 to 3 do writeln i next; }", "writeln"),
        ("{ readln(x); }", "("),
        ("{ readln 1; }", "1"),
        ("{ readln x,; }", ";"),
        ("{ writeln; }", ";"),
        ("{ writeln x,; }", ";"),
        ("{ writeln (x, y); }", ","),
        ("{ writeln 1 plus; }", ";"),
        ("{ writeln 1; } { writeln 2; }", "{"),
    ],
)
def test_rejects_invalid_syntax_at_unexpected_token(text, found):
    with pytest.raises(SyntacticError) as error:
        parse_text(text)

    assert error.value.token.text == found


@pytest.mark.parametrize(
    "text", ["", "{", "{ writeln", "{ writeln 1;", "{ begin writeln 1;"]
)
def test_reports_premature_eof(text):
    with pytest.raises(SyntacticError, match="Конец ввода") as error:
        parse_text(text)

    assert error.value.token is None


def test_error_reports_the_position_of_unexpected_lexeme():
    with pytest.raises(SyntacticError, match=r"Строка 3, столбец 5"):
        parse_text("{\n  writeln 1 plus\n    ;\n}")


def test_nearest_unmatched_if_takes_else():
    tree = parse_text("{ if (true) if (false) writeln 1 else writeln 2; }")
    conditions = [
        node
        for node in visit(tree)
        if isinstance(node, SyntaxNode) and node.rule == "условный"
    ]

    outer, inner = conditions
    assert not outer.children[-1].children
    assert inner.children[-1].children[0].text == "else"


def test_end_of_compound_statement_allows_outer_if_to_take_else():
    tree = parse_text("{ if (true) begin if (false) writeln 1 end else writeln 2; }")
    outer, inner = [
        node
        for node in visit(tree)
        if isinstance(node, SyntaxNode) and node.rule == "условный"
    ]

    assert outer.children[-1].children[0].text == "else"
    assert not inner.children[-1].children


def test_parenthesized_expression_and_operator_priorities_are_reflected_in_tree():
    tree = parse_text("{ writeln ~(a or b) mult c plus d EQ e; }")
    output = next(
        node
        for node in visit(tree)
        if isinstance(node, SyntaxNode) and node.rule == "вывод"
    )

    def operator_at_level(node):
        continuation = node.children[1]
        return continuation.children[0].children[0].text

    relation = output.children[1]
    addition = relation.children[0]
    multiplication = addition.children[0]
    negation = multiplication.children[0]
    grouped = negation.children[1]
    assert operator_at_level(relation) == "EQ"
    assert operator_at_level(addition) == "plus"
    assert operator_at_level(multiplication) == "mult"
    assert negation.children[0].text == "~"
    assert grouped.children[0].text == "("
    assert operator_at_level(grouped.children[1].children[0]) == "or"


def test_flat_expression_does_not_require_recursive_calls_per_term():
    operators = 1500
    tree = parse_text("{ writeln " + "1 plus " * operators + "1; }")

    assert (
        sum(isinstance(node, Token) and node.text == "plus" for node in visit(tree))
        == operators
    )


def test_reports_nesting_limit_separately_from_invalid_syntax():
    source = "{ writeln " + "~" * (sys.getrecursionlimit() + 1) + "true; }"

    with pytest.raises(NestingError, match="Слишком глубокая вложенность"):
        parse_text(source)


@pytest.mark.parametrize(
    ("source", "expected_exit", "output"),
    [
        ("{ writeln 1; }", 0, "Синтаксис корректен."),
        ("{ writeln 1 }", 1, "ожидали ';'"),
        ("{ writeln 8O; }", 1, "недопустимая запись числа"),
    ],
)
def test_cli_distinguishes_lexical_and_syntactic_results(
    tmp_path, source, expected_exit, output
):
    path = tmp_path / "program.txt"
    path.write_text(source, encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-m", "recognizer.parser", str(path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )

    assert result.returncode == expected_exit
    assert output in (result.stderr if expected_exit else result.stdout)
