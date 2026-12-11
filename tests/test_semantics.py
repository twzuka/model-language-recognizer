from pathlib import Path
import subprocess
import sys

import pytest

from recognizer.lexer import scan
from recognizer.parser import parse
from recognizer.semantics import BOOLEAN, INTEGER, REAL, SemanticError, analyze

ROOT = Path(__file__).resolve().parents[1]


def check(text, *, trace=False):
    return analyze(parse(scan(text).tokens), trace=trace)


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("01_area.txt", (("length", INTEGER), ("width", INTEGER), ("area", INTEGER))),
        ("02_numbers.txt", (("whole", INTEGER), ("fraction", REAL))),
        ("03_compare.txt", (("a", INTEGER), ("b", INTEGER), ("same", BOOLEAN))),
        ("04_for.txt", (("i", INTEGER), ("sum", INTEGER))),
        ("05_countdown.txt", (("n", INTEGER), ("limit", INTEGER))),
    ],
)
def test_coursework_examples_pass_all_stages(filename, expected):
    source = (ROOT / "examples" / filename).read_text(encoding="utf-8")
    result = check(source)

    assert (
        tuple((symbol.token.text, symbol.value_type) for symbol in result.identifiers)
        == expected
    )


@pytest.mark.parametrize(
    "program",
    [
        "{ whole : %; whole := 1; }",
        "{ fraction : !; fraction := 1; }",
        "{ fraction : !; fraction := 1.5; }",
        "{ flag : $; flag := true; }",
        "{ x : %; X : !; x := 1; X := x; }",
        "{ x : %; x := 1 plus 2 min 3 mult 4; }",
        "{ x : !; x := 1 plus 2.0 min 3 mult 4.0; }",
        "{ x : !; x := 5 div 2; x := 1.0 div 2; x := 2 div 1.0; x := 2.0 div 1.0; }",
        "{ b : $; b := 1 LT 2.0 EQ true; b := 1.0 GE 2; b := true NE false; }",
        "{ b : $; b := ~(true and false) or true; }",
        "{ b : $; b := ~~true; }",
        "{ b : $; readln b; writeln b, 2.5, 0; }",
        "{ i, n, d : %; readln n, d; for i := 1 to n step d writeln i next; }",
        "{ i : %; for i := 1 to 3 writeln i next; }",
        "{ a : %; if (true) a := 1 else a := 2; while (a GT 0) a := a min 1; }",
        "{ writeln 1; x : %; x := 2; }",
    ],
)
def test_accepts_compatible_types_and_declared_names(program):
    check(program)


@pytest.mark.parametrize(
    ("program", "found", "reason"),
    [
        ("{ x, x : %; }", "x", "повторное объявление"),
        ("{ x : %; x : !; }", "x", "повторное объявление"),
        ("{ x := 1; }", "x", "не объявлена"),
        ("{ x : %; x := y; }", "y", "не объявлена"),
        ("{ writeln x; x : %; }", "x", "не объявлена"),
        ("{ x : %; readln x, y; }", "y", "не объявлена"),
        ("{ writeln 1, x; }", "x", "не объявлена"),
        ("{ if (flag) writeln 1; }", "flag", "не объявлена"),
        ("{ if (true) writeln 1 else writeln x; }", "x", "не объявлена"),
        ("{ while (false) begin writeln x end; }", "x", "не объявлена"),
        ("{ x : %; x := 1.5; }", ":=", "нельзя присвоить"),
        ("{ x : %; x := 5 div 2; }", ":=", "нельзя присвоить"),
        ("{ x : %; x := 1 plus 2.0; }", ":=", "нельзя присвоить"),
        ("{ r : !; r := true; }", ":=", "нельзя присвоить"),
        ("{ b : $; b := 1; }", ":=", "нельзя присвоить"),
        ("{ writeln true plus 1; }", "plus", "не определена"),
        ("{ writeln 1 div false; }", "div", "не определена"),
        ("{ writeln true mult false; }", "mult", "не определена"),
        ("{ writeln true and 1; }", "and", "не определена"),
        ("{ writeln 1 or 0; }", "or", "не определена"),
        ("{ writeln 1 EQ true; }", "EQ", "не определена"),
        ("{ writeln true LT false; }", "LT", "не определена"),
        ("{ writeln 1 LT 2 LT 3; }", "LT", "не определена"),
        ("{ writeln ~1; }", "~", "требует тип"),
        ("{ if (1) writeln 1; }", "if", "логический тип"),
        ("{ while (1.5) writeln 1; }", "while", "логический тип"),
        ("{ for i := 1 to 3 writeln i next; }", "i", "не объявлена"),
        ("{ i : !; for i := 1 to 3 writeln i next; }", "i", "счётчик цикла"),
        ("{ i : $; for i := true to 3 writeln i next; }", "i", "счётчик цикла"),
        ("{ i : %; for i := 1.0 to 3 writeln i next; }", ":=", "нельзя присвоить"),
        ("{ i : %; for i := 1 to 3.0 writeln i next; }", "to", "граница цикла"),
        ("{ i : %; for i := 1 to 3 step true writeln i next; }", "step", "шаг цикла"),
        ("{ i : %; for i := 1 to 3 step 1.5 writeln i next; }", "step", "шаг цикла"),
        ("{ i : %; for i := 1 to 3 step x writeln i next; }", "x", "не объявлена"),
        ("{ i : %; for i := 1 to 3 writeln x next; }", "x", "не объявлена"),
    ],
)
def test_rejects_invalid_context_at_the_offending_lexeme(program, found, reason):
    with pytest.raises(SemanticError, match=reason) as error:
        check(program)

    assert error.value.token.text == found


def test_error_reports_source_position():
    with pytest.raises(SemanticError, match=r"Строка 3, столбец 7"):
        check("{\n x : %;\n x := y;\n}")


def test_type_stack_reduces_multiplication_before_addition():
    result = check("{ result : %; result := 1 plus 2 mult 3; }", trace=True)

    assert [step.stack for step in result.steps] == [
        (),
        ("%",),
        ("%", "plus"),
        ("%", "plus", "%"),
        ("%", "plus", "%", "mult"),
        ("%", "plus", "%", "mult", "%"),
        ("%", "plus", "%"),
        ("%",),
        (),
    ]
    assert result.steps[-3].action == "Свернуть % mult % → %"
    assert result.steps[-2].action == "Свернуть % plus % → %"


def test_type_stack_is_reset_between_expressions():
    result = check("{ writeln (1 plus 2.0), ~false, 1 EQ 2; }", trace=True)

    completed = [
        step for step in result.steps if step.action.startswith("Тип выражения")
    ]
    assert [step.action for step in completed] == [
        "Тип выражения ! снят со стека",
        "Тип выражения $ снят со стека",
        "Тип выражения $ снят со стека",
    ]
    assert all(step.stack == () for step in completed)
    assert check("{ writeln 1; }").steps == ()


def test_flat_expression_keeps_left_to_right_stack_reductions():
    source = "{ x : %; x := " + "1 plus " * 1500 + "1; }"

    assert check(source).identifiers[0].value_type is INTEGER


@pytest.mark.parametrize(
    ("source", "exit_code", "message"),
    [
        (
            "{ x : %; x := 1 plus 2 mult 3; }",
            0,
            "Программа прошла семантическую проверку.",
        ),
        ("{ x : %; x := 2.0; }", 1, "нельзя присвоить"),
        ("{ writeln 1 }", 1, "ожидали ';'"),
        ("{ writeln 8O; }", 1, "недопустимая запись числа"),
    ],
)
def test_cli_validates_all_stages_and_outputs_requested_tables(
    tmp_path, source, exit_code, message
):
    path = tmp_path / "program.txt"
    path.write_text(source, encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "recognizer.semantics",
            str(path),
            "--tables",
            "--trace",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )

    assert result.returncode == exit_code
    if exit_code:
        assert message in result.stderr
        assert result.stdout == ""
    else:
        assert message in result.stdout
        assert "1\tx\t1\t%" in result.stdout
        assert "div\t%\t%\t!" in result.stdout
        assert "Свернуть % mult % → %: [%, plus, %]" in result.stdout
