from pathlib import Path
import subprocess
import sys

import pytest

from recognizer.lexer import LexicalError, Table, TokenKind, scan

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("0", TokenKind.INTEGER),
        ("249", TokenKind.INTEGER),
        ("25D", TokenKind.INTEGER),
        ("29d", TokenKind.INTEGER),
        ("101B", TokenKind.INTEGER),
        ("0b", TokenKind.INTEGER),
        ("17o", TokenKind.INTEGER),
        ("707O", TokenKind.INTEGER),
        ("0AfH", TokenKind.INTEGER),
        ("9h", TokenKind.INTEGER),
        ("1Bh", TokenKind.INTEGER),
        ("12DDh", TokenKind.INTEGER),
        ("8B2H", TokenKind.INTEGER),
        ("1EH", TokenKind.INTEGER),
        ("1E2H", TokenKind.INTEGER),
        ("1D0H", TokenKind.INTEGER),
        (".5", TokenKind.REAL),
        ("0.0", TokenKind.REAL),
        ("1E2", TokenKind.REAL),
        ("1e-3", TokenKind.REAL),
        ("21e+0", TokenKind.REAL),
        ("2.5e+1", TokenKind.REAL),
        (".1E-2", TokenKind.REAL),
    ],
)
def test_recognizes_numeric_literal_as_one_token(text, kind):
    result = scan(text)

    assert [(token.text, token.kind, token.code) for token in result.tokens] == [
        (text, kind, (3, 1))
    ]
    assert result.numbers == (text,)


@pytest.mark.parametrize(
    "text",
    [
        "102B",
        "8o",
        "7X",
        "12AB",
        "1e",
        "1e+",
        ".",
        "3.",
        "2..3",
        "1e+2H",
        "101b2",
        "18O",
        "1e2e3",
        "1.2d",
        "9H0",
        "8B",
        "93O",
        "1E+.",
        "2.1e-H",
    ],
)
def test_rejects_entire_malformed_numeric_literal(text):
    with pytest.raises(LexicalError, match="недопустимая запись числа") as error:
        scan("  " + text)

    assert (error.value.line, error.value.column) == (1, 3)
    assert repr(text) in str(error.value)


def test_word_lookup_is_case_sensitive_and_uses_the_whole_word():
    result = scan("readln readln2 NE Ne near true True afH beginX plus or")

    assert [token.text for token in result.tokens] == [
        "readln",
        "readln2",
        "NE",
        "Ne",
        "near",
        "true",
        "True",
        "afH",
        "beginX",
        "plus",
        "or",
    ]
    assert [token.text for token in result.tokens if token.kind is TokenKind.WORD] == [
        "readln",
        "NE",
        "true",
        "plus",
        "or",
    ]
    assert result.identifiers == ("readln2", "Ne", "near", "True", "afH", "beginX")


def test_interns_identifiers_and_numeric_spellings_in_first_seen_order():
    result = scan("{ x : %; x := 10; y := 10D plus 10; writeln x, y; }")

    assert result.identifiers == ("x", "y")
    assert result.numbers == ("10", "10D")
    assert [
        token.code for token in result.tokens if token.table == Table.IDENTIFIERS
    ] == [(4, 1), (4, 1), (4, 2), (4, 1), (4, 2)]
    assert [token.code for token in result.tokens if token.table == Table.NUMBERS] == [
        (3, 1),
        (3, 2),
        (3, 1),
    ]
    for token in result.tokens:
        assert result.tables()[token.table][token.index - 1] == token.text


def test_recognizes_colon_and_assignment_as_distinct_delimiters():
    result = scan("{ x:%; x:=~(y); r:!; b:$; writeln r,b; }")

    assert [
        token.text for token in result.tokens if token.kind is TokenKind.DELIMITER
    ] == [
        "{",
        ":",
        "%",
        ";",
        ":=",
        "~",
        "(",
        ")",
        ";",
        ":",
        "!",
        ";",
        ":",
        "$",
        ";",
        ",",
        ";",
        "}",
    ]


def test_ignores_comments_and_tracks_coordinates_after_crlf():
    result = scan("x/**/y /* строка\r\n***/ z\rw")

    assert [(token.text, token.line, token.column) for token in result.tokens] == [
        ("x", 1, 1),
        ("y", 1, 6),
        ("z", 2, 6),
        ("w", 3, 1),
    ]


def test_comment_closes_at_first_closing_delimiter():
    result = scan("/* до первого закрытия: /* */ readln x")

    assert [token.text for token in result.tokens] == ["readln", "x"]


def test_rejects_unclosed_comment_at_its_opening():
    with pytest.raises(LexicalError, match="незакрытый комментарий") as error:
        scan("{\n  /* нет закрывающего разделителя\n")

    assert (error.value.line, error.value.column) == (2, 3)


@pytest.mark.parametrize("character", ["@", "/", "*", "=", "_", "+", "-", "Я", "١"])
def test_reports_invalid_character_and_its_position(character):
    with pytest.raises(LexicalError, match="недопустимый символ") as error:
        scan("writeln 1;\n  " + character)

    assert (error.value.line, error.value.column) == (2, 3)
    assert repr(character) in str(error.value)


def test_returns_empty_lexeme_stream_for_only_trivia():
    assert scan(" \t/**/\n").tokens == ()


@pytest.mark.parametrize(
    ("filename", "numbers", "identifiers"),
    [
        ("01_area.txt", (), ("length", "width", "area")),
        (
            "02_numbers.txt",
            ("101B", "17o", "25D", "0AfH", ".5", "2.5e+1", "1E-3", "2E2"),
            ("whole", "fraction"),
        ),
        ("03_compare.txt", ("0",), ("a", "b", "same")),
        ("04_for.txt", ("0", "1", "5", "2", "6"), ("i", "sum")),
        ("05_countdown.txt", ("2", "1"), ("n", "limit")),
    ],
)
def test_coursework_examples_scan(filename, numbers, identifiers):
    source = (ROOT / "examples" / filename).read_text(encoding="utf-8")
    result = scan(source)

    assert result.numbers == numbers
    assert result.identifiers == identifiers
    assert result.tokens[0].text == "{"
    assert result.tokens[-1].text == "}"


def test_cli_prints_pairs_and_optionally_tables(tmp_path):
    source = tmp_path / "example.txt"
    source.write_text("{ writeln 1; }", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-m", "recognizer.lexer", str(source), "--tables"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[0] == "(2,1) (1,11) (3,1) (2,7) (2,2)"
    assert "Таблица 3\n1\t1\n" in result.stdout


def test_cli_reports_error_to_stderr_and_exits_unsuccessfully(tmp_path):
    source = tmp_path / "bad.txt"
    source.write_text("{\n writeln 8O;\n}", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-m", "recognizer.lexer", str(source)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert "Строка 2, столбец 10" in result.stderr
    assert "8O" in result.stderr
