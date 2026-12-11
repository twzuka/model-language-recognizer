import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
ERROR_CASES = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))
EXAMPLES = sorted((ROOT / "examples").glob("*.txt"))


def run_recognizer(source, *options):
    return subprocess.run(
        [sys.executable, "-m", "recognizer", str(source), *options],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("source", EXAMPLES, ids=lambda source: source.stem)
def test_recognizer_accepts_coursework_program(source):
    result = run_recognizer(source)

    assert result.returncode == 0
    assert result.stdout.strip() == "Программа прошла семантическую проверку."
    assert result.stderr == ""


@pytest.mark.parametrize("case", ERROR_CASES, ids=lambda case: Path(case["file"]).stem)
def test_recognizer_identifies_check_stage_and_reason(case):
    result = run_recognizer(FIXTURES / case["file"])

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.startswith(case["category"] + ". ")
    assert case["detail"] in result.stderr


@pytest.mark.parametrize("content", [None, b"\xff"])
def test_recognizer_reports_file_read_failure(tmp_path, content):
    source = tmp_path / "test.txt"
    if content is not None:
        source.write_bytes(content)

    result = run_recognizer(source)

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.startswith("Ошибка чтения файла.")
