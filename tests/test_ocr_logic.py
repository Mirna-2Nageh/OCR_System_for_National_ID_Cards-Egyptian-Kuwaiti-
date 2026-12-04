import ast
import re
from datetime import datetime, date
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "app.py"

tree = ast.parse(SOURCE.read_text())

functions = {
    "normalize_digits",
    "only_digits",
    "clean_arabic",
    "extract_date",
}

nodes = []

for node in tree.body:
    if isinstance(node, ast.Assign):
        if any(
            isinstance(t, ast.Name) and t.id == "AR2EN"
            for t in node.targets
        ):
            nodes.append(node)

    elif isinstance(node, ast.FunctionDef):
        if node.name in functions:
            nodes.append(node)

    elif isinstance(node, ast.ClassDef):
        if node.name == "IDLogic":
            nodes.append(node)

namespace = {
    "re": re,
    "datetime": datetime,
    "date": date,
}

module = ast.Module(body=nodes, type_ignores=[])
exec(compile(module, str(SOURCE), "exec"), namespace)

normalize_digits = namespace["normalize_digits"]
only_digits = namespace["only_digits"]
clean_arabic = namespace["clean_arabic"]
extract_date = namespace["extract_date"]
IDLogic = namespace["IDLogic"]


def test_arabic_digit_normalization():
    assert normalize_digits("١٢٣٤٥") == "12345"


def test_mixed_digit_normalization():
    assert normalize_digits("12٣٤") == "1234"


def test_numeric_extraction():
    assert only_digits("A12-B34") == "1234"


def test_arabic_text_cleaning():
    assert clean_arabic("ABC اختبار XYZ") == "اختبار"


@pytest.mark.parametrize("value", [
    "2000-02-29",
    "2000/02/29",
    "٢٠٠٠-٠٢-٢٩",
    "20000229",
])
def test_valid_date_formats(value):
    assert extract_date(value) == "29/02/2000"


@pytest.mark.parametrize("value", [
    "2001-02-29",
    "2000-02-31",
    "2000-13-01",
    "",
    "invalid",
])
def test_invalid_dates(value):
    assert extract_date(value) == ""


@pytest.mark.parametrize("value", [
    "",
    "123",
    "0" * 14,
    "9" * 14,
    "3" + "00" + "13" + "01" + "0" * 7,
    "3" + "01" + "02" + "29" + "0" * 7,
    "3" + "99" + "01" + "01" + "0" * 7,
])
def test_invalid_id_structure(value):
    assert IDLogic.parse(value)["valid"] is False
