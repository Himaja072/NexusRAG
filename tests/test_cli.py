import pytest

from nexusrag.cli import build_parser, main


def test_parser_requires_a_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_version_flag_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as excinfo:
        build_parser().parse_args(["--version"])
    assert excinfo.value.code == 0
    assert "nexusrag" in capsys.readouterr().out


def test_ask_command_prints_answer_and_citations(capsys):
    exit_code = main(["ask", "What was Acme's total revenue in 2024?", "--role", "employee"])
    out = capsys.readouterr().out
    assert "482.3" in out
    assert "Sources" in out
    assert "confidence=" in out
    assert exit_code == 0


def test_ask_command_refuses_off_topic_question(capsys):
    exit_code = main(["ask", "What is the capital of France?", "--role", "employee"])
    out = capsys.readouterr().out
    assert "could not find enough evidence" in out.lower()
    assert exit_code == 2


def test_ask_command_respects_role_boundaries(capsys):
    exit_code = main(["ask", "How many days of paid time off do employees get?", "--role", "employee"])
    assert exit_code == 2
    capsys.readouterr()
    assert main(["ask", "How many days of paid time off do employees get?", "--role", "hr"]) == 0
