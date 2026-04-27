from pathlib import Path

import pytest
from typer.testing import CliRunner

from docrag.cli import app

runner = CliRunner()

FIXTURES = Path(__file__).parent / "fixtures"


def test_init_creates_db(docrag_home):
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 0
    assert (docrag_home / "store.db").exists()
    assert "Initialized" in result.stdout


def test_init_idempotent(docrag_home):
    runner.invoke(app, ["init"])
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 0


@pytest.mark.integration
def test_add_text_file(docrag_home):
    runner.invoke(app, ["init"])
    result = runner.invoke(app, ["add", str(FIXTURES / "sample.txt")])
    assert result.exit_code == 0
    assert "sample.txt" in result.stdout


@pytest.mark.integration
def test_add_glob(docrag_home):
    runner.invoke(app, ["init"])
    result = runner.invoke(app, ["add", str(FIXTURES / "sample.md"), str(FIXTURES / "sample.txt")])
    assert result.exit_code == 0


@pytest.mark.integration
def test_ask_with_no_documents(docrag_home):
    runner.invoke(app, ["init"])
    result = runner.invoke(app, ["ask", "anything"])
    assert result.exit_code != 0
    assert "rag add" in result.stdout


@pytest.mark.integration
def test_list_shows_added_documents(docrag_home):
    runner.invoke(app, ["init"])
    runner.invoke(app, ["add", str(FIXTURES / "sample.txt")])
    result = runner.invoke(app, ["list"])
    assert result.exit_code == 0
    assert "sample.txt" in result.stdout


@pytest.mark.integration
def test_remove_purges_document(docrag_home):
    runner.invoke(app, ["init"])
    runner.invoke(app, ["add", str(FIXTURES / "sample.txt")])
    result = runner.invoke(app, ["remove", str(FIXTURES / "sample.txt")])
    assert result.exit_code == 0
    listed = runner.invoke(app, ["list"])
    assert "sample.txt" not in listed.stdout
