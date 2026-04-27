from typer.testing import CliRunner

from docrag.cli import app

runner = CliRunner()


def test_init_creates_db(docrag_home):
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 0
    assert (docrag_home / "store.db").exists()
    assert "Initialized" in result.stdout


def test_init_idempotent(docrag_home):
    runner.invoke(app, ["init"])
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 0
