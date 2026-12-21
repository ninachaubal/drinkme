"""`drinkme --help`: the overview names every verb the parser takes, and
points at the flag and environment-variable reference."""

import re

import pytest

from drinkme import cli


def _help(capsys) -> str:
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    return capsys.readouterr().out


def test_the_overview_names_every_verb(capsys):
    out = _help(capsys)
    # argparse's usage line lists the subparsers it was given: {bench,serve,...}
    verbs = re.search(r"\{([a-z,]+)\}", out).group(1).split(",")
    assert {"serve", "pack", "check", "verify", "bench", "publish", "bootstrap"} <= set(verbs)
    lines = out.splitlines()
    for verb in verbs:
        assert any(line.startswith(f"{verb} ") for line in lines), verb


def test_the_help_points_at_the_reference(capsys):
    out = _help(capsys)
    assert "docs/cli.md (#environment-variables)" in out
    assert "THE verb" not in out and "child interpreter" not in out
