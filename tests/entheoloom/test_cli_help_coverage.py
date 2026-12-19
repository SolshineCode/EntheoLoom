"""Every command is listed and explained, and every option a command accepts is named in its `help COMMAND`.

Options of the programs a command wraps are read from their own argparse parsers (cli.parser_options), so a new flag
shows up in the help by itself. Commands that read their options by hand are checked against the option names written
in their own code."""
import inspect
import re

import pytest

from entheoloom import cli

OPTION = re.compile(r"""["'](--[a-z][a-z0-9-]*)["']""")


def _help(name, capsys):
    capsys.readouterr()
    assert cli.main(["help", name]) == 0
    return capsys.readouterr().out


def test_every_command_is_in_the_main_list_under_its_group(capsys):
    capsys.readouterr()
    assert cli.main(["help"]) == 0
    out = capsys.readouterr().out
    for name, c in cli.COMMANDS.items():
        assert re.search(rf"^  {re.escape(name)}\s+{re.escape(c.summary)}$", out, re.M), name
        assert f"\n{c.group}\n" in out, c.group


def test_every_command_has_help_text(capsys):
    for name, c in cli.COMMANDS.items():
        out = _help(name, capsys)
        assert out.startswith(c.usage) and c.summary in out, name


def test_the_new_commands_sit_in_sensible_groups():
    g = {n: c.group for n, c in cli.COMMANDS.items()}
    assert g["demo-pilot"] == g["report-card"] == "Record and check"
    assert g["model-bench"] == g["model"] == "Set up and check"
    assert g["lean"] == "Lean Mode" and g["bake"] == g["lean-pack"] == "Lean Mode"
    assert g["ctl"] == "Perform"


@pytest.mark.parametrize("name", sorted(n for n, c in cli.COMMANDS.items() if cli.command_target(n)))
def test_every_argparse_option_is_in_the_commands_help(name, capsys):
    opts = cli.parser_options(name)
    assert opts, f"{name}: no parser found for {cli.command_target(name)}"
    out = _help(name, capsys)
    for sub, flags in opts.items():
        for flag in flags:
            assert flag in out, f"{name} {sub or ''}: {flag} is not in `entheoloom help {name}`"


@pytest.mark.parametrize("name", sorted(n for n, c in cli.COMMANDS.items() if not cli.command_target(n)))
def test_every_hand_read_option_is_in_the_commands_help(name, capsys):
    src = inspect.getsource(cli.COMMANDS[name].run)
    for helper in cli.HELPERS.get(name, ()):
        src += inspect.getsource(helper)
    out = _help(name, capsys)
    for flag in sorted(set(OPTION.findall(src)) - {"--help"}):
        assert flag in out, f"{name}: {flag} is read by the code but not in `entheoloom help {name}`"


def test_demo_pilot_help_names_the_merged_features(capsys):
    out = _help("demo-pilot", capsys)
    for flag in ("--model", "--no-constrained", "--vision", "--vision-model", "--offline", "--fps", "--size"):
        assert flag in out, flag
    assert "--no-vsync" in out                             # why recordings are smooth behind other windows


def test_no_stale_option_names_in_any_help(capsys):
    for name in cli.COMMANDS:
        out = _help(name, capsys)
        assert "--record-seconds N records" not in out
