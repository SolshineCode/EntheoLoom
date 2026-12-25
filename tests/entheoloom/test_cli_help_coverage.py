"""Every command is listed and explained, and every option a command accepts is named in its `help COMMAND`.

Options of the programs a command wraps are read from their own argparse parsers (cli.parser_options), so a new flag
shows up in the help by itself. Commands that read their options by hand are checked against the option names written
in their own code."""
import inspect
import re

import pytest

from entheoloom import cli, ctl, lean_tools

OPTION = re.compile(r"""["'](--[a-z][a-z0-9-]*)["']""")

# the functions besides the command's own that read more of its options
HELPERS = {"library": (cli.set_origin,), "model": (cli.use_model,), "lean": (lean_tools.report, lean_tools.main, lean_tools._preset_name),
           "ctl": (ctl.main, ctl.split_globals, ctl.connect, ctl.cmd_watch)}

PASSED_ON = {"check": {"--base"}}           # not an option of the command: it hands this to `rig picture` itself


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
    for helper in HELPERS.get(name, ()):
        src += inspect.getsource(helper)
    out = _help(name, capsys)
    for flag in sorted(set(OPTION.findall(src)) - {"--help"} - PASSED_ON.get(name, set())):
        assert flag in out, f"{name}: {flag} is read by the code but not in `entheoloom help {name}`"


def test_demo_pilot_help_names_the_merged_features(capsys):
    out = _help("demo-pilot", capsys)
    for flag in ("--model", "--no-constrained", "--vision", "--vision-model", "--offline", "--fps", "--size"):
        assert flag in out, flag
    assert "--no-vsync" in out                             # why recordings are smooth behind other windows


def test_every_wrapped_program_can_be_started():
    """The commands that hand over to another module name one with a main (`rig` once named a package without)."""
    import importlib
    for name, rows in cli.TARGETS.items():
        for _label, module, _sub in rows:
            assert callable(getattr(importlib.import_module(module), "main", None)), (name, module)
    wrapped = cli.COMMANDS["rig"].run.__closure__
    assert "stage.rig.__main__" in [c.cell_contents for c in wrapped]


def test_check_is_the_checks_before_a_show_and_alone_still_the_doctor(monkeypatch, capsys):
    """`check` was the short name for doctor before it was a command of its own, and then hid that command."""
    got = []
    monkeypatch.setitem(cli.COMMANDS, "check", cli.COMMANDS["check"]._replace(run=lambda a: got.append(("check", a)) or 0))
    monkeypatch.setitem(cli.COMMANDS, "doctor", cli.COMMANDS["doctor"]._replace(run=lambda a: got.append(("doctor", a)) or 0))
    for argv in (["check", "speed"], ["check"], ["check", "--json"]):
        assert cli.main(argv) == 0
    assert got == [("check", ["speed"]), ("doctor", []), ("doctor", ["--json"])]
    assert "flicker" in _help("check", capsys)
