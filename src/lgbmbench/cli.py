"""The `lgbmbench` command: one subcommand per module, each with its own --help."""
import importlib
import sys

COMMANDS = {
    "run": ("lgbmbench.bench", "measure a campaign: uv run lgbmbench run campaigns/smoke.toml"),
    "report": ("lgbmbench.report", "render results/ as Markdown pages"),
    "figures": ("lgbmbench.figures", "plot speed-up against setup time for one machine and campaign"),
    "catalog": ("lgbmbench.catalog", "list the catalog's models"),
    "rows": ("lgbmbench.data", "build models' input rows from their source data and record their hashes"),
}


def usage():
    width = max(map(len, COMMANDS))
    return "usage: lgbmbench <command> [options]\n\n" + "\n".join(
        f"  {name:{width}}  {help_}" for name, (_, help_) in COMMANDS.items())


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print(usage())
        return 0
    if argv[0] not in COMMANDS:
        print(f"unknown command {argv[0]!r}\n\n{usage()}", file=sys.stderr)
        return 2
    module = importlib.import_module(COMMANDS[argv[0]][0])
    return module.main(argv[1:], prog=f"lgbmbench {argv[0]}") or 0
