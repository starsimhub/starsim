# The `starsim` command

The `starsim` command, installed with Starsim. It is apart from the package so that it starts without importing Starsim; `starsim --help` lists the commands.

| File | Commands |
|---|---|
| `__init__.py` | The command itself, and `starsim init` |
| `ai.py` | `starsim ai` and `starsim init ai`: the skills for AI coding agents |
| `build.py` | `starsim init compile` (compiling the kernels) and `starsim init dev` (setting up a clone for development) |
| `convert.py` | `starsim convert`, `starsim import`, and `starsim export` (the conversion itself is `ss.converters`) |
| `help.py` | `starsim help <term>`: looking things up in the docs |
