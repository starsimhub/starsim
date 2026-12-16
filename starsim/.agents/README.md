# Starsim's AI skills

What Starsim gives AI coding agents (Claude Code, Codex, and others), installed with Starsim, so that an agent always has the skills for the version in use. Facts about Starsim belong in the docs, which are tested and read by people too; a skill says how to work with Starsim and which pages to read.

- `skills/`: the skills, in the layout that tools for reading skills from installed packages look for (e.g. `uvx library-skills --claude`)
  - `starsim/`: what an agent reads first: how to write, check, and run a Starsim model
  - `convert-model/`: importing a model from another framework or exporting one to it, with notes on each in `references/`
  - `migrate-starsim3/`: rewriting Starsim v3 code for Starsim v4
- `meta-skill/starsim/`: the short skill that `starsim ai install --global` installs for all projects, which loads the skills above from the project's Starsim (`starsim ai show`). It is kept out of `skills/` so that those tools don't list it.

`starsim init ai` (or `starsim ai install`) links the skills into a project, and the other `starsim` commands suggest that where an AI coding agent is installed and has no skills; `import starsim` run by an agent with no skills prints a note pointing it to `starsim ai show` and `starsim help` (`starsim ai off` stops both, or `STARSIM_SKILL_NOTE=0`). The commands are in `starsim_cli/ai.py`. The user guide's [AI coding agents](../../docs/user_guide/intro_ai.qmd) page tells users how to set them up and use them.
