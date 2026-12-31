# Help build FRIDAY

Thank you for looking here. You don't have to write code to help.

## Easy ways to help

- **Try her and tell us how it went**, above all on a graphics card or a Linux we have not tested.
  Post it in [Discussions](https://github.com/shivam-9090/project-friday/discussions).
- **Report a bug** with the [bug form](https://github.com/shivam-9090/project-friday/issues/new?template=bug_report.yml).
- **Pick a starter task**: [good first issues](https://github.com/shivam-9090/project-friday/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
  and [help wanted](https://github.com/shivam-9090/project-friday/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22).
  Write a comment on it first, so two people don't do the same work.

For a big change, open an issue before you start. It would be sad to turn down a week of your work.

## Change the code

```bash
git clone https://github.com/YOUR-NAME/project-friday.git && cd project-friday   # your fork
./install.sh                      # sets her up inside this folder
uv sync --extra realtime          # developer tools, one time
git switch -c my-change
```

[AGENTS.md](AGENTS.md) shows where everything is. It is written for AI agents, but it is a good
map for people too.

Run the tests that belong to your change:

```bash
.venv/bin/python -m pytest tests/test_x.py
```

Tests use their own database, so they never touch real memories. Run one test session at a time.

## Rules that keep people safe

- **She asks before risky things.** Every tool has a risk level, R0 to R3. A new tool that changes
  something outside FRIDAY must be R2 or higher. See `friday_core/kernel/policy.py`.
- **Local first.** Nothing may send a person's voice, screen or memory to the internet. If a
  feature goes online, say so in the README table and give it an off switch.
- **No private files.** `.env`, `persona/`, `vault/`, `agenda/` and `friday-notes/` stay out of commits.

## Send it

Open a pull request with what changed, why, and how you checked it. A screenshot or a short clip
helps for anything you can see or hear. One change per pull request, please.

AI-written code is fine here. You are still the author: run it, read it, and be ready to explain it.

Please also read the [code of conduct](CODE_OF_CONDUCT.md).
