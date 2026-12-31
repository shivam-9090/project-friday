# Guide for AI coding agents

You are probably here because someone pasted the setup prompt from the README and
wants you to get FRIDAY running on their computer. Follow this file in order.

## Ground rules

- Tell the user what you are about to do before each step, in one short sentence.
- Never run `sudo` yourself. Show the command and let the user run it.
- Ask before downloading a model. Say its size first (table below).
- Never print, paste or commit the contents of `.env`. It holds this computer's keys.
- Do not turn on `tools.allow_shell`, the `docker` or `github` add-ons, or
  `AUTO_APPROVE_R3` unless the user asks for exactly that.
- Do not change `API_HOST` away from `127.0.0.1` during setup.
- If a step fails, read the error and fix the cause. Do not skip the step.

## Set it up

On Ubuntu 24.04 or newer and Debian 13, a person can also install the `.deb` from the releases page and open
FRIDAY from the apps menu. It runs the same steps. Then her folder is
`~/.local/share/project-friday`, and `project-friday doctor` is the health report.

1. **Look first.** This changes nothing:

   ```bash
   ./install.sh --check
   ```

   It prints ✓ for what is ready and ✗ with an exact command for what is missing.
   Help the user with every ✗, then run it again until there are none.

2. **Agree on the model.** `--check` names the one it picked from the graphics memory:

   | Graphics memory | Setup | Model | Download |
   |---|---|---|---|
   | 20 GB or more | full | `gpt-oss:20b` | 13.8 GB + 3.2 GB for vision |
   | 10 to 20 GB | mid | `qwen3.5:9b` | 6.6 GB + 3.2 GB for vision |
   | less, or no NVIDIA card | small | `qwen3.5:4b` | 3.3 GB |

   Python packages need several more GB. Another Ollama model that supports tools works
   with `./install.sh --model NAME`.

3. **Install.** Safe to run again if it stops halfway:

   ```bash
   ./install.sh
   ```

4. **Start her.** This keeps running, so use a separate terminal or a background task:

   ```bash
   ./start-friday.sh
   ```

   The first start downloads the hearing and voice models and can take several minutes.

5. **Check that it works.** In another terminal:

   ```bash
   curl -s http://127.0.0.1:8000/health/live     # the control plane answers
   ./doctor.sh                                   # the full health report
   ```

   Then ask the user to type `what time is it?` in the window. When she answers, setup
   is done. After that they can say "hey friday" out loud.

## When something goes wrong

| What you see | Cause and fix |
|---|---|
| `An older FRIDAY database exists` | A Docker volume from an earlier install. Get the old `.env` back. Do not delete the volume without asking: it holds the user's memories. |
| Port 5432, 6379, 8000 or 8766 is busy | Another program uses it. Find it with `ss -ltnp`, then ask the user. |
| `backend offline` in the window | The backend is still loading, or it stopped. Read the terminal of `start-friday.sh`. |
| She answers in text but there is no sound | Run `./doctor.sh` and look at the audio part. |
| Out of memory on the graphics card | Pick a smaller model in `backend/config.local.yaml`, or set `stt.model: small`. |
| Very slow replies | The model runs on the processor. See `ollama ps`. |

## Where things are

| Path | What it is |
|---|---|
| `backend/config.yaml` | All settings, with comments. Shared, so do not put personal values here. |
| `backend/config.local.yaml` | This computer's settings. Overrides the file above. Ignored by git. |
| `.env` | Keys and ports. Ignored by git. |
| `backend/friday/` | Voice loop: hearing, speaking, vision, tools, memory |
| `friday_core/` | Shared core: turns, permissions, jobs, database |
| `apps/api/` | Control plane on port 8000 and the web dashboard |
| `frontend/` | The desktop window (PySide6 + QML) |
| `mobile/` | Android app (Kotlin), experimental |
| `packaging/linux/` | The `.deb` package: `./packaging/linux/build-deb.sh` |
| `persona/soul.md` | How she talks and behaves |
| `skills/` | How-tos she can follow, one markdown file each |

## Changing the code

- Install the developer tools once: `uv sync --extra realtime`
- Run the tests that belong to your change: `.venv/bin/python -m pytest tests/test_x.py`
  Tests use a database of their own (`friday_test`), so they never touch real memories. Run one test session at a time.
- Every tool has a risk level, R0 to R3. A new tool that changes something outside
  FRIDAY must be R2 or higher, so she asks first. See `friday_core/kernel/policy.py`.
- `persona/`, `vault/`, `agenda/` and `friday-notes/` fill up with private notes while
  she runs. Git ignores them. Keep it that way.
- Some comments mention planning notes such as `first.talk.md`. Those were private
  working notes and are not part of this repository.
