<h1 align="center">Project Friday</h1>

<p align="center">
  <b>I built Iron Man's FRIDAY for Linux. She runs on your PC, with no API key.</b><br>
  Say "hey friday". She listens, answers out loud, remembers you, sees your screen when you ask, and gets things done.
</p>

<p align="center">
  <a href="https://github.com/shivam-9090/project-friday/releases/latest"><img alt="Newest release" src="https://img.shields.io/github/v/release/shivam-9090/project-friday?color=46e6ff"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-46e6ff"></a>
  <img alt="Runs on Linux" src="https://img.shields.io/badge/runs%20on-Linux-46e6ff">
  <img alt="No API key needed" src="https://img.shields.io/badge/API%20key-not%20needed-46e6ff">
</p>

<p align="center">
  <a href="#download"><b>Download</b></a> ·
  <a href="#or-let-your-ai-set-it-up">Let your AI install it</a> ·
  <a href="#what-she-can-do">What she can do</a> ·
  <a href="#what-you-need">What you need</a> ·
  <a href="#what-stays-on-your-computer">Privacy</a> ·
  <a href="https://github.com/shivam-9090/project-friday/discussions">Ask a question</a>
</p>

https://github.com/user-attachments/assets/8b671123-313e-4b84-9af9-8ac540fcb4fa

<p align="center">
  🔊 <b>Turn the sound on.</b> The question is a test voice. Her voice, her answer and the wait are real,
  recorded on an RTX 5090.
</p>

<p align="center">Do you like her? A ⭐ helps other people find her.</p>

## Download

| | File | What you get |
|---|---|---|
| **Ubuntu 24.04 or newer, Debian 13** | [`project-friday_0.1.2_all.deb`](https://github.com/shivam-9090/project-friday/releases/latest) | FRIDAY in your apps menu |
| **Android 8 or newer** | [`friday-companion-0.1.2.apk`](https://github.com/shivam-9090/project-friday/releases/latest) | The phone app, [experimental](#phone-app). It needs the desktop version |

Download the `.deb`, then:

```bash
sudo apt install ~/Downloads/project-friday_0.1.2_all.deb
```

Open **FRIDAY** from your apps menu, or run `project-friday`. The file is small because the first
start does the big part: it checks your computer, tells you exactly what is missing, and asks
before it downloads anything. After that she opens directly.

Your settings and her memory are in `~/.local/share/project-friday`. An update keeps them, and
`sudo apt remove project-friday` leaves them there too.

## Or start from the code

```bash
git clone https://github.com/shivam-9090/project-friday.git && cd project-friday
./install.sh
./start-friday.sh
```

`install.sh` looks at your computer, picks an AI model that fits your graphics card, and sets
everything up inside this folder. It never uses `sudo`. If something is missing, it prints the
exact command and stops. To only look and change nothing, run `./install.sh --check`.

Then say **"hey friday, what time is it?"** or type it in the window.

## Or let your AI set it up

Open **Claude Code, Codex, Gemini CLI, Cursor** or any other AI that can run commands on your
computer, and paste this:

```text
Set up Project Friday on this computer for me:
https://github.com/shivam-9090/project-friday

1. Clone it into ~/project-friday. If this folder is already the repo, use it.
2. Read AGENTS.md in the repo and follow its setup steps in order.
3. Run ./install.sh --check first and tell me in plain words what is missing.
4. Never run sudo yourself. Show me the command and wait until I have run it.
5. Before downloading an AI model, tell me its size and ask me.
6. Start her, check that http://127.0.0.1:8000/health/live answers, then tell me
   what to say to try her out.

If a step fails, find the cause and fix it. Do not skip it.
```

## What she can do

| | Try saying |
|---|---|
| **Talk** and keep the conversation going without the wake word | "hey friday, I'm stuck on a bug" |
| **Remember** you, in notes you can open and edit | "remember that my exam is on Friday" |
| **See** your screen or camera, only when you ask | "what does this error on my screen mean?" |
| **Plan** your day with goals, tasks, reminders and a focus timer | "remind me to call mom at 6" |
| **Search** the web, read pages, find and play videos | "find a good video about black holes" |
| **Open** apps and websites | "open spotify" |
| **Write code** and test it until it works | "write a script that renames my photos by date" |
| **Learn** new how-tos and follow them later | "learn how to set up my project" |
| **Use add-ons** (MCP): weather, web pages and a calculator are on; files, browser, git and more are one line away | "will it rain tomorrow?" |

<p align="center">
  <img src="docs/images/states.gif" alt="The reactor is cyan while she listens, amber while she thinks and green while she speaks" width="720">
</p>

## What you need

- **Linux.** Built and tested on Ubuntu. Windows and macOS are not supported yet.
- **[Docker](https://docs.docker.com/engine/install/)** for her memory, **[Ollama](https://ollama.com/download)** for the AI model, and **[uv](https://docs.astral.sh/uv/getting-started/installation/)** for Python.
- A microphone and speakers. Node.js is optional, for the browser and file add-ons.
- An internet connection for the install. Python packages alone are about 3.5 GB to download.

The installer chooses by the memory of your NVIDIA graphics card:

| Graphics memory | Model it picks | Model download | Tested? |
|---|---|---|---|
| 20 GB or more | `gpt-oss:20b` + screen vision | 17 GB | Yes, on an RTX 5090 |
| 10 to 20 GB | `qwen3.5:9b` + screen vision | 10 GB | Not yet |
| Less, or none | `qwen3.5:4b`, no vision | 3.3 GB | Not this one. Another 4B model worked, but it made things up and repeated itself. Slow without a graphics card |

Want another one? `./install.sh --model NAME` takes any Ollama model that supports tools.
If you try the untested rows, please [tell us how it went](https://github.com/shivam-9090/project-friday/discussions).

## How it works

<p align="center">
  <img src="docs/images/how-it-works.svg" alt="Your voice, typing or phone goes to the control plane on your computer. It uses the local model, memory and tools, and asks you before risky actions." width="100%">
</p>

One program, the control plane, runs every turn, so the voice, the window and the phone all
share the same memory and the same rules. More detail:
[processes](infra/systemd/README.md) · [window and API](docs/ui-connections.md) ·
[memory](docs/memory-retention.md) · [how it was built](docs/journey.md)

## What stays on your computer

Your voice, the AI model, her memory and what she sees on your screen are all handled locally.
There is no account and no API key.

These things do use the internet:

| What | Where it goes | Turn it off |
|---|---|---|
| Web search and reading pages | DuckDuckGo and the page itself | `web: {enabled: false}` |
| Reading up on a topic by herself, up to 6 times a day | Same as above | `exploration: {enabled: false}` |
| Videos | YouTube | Don't ask for them |
| Add-ons | Weather goes to Open-Meteo. Add-ons are downloaded on first use. | `mcp: {enabled: false}` |
| Models and voices | Downloaded once from Ollama, Hugging Face and GitHub | |

Everything she learns is saved in `persona/`, `vault/`, `agenda/` and `friday-notes/`. Git
ignores these folders, so your private notes don't end up in a commit.

## Is it safe?

She can act on your computer, so she has limits:

- **She asks first** before she calls or texts someone, writes and runs code, changes files
  through an add-on, or changes a git repository.
- **Terminal commands are off.** So are the Docker and GitHub add-ons. You turn them on yourself.
- **Only this computer can reach her** until you change that for your phone.
- **Your keys are random** and are made during the install.

She is still an AI model and makes mistakes. Check important things yourself, and don't give her
access you would not give a new helper.

## Make her yours

Put your changes in `backend/config.local.yaml`. It overrides
[`backend/config.yaml`](backend/config.yaml), where every setting is explained.

```yaml
wake_word: computer
tts:
  kokoro_voice: bf_emma     # a British voice
chief:
  morning_brief_at: "07:30"
mcp:
  servers:
    git: {enabled: true}    # turn on one more add-on
```

- Change how she talks: [`persona/soul.md`](persona/soul.md)
- Teach her a how-to: add a markdown file to [`skills/`](skills)
- Something is not working: run `./doctor.sh`

## Phone app

The [Android app](mobile/README.md) sends her messages from your phone through your own private
[Tailscale](https://tailscale.com/download) network. It is **experimental**. Typed messages work;
talking to her from the phone also needs a LiveKit server and is not tested on a real phone yet.

1. Install Tailscale on the computer and the phone, and sign in to the same account.
2. On the computer: `tailscale serve --bg 8000`. It prints the address, like `my-pc.tail1234.ts.net`.
3. While she is running: `project-friday pair`. It prints a 6-digit code that works for 5 minutes.
   (Started from the code? Use `curl http://127.0.0.1:8000/device/pairing-code`.)
4. In the app, tap the sliders at the top, type the address and the code, and tap **Pair node**.

Android warns about apps from outside the Play Store. That is expected here. The app asks for the
microphone, nearby devices (earbuds) and notifications. The other permissions stay off until you
turn them on.

## Help build it

You don't have to write code. Trying her on your computer and telling us how it went helps a lot.

- **Questions and ideas:** [Discussions](https://github.com/shivam-9090/project-friday/discussions)
- **Something is broken:** [open an issue](https://github.com/shivam-9090/project-friday/issues/new/choose)
- **Want to build?** Start with [CONTRIBUTING.md](CONTRIBUTING.md) and a
  [good first issue](https://github.com/shivam-9090/project-friday/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22).
  Working with an AI agent? It will read [AGENTS.md](AGENTS.md).

New features are shown in short videos on [YouTube](https://www.youtube.com/@shivamvaghaniai).

## License

[MIT](LICENSE). Models, voices and add-ons that are downloaded have their own licenses.
This is a fan-made personal project. It is not connected to Marvel or Disney.
