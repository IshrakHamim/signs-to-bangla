# Before you sleep: 15-minute setup

Do steps 1 to 5 once. Then start the build with step 6.

## 1. Install the tools
```bash
xcode-select --install                      # git and compilers (skip if already installed)
brew install uv                             # Python manager (install Homebrew first if you don't have it)
curl -fsSL https://claude.ai/install.sh | bash   # Claude Code command-line tool
```
Open a new terminal, run `claude` once and log in with your Pro account. If it offers to switch to auto mode, accept. Then type `/exit`.

## 2. Docker Desktop
- Install or update Docker Desktop and open it.
- Settings > AI: turn on **Docker Model Runner** and **host-side TCP support** (port 12434). Apply.

## 3. Kaggle token
kaggle.com > Settings > API > **Create New Token**. Then:
```bash
mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
```

## 4. Project folder
Make a folder (for example `~/Projects/signs-to-bangla`) and unzip the kit into it. It contains `PROMPT.md`, `overnight.sh`, `SETUP.md` and the hidden `.claude/` folder (press Cmd+Shift+. in Finder to see hidden files).

## 5. Allow automatic shutdown (one time)
The runner shuts the Mac down when the build is finished. macOS needs your password for that, so allow these two commands, and only these, to run without it. Paste this into Terminal and enter your password once:
```bash
echo "$(whoami) ALL=(root) NOPASSWD: /sbin/shutdown, /usr/bin/pmset" | sudo tee /etc/sudoers.d/signs-to-bangla >/dev/null \
  && sudo chmod 440 /etc/sudoers.d/signs-to-bangla && sudo visudo -cf /etc/sudoers.d/signs-to-bangla
```
It should print `parsed OK`. To undo it later: `sudo rm /etc/sudoers.d/signs-to-bangla`.

## 6. Start the build
**Easiest:** open the folder in VS Code, open the Claude Code panel, choose **Opus**, and send:

> Follow PROMPT.md.

Claude runs the pre-flight check. If something from steps 1 to 5 is missing, it tells you what to fix. Once the check passes, it opens a separate Terminal window running `overnight.sh` and stops. The build continues in that Terminal window: closing VS Code is fine, closing that window is not.

**Or by hand:** in the Terminal app, `cd` into the folder and run:
```bash
chmod +x overnight.sh
./overnight.sh --check
./overnight.sh
```

Keep the Mac **plugged in with the lid open**. The runner keeps it awake (the screen can go dark). When `PROGRESS.md` reaches `STATUS: ALL_DONE`, it commits everything, waits 2 minutes and shuts the Mac down. If the build isn't finished, the Mac stays on and the runner keeps going.

Stop it any time with Ctrl+C in its window; running `./overnight.sh` again resumes from `PROGRESS.md`.

## 7. In the morning
- `MORNING_REPORT.md`: what was built, how to start it, test results and known issues (written at the end).
- `PROGRESS.md`: where it got to, if it isn't finished yet.
- `NEEDS_USER.md`: anything only you can fix (it exists only if needed).
- `logs/overnight/overnight.log`: a timeline of sessions, jobs and usage-limit waits.
- To use the finished system: open Docker Desktop, run `docker compose up -d` in the folder, then open http://localhost:8080.

## Options
- **Model:** everything runs on **Opus**. If Opus isn't available on your plan, start with `MODEL=sonnet ./overnight.sh`.
- **Keep the Mac on when finished:** `SHUTDOWN=0 ./overnight.sh`.
- **Permission mode:** if the check says auto mode is unavailable, use `MODE=bypassPermissions ./overnight.sh` (skips every permission check; use it only in this folder).
- **Sleep while waiting for a usage reset** (only when no training job is running; step 5 already allows it): `ALLOW_SLEEP=1 ./overnight.sh`. A sleeping Mac pauses everything, so the default is to stay awake.
