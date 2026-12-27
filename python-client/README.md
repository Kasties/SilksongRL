# Training dashboard and replays

Tracking is enabled in `server_config.json` and stays on this machine. Each model
initialization creates a separate run under `logs/training/`, which keeps
different boss sessions separate. No account is needed and nothing is uploaded.

## Open TensorBoard

From this directory:

```powershell
.venv\Scripts\tensorboard.exe --logdir logs/training
```

Then open http://localhost:6006. It can stay open while training; new points
appear when it refreshes. Existing environments need TensorBoard installed once
with `pip install -r requirements.txt` (or `uv pip install -r requirements.txt`).

Metrics are grouped by prefix. `episode/` and `reward/` are plotted per fight, `train/`
per PPO update:

| Group | What it shows |
| --- | --- |
| `episode/` | Return, rolling mean over 100 fights, fight length, elapsed seconds, win and rolling win rate |
| `reward/` | Damage dealt, damage taken (including healing), approach, low position, distance, survival and terminal contributions, plus any unattributed reward |
| `train/` | PPO losses, entropy, KL, clip fraction, explained variance, learning rate and update count |
| `video/` | Latest sampled hybrid-observation replay (Images tab) |

The `config` entry in the Text tab includes all reward weights and thresholds, HP/position
normalization parameters, PPO settings, observation dimensions and checkpoint
status. These values are sent by the mod actually running the encounter.
Reward coefficients live in `RewardParameters` and each encounter's `RewardConfig`
in the Unity source.

Each run also saves `config.json` and `metrics.jsonl`, even if TensorBoard is not
installed. Set `tracking.enabled` to `false` to disable tracking entirely, or
`tracking.tensorboard` to `false` for JSON and replays only. Runs recorded before the
switch to TensorBoard have only the JSON files and do not appear in it.

## Replays

`tracking.video` controls replay generation. Hybrid observations already contain
grayscale game images, so recording adds no screen capture or socket payload.
The latest completed training fight is written to the session's
`latest_episode.gif` and logged to TensorBoard. It is a sampled view of what the agent
sees, not a full-resolution or real-time recording. Evaluation mode currently
does not send transitions and therefore does not produce these recordings.

Defaults sample every 4 transitions and keep the last 600 frames, played at 8 fps.
Long fights show only their tail. Adjust `every_n_steps`, `max_frames`, and `fps`
in the JSON, or set `video.enabled` to `false`. Encoding happens on a background
worker, with at most one pending replay; if it cannot keep up, a replay is skipped
so training can continue. The GIF file is overwritten each time; TensorBoard's event
file keeps every logged replay, so it grows over long hybrid sessions.

**The current Lace 1 setup uses vector observations, so it logs all metrics but
cannot produce a gameplay replay.** Lace 2, Savage Beastfly and
Karmelita see the screen. Do not change a checkpoint's observation format just to enable video.

## Install the updated mod

The trainer and `SilksongRL.dll` must match: mod 1.2.0 speaks protocol 4, and older mods
are refused with a message. Build the Release configuration, then, with the game
closed, copy `unity-mod/SilksongRL/bin/Release/SilksongRL.dll` to the game's
`BepInEx/plugins/SilksongRL.dll` and the `savestates` folder next to it (paths are
relative to the repository root).
On this machine, close the game and run `Start-SilksongRL.cmd`: the launcher installs
the rebuilt mod and restarts its server when Python sources or configuration have
changed. It resumes the saved checkpoint; unsaved in-memory training is not carried
over. If the game is still open, it asks you to close it before updating. For another
game installation, pass `-GameDir` to `Start-SilksongRL.ps1`.

Historical checkpoint episode counts may include the old PPO-update counting bug.
New updates no longer create fake episodes or reset an unfinished fight's return.
Rolling metrics cover the current session; resumed episode numbers start at the
checkpoint's stored count. An interrupted fight is not logged as completed.

Outcome protocol v2 (mod 1.0.1) requires death evidence for wins/losses. A missing
boss or a manual savestate reload is marked `episode/interrupted`, carries no win
bonus, and is excluded from the win-rate denominator. `episode/outcome_reason`
records why a fight ended and `episode/known_outcomes_100` shows the denominator
within the last 100 episode boundaries. Older mods' outcomes are unverified and
do not produce win-rate metrics. Terminal transitions are sent before automatic
reset. Old runs produced by the null-boss detector cannot be reliably corrected
afterward; compare against a fresh v2 run.

Before mod 1.1.1, `episode/final_boss_hp_fraction` could wrongly read 1.0 after a
loss, because it was sampled after the savestate reload.

## Verification

```powershell
.venv\Scripts\python.exe -m unittest test_training_tracking test_parallel_training -v
```
