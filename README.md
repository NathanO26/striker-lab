# ⚽ Striker Lab

Analyse **how football strikers score**. Give it a goal clip and it will:

1. **Find clips** to study (`striker-lab find`)
2. **Convert / trim** any video to a clean MP4 (`striker-lab convert`)
3. **Track** every player (with body keypoints) and the ball across the whole video (YOLO + ByteTrack)
4. **Measure** the things coaches care about (see the table below)
5. **Render an annotated MP4** with slow-motion and on-screen callouts that explain each moment
6. **Write a report** (`report.html` + `report.md` + `metrics.json`) in plain English
7. *(Optional)* Ask **Claude** to look at the key frames and explain the goal in simple words, including *"what I'd have done"*

> Honest note: this is video analysis from a normal camera. Numbers are **estimates** scaled by the striker's
> body height ("BH"), not lab data. Broadcast footage with camera cuts and zooms is hard; one continuous shot works best.

## Install

```bash
git clone https://github.com/<you>/striker-lab.git
cd striker-lab
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e .
# also install ffmpeg: https://ffmpeg.org/download.html  (for convert + H.264 output)
export ANTHROPIC_API_KEY=sk-ant-...                     # optional, only for the Claude explanation
```
YOLO model weights download automatically on first run.

## Use

```bash
# 1. find clips (lists links; saves clips/search_results.json)
striker-lab presets
striker-lab find --preset late-run
striker-lab find "striker back to goal finish" --max 15
# optional: --download 3   (only for footage you're allowed to use; respect the site's terms)

# 2. clean up / trim a clip to just the goal (3-8 seconds is ideal)
striker-lab convert goal.mov --start 12 --end 19 --width 1280

# 3. see the player IDs if you want to pick the striker yourself
striker-lab preview goal_converted.mp4 --at 1.5

# 4. analyse
striker-lab analyse goal_converted.mp4 --goal-side right --striker-foot right \
    --me "right-footed, 18, learning to play as a striker"
# add --no-ai to skip Claude, --striker-id 7 to force the striker, --touch-sensitivity 1.2 to find more touches
```
Output goes to `output/<clip name>/`: `annotated.mp4`, `report.html`, `report.md`, `metrics.json`, `frames/`.

## Fast mode (no graphics card)

Tracking is heavy. On a normal laptop CPU a 5 s clip can take minutes. Add `--fast` to use the small YOLO models,
640px images and every 2nd frame (roughly 5x quicker, less accurate, especially for the ball):

```bash
striker-lab analyse goal.mp4 --fast
```
Use full quality for the few clips you want to study closely.

## Analyse a whole player (search, split, analyse, sort)

```bash
striker-lab player "Cristiano Ronaldo" --max 5 --max-goals 10 --fast
```
This searches `"<name> goals"`, **downloads** the videos (it asks first; only use footage you're allowed to use),
splits compilations into single scenes at camera cuts, analyses each, and files it under its best-matching type
in `output/<player>/<type>/`. Open `output/<player>/index.html` to browse. Add `--ai` for Claude explanations.

Types: first touch then finish, late run, checking away, back-to-goal, rebound, composure, beating a defender,
poacher, other. Sorting uses simple rules on the measurements, so some goals fit several types or none.
Scenes that fail (ball not found, replays, celebrations) are skipped and listed in the terminal.
It trusts the video titles for who the player is.

**Year:** video files don't contain the date a goal was scored, so the year (or season, like `2023/24`) is read from the
video title, then the description. If neither has one, it shows the upload year marked `(uploaded)`, which is *not* the goal
year. Compilations cover many goals, so one year may cover the whole video. Each goal folder gets a `source.json` with the
title, link and year guess, and the index lists goals oldest first within each type. Start small (`--max 3 --max-goals 6`) to check the results.

## What it covers

| You wanted | How it's measured | Output |
|---|---|---|
| **Off-ball movement** | Striker path + speed bursts, relative to shot time | Run bursts, "RUN STARTS" callouts |
| **Head scanning** | Nose-vs-shoulder offset flips (head-turn proxy) | Head turns/second before touch & shot |
| **Defender positions** | Teams split by shirt colour; distance to nearest defender | Red gap line with distance in BH |
| **Dribbling past defenders** | Shoulder-line swings, pace change, space gained near defenders | Shoulder-drop events, separation gain |
| **First touch** | Closest body part to ball, ball direction in vs out, toward goal / away from defender | Body part, direction change, cushioned vs pushed |
| **Body shape when receiving** | Shoulder line vs torso length | facing goal / half-turned / side-on / back to goal |
| **Touches before the shot** | Ball-velocity spikes while the ball is at the striker's feet | Count, body parts, foot of the shot |
| **Decision: shoot or pass** | Unmarked teammates ahead when the shot is taken, plus Claude's view | Note + "what would I have done?" prompt |
| **Plant foot & head over ball** | Ankle positions and nose vs ball at contact | PLANT / KICK markers on the video |
| **Contact & placement** | Ball speed (rough laces-vs-placed guess), ball path vs keeper | km/h estimate, side relative to keeper |
| **Goalkeeper** | Player nearest the goal edge at contact | Distance and path relative to keeper |
| **Composure** | Time from last touch to shot vs defender pressure | Seconds + distance |
| **Timing of runs** | Burst start vs what nearest defender's head is doing | "defender watching the ball" flag |
| **Checking away to go forward** | Backwards segment then a forward burst, did the defender follow? | CHECK AWAY callouts |
| **Where they wait in the box** | Defenders above and below striker (between defenders) | Note |
| **Rebounds / second balls** | Ball direction changes after the shot, did the striker close in? | BLOCK/SAVE callouts |
| **Holding off / back-to-goal** | Back-to-goal touches, body between ball and defender, arms out | Note |
| **After losing the ball** | Press / track back / switch off after a lost touch | Note |

Every category is also in the report even when it can't be measured, and it says so rather than guessing.

## Weekly clip finder (GitHub Action)

`.github/workflows/find-clips.yml` runs every Monday, searches every preset and adds new links to `clips/links.md`.
Run it any time from the repo's **Actions** tab (*weekly clip finder → Run workflow*). It only collects links.
YouTube sometimes blocks cloud servers; if a run finds nothing, run `python scripts/collect_clips.py` on your own computer.

## Known limits (please read)

* **Camera dependent.** Body shape, head turns and "which side of the keeper" are read from a 2D image. A side-on
  broadcast angle and a behind-the-goal angle give different results. Check the slow-mo frames.
* **Ball tracking** is the weakest part (small, fast, often hidden). Use 1080p or better and clips without cuts.
* **Team split** uses shirt colour; goalkeepers and referees can be mislabelled.
* **Contact type** (inside vs laces) is only a guess from ball speed.
* Thresholds are starting points; tune with `--touch-sensitivity`. PRs welcome.

## Project layout

```
striker_lab/
  finder.py      find clips (yt-dlp search)
  years.py       guess the year/season from titles
  scenes.py      split compilations into single scenes
  library.py     sort goals by type + index page
  pipeline.py    one clip in, video + report out
  convert.py     ffmpeg convert / trim / H.264
  tracking.py    YOLO pose + ByteTrack + ball detection (cached)
  metrics.py     all the football measurements and plain-English notes
  render.py      annotated MP4 with slow-mo and callouts
  ai_review.py   optional Claude explanation of key frames
  report.py      report.html / report.md / metrics.json
  categories.py  the list of everything analysed
scripts/         collect_clips.py (used by the weekly GitHub Action)
tests/           synthetic-data tests (no GPU or real video needed)
```

## Tests

```bash
pip install pytest && pytest -q
```

## Legal

Only analyse footage you own or have permission to use. Downloading from video sites may breach their terms and
copyright law; `--download` is provided for personal study and you are responsible for how you use it.

## License

MIT
