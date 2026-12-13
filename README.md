# crispz-dataset-studio

> One reference photo in, a captioned, likeness-checked character LoRA dataset out.
> A standalone local app that drives the crispz family engines (crispz-klein,
> crispz-qwen-edit, crispz-flux3, crispz-moss, crispz-minimax...) through their CLI
> protocol v1, starts them itself, and trains and scores the LoRA with ai-toolkit.
> Version 0.2.0 (2026-11-28). Changes: [CHANGELOG.md](CHANGELOG.md).

![crispz Dataset Studio: a 25-card run on crispz-klein, the likeness badge on each card](assets/dataset-studio.png)

## What it does

1. Pick the dataset type (Character, Style, Object, Concept), then drop 1 to 4
   reference photos (see "Dataset types" below). For a character only the main face
   of each photo matters.
2. Pick a prompt set (25 shots: framing, angles, expressions, poses, places, light), or
   edit the lines.
3. Run. For every line the engine edits the reference with that instruction, the
   engine's face service (insightface, the same as its Face Swap) gives the ArcFace
   embedding of the result, and the likeness against the reference is scored 0-100.
   Below the threshold the card is re-rolled with a new seed (up to N times); the best
   try is kept and the card says when it stayed below. Size: a fixed width x height,
   or "Reference size" (no size sent, the engine keeps the input's own). Speed: the
   engine's setting, or `fast` of the edit op (Lightning 8 / 4 steps with the edit
   LoRA, auto, off); Steps and Guidance empty = the engine's defaults.
4. Captions: the prompt line (trigger word first), a local Ollama vision model, or both.
   The vision model can also come from an OpenAI-compatible server (Unsloth Studio,
   LM Studio, llama.cpp, vLLM): Settings, "Caption model", API "OpenAI-compatible", the
   server URL (Unsloth: `http://127.0.0.1:8888`) and its API key (`sk-unsloth-...`).
   That API does not say which models see images: pick a vision model yourself. Unlike
   Ollama (`keep_alive` 0), such a server keeps its model in VRAM next to the engine.
5. Review the grid: reject, restore, re-roll a card, pick another try, edit a caption.
6. Export the `001.png` + `001.txt` pairs (kohya, ai-toolkit, OneTrainer), long side
   1024 / 1536 / 2048, PNG or JPG, to the output folder of Settings with the crispz
   layout: `out/YYYY-MM-DD/<project>_<YYYYMMDD-HHMMSS>/` (one lot per export, never
   overwritten) and the ZIP of the same name beside it. The viewer walks the cards
   with Prev / Next or the arrow keys.
7. Hand it to ai-toolkit (optional, local). With the AI-Toolkit folder set in
   Settings (the install itself, a folder inside it such as `output`, or the
   Easy-Install folder above it: the app finds the one holding `run.py`), a finished
   dataset shows a green bar with "Create AI-Toolkit job": the pairs are copied to
   `<ai-toolkit>/datasets/<project>_<preset>_vN/` and the config is written to
   `<ai-toolkit>/config/<same name>.yaml`, with the FLUX.2 Klein 4B or 9B recipe of
   `docs/lora-klein-2026-10-31.md` (rank 16, 1500 steps by default). Nothing starts on
   its own: the dialog gives the command line, or the dataset is in ai-toolkit's UI.
   A new job never overwrites an earlier one (`_v2`, `_v3`).
   Models beyond Klein (2026-11-02, 2026-11-16): FLUX.3 Image Klein, Z-Image Turbo,
   Qwen-Image, FLUX.1 Krea dev, Krea 2 Turbo, Ideogram 4, MOSS-Image SFT or Base (crispz-moss; a Base LoRA runs on SFT),
   MiniMax-H3-Image (crispz-minimax: made for 2K and more, export at 2048, scored at
   1536x2048) and an SDXL checkpoint, with ai-toolkit's
   own defaults for each (marked "not tested" until a training on the 5090 confirms
   them). Z-Image Turbo and Krea 2 Turbo train with ai-toolkit's training adapter,
   as crispz-studio and crispz-krea2 run the Turbo models. The LoRA is copied and
   scored in the crispz app that runs its model (Score on "auto": crispz-studio for
   Z-Image, crispz-flux3 for FLUX.3...); none configured, the score is skipped and
   says which app to add. Illustrious, Pony and other SDXL anime checkpoints: pick
   "SDXL checkpoint", give its .safetensors (a LoRA trained on SDXL base holds badly
   on them), caption with "Ollama tags" (Danbooru-style tags, optional prefix such as
   Pony's quality tags) and "Re-caption the dataset" to rewrite the captions of a
   dataset already rendered, without a new render.

8. "Launch training" (in the job dialog, or the green bar once a job exists) runs
   `run.py config/<job>.yaml` with ai-toolkit's own `.venv` interpreter,
   `PYTHONUTF8=1` and `HF_TOKEN` (from the environment or the Hugging Face token
   file, needed by the gated Klein 9B base). A blue panel follows it: step, loss,
   elapsed and remaining time, the log tail, Stop (the whole process tree; the saves
   written every 250 steps stay). One GPU: no render and no engine start during a
   training, and the engine Dataset Studio started is stopped first only after a
   confirmation. The training is detached: closing Dataset Studio does not stop it,
   and the next start picks its status up again (`logs/training.json`). The log is
   `<ai-toolkit>/output/<job>.dataset-studio.log`, the LoRA
   `<ai-toolkit>/output/<job>/<job>.safetensors`.
9. "Copy LoRA to crispz-klein" (the training panel once done, or the green bar):
   pick the final LoRA or a step save (1250, 1000...) and the engine; the file goes
   into that app's LoRA folder with the app's own rule (`loras_dir` of its
   `preferences.json`, then of its `config.txt`, else `<app>/loras`; an engine's
   `loras_dir` in Dataset Studio's config wins). Never overwritten: the same file is
   left as is, another one under that name gets `_2`. The dialog reminds which
   checkpoint to pick (a 4B LoRA is skipped on Klein 9B, and the reverse).
10. "Score LoRA" measures the trained LoRA with the card scale: test renders in the
    engine (txt2img, four prompts by default, editable, the trigger word in front,
    seed 42, 832x1216), each with the LoRA and, same prompt and seed, without it,
    scored against the project's reference (ArcFace cosine x 100). Several saves of
    the job (final, 1250, 1000...) are scored in one go, the table compares their
    means and shows the renders side by side. A shot with no face (rear view) is not
    scored. The engine must run the checkpoint the LoRA was trained on: crispz-klein
    with the protocol's `switch_model` (its caps say `supports.switch_model`) is
    switched to FLUX.2-klein-4B or 9B for the test, said in the log, and keeps that
    model afterwards (box "switch the engine", on by default). With an older engine,
    or the box unticked, a 4B LoRA on a 9B engine (or a LoRA the engine reports as
    skipped) stops the scoring with the reason instead of scoring renders that
    ignored it. Renders and `scores.json` are kept in
    `projects/<name>/lora_tests/<lora>/`, the means in `project.json`. One GPU job at
    a time: no scoring during a run or a training, and the reverse.

### Review: cards too close, Info, Compare

Ideas taken from DTInspector (qxm.de DT Helper), cut down to a dataset:
- **Check similar** (green bar): kept cards too close to each other, by a perceptual
  hash (dHash, 64 bits) and an exact copy check (SHA-256). A LoRA learns a repeated
  composition instead of the identity: the pairs are marked on the cards, with a link
  that compares them; the export, the AI-Toolkit job and the autopilot say so too.
  Nothing is removed. `similar_max` (default 6 of 64 bits) sets how close is too close.
- **Info** (viewer): what the engine rendered (the line with its {a|b} groups expanded,
  seed, model, size, steps) from the PNG's `crispz` chunk, with the card's likeness,
  flags and caption.
- **Compare** (viewer, or the link of a pair): any two renders of the project, tries
  included, with a slider, side by side or an A/B toggle (space); the settings that
  differ are highlighted, and the words of the rendered line and caption that changed.

### From IrfanView (or any viewer)

`send_to_studio.bat <image>` creates a project with that photo as its reference and opens
it in the browser (Dataset Studio is started if it is not running; an existing project
name gets `-2`). IrfanView has no public plugin SDK, but its external editor (Shift+E)
runs a program on the current file: in IrfanView's INI file (Options > Properties >
Misc. shows where it is), add a `[CustomEditors]` section with one line per extension:

```
[CustomEditors]
JPG=D:\Github\crispz-dataset-studio\send_to_studio.bat "%1"
PNG=D:\Github\crispz-dataset-studio\send_to_studio.bat "%1"
```

Then Shift+E on a photo starts a dataset project from it. Explorer's "Send to" works the
same way with a shortcut to the .bat. Everything goes through Dataset Studio's local API
(127.0.0.1): nothing leaves the PC.

### Autopilot and queue

Tick "Run goes all the way to the LoRA" (Autopilot box) and Run becomes "Run + LoRA":
the dataset is rendered, then exported, the AI-Toolkit job is created (model and steps
of the box), the engine Dataset Studio started is stopped to free the GPU, the training
runs, and the LoRA is copied into the scoring engine (klein by default, "no score" to
stop at the training) and scored with and without: the final file and the two latest
saves, the engine switched to the right Klein checkpoint when it can. Each step is
checked before the next (a failed or unrendered card, fewer than 5 cards kept, a
training that does not end "done", a LoRA the engine skips): the chain stops with its
reason, shown in the violet panel and the log. Cancel stops the step in flight. If
Dataset Studio is restarted during the training (which keeps going), the chain picks
up there (`logs/autopilot.json`). Cut at any other step, the violet panel says
"interrupted" and offers Resume: the chain restarts at that step (the cards already
rendered are kept, an existing job is trained again from its last save) and then the
rest of the queue; Drop forgets it, nothing already rendered or trained is deleted.

Safeguards for a run nobody watches:
- a gated base (FLUX.2-klein-base-9B) is checked with `HfApi().auth_check` in
  ai-toolkit's own interpreter BEFORE the first card is rendered (Autopilot, Queue)
  or the training starts: no access stops it at once with the fix (accept the
  licence with the account whose token is on this PC); a check that cannot run
  (offline) is said in the log and does not block;
- the LoRA copied into an engine carries the project's trigger word in its
  metadata (`trigger_words`, read by crispz-klein as the LoRA's keywords) and its
  origin (`crispz_dataset_studio`); ai-toolkit's own file is left untouched;
- a browser notification when a training, a LoRA score, an autopilot project or the
  whole queue ends (allowed on the first click that starts one), and the tab title
  shows the step in flight.

Keep only the best (Autopilot box, on by default, or the button of the score
dialog): after the score, the save with the best likeness (ties: the final, then the
latest step) goes into the engine as `<project>_<preset>_best.safetensors`, with the
trigger word in its metadata, and the other copies Dataset Studio made of that job
are removed from the engine's folder. Only files Dataset Studio recorded as its own
copies, with the tensors of a save of that job, are removed: a LoRA put there by hand
is never touched, and ai-toolkit's output folder keeps every save. A newer job of the
same project and preset replaces the `_best` file (said in the log). A best that beats
"without the LoRA" by less than 5 points is reported as weak.

"Queue" runs the autopilot on several projects, one after the other, each with the
settings of its own Autopilot box: a night batch. A project that fails is recorded
with its reason and the next one starts; "Cancel all" also empties the queue. The
panel lists each project's outcome and LoRA likeness.

"Clone" (header) copies the open project under a new name, with its renders and
tries, or with the reference, settings and prompts only (every card pending): to try
another model or subject on the same identity without losing the first dataset.

Everything is on disk under `projects/<name>/` (`project.json`, `reference.png`,
`cards/NNN_tK.png`): a run resumes where it stopped and re-renders only the pending,
rejected or failed cards.

## The engine is started for you

Settings lists the family engines with their install folder and URL. When nothing
answers at the URL, Dataset Studio starts `<folder>/app.py` with the folder's `.venv`
(then Pinokio's `env`, then `py -3`), passes the URL's port through
`GRADIO_SERVER_PORT`, logs to `logs/<engine>.log`, and waits for the `cli_caps`
endpoint. No change is needed in the engines: they already read that variable and do
not open a browser. Give each engine its own port (7861, 7862, 7863 in
`config-sample.json`). One engine at a time: two family apps do not fit on one GPU,
so a second launch is refused until the first is stopped from Settings. An engine you
started by hand is used as is and never killed.

The model loads at the first image, so the first card of a session is slow.

## Install and run

Server: Python stdlib. Dependency: Pillow. Dataset Studio runs in its own `.venv`:
`run.bat` (`run.ps1`, `run.sh`) makes it on the first start through `install.bat auto`
(Python 3.13 to 3.10), then uses it every time. It never installs anything in an
engine's venv; an engine's venv is used only when the `.venv` cannot be made, with a
WARNING (until 2026-12-12 it borrowed `../crispz-klein/.venv` silently, so what the
look score could do depended on which engine was installed).

Optional, for the look score of object and concept datasets: DINOv2-small, CPU torch
and transformers (`requirements-look.txt`, about 250 MB, the GPU stays with the
engine). `install.bat` asks; `install.bat look` adds it any time. The start banner
says which Python runs and whether the look score has DINOv2.

```bash
run.bat                 # http://127.0.0.1:8780
.\run.ps1               # the same from PowerShell (arguments go to ds_server.py)
install.bat look        # add DINOv2 to the .venv
python ds_server.py --port 8780 --no-browser
```

If PowerShell refuses scripts ("running scripts is disabled on this system"):
`powershell -ExecutionPolicy Bypass -File .\run.ps1`.

Tests (CPU, a fake engine, no model): `python -m pytest tests -q`.

## Dataset types

The type, chosen above the reference photos, changes five things:

| | Character | Style | Object (outfit) | Concept (pose) |
|---|---|---|---|---|
| Reference photos | the face, 1 to 4 photos averaged | the style | the object or the clothes | the pose or effect |
| Prompt set | `character-25` | `style-25`: 25 very different subjects | `object-25` or `outfit-25` (the same thing on different people) | `concept-25`: different people and places |
| Cards | edits of the main photo | new images generated from the photos (gen with refs, klein and flux3), or edits | same | same |
| Score | face likeness (ArcFace) | look score (`ds_look.py`) | look score | look score |
| Captions (vision model) | everything but the face | the content, never the style | everything but the object's details | who and where, never the concept |
| ai-toolkit job | rank 16 | rank 32, `content_or_style: style` | rank 16, `content_or_style: content` | rank 16 |

The Subject field names the object or the concept ("the red leather biker jacket") and
goes in front of every line; the trigger word replaces it in the captions. Changing
the type loads its prompt set while the lines are still the previous type's set
untouched.

The look score compares a card with every reference photo and keeps the best match.
"auto" uses the built-in colour and texture score for a style and DINOv2-small
(`facebook/dinov2-small`) for an object or a concept. DINOv2 needs
`install.bat look` (`./install.sh look`: CPU torch and transformers in Dataset
Studio's `.venv`, see Install and run); without them the colour score is used and the log says it is a
weak judge of an object (it follows the background). Look min defaults to 0: the
score is shown, nothing is re-rolled until you pick a floor after a first batch.

## Import a set

A set made elsewhere can be imported in place of generated cards: a folder of images,
each with a caption file of the same name (`photo.jpg` + `photo.txt`, the kohya /
ai-toolkit layout). Box "Import a set" in a project: type the folder (read by the
server) or choose it in the browser, then Import.

- every image becomes a done card, nothing is rendered (no Re-roll on them); the prompt
  lines are the captions as they came and are read only;
- the project's trigger word goes in front of each caption when it is set and missing;
  an image without a caption file gets an empty caption: Re-caption (Ollama vision)
  fills it, with the rules of the dataset type;
- without reference photos, up to 4 imported images spread over the set become them,
  so the LoRA score has something to compare against;
- "add to the imported set" appends, otherwise an import starts the set over;
- the rest of the chain works as usual: export, ai-toolkit job, LoRA score.

Each card with an image (imported or rendered) can be made again from ITS OWN image,
which is then the only reference (not the project's photos):

- **Bigger**: the same picture rendered at the project's size (long side = the larger
  of width and height), for an image too small to train on; the caption stays;
- **New in its style**: you type what the new image shows, the engine makes it in the
  style of that card's image (gen with refs when the engine can, else an edit); the
  caption is written for the new image. "Style refs" (Render box, default 2) sends up
  to 3 OTHER images of the set along, spread over it, within the engine's max_refs:
  the engine sees the style they share rather than one photograph. Write the traits
  of the style in the line you type (format, light, framing, film): that is where
  they belong, not in the captions;
- **Re-caption**: this card's caption written again from its image by the vision model
  (Settings), with the dataset type's rules and the trigger word in front; if the
  model does not answer, the caption is kept and that is said.

The new render becomes a try and the card's image; the earlier one stays in the try
menu, and picking it back restores its caption.

**Normalize set** (top bar) runs Bigger on every card, the images whose long side is
under the project's size only (or all of them, asked), one after the other with the
run's progress, Cancel and failure stop; the source is always the imported original.
It needs an engine that edits. It evens out the sizes, but the engine re-interprets
each image: for a style, training on the originals is often better.

On an imported set the trigger word follows its setting: a new word replaces the old
one in front of every caption. **Remove from captions** (Captions box) takes phrases
split by `;` and removes them from every caption (any case, whole words), the trigger
word kept in front: "a black and white photograph of; grainy; vintage" leaves captions
that describe the scene, so the style goes to the trigger word.

For a style, pick the type "Style" before importing (content_or_style style, rank 32),
use a neutral trigger word, and prefer captions that describe the scene rather than
the style itself.

## Likeness scale

score = ArcFace cosine x 100, clamped. Same person photos usually sit above 50,
different people below 30; a generated image of the same identity lands in between.
The default threshold 35 is a floor for clear drift, to calibrate after a first batch
on the real engine (the raw cosine is kept per try in `project.json`).

## Status (2026-10-30)

- Done on CPU: engine client and launcher, project state, run loop with re-rolls and
  resume, captions (prompt / Ollama / both), export, SPA, 23 tests.
- First real run on crispz-klein (2026-10-29, RTX 5090): klein launched by Dataset
  Studio in 10 s on port 7861 (its own .venv); FLUX.2-klein-9B under model offload
  (klein's own choice on 32 GB), 9 to 45 s per edit at 1024, 3 cards x 2 tries in
  170 s. The identity (a comic character) was kept in the two comic cards and turned
  photoreal in the "studio portrait" one; ArcFace cosines stayed at 0.03 to 0.29, so
  the 35 threshold is too high for a drawn character and the scale needs a photo
  reference to calibrate.
- Second run, same day, a photo-like reference (a stylised character portrait) on
  klein-4B through the per-project Model setting (spec.model, the user's app keeps
  its 9B): 4B loaded in 16 s, 3 s per edit, 4 s per card with the face round trip,
  3 cards in 34 s, 17.9 GB resident. Likeness 56 / 64 / 79, all above the threshold
  at the first try, and the eye agrees (the 79 keeps every feature, the 56 drifts a
  little on a close-up). So: threshold 35 is a safe drift floor, 50 a quality floor,
  on a photo reference; a drawn reference needs its own, lower scale.
- Full 25-shot run on the same reference, klein-4B, threshold 50, 2 re-rolls: 25 cards
  in 247 s, 54 tries at 5.2 s each, scores 9 to 80 (mean 51), 10 cards passed at the
  first try, 10 stayed below 50 after 3 tries. The weak ones are telling: a rear view
  or closed eyes give ArcFace nothing to compare (scores 9 and 19 on cards that LOOK
  right), and close-ups that re-describe the face ("no makeup look") lose the
  character's non-human traits. Two things to add: an "unscored" mark for lines the
  face model cannot judge (no re-roll on score), and a subject description prefixed
  to every line ("the same black panther humanoid, ..."), the identity phrase the
  25-shot packs rely on. Both were added the same evening and the 8 weak scored
  cards were re-rendered with the subject phrase "the same black panther humanoid
  character with a hair bun and small earrings": 7 of 8 now pass 50 (46 to 65, the
  bathroom close-up went from a plain human at 26 to the character at 50), mean of
  the 22 scored cards 60, the 3 unscored lines rendered once. Then crispz-qwen-edit.
- crispz-qwen-edit (2026-10-30, same 3 cards, seed 1000, Qwen-Image-Edit-2511 Q6
  GGUF): the first pass came back ghosted and tiled although ArcFace said 54 to 60.
  Two causes, both on the Dataset Studio side: it sent 1024x1024 for a 896x1344
  reference (the edit was recomposed into a square) and no speed mode, so the engine
  ran its 8-step default without the Lightning LoRA. With "Reference size" and
  Speed = Lightning 8 steps (spec.fast, the 2511 Lightning LoRA stacked by the
  engine): clean edits at 832x1248 in 33 to 42 s, likeness 63 / 52 / 57. The control
  lot at 40 steps / CFG 4 without the LoRA scored 79 / 76 / 28 but barely edited
  (two cards are the reference re-rendered) at 115 to 147 s: a high score is not an
  edit. So on qwen-edit: Reference size + Lightning 8.
- Visual checks beside the likeness (same day, `ds_quality.py`): a try whose 32x32
  grayscale correlation with the reference is 0.9 or more is flagged as "the
  reference copied back" (real edits measured 0.69 at most, the copies 0.95 and
  0.98), and, when "artifacts (Ollama vision)" is ticked, the caption model answers
  one closed question (ghosting, doubling, tiling) and a YES flags the try. A flagged
  try is re-rolled like a low score, the best unflagged try wins, and the card says
  when the kept try is still flagged. 26 tests.
- Captions follow the engine's draw (same day): the engines expand the `{a|b|c}`
  groups of a prompt line themselves, bound to the seed, and only the PNG's `crispz`
  chunk carries the line they rendered. The first exported lot had two captions
  still reading `{dark suit|elegant blouse}`; the caption is now built from that
  chunk (subject prefix stripped), the raw line stays the card's key. 27 tests.
- The 25 shots on the three engines, same photo-like reference (896x1344), same
  subject phrase, threshold 50, 2 re-rolls, Reference size (2026-10-30, RTX 5090):

  | engine | setting | mean (22 scored) | pass at 50 | first try | tries | per try |
  |---|---|---|---|---|---|---|
  | crispz-klein, FLUX.2-klein-4B | 1024x1024 | 60 | 19 / 22 | 10 | 54 | 5 s |
  | crispz-qwen-edit, 2511 Q6 GGUF | Lightning 8 | 53 | 15 / 22 | 8 | 49 | 61 s |
  | crispz-flux3, FLUX.3 Image Klein | 16 steps | 79 | 22 / 22 | 22 | 25 | 16 s |

  flux3 keeps the face on every framing (94 on the frontal close-up, 87 to 92 on the
  full-body shots, 57 on the weakest), no try looked like the reference (copy
  similarity 0.39 at most), 25 cards in 7 minutes; its one drift is the hair, auburn
  turning chestnut. qwen-edit renders beautiful scenes but loses the face on
  profiles and small faces (27 to 36), and a full-body try takes 60 to 100 s.
  klein-4B is the fastest and holds the middle. So the default engine for a
  character dataset is flux3 when the card fits (19 GB), klein-4B otherwise.

  The flux3 lot, left to right: the reference, card 001 (close-up, 94), card 013
  (office, 95; the engine drew "elegant blouse" from the `{dark suit|elegant blouse}`
  group), card 020 (crouching, 92):

  ![crispz-flux3: the reference and three cards of the 25-card run](assets/flux3-reference-and-cards.jpg)

  The 25 cards with their likeness (n/s = not scored: laughing, back view, eyes
  closed, the face model cannot judge them). Every card is the first try:

  ![crispz-flux3: the 25 cards with their likeness score](assets/flux3-25-cards.jpg)

  | card | 001 | 002 | 003 | 004 | 005 | 006 | 007 | 008 | 009 | 010 | 011 | 012 | 013 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | likeness | 94 | 72 | 64 | 59 | n/s | 70 | 80 | 92 | 92 | 93 | 57 | n/s | 95 |

  | card | 014 | 015 | 016 | 017 | 018 | 019 | 020 | 021 | 022 | 023 | 024 | 025 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | likeness | 64 | 87 | 84 | 78 | n/s | 87 | 92 | 62 | 74 | 80 | 92 | 69 |

  Exported as `out/2026-10-30/trial-flux3_<stamp>/`: 25 pairs `NNN.png` (683x1024,
  long side 1024) + `NNN.txt`, and the ZIP beside it. The test suite on the same day:

  ```
  python -m pytest tests -q
  ...........................                                              [100%]
  27 passed in 48.20s
  ```
- Family fix shipped with it: `cli_faces` imported a function that did not exist in
  klein and flux3 (`detect_faces_full`), so no client could get embeddings.
- Later: a `dataset` op in the family protocol so the same run can be driven without
  the UI; a bounding-box / outfit lock; per-card prompt overrides.
