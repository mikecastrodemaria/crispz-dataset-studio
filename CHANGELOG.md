# Changelog

## Unreleased

- `run.ps1`: the PowerShell launcher, the same steps as `run.bat` (own .venv made by
  `install.bat auto`, Pillow check, arguments to ds_server.py, window kept open on an
  error).
- New in its style sends up to 3 other images of the set as references with the card's
  own ("Style refs", default 2, within the engine's max_refs). Re-caption on each
  card: its caption from its image by the vision model, type rules, trigger in front.
- Normalize set: Bigger on every card (the small ones by default), from each imported
  original. On an imported set the trigger word follows its setting in the captions.
  Remove from captions: phrases split by ; removed from every caption, trigger kept.
- Import a set: a folder of images with their .txt captions (or a folder chosen in
  the browser) becomes done cards, nothing rendered; trigger word added in front, up
  to 4 images taken as reference photos when there are none, Re-caption fills the
  missing captions. Then export, ai-toolkit job and LoRA score as usual.
- A card can be made again from its own image (the only reference): "Bigger" renders
  the same picture at the project's size, "New in its style" a new picture of a typed
  line in that image's style. A new try; the earlier image and its caption stay in the
  try menu.
- Starting the app while an OLDER instance still runs on the port (typically after a
  `git pull`) no longer opens the browser on the old one in silence: the start says
  why (other version, or code changed since it started) and asks to close it first;
  `run.bat` keeps its window open to read it. Same code: it opens it as before.
- Dataset Studio runs in its own `.venv`, made on the first start by `run.bat` /
  `run.sh` (through `install.bat auto` / `install.sh auto`). It no longer borrows
  crispz-klein's or crispz-flux3's venv, except as a last resort with a WARNING.
  `install.bat` offers DINOv2 for the look score (`requirements-look.txt`, CPU torch,
  about 250 MB), `install.bat look` adds it any time. The start banner says which
  Python runs and whether DINOv2 is there; the Look score menu says it too.
- The dataset type now drives the whole chain (style, object, concept):
  - prompt sets `style-25`, `object-25`, `outfit-25` and `concept-25`; changing the type
    loads its set when the lines are the previous set untouched;
  - cards are new images generated from the reference photos (gen with refs) when the
    engine can, with the type's instruction after the line ("same art style as the
    reference", "exactly the object shown"); "Cards from" switches back to edits;
  - a look score (`ds_look.py`) replaces the face likeness: colour and texture for a
    style, DINOv2-small for an object or a concept when torch is installed; "Look min"
    re-rolls under a floor (0 = shown only). The LoRA score uses it too, with test
    lines of the type;
  - the vision model's caption rule follows the type (a style's captions never name the
    style, an object's never describe it, a concept's never describe the concept);
  - the ai-toolkit job gets `content_or_style` (style / content) and rank 32 for a style.
  - The "rear view" / "eyes closed" guess that skips the score applies to characters
    only.
- Up to 4 reference photos per project, shown as thumbnails (the fewer, the bigger).
  Drop, paste, the file dialog and the path field (paths split by ;) add one or several
  photos; each thumbnail can become the main photo or be removed, "clear all" starts a
  new identity. The main photo stays the edit input; the others go to the engine as
  extra references within its max_refs (a project switch turns that off). For a
  character, the faces of all the photos are averaged into the identity the likeness
  is scored against, and a photo that does not look like the others is named.
- Dataset type before the photos: Character, Style, Object or Concept. Only a character
  gets the face check; the other types render each card once without a likeness score,
  and the autopilot skips the LoRA score (a face likeness). Projects from before keep
  their single photo and are characters.
- GPU safeguards for runs: the models Ollama keeps in memory are unloaded at the start
  of a run (ollama.unload_before_run, default on); a 'CUDA error' from the engine
  restarts the engine Dataset Studio started and tries the card again once, a second
  one stops the run with what holds the GPU (nvidia-smi).
- Train on several models from one dataset: "Train on" lists the models by family
  (FLUX.2 Klein 4B / 9B, MOSS SFT / Base, Krea dev / Krea 2...), several can be ticked,
  each with its own checkpoint. The dataset is rendered and exported once, then each
  model gets its job, training and score in turn, on its own app; a failed model is
  recorded and the next one starts. The autopilot panel shows one line per model, the
  project list puts the project in the group of each of its models.
- Train on as a compact, full-width grid: one line per family, a chip per model (short
  name, HF / adapter tags), the chosen models listed under it in their order with a
  checkpoint field each.
- Side sections fold: a triangle on each title, a one-line summary when folded, the
  state kept in the browser.
- Copy LoRA: the button names the app of the job's model (it said crispz-klein for a
  MOSS LoRA).
- Captions and the artifact check can use an OpenAI-compatible server (Unsloth Studio,
  LM Studio, llama.cpp, vLLM) instead of Ollama: Settings, "Caption model", API
  "OpenAI-compatible", URL and API key.

## 0.2.0 (2026-11-28)

From a finished dataset to a trained, scored LoRA, hands off.

### Training and scoring
- Create the AI-Toolkit job from a finished dataset, launch the training from Dataset
  Studio and follow it; copy the LoRA into an engine's LoRA folder.
- Score LoRA: the likeness of the trained LoRA on the card scale, with and without it;
  keep only the best save in the engine.
- Presets beyond Klein: FLUX.3, Z-Image Turbo, Qwen-Image, FLUX.1 Krea dev, Krea 2
  Turbo, Ideogram 4, MOSS-Image SFT and Base, MiniMax-H3-Image, and an SDXL checkpoint
  (Illustrious, Pony) with tag captions and Re-caption.
- Train on your own checkpoint for every preset ai-toolkit can load one for (Ideogram 4
  refused by name, Klein and Krea 2 bf16 only); the score uses the same file when the
  engine has it.
- Send to training: the rest of the chain on a finished dataset, by hand.

### Autopilot and queue
- One click from the reference photo to a scored LoRA; a queue of projects, one after
  the other, with the engine swapped between steps.
- The queue follows each project's "Run goes all the way to the LoRA" box (dataset
  only otherwise) and shows it before the start.
- An interrupted chain says so and can be resumed with its queue.
- Safeguards for unattended runs: gated Hugging Face check before the first card,
  trigger word in the LoRA metadata, desktop notifications.
- A text-to-image dataset engine (crispz-ideogram, crispz-krea2) is refused before the
  queue starts.

### Runs
- Stop after 3 tries in a row copied back from the reference (setting "stop after"),
  and after 3 cards in a row failing with the same engine error.
- The edit speed mode (Lightning) goes to qwen-edit only.
- An engine still booting is waited for; localhost is always in NO_PROXY (Gradio quit
  at boot behind a proxy).
- After a first Ollama timeout, the rest of the run goes without it (captions from the
  prompt line, no artifact check), said once, with a reminder to Re-caption.

### Projects and review
- Home screen: the list of projects as tiles (thumbnail, progress, stage, engine, LoRA
  model, best LoRA score, what is running), grouped by LoRA model or by a group of
  yours, by engine or by stage; search, stage filter, sort; Hide / Show; drawn in
  batches as the page scrolls. A click opens the project screen.
- Clone a project (with or without its renders), Delete a project.
- Review tools: cards too close to each other, Info, Compare; send a photo from
  IrfanView.

### Interface
- Settings: the dialog scrolls; nameless engines and shared ports are refused.
- Terminal: a start banner (engines, ai-toolkit, projects) and coloured log lines.

## 0.1.0 (2026-10-29)

First version: a standalone app that drives and launches the crispz family engines,
renders a captioned character dataset from one reference photo and scores each card's
likeness against it (ArcFace).
