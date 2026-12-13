"""crispz-dataset-studio - a dataset project: state on disk, the run loop, the export.

A project is ONE folder under projects/<name>/:
    project.json      everything below (re-read / re-written at every operation)
    reference.png     the main reference photo (the edit input); reference_2.png up to
                      reference_4.png: more photos of the same subject (2026-12-12)
    cards/NNN_tK.png  every try K of card NNN (kept: the user can go back)
    export/           the last ZIP and its unpacked pairs

project.json:
    {"name", "created", "engine", "reference", "references", "ref_analysis",
     "ref_check", "ref_embedding", "ref_faces",
     "settings": {"promptset", "prompts": [...], "width", "height", "steps",
                  "threshold", "max_rerolls", "caption_source", "trigger_word",
                  "detail_faces", "export_size", "export_format"},
     "cards": [{"index", "prompt", "status", "file", "seed", "score", "detail",
                "tries": [{"file", "seed", "score", "detail"}], "caption",
                "caption_source_used", "warnings", "error"}]}

Card statuses: pending (never rendered), done (rendered, kept), rejected (the user
dropped it: a run renders it again), failed (the engine refused; the error is kept).

The run loop (Runner) is a thread: for every card to render, 1 + max_rerolls tries
at most, each try = cli_edit(reference, prompt) -> cli_faces(result) -> likeness; the
first try above the threshold wins, else the best one is kept and the card says so.
Then the caption. project.json is saved after every card, so a crash or a Cancel
loses at most the card in flight and the next run resumes where it stopped (only
pending / rejected / failed cards are rendered, unless force=True).

Cancel is checked between tries: the engine's own queue finishes the image in
flight (3 s on klein, 15 s on flux3), we do not interrupt it remotely.
"""

import os
import io
import re
import json
import time
import random
import shutil
import zipfile
import threading

import ds_likeness
import ds_look
import ds_captions
import ds_quality

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECTS_DIR = os.path.join(HERE, "projects")
PROMPTSETS_DIR = os.path.join(HERE, "promptsets")

# Exports follow the family layout (crispz-klein cz_imageio: default_output_dir "out"
# next to the app, a YYYY-MM-DD subfolder per day). On top of it, one folder per
# export, the LOT: <out>/<date>/<project>_<YYYYMMDD-HHMMSS>/ holding the NNN.png +
# NNN.txt pairs, with <lot>.zip beside it. A lot is never overwritten: two exports of
# the same project the same second get _2, _3 (the family's _unique_path rule). The
# working files (reference, cards/, tries) stay in projects/<name>/ (2026-10-29).
DEFAULT_OUTPUT_DIR = "out"


def output_root(output_dir=None):
    """The absolute export root: a relative setting is taken from the app folder."""
    d = (output_dir or "").strip() or DEFAULT_OUTPUT_DIR
    d = os.path.expanduser(d)
    if not os.path.isabs(d):
        d = os.path.join(HERE, d)
    return os.path.normpath(d)


def _unique_dir(path):
    if not os.path.exists(path) and not os.path.exists(path + ".zip"):
        return path
    i = 2
    while os.path.exists(f"{path}_{i}") or os.path.exists(f"{path}_{i}.zip"):
        i += 1
    return f"{path}_{i}"


def lot_dir(name, output_dir=None, date_subfolders=True, now=None):
    """(lot folder, path relative to the output root) for a new export of `name`."""
    root = output_root(output_dir)
    t = now or time.localtime()
    parent = os.path.join(root, time.strftime("%Y-%m-%d", t)) if date_subfolders else root
    lot = _unique_dir(os.path.join(parent, f"{safe_name(name)}_{time.strftime('%Y%m%d-%H%M%S', t)}"))
    return lot, os.path.relpath(lot, root).replace(os.sep, "/")

# The engines with edit speed modes (spec.fast: Lightning LoRA, model profile). The
# other family apps inherited the protocol field but refuse any mode but 'off'
# (2026-11-17: MiniMax, "unknown edit speed: 'Lightning 8 steps'", on every card of a
# clone of a qwen-edit project). The setting is kept on the project, only not sent.
FAST_TOOLS = {"crispz-qwen-edit"}
# Cards in a row failing with the same engine error that stop a run.
FAIL_STOP = 3

DEFAULT_SETTINGS = {
    "promptset": "character-25", "prompts": [], "width": 1024, "height": 1024,
    "steps": None, "threshold": 35, "max_rerolls": 2, "caption_source": "prompt",
    "trigger_word": "", "detail_faces": None, "export_size": 1024,
    "export_format": "png", "guidance": None,
    # "fixed" sends width x height; "reference" sends no size at all, so the engine
    # keeps the input's own dimensions (qwen-edit edits in place; klein renders at the
    # reference's size). Added on 2026-10-30: a 896x1344 portrait reference forced into
    # 1024x1024 on qwen-edit came back recomposed and doubled.
    "size_mode": "fixed",
    # spec.fast of the edit op (protocol v1, klein and qwen-edit): "" = the engine's
    # own setting, "off", "auto" (the model's profile), "lightning-4", "lightning-8"
    # (the Lightning LoRA stacked on the edit model). Without it qwen-edit ran its
    # 8-step default WITHOUT the Lightning LoRA (2026-10-30: ghosted, tiled faces).
    "fast": "",
    # Visual checks beside the likeness (ds_quality, 2026-10-30): a try that is the
    # reference copied back (correlation >= 0.9) or, with Ollama, one with ghosting
    # or doubling is flagged and re-rolled like a low score.
    "copy_check": True, "artifact_check": False,
    # Stop the run after this many tries IN A ROW flagged "reference copied back" (0 =
    # never). 2026-11-16: an engine answered every edit with the reference itself
    # (similarity 0.93 to 1.00 on six tries in a row); the run would have gone on for
    # 25 cards x 3 tries, about 80 minutes of copies.
    "copy_stop": 3,
    # What the dataset is about (2026-12-12): "character" checks the face against the
    # reference photos; "style", "object" and "concept" have no face to score. And
    # whether the reference photos after the first go to the engine as extra refs.
    "dataset_type": "character", "refs_extra": True,
    # Without a face (style, object, concept): how a card is made, "auto" = a new image
    # generated from the reference photos when the engine can (gen op with refs), else
    # an edit of the main photo; "edit" = always an edit. And the look score (ds_look):
    # its method and the floor under which a try is re-rolled (0 = shown only).
    "make_mode": "auto", "look_method": "auto", "look_threshold": 0,
    # "New in its style" (2026-12-13): how many OTHER images of the set go along as
    # references with the card's own (0 to 3, within the engine's max_refs): the engine
    # sees the style the images share instead of one photograph.
    "style_refs": 2,
    # The engine's checkpoint for this project (spec.model, the protocol's per-call
    # switch: klein calls set_zimage_model). Empty = the engine's own setting. Added
    # on 2026-10-29 so a dataset can run on klein-4B while the user's app stays on 9B.
    "model": "",
    # Prefixed to EVERY line sent to the engine ("the same black panther humanoid with
    # a hair bun, "): the identity phrase. "same person" alone loses a non-human
    # character's traits on close-ups (25-shot run of 2026-10-29). Captions do not
    # carry it: the trigger word is the training-side identity.
    "subject": "",
    # Autopilot (ds_autopilot, 2026-11-01): Run chains the dataset, the export, the
    # ai-toolkit job, the training and the LoRA score. Preset and steps of the job,
    # and the engine the LoRA is scored on ("" = no score).
    "autopilot": False, "auto_preset": "klein4b", "auto_steps": 1500,
    # Several models trained on the same dataset, one after the other (2026-12-10):
    # auto_presets (auto_preset = its first, kept for what reads one model) and a
    # checkpoint per model (train_checkpoints; sdxl_checkpoint stays the first one's).
    "auto_presets": [], "train_checkpoints": {},
    # auto_score_engine "auto" = the crispz app of the trained model (crispz-klein for
    # Klein, crispz-studio for Z-Image...: ds_aitoolkit.engine_for_preset)
    "auto_score": True, "auto_score_engine": "auto",
    # after the score, only the best save stays in the engine, as <job base>_best
    "auto_keep_best": True,
    # Captions in tags (caption_source "tags", ds_captions.TAGS): an optional prefix
    # after the trigger word, e.g. Pony's quality tags. sdxl_checkpoint: the SDXL
    # checkpoint (Illustrious, Pony... a .safetensors path or a HF repo) the "sdxl"
    # ai-toolkit preset trains on; empty = SDXL base (2026-11-02).
    "tag_prefix": "", "sdxl_checkpoint": "",
    # Cards too close to each other (ds_similar): the largest dHash distance (of 64
    # bits) still reported as "too close"; 0 = near-identical only (2026-11-06).
    "similar_max": 6,
}

# A line the face model cannot judge (rear view, closed eyes, face hidden): the card
# is rendered once, shown as "unscored", never re-rolled on its score. Explicit with
# a trailing #noscore, or guessed from the wording (announced per card).
NOSCORE_MARK = "#noscore"
NOSCORE_WORDS = ("rear view", "from behind", "walking away", "back to the camera",
                 "eyes closed", "face hidden", "facing away")


def split_line(prompt, guess=True):
    """(text without the mark, scored: bool, reason or None). guess=False (a dataset
    with no face) keeps only the explicit #noscore mark."""
    t = (prompt or "").strip()
    if t.lower().endswith(NOSCORE_MARK):
        return t[:-len(NOSCORE_MARK)].rstrip(" ,"), False, "marked #noscore"
    if not guess:
        return t, True, None
    low = t.lower()
    for w in NOSCORE_WORDS:
        if w in low:
            return t, False, f"'{w}' in the line: the face model cannot judge it"
    return t, True, None


def resolved_text(image_path, text, settings):
    """The card's text as the engine really rendered it. The engines expand the
    {a|b|c} groups and __wildcards__ of a prompt themselves, bound to the seed, and
    the protocol result does not carry the expanded line: only the PNG does, in the
    "crispz" chunk (json, key "prompt", subject prefix included). Exported lot of
    2026-10-30: two captions still read "{dark suit|elegant blouse}", so the
    caption is built from that chunk when the line has a group or a wildcard. The
    raw text is kept when the chunk is missing (another engine, a copied file)."""
    if "{" not in (text or "") and "__" not in (text or ""):
        return text
    try:
        from PIL import Image
        with Image.open(image_path) as im:
            meta = json.loads(im.info.get("crispz") or "{}")
    except Exception:
        return text
    used = " ".join((meta.get("prompt") or "").split())
    if not used:
        return text
    subj = " ".join(((settings or {}).get("subject") or "").split()).rstrip(" ,")
    if subj and used.startswith(subj + ", "):
        return used[len(subj) + 2:]
    return used


def engine_prompt(prompt, settings):
    """The line as the engine gets it: subject prefix + text without the mark."""
    text, _, _ = split_line(prompt)
    subj = " ".join(((settings or {}).get("subject") or "").split()).rstrip(" ,")
    return f"{subj}, {text}" if subj and text else (subj or text)

_LOCK = threading.RLock()
_LOG_HOOK = None


def set_log_hook(fn):
    global _LOG_HOOK
    _LOG_HOOK = fn


def _log(msg):
    line = f"[project] {msg}"
    (_LOG_HOOK or (lambda s: print(s, flush=True)))(line)


# ----------------------------------------------------------------------------
# Prompt sets
# ----------------------------------------------------------------------------
def parse_promptset(text):
    """One prompt per non-empty, non-comment line (a trailing #noscore is kept: it is
    part of the line, see split_line)."""
    out = []
    for line in (text or "").splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            out.append(s)
    return out


def list_promptsets():
    out = []
    if os.path.isdir(PROMPTSETS_DIR):
        for f in sorted(os.listdir(PROMPTSETS_DIR)):
            if f.lower().endswith(".txt"):
                p = os.path.join(PROMPTSETS_DIR, f)
                with open(p, encoding="utf-8") as fh:
                    n = len(parse_promptset(fh.read()))
                out.append({"name": f[:-4], "count": n})
    return out


def load_promptset(name):
    p = os.path.join(PROMPTSETS_DIR, f"{name}.txt")
    if not os.path.isfile(p):
        raise FileNotFoundError(f"prompt set not found: {name}")
    with open(p, encoding="utf-8") as fh:
        return parse_promptset(fh.read())


# ----------------------------------------------------------------------------
# Project files
# ----------------------------------------------------------------------------
def safe_name(name):
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", str(name or "").strip()).strip("-.")
    if not s:
        raise ValueError("empty project name")
    return s[:64]


def project_dir(name):
    return os.path.join(PROJECTS_DIR, safe_name(name))


def delete(name):
    """Removes the project's folder (cards, tries, reference, settings), nothing else:
    exports in the output folder, ai-toolkit jobs and the LoRAs copied into engines
    stay where they are."""
    d = project_dir(name)
    root = os.path.abspath(PROJECTS_DIR)
    if os.path.dirname(os.path.abspath(d)) != root or not os.path.isfile(
            os.path.join(d, "project.json")):
        raise FileNotFoundError(f"no project named '{name}'")
    with _LOCK:
        shutil.rmtree(d)
    _log(f"deleted project '{os.path.basename(d)}' (its folder; exports, ai-toolkit jobs "
         f"and copied LoRAs are kept)")
    return os.path.basename(d)


def list_projects():
    out = []
    if os.path.isdir(PROJECTS_DIR):
        for d in sorted(os.listdir(PROJECTS_DIR)):
            pj = os.path.join(PROJECTS_DIR, d, "project.json")
            if os.path.isfile(pj):
                try:
                    p = load(d)
                except Exception:
                    continue
                cards = p.get("cards") or []
                done = sum(1 for c in cards if c.get("status") == "done")
                failed = sum(1 for c in cards if c.get("status") == "failed")
                scores = [h for h in p.get("lora_scores") or [] if h.get("mean_lora") is not None]
                best = max(scores, key=lambda h: h["mean_lora"]) if scores else None
                if not p.get("reference"):
                    stage = "new"
                elif best:
                    stage = "scored"
                elif p.get("last_aitk"):
                    stage = "trained"
                elif cards and done == len(cards):
                    stage = "dataset"
                else:
                    stage = "rendering"
                try:
                    updated = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(pj)))
                except OSError:
                    updated = p.get("created") or ""
                out.append({"name": d, "created": p.get("created"), "updated": updated,
                            "engine": p.get("engine"),
                            "has_reference": bool(p.get("reference")),
                            "reference": p.get("reference") or "",
                            "references": len(refs_of(p)),
                            "dataset_type": (p.get("settings") or {}).get("dataset_type")
                            or "character",
                            "cards": len(cards), "done": done, "failed": failed,
                            "stage": stage, "hidden": bool(p.get("hidden")),
                            "group": p.get("group") or "",
                            "job": (p.get("last_aitk") or {}).get("job") or "",
                            "lora_score": best["mean_lora"] if best else None,
                            "base_score": best.get("mean_base") if best else None,
                            "autopilot": bool((p.get("settings") or {}).get("autopilot")),
                            "auto_preset": (p.get("settings") or {}).get("auto_preset") or "",
                            "auto_presets": (p.get("settings") or {}).get("auto_presets")
                            or [(p.get("settings") or {}).get("auto_preset") or ""]})
    return out


def set_meta(name, hidden=None, group=None):
    """Project-list bookkeeping (2026-11-28): hide or show a project, set its group
    ('' = grouped by the model its LoRA trains on). The renders are not touched."""
    p = load(name)
    if hidden is not None:
        p["hidden"] = bool(hidden)
    if group is not None:
        p["group"] = " ".join(str(group).split())[:60]
    save(p)
    return p


def create(name, engine=None, promptset="character-25"):
    d = project_dir(name)
    if os.path.isdir(d):
        raise FileExistsError(f"project already exists: {os.path.basename(d)}")
    os.makedirs(os.path.join(d, "cards"))
    settings = dict(DEFAULT_SETTINGS)
    settings["promptset"] = promptset
    try:
        settings["prompts"] = load_promptset(promptset)
    except FileNotFoundError:
        settings["prompts"] = []
    p = {"name": os.path.basename(d), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
         "engine": engine or "", "reference": "", "ref_embedding": None,
         "ref_faces": 0, "settings": settings, "cards": []}
    _rebuild_cards(p)
    save(p)
    return p


def clone(src_name, new_name, with_renders=True):
    """A copy of a project under a new name, to vary one setting (model, subject,
    prompts) without losing the original. with_renders=True copies the cards and every
    try as they are; False keeps the reference, its face embedding, the settings and
    the prompts, and resets every card to pending (a fresh run of the same identity).
    The last export is not carried over: the lot belongs to the source project."""
    src = load(src_name)
    sd = project_dir(src["name"])
    dd = project_dir(new_name)
    if os.path.exists(dd):
        raise FileExistsError(f"project already exists: {os.path.basename(dd)}")
    os.makedirs(os.path.join(dd, "cards"))
    with _LOCK:
        for f in refs_of(src):
            if os.path.isfile(os.path.join(sd, f)):
                shutil.copy2(os.path.join(sd, f), os.path.join(dd, f))
        p = json.loads(json.dumps(src))
        if with_renders:
            cdir = os.path.join(sd, "cards")
            for f in os.listdir(cdir) if os.path.isdir(cdir) else []:
                if os.path.isfile(os.path.join(cdir, f)):
                    shutil.copy2(os.path.join(cdir, f), os.path.join(dd, "cards", f))
        else:
            p["cards"] = []
            _rebuild_cards(p)
    p["name"] = os.path.basename(dd)
    p["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
    p["cloned_from"] = src["name"]
    p.pop("last_export", None)
    p.pop("last_aitk", None)
    save(p)
    _log(f"cloned '{src['name']}' to '{p['name']}' "
         f"({'with its renders' if with_renders else 'settings and reference only'})")
    return p


def load(name):
    with open(os.path.join(project_dir(name), "project.json"), encoding="utf-8") as fh:
        return json.load(fh)


def save(p):
    d = project_dir(p["name"])
    tmp = os.path.join(d, "project.json.tmp")
    with _LOCK:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(p, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, os.path.join(d, "project.json"))


def _rebuild_cards(p):
    """Cards follow the prompt list: an existing card keeps its renders when its
    prompt text is unchanged, a changed line resets the card to pending (the render
    no longer matches its prompt), extra cards are dropped."""
    if p.get("imported"):
        return                       # an imported set: its cards are the images
    old = {c["index"]: c for c in p.get("cards") or []}
    cards = []
    for i, prompt in enumerate(p["settings"].get("prompts") or [], start=1):
        c = old.get(i)
        _, scored, _ = split_line(prompt, guess=is_character(p))
        if c and c.get("prompt") == prompt:
            c["scored"] = scored
            cards.append(c)
        else:
            cards.append({"index": i, "prompt": prompt, "status": "pending", "file": "",
                          "seed": None, "score": None, "detail": {}, "tries": [],
                          "caption": "", "caption_source_used": "", "warnings": [],
                          "error": "", "scored": scored})
    p["cards"] = cards


def update_settings(p, new):
    """Applies a settings dict from the UI. Changing the prompt set reloads its
    lines; editing 'prompts' directly wins over 'promptset'."""
    s = p["settings"]
    old_type = s.get("dataset_type") or "character"
    if p.get("imported") and "trigger_word" in new:
        swap_trigger(p, s.get("trigger_word") or "", str(new.get("trigger_word") or ""))
    if p.get("imported") and ("prompts" in new or "promptset" in new):
        # the lines of an imported set are its captions as they came: a prompt set
        # would have nothing to render (every card is an image already)
        new = {k: v for k, v in new.items() if k not in ("prompts", "promptset")}
    # Picking a prompt set ALWAYS reloads its lines (even under the same name: the
    # lines may have been edited by hand since, which is exactly when the user picks
    # the set again to get them back, 2026-10-29).
    if "promptset" in new and "prompts" not in new:
        s["promptset"] = new["promptset"]
        s["prompts"] = load_promptset(new["promptset"])
    for k, v in new.items():
        if k == "prompts":
            s["prompts"] = parse_promptset("\n".join(v) if isinstance(v, list) else v)
        elif k in DEFAULT_SETTINGS:
            s[k] = v
    for k in ("width", "height", "export_size"):
        s[k] = max(64, min(4096, int(s.get(k) or DEFAULT_SETTINGS[k])))
    s["threshold"] = max(0, min(100, int(s.get("threshold") or 0)))
    s["max_rerolls"] = max(0, min(10, int(s.get("max_rerolls") or 0)))
    s["steps"] = int(s["steps"]) if s.get("steps") not in (None, "", 0, "0") else None
    s["guidance"] = float(s["guidance"]) if s.get("guidance") not in (None, "") else None
    s["model"] = str(s.get("model") or "").strip()
    if s.get("size_mode") not in ("fixed", "reference"):
        s["size_mode"] = "fixed"
    s["fast"] = str(s.get("fast") or "").strip().lower()
    if s["fast"] not in ("", "off", "auto", "lightning-4", "lightning-8"):
        s["fast"] = ""
    s["copy_check"] = bool(s.get("copy_check", True))
    if s.get("dataset_type") not in DATASET_TYPES:
        s["dataset_type"] = "character"
    s["refs_extra"] = bool(s.get("refs_extra", True))
    if s.get("make_mode") not in ("auto", "edit"):
        s["make_mode"] = "auto"
    if s.get("look_method") not in ds_look.METHODS:
        s["look_method"] = "auto"
    try:
        s["look_threshold"] = max(0, min(100, int(s.get("look_threshold") or 0)))
    except (TypeError, ValueError):
        s["look_threshold"] = 0
    # A new dataset type brings its own prompt set, when the lines are still the
    # previous type's set untouched (hand-edited lines are never replaced)
    if s["dataset_type"] != old_type and s.get("promptset") == TYPE_SETS.get(old_type) \
            and "promptset" not in new:
        try:
            untouched = s.get("prompts") == load_promptset(s["promptset"])
        except FileNotFoundError:
            untouched = False
        if untouched:
            try:
                s["prompts"] = load_promptset(TYPE_SETS[s["dataset_type"]])
                s["promptset"] = TYPE_SETS[s["dataset_type"]]
            except FileNotFoundError:
                pass
    try:
        s["style_refs"] = max(0, min(3, int(s.get("style_refs") if s.get("style_refs")
                                            not in (None, "") else 2)))
    except (TypeError, ValueError):
        s["style_refs"] = 2
    s["artifact_check"] = bool(s.get("artifact_check"))
    try:
        s["copy_stop"] = max(0, min(30, int(s.get("copy_stop") if s.get("copy_stop")
                                            not in (None, "") else 3)))
    except (TypeError, ValueError):
        s["copy_stop"] = 3
    s["subject"] = " ".join(str(s.get("subject") or "").split())
    s["tag_prefix"] = " ".join(str(s.get("tag_prefix") or "").split())
    try:
        s["similar_max"] = max(0, min(32, int(s.get("similar_max") if s.get("similar_max")
                                              not in (None, "") else 6)))
    except (TypeError, ValueError):
        s["similar_max"] = 6
    s["sdxl_checkpoint"] = str(s.get("sdxl_checkpoint") or "").strip().strip('"')
    if s.get("caption_source") not in ("prompt", "ollama", "both", "tags"):
        s["caption_source"] = "prompt"
    if s.get("export_format") not in ("png", "jpg"):
        s["export_format"] = "png"
    s["autopilot"] = bool(s.get("autopilot"))
    s["auto_score"] = bool(s.get("auto_score", True))
    s["auto_keep_best"] = bool(s.get("auto_keep_best", True))
    s["auto_score_engine"] = str(s.get("auto_score_engine") or "").strip()
    try:
        s["auto_steps"] = max(50, min(100000, int(s.get("auto_steps") or 1500)))
    except (TypeError, ValueError):
        s["auto_steps"] = 1500
    import ds_aitoolkit
    if s.get("auto_preset") not in ds_aitoolkit.PRESETS:
        s["auto_preset"] = ds_aitoolkit.DEFAULT_PRESET
    if "auto_presets" in new or not s.get("auto_presets"):
        s["auto_presets"] = ds_aitoolkit.normalize_presets(
            s.get("auto_presets") if "auto_presets" in new else [], s["auto_preset"])
        if "auto_presets" in new:
            s["auto_preset"] = s["auto_presets"][0]
    elif "auto_preset" in new and s["auto_preset"] not in s["auto_presets"]:
        # the single 'Train on' changed by an older page: it leads the list
        s["auto_presets"] = [s["auto_preset"]] + [x for x in s["auto_presets"] if x != s["auto_preset"]]
    ck = s.get("train_checkpoints") if isinstance(s.get("train_checkpoints"), dict) else {}
    s["train_checkpoints"] = {k: str(v or "").strip().strip('"') for k, v in ck.items()
                              if k in ds_aitoolkit.PRESETS and str(v or "").strip()}
    if "train_checkpoints" in new:
        s["sdxl_checkpoint"] = s["train_checkpoints"].get(s["auto_preset"], "")
    _rebuild_cards(p)
    save(p)
    return p


# Several reference photos (2026-12-12): up to 4 photos of the same subject. The first
# one is the MAIN photo, the edit input of every card (an edit transforms ONE image);
# the others go to the engine as extra references when it takes them (refs_extra), and
# for a character their faces are averaged into the identity the likeness is scored
# against: one photo with a hard light or a smile pulls the score less. A photo that
# does not look like the others (pairwise ArcFace cosine below REF_CONSISTENCY) is
# named in a warning: another person in the set spoils the average.
MAX_REFS = 4
REF_CONSISTENCY = 0.4
# What the dataset is about (2026-12-12). Only a character has a face to check: the
# other types render without the likeness (one try per card, said once per run).
DATASET_TYPES = ("character", "style", "object", "concept")
TYPE_SETS = {"character": "character-25", "style": "style-25", "object": "object-25",
             "concept": "concept-25"}
# What the engine is told about the reference photos, after the line (engine_prompt).
# A character needs nothing: the edit keeps the face of the input.
TYPE_GUIDE = {
    "style": ("Render it in exactly the same art style as the reference image(s): same "
              "medium, line work, brushwork, colour palette, lighting and texture. Do not "
              "copy the subject or the composition of the reference."),
    "object": ("It must be exactly the one shown in the reference image(s): same shape, "
               "proportions, colours, materials and details."),
    "concept": "Follow the concept shown in the reference image(s) exactly.",
}


def refs_of(p):
    """The project's reference photos, main first (a project from before 2026-12-12
    has only 'reference')."""
    r = [x for x in (p.get("references") or []) if x]
    if not r and p.get("reference"):
        r = [p["reference"]]
    return r


def is_character(p):
    return ((p.get("settings") or {}).get("dataset_type") or "character") == "character"


def _ref_name(taken):
    for i in range(1, MAX_REFS + 1):
        n = "reference.png" if i == 1 else f"reference_{i}.png"
        if n not in taken:
            return n
    raise ValueError(f"{MAX_REFS} reference photos at most")


def _reset_cards(p, d):
    # The renders of the previous identity go: a new reference means a new dataset,
    # and NNN_tK.png names would otherwise mix two people (seen on 2026-10-29).
    cards_dir = os.path.join(d, "cards")
    for f in os.listdir(cards_dir) if os.path.isdir(cards_dir) else []:
        try:
            os.remove(os.path.join(cards_dir, f))
        except OSError:
            pass
    for c in p["cards"]:
        c.update({"status": "pending", "file": "", "seed": None, "score": None,
                  "detail": {}, "tries": [], "caption": "", "error": ""})


def _store_refs(p, refs):
    p["references"] = list(refs)
    p["reference"] = refs[0] if refs else ""
    keep = set(refs)
    p["ref_analysis"] = {k: v for k, v in (p.get("ref_analysis") or {}).items() if k in keep}
    _average_refs(p)


def set_reference(p, data, engine=None, mode="replace"):
    """Stores reference photos (bytes, or a list of bytes). mode "replace" (the
    default, the route of a single photo since 2026-10-29) drops the old photos and
    sends every card back to pending: a new identity. mode "add" appends to the set
    (MAX_REFS at most) and keeps the cards. With a running engine, the faces are
    analysed at once for a character. Returns (project, warning or None)."""
    from PIL import Image
    blobs = [b for b in (data if isinstance(data, (list, tuple)) else [data]) if b]
    if not blobs:
        raise ValueError("empty image")
    # every image decoded before anything changes on disk: one bad file refuses the lot
    imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in blobs]
    d = project_dir(p["name"])
    notes = []
    if mode == "replace":
        for f in refs_of(p):
            try:
                os.remove(os.path.join(d, f))
            except OSError:
                pass
        cur = []
        p["ref_analysis"], p["ref_embedding"], p["ref_check"] = {}, None, {}
        _reset_cards(p, d)
    else:
        cur = refs_of(p)
    room = MAX_REFS - len(cur)
    if room <= 0:
        raise ValueError(f"{MAX_REFS} reference photos at most: remove one first")
    if len(imgs) > room:
        notes.append(f"{len(imgs) - room} photo(s) left out: {MAX_REFS} at most")
        imgs = imgs[:room]
    for img in imgs:
        n = _ref_name(cur)
        img.save(os.path.join(d, n), "PNG")
        (p.setdefault("ref_analysis", {})).pop(n, None)
        cur.append(n)
    _store_refs(p, cur)
    p["ref_faces"] = 0 if mode == "replace" else p.get("ref_faces", 0)
    if engine is not None:
        w = refresh_reference_embedding(p, engine)
        if w:
            notes.append(w)
    save(p)
    return p, "; ".join(notes) or None


def edit_references(p, action, index=0):
    """remove / main (the photo at index becomes the edit input) / clear (every photo
    goes and the cards go back to pending, like a new identity). Returns (project,
    message)."""
    d = project_dir(p["name"])
    refs = refs_of(p)
    if action == "clear":
        for f in refs:
            try:
                os.remove(os.path.join(d, f))
            except OSError:
                pass
        p["ref_analysis"] = {}
        _store_refs(p, [])
        p["ref_faces"] = 0
        _reset_cards(p, d)
        save(p)
        return p, "reference photos cleared, every card is pending again"
    if not 0 <= int(index) < len(refs):
        raise ValueError(f"no reference photo #{int(index) + 1}")
    index = int(index)
    if action == "remove":
        f = refs.pop(index)
        try:
            os.remove(os.path.join(d, f))
        except OSError:
            pass
        _store_refs(p, refs)
        msg = f"photo {index + 1} removed"
        if index == 0 and refs:
            msg += "; the next one is now the main photo (the edit input)"
    elif action == "main":
        refs.insert(0, refs.pop(index))
        _store_refs(p, refs)
        msg = f"photo {index + 1} is now the main photo (the edit input)"
    else:
        raise ValueError(f"unknown action: {action}")
    if refs:
        p["ref_faces"] = ((p.get("ref_analysis") or {}).get(refs[0]) or {}).get("faces", 0)
    if any(c.get("status") == "done" for c in p["cards"]):
        msg += ": the cards already rendered keep their images and scores (Re-render to follow)"
    save(p)
    return p, msg


def _average_refs(p):
    """ref_embedding = the mean of the photos' unit face vectors (main face of each),
    ref_check = the consistency of the set. Pure Python, 512 floats per photo."""
    an = p.get("ref_analysis") or {}
    embs = [(f, ds_likeness._norm(an[f]["embedding"])) for f in refs_of(p)
            if (an.get(f) or {}).get("embedding")]
    embs = [(f, e) for f, e in embs if e]
    if not embs:
        # a project from before 2026-12-12 keeps the single embedding it has until
        # its photos are analysed (needs_analysis, at the next run)
        if an or not refs_of(p):
            p["ref_embedding"], p["ref_check"] = None, {}
        return
    mean = [sum(col) / len(embs) for col in zip(*(e for _, e in embs))]
    p["ref_embedding"] = ds_likeness._norm(mean)
    check = {"photos": len(embs), "outliers": []}
    if len(embs) > 1:
        refs = refs_of(p)
        worst = 1.0
        for f, e in embs:
            others = [sum(x * y for x, y in zip(e, o)) for g, o in embs if g != f]
            m = sum(others) / len(others)
            worst = min(worst, m)
            if m < REF_CONSISTENCY:
                check["outliers"].append({"photo": refs.index(f) + 1, "cosine": round(m, 3)})
        check["min"] = round(worst, 3)
    p["ref_check"] = check


def needs_analysis(p):
    """A character whose identity misses a photo's faces (or any embedding)."""
    if not is_character(p) or not refs_of(p):
        return False
    an = p.get("ref_analysis") or {}
    return not p.get("ref_embedding") or any(f not in an for f in refs_of(p))


def refresh_reference_embedding(p, engine):
    """cli_faces on every reference photo not analysed yet (character datasets
    only); returns a warning string or None."""
    refs = refs_of(p)
    if not refs or not os.path.isfile(os.path.join(project_dir(p["name"]), refs[0])):
        return "no reference image"
    if not is_character(p):
        return None
    an = p.setdefault("ref_analysis", {})
    warns = []
    many = len(refs) > 1
    for i, f in enumerate(refs, start=1):
        if f in an:
            continue
        r = engine.faces(os.path.join(project_dir(p["name"]), f))
        if not r.get("ok"):
            warns.append(f"reference faces: {r.get('error')}")
            continue
        faces = r.get("faces") or []
        main = ds_likeness.main_face(faces)
        an[f] = {"faces": len(faces), "embedding": main.get("embedding") if main else None}
        who = f"photo {i}" if many else "the reference"
        if not main:
            warns.append(f"no face found on {who}" + (": left out of the identity" if many
                         else ": likeness will be 0 for every card"))
        elif len(faces) > 1:
            warns.append(f"{len(faces)} faces on {who}: the largest one is the identity")
    p["ref_faces"] = (an.get(refs[0]) or {}).get("faces", 0)
    _average_refs(p)
    if not any((an.get(f) or {}).get("embedding") for f in refs):
        p["ref_embedding"] = None
    for o in (p.get("ref_check") or {}).get("outliers") or []:
        warns.append(f"photo {o['photo']} does not look like the others (cosine "
                     f"{o['cosine']}): another person? it pulls the identity away")
    return "; ".join(warns) or None


def score_floor(s):
    """The score under which a try is re-rolled: the likeness threshold for a
    character, the look threshold for the other types."""
    s = s or {}
    if (s.get("dataset_type") or "character") == "character":
        return int(s.get("threshold") or 0)
    return int(s.get("look_threshold") or 0)


def _call(engine, spec):
    """A card's engine call: gen when the spec has no input image, else edit."""
    return engine.edit(spec) if spec.get("input") else engine.gen(spec)


def _gen_size(ref_path, s):
    """width x height of a generated card: the project's size, or with size_mode
    "reference" the main photo's shape at the project's pixel count, 16 px steps."""
    w, h = int(s.get("width") or 1024), int(s.get("height") or 1024)
    if s.get("size_mode") != "reference":
        return w, h
    try:
        from PIL import Image
        with Image.open(ref_path) as im:
            rw, rh = im.size
    except Exception:
        return w, h
    area = w * h
    k = (area / float(rw * rh)) ** 0.5
    return max(256, int(round(rw * k / 16)) * 16), max(256, int(round(rh * k / 16)) * 16)


# Remake of one card from its own image (Runner._remake_card)
REMAKE_MODES = ("bigger", "style")
REMAKE_BIGGER = ("the same image, identical composition, subject, framing, pose, light and "
                 "tones, nothing added or removed; sharper and more detailed, at a higher "
                 "resolution")


def _remake_source(p, card):
    """The image a remake starts from: an imported card's original (its first try),
    else the card's current image."""
    first = (card.get("tries") or [{}])[0].get("file") if card.get("imported") else None
    return os.path.join(project_dir(p["name"]), first or card["file"])


def style_refs_for(p, card, n):
    """Up to n OTHER cards' source images, spread over the set (the card's own neighbours
    would be the same sitting): the extra references of "New in its style"."""
    others = [c for c in p["cards"] if c["index"] != card["index"] and c.get("file")
              and c.get("status") == "done" and os.path.isfile(_remake_source(p, c))]
    if n <= 0 or not others:
        return []
    n = min(n, len(others))
    pick = [others[round(i * (len(others) - 1) / max(1, n - 1))] for i in range(n)] if n > 1 \
        else [others[len(others) // 2]]
    out = []
    for c in pick:
        f = _remake_source(p, c)
        if f not in out:
            out.append(f)
    return out


def normalize_todo(p, only_small=True):
    """The cards Normalize redoes: every done card with an image, or only those whose
    source image has its long side under the project's (max of width and height)."""
    from PIL import Image
    target = max(int(p["settings"].get("width") or 1024), int(p["settings"].get("height") or 1024))
    out = []
    for c in p["cards"]:
        if c.get("status") != "done" or not c.get("file"):
            continue
        src = _remake_source(p, c)
        if not os.path.isfile(src):
            continue
        if only_small:
            try:
                with Image.open(src) as im:
                    if max(im.size) >= target:
                        continue
            except Exception:
                continue
        out.append(c)
    return out


def _scaled_size(path, long_side):
    """The image's shape with its long side at long_side, 16 px steps (never under 256)."""
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
    r = float(long_side) / max(w, h)
    return (max(256, int(round(w * r / 16)) * 16), max(256, int(round(h * r / 16)) * 16))


def cards_to_render(p, force=False, only=None):
    out = []
    for c in p["cards"]:
        if only is not None and c["index"] not in only:
            continue
        if c.get("imported"):
            continue                 # an imported image is never rendered again
        if force or c.get("status") in ("pending", "rejected", "failed"):
            out.append(c)
    return out


# ----------------------------------------------------------------------------
# The run loop
# ----------------------------------------------------------------------------
# What a GPU failure in an engine looks like (torch, the driver, cuBLAS, an OOM).
_CUDA_ERR = re.compile(r"CUDA error|cudaError|AcceleratorError|CUDA out of memory|CUBLAS_STATUS|"
                       r"device-side assert", re.I)


def _gpu_users_note():
    """': on the GPU now: <process> <MiB> ...' from nvidia-smi, '' when it is not there."""
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=8).stdout.strip()
    except Exception:
        return ""
    rows = [", ".join(x.strip() for x in l.split(",")) for l in out.splitlines() if l.strip()]
    return ("; on the GPU now: " + " | ".join(rows)) if rows else ""


class Runner:
    """One run at a time per process (the engine serializes the GPU anyway)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.thread = None
        self.cancel_flag = False
        self._remake = None
        self._say_later = None
        self.state = {"running": False, "project": None, "done": 0, "total": 0,
                      "current": None, "text": "", "ok": None, "error": "",
                      "started": None, "finished": None, "log": []}

    def _say(self, text):
        self.state["text"] = text
        self.state["log"] = (self.state["log"] + [text])[-200:]
        _log(text)

    def status(self):
        s = dict(self.state)
        s["log"] = s["log"][-30:]
        return s

    def cancel(self):
        if self.state["running"]:
            self.cancel_flag = True
            self._say("cancel requested: the card in flight finishes on the engine, "
                      "then the run stops")
            return True
        return False

    def start(self, name, engines, ollama_cfg, force=False, only=None, engine_name=None,
              seed=None, swap_engine=False, remake=None):
        """force on the WHOLE project (only=None) renders every card from scratch: its
        earlier tries are deleted. force on some cards (only=...) is the Re-roll: the
        card gets more tries and keeps the earlier ones, but only those rendered with
        the same engine prompt and model; a try made under another subject or model is
        dropped, it has no business in 'best of'. (The 25-card run of 2026-10-29 kept
        three tries of a previous subject per card.) seed = a base seed: try t of every
        card uses seed + t - 1, so two runs compare like for like (an A/B of models)."""
        with self.lock:
            if self.state["running"]:
                return {"ok": False, "error": "a run is already in progress"}
            p = load(name)
            if not p.get("reference"):
                return {"ok": False, "error": "set a reference photo first"}
            if remake:
                # one card made again from ITS OWN image (remake_modes), imported or not
                remake = dict(remake)
                if remake.get("mode") not in REMAKE_MODES:
                    return {"ok": False, "error": f"remake mode: {', '.join(REMAKE_MODES)}"}
                if remake.get("batch") and remake["mode"] == "bigger":
                    # Normalize set: every card with an image, the small ones only by
                    # default (an image already at the project's size is not redone)
                    todo = normalize_todo(p, only_small=remake.get("only_small", True))
                    if not todo:
                        return {"ok": True, "started": False,
                                "message": "nothing to normalize: every image is already at "
                                           "the project's size (untick 'only the small ones' "
                                           "to redo them all)"}
                    only = {c["index"] for c in todo}
                if not only or (len(only) != 1 and not remake.get("batch")):
                    return {"ok": False, "error": "a remake is for one card"}
                if remake["mode"] == "style" and not str(remake.get("prompt") or "").strip():
                    return {"ok": False, "error": "a new image in the card's style needs a line "
                                                  "saying what it shows"}
                todo = [c for c in p["cards"] if c["index"] in only and c.get("file")]
                if not todo:
                    return {"ok": False, "error": "this card has no image to start from"}
                if remake.get("batch"):
                    self._say_later = (f"normalize: {len(todo)} image(s) redone at the "
                                       f"project's size from their own image")
            else:
                todo = cards_to_render(p, force=force, only=only)
            self._remake = remake or None
            if not todo:
                return {"ok": True, "started": False,
                        "message": "nothing to render: every card is done "
                                   "(reject some, or use force)"}
            self.cancel_flag = False
            self.state.update({"running": True, "project": p["name"], "done": 0,
                               "total": len(todo), "current": None, "text": "",
                               "ok": None, "error": "", "started": time.time(),
                               "finished": None, "log": []})
            fresh = bool(force) and only is None
            self.thread = threading.Thread(
                target=self._run, args=(p, engines, ollama_cfg, todo, engine_name, fresh,
                                        None if seed is None else int(seed), bool(swap_engine)),
                daemon=True, name="ds-run")
            self.thread.start()
            return {"ok": True, "started": True, "total": len(todo)}

    def wait(self, timeout=None):
        if self.thread:
            self.thread.join(timeout)
        return not self.state["running"]

    # -- the loop -------------------------------------------------------------
    def _run(self, p, engines, ollama_cfg, todo, engine_name, fresh=False, base_seed=None,
             swap_engine=False):
        try:
            name = engine_name or p.get("engine") or None
            self._free_ollama(ollama_cfg)
            self._say(f"engine: checking {name or engines.default}")
            engine, r = engines.ensure(name, swap=swap_engine)
            if not r.get("ok"):
                raise RuntimeError(r.get("error"))
            if r.get("started"):
                self._say(r.get("message") or "engine started")
            p["engine"] = engine.name
            caps = engine.caps() or {}
            sup = caps.get("supports") or {}
            # A dataset without a face: a new image generated from the reference photos
            # (gen op with refs: klein and flux3 take several) rather than an edit of
            # the main photo, which keeps its subject and layout (2026-12-12)
            st = p["settings"]
            self._gen = (not is_character(p) and st.get("make_mode", "auto") == "auto"
                         and "gen" in (caps.get("ops") or []) and bool(sup.get("refs")))
            if not is_character(p) and st.get("make_mode", "auto") == "auto" and not self._gen:
                self._say(f"{caps.get('tool') or engine.name} cannot generate from reference "
                          f"images (gen with refs): every card is an edit of the main photo")
            if self._remake and self._remake.get("mode") == "bigger" and not sup.get("edit", True):
                raise RuntimeError(f"{caps.get('tool') or engine.name} cannot edit an image: "
                                   f"'Bigger' and Normalize need an engine that edits (klein, "
                                   f"flux3, qwen-edit...)")
            if getattr(self, "_say_later", None):
                self._say(self._say_later)
                self._say_later = None
            if not sup.get("edit", True) and not self._gen and not self._remake:
                raise RuntimeError(f"{caps.get('tool')} does not support the edit op: it is text "
                                   f"to image only and cannot render dataset cards. Render "
                                   f"with an engine that edits (klein, flux3, qwen-edit), or "
                                   f"clone a finished project with 'keep the renders'")
            if not is_character(p):
                lt = int(st.get("look_threshold") or 0)
                self._say(f"{st.get('dataset_type')} dataset: no face to check, each card gets "
                          f"a look score against the reference photos"
                          + (f" (re-rolled under {lt})" if lt else " (shown only, no re-roll)")
                          + (": cards generated from the photos" if self._gen else ""))
            elif not sup.get("faces", True):
                self._say("WARNING: this engine has no face service (insightface "
                          "missing?): likeness scores will all be 0")
            if needs_analysis(p):
                w = refresh_reference_embedding(p, engine)
                if w:
                    self._say(f"reference: {w}")
                save(p)
            d = project_dir(p["name"])
            ref = os.path.join(d, p["reference"])
            s = p["settings"]
            # the other photos ride along as extra references when the engine takes
            # them (max_refs, the main photo counts as one), said once
            self._extra = []
            extra = [os.path.join(d, f) for f in refs_of(p)[1:]]
            if extra and s.get("refs_extra", True):
                room = int(sup.get("max_refs") or 1) - 1 if sup.get("refs", True) else 0
                self._extra = extra[:max(0, room)]
                if len(self._extra) < len(extra):
                    self._say(f"{caps.get('tool') or engine.name} takes {max(0, room) + 1} reference(s): "
                              f"{len(extra) - len(self._extra)} extra photo(s) not sent"
                              + (", the faces of all of them still make the identity"
                                 if is_character(p) else ""))
                if self._extra:
                    self._say(f"{len(self._extra)} extra reference photo(s) sent with every edit")
            elif extra:
                self._say("extra reference photos not sent (turned off in the project)"
                          + (": they only refine the identity score" if is_character(p) else ""))
            self._look = None
            if not is_character(p):
                self._look = ds_look.Scorer([os.path.join(d, f) for f in refs_of(p)],
                                            s.get("look_method") or "auto", say=self._say,
                                            dataset_type=s.get("dataset_type"))
            if self._gen:
                # gen has no input image: every photo goes as a reference
                self._extra = [ref] + self._extra if s.get("refs_extra", True) else [ref]
            self._copy_streak = 0
            self._copy_stop = None
            self._fail_streak = []
            self._tool = str(caps.get("tool") or "")
            self._fast_said = False
            self._ollama_off = None
            for n, card in enumerate(todo, start=1):
                if self.cancel_flag:
                    self._say(f"cancelled after {n - 1} card(s)")
                    break
                self.state["current"] = card["index"]
                if self._remake:
                    self._remake_card(engine, p, card, d, s, ollama_cfg, caps, base_seed)
                else:
                    self._render_card(engine, p, card, ref, d, s, ollama_cfg, fresh, base_seed)
                save(p)
                self.state["done"] = n
                if self._copy_stop:
                    raise RuntimeError(self._copy_stop)
                # The same engine error card after card: stop instead of walking the
                # whole set (2026-11-17: a clone of a qwen-edit project kept its Lightning
                # speed mode, MiniMax refused all 25 cards with the same KeyError).
                if card.get("status") == "failed" or (self._remake and card.get("error")):
                    self._fail_streak.append(card.get("error") or "")
                else:
                    self._fail_streak = []
                if len(self._fail_streak) >= FAIL_STOP and len(set(self._fail_streak[-FAIL_STOP:])) == 1:
                    raise RuntimeError(f"stopped: {FAIL_STOP} cards in a row failed with the same "
                                       f"engine error: {self._fail_streak[-1]}")
            self.state["ok"] = not self.cancel_flag
            if self._ollama_off:
                self._say("reminder: Ollama was skipped after a timeout, the captions are "
                          "the prompt lines: stop the engine, then Re-caption")
        except Exception as e:
            self.state["ok"] = False
            self.state["error"] = f"{type(e).__name__}: {e}"
            self._say(f"run failed: {self.state['error']}")
        finally:
            self.state["running"] = False
            self.state["current"] = None
            self.state["finished"] = time.time()

    def _drop_stale_tries(self, card, d, prompt, model, fresh):
        """Removes the tries (and their files) that cannot compete with the ones about
        to be rendered: all of them on a fresh run, those of another prompt or model
        otherwise. Tries from before this rule (no 'prompt' recorded) count as stale."""
        keep, gone = [], []
        for tr in card.get("tries") or []:
            same = (tr.get("prompt") == prompt and (tr.get("model") or "") == model)
            (gone if fresh or not same else keep).append(tr)
        for tr in gone:
            try:
                os.remove(os.path.join(d, tr["file"]))
            except OSError:
                pass
        card["tries"] = keep
        if gone:
            self._say(f"card {card['index']:03d}: {len(gone)} earlier try(ies) dropped "
                      f"({'fresh run' if fresh else 'another subject, prompt or model'})")
        # the file names follow the try count: with tries removed, a new name is picked
        # past every file still on disk, so nothing is overwritten
        return keep

    # Ollama timing out during a run (2026-11-28: a 31B vision model next to the engine
    # took 280 s to load, past the 180 s limit, and was unloaded after each call: every
    # card waited 3 minutes for nothing). After the first timeout the rest of the run
    # does without it: captions from the prompt line, no artifact check; said once,
    # with Re-caption to run once the engine is stopped.
    def _ollama_settings(self, s):
        if not getattr(self, "_ollama_off", None):
            return s
        s = dict(s, artifact_check=False)
        if (s.get("caption_source") or "prompt") != "prompt":
            s["caption_source"] = "prompt"
        return s

    def _ollama_watch(self, error, what):
        e = str(error or "")
        if getattr(self, "_ollama_off", None) or not re.search(r"timed? ?out|TimeoutError", e, re.I):
            return
        self._ollama_off = what
        self._say(f"WARNING: Ollama timed out on {what}: the rest of this run goes without "
                  f"it (captions from the prompt line, no artifact check). A large vision "
                  f"model next to the engine loads too slowly: when the run is done, stop "
                  f"the engine and click Re-caption, or pick a smaller vision model")

    def _free_ollama(self, ollama_cfg):
        """Before a run: the models Ollama keeps in memory leave the GPU to the engine
        (config ollama.unload_before_run, default on), each said in the log."""
        cfg = ollama_cfg or {}
        if cfg.get("unload_before_run", True) is False or not cfg.get("url"):
            return                               # turned off, or no Ollama in Settings
        url = cfg["url"] if ds_captions.api_of(cfg) == "ollama" else ds_captions.DEFAULT_URL
        for m in ds_captions.ollama_loaded(url):
            if ds_captions.ollama_unload(url, m["name"]):
                self._say(f"Ollama: {m['name']} ({m['size_vram_gb']} GB) unloaded to leave the "
                          f"GPU to the engine (it reloads on its next use)")
            else:
                self._say(f"WARNING: Ollama keeps {m['name']} ({m['size_vram_gb']} GB) on the GPU "
                          f"and did not unload it: the engine may run out of memory")

    def _gpu_retry(self, engine, spec, r, idx, ollama_cfg):
        err = r.get("error") or ""
        if not engine.started_by_us():
            raise RuntimeError(f"card {idx:03d}: the GPU failed in engine '{engine.name}' ({err[:160]}); "
                               f"it was not started by Dataset Studio, restart it yourself"
                               + _gpu_users_note())
        self._say(f"card {idx:03d}: the GPU failed ({err[:120]}): restarting {engine.name} and "
                  f"trying the card again")
        engine.stop()
        self._free_ollama(ollama_cfg)
        lr = engine.launch(wait=True)
        if not lr.get("ok"):
            raise RuntimeError(f"card {idx:03d}: restarting {engine.name} after a GPU error failed: "
                               f"{lr.get('error')}")
        r2 = _call(engine, spec)
        if not r2.get("ok") and _CUDA_ERR.search(r2.get("error") or ""):
            raise RuntimeError(f"card {idx:03d}: the GPU failed again after a restart of {engine.name} "
                               f"({(r2.get('error') or '')[:160]}); the card's memory is probably "
                               f"full" + _gpu_users_note())
        if r2.get("ok"):
            self._say(f"card {idx:03d}: rendered after the restart")
        return r2

    def _remake_card(self, engine, p, card, d, s, ollama_cfg, caps, base_seed=None):
        """A card made again from its own image, not from the project's photos
        (2026-12-13, asked for imported sets): "bigger" renders the same picture at the
        project's size (an imported image too small for training), "style" a new
        picture of the given line in the image's style. The new render is a new try
        and becomes the card's image; the earlier ones stay in the try menu."""
        idx = card["index"]
        mode = self._remake["mode"]
        src = _remake_source(p, card)
        sup = caps.get("supports") or {}
        seed = base_seed if base_seed is not None else random.randint(0, 2 ** 31 - 1)
        long_side = max(int(s.get("width") or 1024), int(s.get("height") or 1024))
        w, h = _scaled_size(src, long_side)
        line = " ".join(str(self._remake.get("prompt") or "").split())
        if mode == "bigger":
            prompt = REMAKE_BIGGER
            spec = {"prompt": prompt, "input": src, "refs": [src], "seed": seed,
                    "width": w, "height": h}
        else:
            prompt = line.rstrip(" .,")
            if TYPE_GUIDE.get(s.get("dataset_type")):
                prompt = f"{prompt}. {TYPE_GUIDE[s['dataset_type']]}"
            room = max(0, int(sup.get("max_refs") or 1) - 1) if sup.get("refs") else 0
            want = int(s.get("style_refs", 2) or 0)
            extra = style_refs_for(p, card, min(want, room))
            if want and len(extra) < want:
                self._say(f"card {idx:03d}: {len(extra)} other image(s) of the set sent with it "
                          f"({caps.get('tool') or engine.name} takes {room + 1} reference(s))"
                          if room < want else
                          f"card {idx:03d}: only {len(extra)} other image(s) in the set to send")
            elif extra:
                self._say(f"card {idx:03d}: {len(extra)} other image(s) of the set sent as "
                          f"style references with it")
            if "gen" in (caps.get("ops") or []) and sup.get("refs"):
                spec = {"prompt": prompt, "refs": [src] + extra, "seed": seed,
                        "width": w, "height": h}
            else:
                self._say(f"card {idx:03d}: {caps.get('tool') or engine.name} cannot generate "
                          f"from a reference image: the new image is an edit of this one")
                spec = {"prompt": prompt, "input": src, "refs": [src], "seed": seed,
                        "width": w, "height": h}
        spec["out_dir"] = os.path.join(d, "cards")
        for k in ("steps",):
            if s.get(k):
                spec[k] = int(s[k])
        if (s.get("model") or "").strip():
            spec["model"] = s["model"].strip()
        if s.get("guidance") is not None:
            spec["guidance"] = float(s["guidance"])
        self._say(f"card {idx:03d}: remake '{mode}' from its own image at {w}x{h} (seed {seed})")
        t0 = time.time()
        r = _call(engine, spec)
        if not r.get("ok") and _CUDA_ERR.search(r.get("error") or ""):
            r = self._gpu_retry(engine, spec, r, idx, ollama_cfg)
        src_out = (r.get("images") or [None])[0] if r.get("ok") else None
        if not src_out or not os.path.isfile(src_out):
            card["error"] = r.get("error") or f"engine returned no image file ({src_out})"
            card.setdefault("warnings", []).append(f"remake failed: {card['error']}")
            self._say(f"card {idx:03d}: remake FAILED: {card['error']} (the card keeps its image)")
            return
        k = len(card.get("tries") or []) + 1
        while os.path.exists(os.path.join(d, "cards", f"{idx:03d}_t{k}.png")):
            k += 1
        dst_name = f"{idx:03d}_t{k}.png"
        shutil.move(src_out, os.path.join(d, "cards", dst_name))
        for ext in (".json", ".txt"):
            side = os.path.splitext(src_out)[0] + ext
            if os.path.isfile(side):
                try:
                    os.remove(side)
                except OSError:
                    pass
        dst = os.path.join(d, "cards", dst_name)
        if getattr(self, "_look", None):
            score, detail = self._look.score(dst)
        else:
            score, detail = None, {}
        detail = dict(detail, remake=mode)
        if mode == "bigger":
            caption, line_kept = card.get("caption") or "", card["prompt"]
        else:
            cap = ds_captions.caption_for(dst, line, self._ollama_settings(s), ollama_cfg)
            caption, line_kept = cap["caption"], line
            if cap.get("warning"):
                card.setdefault("warnings", []).append(cap["warning"])
        tr = {"file": f"cards/{dst_name}", "seed": r.get("seed_used", seed), "score": score,
              "detail": detail, "prompt": prompt, "model": (s.get("model") or "").strip(),
              "flags": [], "time_s": round(time.time() - t0, 1), "remake": mode,
              "caption": caption, "line": line_kept}
        card.setdefault("tries", []).append(tr)
        card.update({"status": "done", "file": tr["file"], "seed": tr["seed"], "score": score,
                     "detail": detail, "caption": caption, "prompt": line_kept, "error": ""})
        if p.get("imported"):
            s["prompts"] = [c["prompt"] for c in p["cards"]]
        self._say(f"card {idx:03d}: remade ({mode}), {tr['time_s']} s"
                  + (f", look {score}" if score is not None else "")
                  + "; the earlier image stays in the try menu")

    def _render_card(self, engine, p, card, ref, d, s, ollama_cfg, fresh=False,
                     base_seed=None):
        idx = card["index"]
        card.update({"status": "rendering", "error": "", "warnings": []})
        best = None
        character = is_character(p)
        text, scored, why = split_line(card["prompt"], guess=character)
        card["scored"] = scored
        n_tries = (1 + int(s.get("max_rerolls") or 0)) if scored else 1
        if not scored:
            self._say(f"card {idx:03d}: unscored ({why}): one try, kept as is")
        prompt = engine_prompt(card["prompt"], s)
        if not character and TYPE_GUIDE.get(s.get("dataset_type")):
            prompt = f"{prompt.rstrip(' .,')}. {TYPE_GUIDE[s['dataset_type']]}"
        gen = bool(getattr(self, "_gen", False))
        floor = score_floor(s)
        model = (s.get("model") or "").strip()
        self._drop_stale_tries(card, d, prompt, model, fresh)
        for t in range(1, n_tries + 1):
            if self.cancel_flag and t > 1:
                break
            seed = (base_seed + t - 1) if base_seed is not None else random.randint(0, 2 ** 31 - 1)
            if gen:
                spec = {"prompt": prompt, "refs": list(self._extra), "seed": seed,
                        "out_dir": os.path.join(d, "cards")}
                spec["width"], spec["height"] = _gen_size(ref, s)
            else:
                spec = {"prompt": prompt, "input": ref,
                        "refs": [ref] + list(getattr(self, "_extra", [])), "seed": seed,
                        "out_dir": os.path.join(d, "cards")}
            if s.get("size_mode") != "reference" and not gen:
                spec["width"], spec["height"] = int(s["width"]), int(s["height"])
            if s.get("fast"):
                if s["fast"] == "off" or getattr(self, "_tool", "") in FAST_TOOLS:
                    spec["fast"] = s["fast"]
                elif not getattr(self, "_fast_said", False):
                    self._fast_said = True
                    self._say(f"speed mode '{s['fast']}' ignored: only "
                              f"{', '.join(sorted(FAST_TOOLS))} has edit speed modes "
                              f"(this engine is {getattr(self, '_tool', '') or 'unknown'}); "
                              f"set Fast to 'engine setting' in the project to silence this")
            if (s.get("model") or "").strip():
                spec["model"] = s["model"].strip()
            if s.get("steps"):
                spec["steps"] = int(s["steps"])
            if s.get("guidance") is not None:
                spec["guidance"] = float(s["guidance"])
            if s.get("detail_faces") is not None:
                spec["detail_faces"] = bool(s["detail_faces"])
            self._say(f"card {idx:03d} try {t}/{n_tries}: rendering (seed {seed})")
            t0 = time.time()
            r = _call(engine, spec)
            if not r.get("ok") and _CUDA_ERR.search(r.get("error") or ""):
                # the driver dropped the engine's GPU work (2026-12-11: a 17 GB Ollama
                # model kept next to the engine filled the 5090, 'CUDA error: unknown
                # error'); the engine process cannot compute any more: restart it once
                # and try the card again, else stop with what holds the card
                r = self._gpu_retry(engine, spec, r, idx, ollama_cfg)
            if not r.get("ok"):
                card["status"] = "failed"
                card["error"] = r.get("error") or "engine error"
                self._say(f"card {idx:03d}: FAILED: {card['error']}")
                return
            for w in r.get("warnings") or []:
                if w not in card["warnings"]:
                    card["warnings"].append(w)
            src = (r.get("images") or [None])[0]
            if not src or not os.path.isfile(src):
                card["status"] = "failed"
                card["error"] = f"engine returned no image file ({src})"
                return
            k = len(card["tries"]) + 1
            while os.path.exists(os.path.join(d, "cards", f"{idx:03d}_t{k}.png")):
                k += 1
            dst_name = f"{idx:03d}_t{k}.png"
            dst = os.path.join(d, "cards", dst_name)
            if os.path.abspath(src) != os.path.abspath(dst):
                shutil.move(src, dst)
                # the engine writes a sidecar .json / .txt next to some images; tidy it
                for ext in (".json", ".txt"):
                    side = os.path.splitext(src)[0] + ext
                    if os.path.isfile(side):
                        try:
                            os.remove(side)
                        except OSError:
                            pass
            fr = engine.faces(dst) if character else {"ok": False}
            if not character:
                score, detail = (self._look.score(dst) if getattr(self, "_look", None)
                                 else (0, {"reason": "no look scorer"}))
            elif fr.get("ok"):
                score, detail = ds_likeness.score(p.get("ref_embedding"), fr.get("faces"))
            else:
                score, detail = 0, {"reason": f"faces: {fr.get('error')}"}
            flags, qdetail = ds_quality.check(ref, dst, self._ollama_settings(s), ollama_cfg)
            a = str(qdetail.get("artifact") or "")
            self._ollama_watch(a if a.startswith("not checked") else "", "the artifact check")
            detail = dict(detail, **qdetail)
            tr = {"file": f"cards/{dst_name}", "seed": r.get("seed_used", seed),
                  "score": score, "detail": detail, "prompt": prompt, "model": model,
                  "flags": flags, "time_s": round(time.time() - t0, 1)}
            card["tries"].append(tr)
            self._say(f"card {idx:03d} try {t}: {'likeness' if character else 'look'} {score} "
                      f"({detail.get('reason') or ('cos ' + str(detail.get('cosine')) if character else detail.get('method', '') + ', closest photo ' + str(detail.get('closest_photo')))}), "
                      f"{tr['time_s']} s" + (f"; FLAGGED: {'; '.join(flags)}" if flags else ""))
            if any(f.startswith("looks like the reference copied back") for f in flags):
                self._copy_streak = getattr(self, "_copy_streak", 0) + 1
            else:
                self._copy_streak = 0
            limit = int(s.get("copy_stop", 3) or 0)
            if limit and self._copy_streak >= limit:
                self._copy_stop = (
                    f"stopped: {self._copy_streak} tries in a row came back as the reference "
                    f"itself (engine '{engine.name}'): it does not vary the image, the dataset "
                    f"would be copies of the reference. Check one edit by hand in the app, or "
                    f"render with klein, flux3 or qwen-edit. Setting copy_stop = 0 turns this "
                    f"stop off")
                self._say(self._copy_stop)
            # the best try: an unflagged one first, then the score
            if best is None or (not flags, score) > (not best.get("flags"), best["score"]):
                best = tr
            if not scored or (score >= floor and not flags):
                break
            if getattr(self, "_copy_stop", None):
                break
        if best is None:
            card["status"] = "failed"
            card["error"] = "cancelled before the first try"
            return
        card.update({"status": "done", "file": best["file"], "seed": best["seed"],
                     "score": best["score"], "detail": best["detail"]})
        if best.get("flags"):
            card["warnings"].append("kept try is flagged: " + "; ".join(best["flags"]))
        if not scored:
            card["detail"] = dict(best["detail"], unscored=why)
        elif best["score"] < floor:
            card["warnings"].append(f"best of {len(card['tries'])} tries is below the "
                                    f"threshold ({best['score']} < {floor}): "
                                    f"review it")
        text = resolved_text(os.path.join(d, best["file"]), text, s)
        cap = ds_captions.caption_for(os.path.join(d, best["file"]), text,
                                      self._ollama_settings(s), ollama_cfg)
        self._ollama_watch(cap.get("warning"), "the captions")
        card["caption"] = cap["caption"]
        card["caption_source_used"] = cap["source_used"]
        if cap.get("warning"):
            card["warnings"].append(cap["warning"])
            self._say(f"card {idx:03d}: {cap['warning']}")


RUNNER = Runner()


# ----------------------------------------------------------------------------
# Card edits and export
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# Import of an existing set (2026-12-13)
# ----------------------------------------------------------------------------
# A set made elsewhere (photos of a style, a dataset from another tool): image files
# with a caption beside each, the kohya / ai-toolkit pair layout (photo.jpg +
# photo.txt). Each image becomes a done card, nothing is rendered; the rest of the
# chain works as on a generated set (captions, re-caption, export, ai-toolkit job,
# LoRA score). Asked by Mike to train a style from photographs.
IMPORT_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
CAPTION_EXTS = (".txt", ".caption")


def read_set_folder(folder):
    """[(file name, image bytes, caption or None)] of a folder, by name. A caption is
    the .txt (or .caption) of the same base name; sub-folders are not read."""
    folder = str(folder or "").strip().strip('"')
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"no such folder: {folder}")
    names = sorted(os.listdir(folder), key=str.lower)
    caps = {}
    for n in names:
        stem, ext = os.path.splitext(n)
        if ext.lower() in CAPTION_EXTS and (stem.lower() not in caps or ext.lower() == ".txt"):
            caps[stem.lower()] = os.path.join(folder, n)
    out = []
    for n in names:
        stem, ext = os.path.splitext(n)
        if ext.lower() not in IMPORT_EXTS or not os.path.isfile(os.path.join(folder, n)):
            continue
        with open(os.path.join(folder, n), "rb") as fh:
            data = fh.read()
        cap = None
        if stem.lower() in caps:
            with open(caps[stem.lower()], encoding="utf-8-sig", errors="replace") as fh:
                cap = fh.read()
        out.append((n, data, cap))
    if not out:
        raise ValueError(f"no image in {folder} ({', '.join(IMPORT_EXTS)})")
    return out


def _with_trigger(caption, trigger):
    t = (trigger or "").strip()
    if not t or caption.lower().startswith(t.lower()):
        return caption
    return f"{t}, {caption}" if caption else t


def _caption_trigger(caption, old, new):
    c = caption or ""
    o, n = (old or "").strip(), (new or "").strip()
    if o and c.lower().startswith(o.lower()):
        c = c[len(o):].lstrip(" ,")
    elif n and c.lower().startswith(n.lower()):
        return c
    return _with_trigger(c, n) if c else c


def swap_trigger(p, old, new):
    """On an imported set the captions came from files: a new trigger word replaces the
    old one in front of each (or goes in front), in the tries too. Returns the count
    of captions changed. (2026-12-13: the word set after the import never reached the
    35 captions of an imported set.)"""
    if (old or "").strip() == (new or "").strip():
        return 0
    n = 0
    for c in p.get("cards") or []:
        for holder in [c] + list(c.get("tries") or []):
            if holder.get("caption"):
                v = _caption_trigger(holder["caption"], old, new)
                if v != holder["caption"]:
                    holder["caption"] = v
                    n += holder is c
    _log(f"trigger word '{old}' -> '{new}': {n} caption(s) updated")
    return n


def strip_captions(p, phrases):
    """Removes each phrase (case-insensitive, whole words) from every caption, the
    trigger word kept in front; the punctuation left behind is tidied and the first
    letter after the trigger capitalised. Returns the count of captions changed.
    A style's captions should describe the scene, not the style: "a black and white
    photograph of" puts the style on those words instead of the trigger."""
    if isinstance(phrases, str):
        phrases = re.split(r"[;\n]+", phrases)
    phrases = sorted({" ".join(x.split()) for x in phrases if x and x.strip()}, key=len, reverse=True)
    if not phrases:
        raise ValueError("no phrase to remove")
    pats = [re.compile(r"(?<!\w)" + r"\s+".join(map(re.escape, ph.split())) + r"(?!\w)", re.I)
            for ph in phrases]
    trig = (p["settings"].get("trigger_word") or "").strip()
    n = 0
    for c in p.get("cards") or []:
        for holder in [c] + list(c.get("tries") or []):
            cap = holder.get("caption") or ""
            if not cap:
                continue
            head = ""
            if trig and cap.lower().startswith(trig.lower()):
                head, cap = cap[:len(trig)], cap[len(trig):].lstrip(" ,")
            body = cap
            for pat in pats:
                body = pat.sub("", body)
            body = re.sub(r"\s+([,.;:])", r"\1", body)
            body = re.sub(r"([,;:])(\s*[,;:.])+", r"\1", body)
            body = re.sub(r"\s{2,}", " ", body).strip(" ,;:")
            body = re.sub(r"^(?:of|a|an|the|is|with)\s+(?=(?:a|an|the)\b)", "", body, flags=re.I)
            if body:
                body = body[0].upper() + body[1:]
            v = f"{head}, {body}" if head and body else (head or body)
            if v != holder.get("caption"):
                holder["caption"] = v
                n += holder is c
    save(p)
    _log(f"captions: {', '.join(repr(x) for x in phrases)} removed, {n} caption(s) changed")
    return n


def import_set(p, items, mode="replace", dataset_type=None):
    """Imports [(name, bytes, caption or None)] as done cards. mode "replace" drops
    the project's cards (and their files), "add" appends after them. The caption is
    kept as written, one line, with the project's trigger word in front when it is
    set and missing. Without reference photos, up to MAX_REFS imported images spread
    over the set become them: the look score of the LoRA compares against those.
    Returns (project, message)."""
    from PIL import Image
    if p.get("cards") and not p.get("imported") and any(
            c.get("file") for c in p["cards"]) and mode == "add":
        raise ValueError("this project has generated cards: import into a new project")
    imgs = []
    for name, data, cap in items:
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except Exception as e:
            raise ValueError(f"{name}: not a readable image ({e})")
        imgs.append((name, img.convert("RGB"), cap))
    if not imgs:
        raise ValueError("no image to import")
    d = project_dir(p["name"])
    cdir = os.path.join(d, "cards")
    os.makedirs(cdir, exist_ok=True)
    s = p["settings"]
    if dataset_type in DATASET_TYPES:
        s["dataset_type"] = dataset_type
    if mode != "add" or not p.get("imported"):
        for f in os.listdir(cdir):
            try:
                os.remove(os.path.join(cdir, f))
            except OSError:
                pass
        cards = []
    else:
        cards = list(p["cards"])
    start = max([c["index"] for c in cards] or [0]) + 1
    missing = 0
    for k, (name, img, cap) in enumerate(imgs):
        idx = start + k
        fname = f"cards/{idx:03d}_t1.png"
        img.save(os.path.join(d, fname), "PNG")
        text = " ".join((cap or "").split())
        if not text:
            missing += 1
        line = text or os.path.splitext(name)[0]
        cards.append({"index": idx, "prompt": line, "status": "done", "file": fname,
                      "seed": None, "score": None, "detail": {"imported_from": name},
                      "tries": [{"file": fname, "seed": None, "score": None,
                                 "detail": {"imported_from": name}, "line": line,
                                 "caption": _with_trigger(text, s.get("trigger_word")) if text else ""}],
                      "caption": _with_trigger(text, s.get("trigger_word")) if text else "",
                      "caption_source_used": "imported" if text else "",
                      "warnings": [], "error": "", "scored": False, "imported": True})
    p["cards"] = cards
    s["prompts"] = [c["prompt"] for c in cards]
    s["promptset"] = ""
    p["imported"] = {"count": len(cards), "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    notes = [f"{len(imgs)} image(s) imported" + (f", {len(cards)} in the set" if len(cards) != len(imgs) else "")]
    if missing:
        notes.append(f"{missing} without a caption file: use Re-caption (Ollama vision) "
                     f"before the export")
    if not refs_of(p):
        n = min(MAX_REFS, len(cards))
        pick = [cards[round(i * (len(cards) - 1) / max(1, n - 1))] for i in range(n)] if n > 1 else cards[:1]
        refs = []
        for c in pick:
            r = _ref_name(refs)
            shutil.copy2(os.path.join(d, c["file"]), os.path.join(d, r))
            refs.append(r)
        _store_refs(p, refs)
        notes.append(f"{len(refs)} of them set as reference photos (the look score of the "
                     f"LoRA compares against them)")
    save(p)
    _log(f"import '{p['name']}': " + "; ".join(notes))
    return p, "; ".join(notes)


def recaption(name, ollama_cfg, progress=None):
    """Writes every kept card's caption again with the project's current caption
    settings (source, trigger word, tag prefix): a dataset rendered with prompt
    captions gets tag captions for an SDXL anime checkpoint without a new render.
    Captions edited by hand are replaced. Returns {count, fallbacks, warnings}."""
    p = load(name)
    d = project_dir(name)
    s = p["settings"]
    cards = [c for c in p["cards"] if c.get("status") == "done" and c.get("file")]
    fallbacks, warnings = 0, []
    for n, c in enumerate(cards, start=1):
        if progress:
            progress(n, len(cards), c["index"])
        path = os.path.join(d, c["file"])
        text, _, _ = split_line(c["prompt"])
        text = resolved_text(path, text, s)
        cap = ds_captions.caption_for(path, text, s, ollama_cfg)
        c["caption"] = cap["caption"]
        c["caption_source_used"] = cap["source_used"]
        if cap.get("warning"):
            fallbacks += 1
            if cap["warning"] not in warnings:
                warnings.append(cap["warning"])
        save(p)                      # card by card: a crash keeps what is done
    _log(f"recaption '{name}': {len(cards)} card(s), source {s.get('caption_source')}"
         + (f", {fallbacks} fell back to the prompt line ({'; '.join(warnings)})"
            if fallbacks else ""))
    return {"count": len(cards), "fallbacks": fallbacks, "warnings": warnings}


def recaption_card(name, index, ollama_cfg):
    """One card's caption written again from its image: the vision model with the
    dataset type's rules (a "prompt line" source asks the vision model anyway: that is
    what the button is for), trigger word in front. The try on show keeps it too.
    Returns {card, warning?}."""
    p = load(name)
    card = next((c for c in p["cards"] if c["index"] == int(index)), None)
    if card is None or not card.get("file"):
        raise KeyError(f"no image on card {index}")
    s = dict(p["settings"])
    if (s.get("caption_source") or "prompt") == "prompt":
        s["caption_source"] = "ollama"
    path = os.path.join(project_dir(name), card["file"])
    text, _, _ = split_line(card["prompt"])
    cap = ds_captions.caption_for(path, resolved_text(path, text, s), s, ollama_cfg)
    if cap.get("warning"):
        # the vision model did not answer: the card keeps its caption, said
        _log(f"card {int(index):03d}: re-caption failed, caption kept ({cap['warning']})")
        return {"card": card, "warning": cap["warning"]}
    card["caption"] = cap["caption"]
    card["caption_source_used"] = cap["source_used"]
    for tr in card.get("tries") or []:
        if tr.get("file") == card["file"] and "caption" in tr:
            tr["caption"] = cap["caption"]
    save(p)
    _log(f"card {int(index):03d}: re-captioned ({cap['source_used']})")
    return {"card": card}


def update_card(p, index, caption=None, status=None, use_try=None):
    card = next((c for c in p["cards"] if c["index"] == int(index)), None)
    if card is None:
        raise KeyError(f"no card {index}")
    if caption is not None:
        card["caption"] = str(caption)
    if status in ("rejected", "done"):
        if status == "done" and not card.get("file"):
            raise ValueError("card has no render to restore")
        card["status"] = status
    if use_try is not None:
        tr = card["tries"][int(use_try)]
        card.update({"file": tr["file"], "seed": tr["seed"], "score": tr["score"],
                     "detail": tr["detail"], "status": "done"})
        # a remade or imported try brings back its own caption and line
        if "caption" in tr:
            card["caption"] = tr["caption"]
        if tr.get("line"):
            card["prompt"] = tr["line"]
            if p.get("imported"):
                p["settings"]["prompts"] = [c["prompt"] for c in p["cards"]]
    save(p)
    return card


def export(p, size=None, fmt=None, output_dir=None, date_subfolders=True):
    """The done cards as NNN.<ext> + NNN.txt, the kohya / ai-toolkit / OneTrainer
    pair layout, written to a new lot folder under the output root (see lot_dir)
    and zipped beside it. Images are resized so the LONG side = size (never
    upscaled). Returns {dir, zip, zip_rel, lot, count, skipped, size, format}."""
    from PIL import Image
    d = project_dir(p["name"])
    s = p["settings"]
    size = int(size or s.get("export_size") or 1024)
    fmt = (fmt or s.get("export_format") or "png").lower()
    ext = "jpg" if fmt == "jpg" else "png"
    out_dir, lot_rel = lot_dir(p["name"], output_dir, date_subfolders)
    os.makedirs(out_dir)
    count, skipped = 0, []
    for c in p["cards"]:
        if c.get("status") != "done" or not c.get("file"):
            skipped.append(c["index"])
            continue
        src = os.path.join(d, c["file"])
        if not os.path.isfile(src):
            skipped.append(c["index"])
            continue
        img = Image.open(src).convert("RGB")
        w, h = img.size
        if max(w, h) > size:
            r = size / float(max(w, h))
            img = img.resize((max(1, round(w * r)), max(1, round(h * r))), Image.LANCZOS)
        stem = os.path.join(out_dir, f"{c['index']:03d}")
        if ext == "jpg":
            img.save(stem + ".jpg", "JPEG", quality=95)
        else:
            img.save(stem + ".png", "PNG")
        with open(stem + ".txt", "w", encoding="utf-8") as fh:
            fh.write((c.get("caption") or "").strip() + "\n")
        count += 1
    zpath = out_dir + ".zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(out_dir)):
            z.write(os.path.join(out_dir, f), f)
    r = {"dir": out_dir, "zip": zpath, "zip_rel": lot_rel + ".zip", "lot": lot_rel,
         "count": count, "skipped": skipped, "size": size, "format": ext}
    p["last_export"] = dict(r, when=time.strftime("%Y-%m-%d %H:%M:%S"))
    save(p)
    return r
