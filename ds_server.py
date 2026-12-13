"""crispz-dataset-studio - local server (stdlib): the SPA + a JSON API.

    python ds_server.py [--port 8780] [--no-browser]

Same shape as comics2crispz: http.server, zero server dependency, Pillow for the
reference and the export only. Dataset Studio renders nothing: the images come from
a crispz family engine (ds_engines), which it can start itself.

Routes:
  GET  /                      -> assets/studio.html
  GET  /assets/<f>            -> SPA files
  GET  /file/<project>/<rel>  -> project files (reference.png, cards/)
  GET  /out/<rel>             -> the export root (lot folders and their ZIPs)
  POST /api/<op>              -> JSON in / JSON out, {ok: true, ...} or {ok: false, error}

Ops:
  config_get {}                         the config (engines, ollama, port)
  config_set {config}                   writes config.json, reloads the engines
  engines {}                            status of every engine (probe)
  engine_launch {name}                  start the engine (blocks until cli_caps answers)
  engine_stop {name}                    stop the engine WE started
  ollama_models {}                      installed Ollama models
  promptsets {}                         bundled prompt sets
  projects {}                           the project list
  project_new {name, engine?, promptset?}
  project_get {name}
  project_settings {name, settings}     update settings / prompts
  set_reference {name, data (base64, or a list) | path (a local file, or a list),
                 mode: add | replace}    up to 4 reference photos, the first is the main one
  reference_edit {name, action: remove | main | clear, index}
  run {name, force?, only?, engine?}    start the run thread
  cancel {}
  status {}                             the run state (poll)
  card_update {name, index, caption?, status?, use_try?}
  export {name, size?, format?}         -> {zip_rel, count}
  project_clone {name, new_name, with_renders?}  copy a project under a new name
  aitk_status {}                        ai-toolkit folder found?, presets
  aitk_create {name, preset?, steps?, lot?}  copy a lot into ai-toolkit's datasets
                                        and write config/<job>.yaml (lot = an
                                        export's lot path; none = a fresh export)
  aitk_train {name, job?, stop_engine?} start ai-toolkit on the job (default: the
                                        project's last one); the GPU must be free
  aitk_train_stop {}                    stop the training (whole process tree)
  lora_targets {name, job?}             the job's LoRA files + the engines' LoRA folders
  lora_copy {name, job?, file?, engine?} copy a LoRA of the job into an engine's folder
  lora_score {name, job?, files?, engine?, prompts?, weight?, baseline?, seed?,
              switch_model?}
                                        txt2img tests with / without the LoRA, scored
                                        against the reference (thread; see status)
  lora_score_cancel {}
  lora_keep_best {name, job?, engine?}  only the best scored save stays in the engine,
                                        as <project>_<preset>_best.safetensors
  autopilot_start {name}                Run + export + job + training + score, hands off
                                        (the project's auto_* settings)
  autopilot_queue {names: [...]}        the autopilot on several projects, one after
                                        the other (each with its own auto_* settings)
  image_meta {name, file}               size, crispz PNG chunk, card / try data
  similar {name, max_distance?}         pairs of kept cards too close to each other
  recaption {name}                      captions of the kept cards written again with the
                                        current settings (e.g. Ollama tags), in a thread
  autopilot_resume {}                   restart a chain cut by a restart, at its step,
                                        with the rest of its queue
  autopilot_cancel {all?}               all: also empty the queue (or drop a cut chain)
  status {} also carries 'training', 'lora_score' and 'autopilot' (job, progress, log tail, result)
"""

import os
import re
import sys
import json
import time
import base64
import argparse
import threading
import mimetypes
import posixpath
import webbrowser
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import ds_engines
import ds_project
import ds_aitoolkit
import ds_lorascore
import ds_similar
import ds_autopilot
import ds_term
import ds_captions
import ds_look

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
CONFIG_PATH = os.path.join(HERE, "config.json")
SAMPLE_PATH = os.path.join(HERE, "config-sample.json")
DEFAULT_PORT = 8780
APP_VERSION = "0.2.0"

_LOG_LOCK = threading.Lock()


def _checkpoint_of(s, preset):
    """The training checkpoint of one model of the project: train_checkpoints, else the
    former single field (sdxl_checkpoint) when it is the project's first model."""
    ck = (s.get("train_checkpoints") or {}).get(preset)
    if ck:
        return ck
    return (s.get("sdxl_checkpoint") or "") if preset == s.get("auto_preset") else ""


def log(msg):
    with _LOG_LOCK:
        print(ds_term.line(msg), flush=True)


ds_engines.set_log_hook(log)
ds_project.set_log_hook(log)
ds_aitoolkit.set_log_hook(log)
ds_lorascore.set_log_hook(log)
ds_autopilot.set_log_hook(log)


def load_config():
    path = CONFIG_PATH if os.path.isfile(CONFIG_PATH) else SAMPLE_PATH
    try:
        with open(path, encoding="utf-8") as fh:
            cfg = json.load(fh)
    except Exception as e:
        log(f"config: {path} unreadable ({e}), using defaults")
        cfg = {}
    cfg.setdefault("engines", {})
    cfg.setdefault("ollama", {"url": ds_captions.DEFAULT_URL, "model": "", "keep_alive": 0})
    if path == SAMPLE_PATH:
        log("config: no config.json yet, using config-sample.json (Settings writes it)")
    return cfg


def save_config(cfg):
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    tmp = CONFIG_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, CONFIG_PATH)


class Studio:
    """The API. One instance per process; the handler calls studio.op(name, data)."""

    def __init__(self, config=None):
        self.config = config or load_config()
        self.engines = ds_engines.Engines(self.config)
        self.runner = ds_project.RUNNER
        self.recap = {"running": False}
        self._resume_autopilot()

    def _resume_autopilot(self):
        """A chain cut by a restart during the training: the training is detached and
        went on, so the chain picks up there (then scores). Any other step: said."""
        ap = ds_autopilot.autopilot()
        st = ap.status()
        cut = st.get("interrupted")
        if not cut:
            return
        tr = ds_aitoolkit.trainer()
        if cut == "training" and st.get("job") and tr.state.get("job") == st["job"]:
            log(f"autopilot: resuming '{st.get('project')}' at the training ({st['job']})")
            try:
                ap.start(self, st["project"], resume_at="training")
            except Exception as e:
                log(f"autopilot: cannot resume: {e}")
        else:
            log(f"autopilot: the chain of '{st.get('project')}' was cut at the {cut} by a "
                f"restart" + (f" ({len(st.get('queue') or [])} more project(s) queued)"
                             if st.get("queue") else "") + ": Resume in the panel goes on")
    # -- helpers --------------------------------------------------------------
    def _project(self, data):
        name = data.get("name")
        if not name:
            raise ValueError("missing project name")
        return ds_project.load(name)

    def _engine_or_none(self, name=None):
        try:
            e = self.engines.get(name)
        except KeyError:
            return None
        return e if e.caps(max_age=0) else None

    # -- ops ------------------------------------------------------------------
    def op(self, name, data):
        fn = getattr(self, f"op_{name}", None)
        if fn is None:
            return {"ok": False, "error": f"unknown op '{name}'"}
        try:
            out = fn(data or {})
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
        if isinstance(out, dict) and "ok" not in out:
            out["ok"] = True
        return out

    def op_config_get(self, data):
        cfg = {k: v for k, v in self.config.items() if not k.startswith("_")}
        return {"config": cfg, "config_file": CONFIG_PATH,
                "exists": os.path.isfile(CONFIG_PATH), "version": APP_VERSION}

    def op_config_set(self, data):
        cfg = data.get("config")
        if not isinstance(cfg, dict):
            raise ValueError("config must be an object")
        cfg.setdefault("engines", {})
        # One URL per engine: two engines on one port were taken for each other
        # (Moss and ideogram both on 7860, 2026-11-16): the probe of one answered
        # for the other and renders went to the wrong model.
        seen = {}
        for name, ec in (cfg.get("engines") or {}).items():
            if not str(name).strip():
                raise ValueError("an engine has no name")
            url = str((ec or {}).get("url") or "").strip().rstrip("/").lower()
            port = url.rsplit(":", 1)[-1] if url else ""
            key = port if port.isdigit() and ("127.0.0.1" in url or "localhost" in url) else url
            if key and key in seen:
                raise ValueError(f"engines '{seen[key]}' and '{name}' share the same port ({key}): "
                                 f"give each engine its own port")
            seen[key] = name
        cfg.setdefault("ollama", self.config.get("ollama", {}))
        cfg.setdefault("port", self.config.get("port", DEFAULT_PORT))
        cfg.setdefault("output_dir", self.config.get("output_dir", ds_project.DEFAULT_OUTPUT_DIR))
        cfg.setdefault("date_subfolders", self.config.get("date_subfolders", True))
        cfg.setdefault("ai_toolkit_dir", self.config.get("ai_toolkit_dir", ""))
        save_config(cfg)
        self.config = cfg
        self.engines.reload(cfg)
        log(f"config: saved {CONFIG_PATH} ({len(cfg['engines'])} engine(s))")
        return {"config": cfg, "engines": self.engines.statuses()}

    def op_engines(self, data):
        return {"engines": self.engines.statuses(), "default": self.engines.default}

    def _training_guard(self, what):
        if ds_aitoolkit.trainer().running():
            raise RuntimeError(f"an ai-toolkit training ('{ds_aitoolkit.trainer().state['job']}') "
                               f"is using the GPU: wait for it or stop it before {what}")

    def op_engine_launch(self, data):
        self._training_guard("starting an engine")
        e = self.engines.get(data.get("name"))
        other = self.engines.alive_child()
        if other is not None and other is not e:
            return {"ok": False, "error": f"engine '{other.name}' started by Dataset Studio "
                    f"is still running: stop it first (one family app on the GPU at a time)"}
        r = e.launch(wait=True)
        r["status"] = e.status()
        return r

    def op_engine_stop(self, data):
        e = self.engines.get(data.get("name"))
        r = e.stop()
        r["status"] = e.status()
        return r

    def op_ollama_models(self, data):
        """The VISION models only (Ollama's own capability flag): the captioner has to
        look at the card. `all` = true lists every installed model for reference."""
        ol = self.config.get("ollama") or {}
        if ds_captions.api_of(ol) == "openai":
            # An OpenAI-compatible server (Unsloth, LM Studio...): /v1/models has no
            # vision flag, so every model is listed and the choice is the user's.
            allm = ds_captions.openai_models(ol.get("url") or ds_captions.DEFAULT_OPENAI_URL,
                                             ol.get("api_key") or "")
            return {"models": allm, "installed": len(allm), "api": "openai",
                    "message": (f"{len(allm)} model(s) listed: pick one that can see images "
                                f"(this API does not say which)" if allm else
                                "server not reachable, API key refused, or no model listed")}
        url = ol.get("url") or ds_captions.DEFAULT_URL
        allm = ds_captions.ollama_models(url)
        vis = ds_captions.ollama_vision_models(url) if allm else []
        return {"models": vis, "installed": len(allm),
                "message": (None if vis or not allm else
                            f"{len(allm)} Ollama model(s) installed, none with the vision "
                            f"capability: pull a vision model (llava, qwen3-vl, gemma3...)")}

    def op_promptsets(self, data):
        return {"promptsets": ds_project.list_promptsets()}

    def op_projects(self, data):
        """The project list, with what the home screen shows: the group (the user's,
        else the model the LoRA trains on), the preset's label and what is running."""
        out = ds_project.list_projects()
        running = self.runner.state.get("project") if self.runner.state.get("running") else None
        ap = ds_autopilot.autopilot().status()
        auto = ap.get("project") if ap.get("running") else None
        queued = {q[0] if isinstance(q, (list, tuple)) else q for q in ap.get("queue") or []}
        for x in out:
            pr = ds_aitoolkit.PRESETS.get(x["auto_preset"] or ds_aitoolkit.DEFAULT_PRESET) or {}
            x["preset_label"] = pr.get("label", x["auto_preset"])
            x["preset_labels"] = [(ds_aitoolkit.PRESETS.get(k) or {}).get("label", k)
                                  for k in x.get("auto_presets") or [] if k]
            x["group_label"] = x["group"] or x["preset_label"] or "no model"
            x["busy"] = ("rendering" if x["name"] == running else
                         "autopilot" if x["name"] == auto else
                         "queued" if x["name"] in queued else "")
        return {"projects": out}

    def op_project_meta(self, data):
        p = self._project(data)
        p = ds_project.set_meta(p["name"], hidden=data.get("hidden"), group=data.get("group"))
        return {"hidden": bool(p.get("hidden")), "group": p.get("group") or ""}

    def op_project_new(self, data):
        p = ds_project.create(data.get("name"), engine=data.get("engine") or self.engines.default,
                              promptset=data.get("promptset") or "character-25")
        return {"project": p}

    def op_project_get(self, data):
        return {"project": self._project(data)}

    def op_project_settings(self, data):
        p = self._project(data)
        if self.runner.state["running"] and self.runner.state["project"] == p["name"]:
            raise RuntimeError("settings are locked while a run is in progress")
        if data.get("engine") is not None:
            p["engine"] = str(data["engine"])
        p = ds_project.update_settings(p, data.get("settings") or {})
        return {"project": p}

    def op_info(self, data):
        """What this install can do, for the page: the look score's DINOv2."""
        return {"version": APP_VERSION, "look_dino": ds_look.dino_installed(),
                "python": sys.executable}

    def op_set_reference(self, data):
        """One photo or several (data: a data URL or a list; path: a file, a list, or
        paths split by ';' or new lines). mode "add" appends to the set (the page),
        "replace" (the default) starts a new identity."""
        p = self._project(data)
        paths = data.get("paths") or data.get("path") or []
        if isinstance(paths, str):
            paths = re.split(r"[;\n]+", paths)
        paths = [str(x).strip().strip('"') for x in paths if str(x).strip().strip('"')]
        blobs = []
        if paths:
            # Everything is local: a path typed in the page is read by the server. This
            # is the route that works when the browser cannot open a file dialog (the
            # desktop app's embedded pane, 2026-10-29).
            for path in paths:
                if not os.path.isfile(path):
                    raise FileNotFoundError(f"no such file: {path}")
                with open(path, "rb") as fh:
                    blobs.append(fh.read())
        else:
            raws = data.get("datas") or data.get("data") or ""
            for raw in raws if isinstance(raws, list) else [raws]:
                raw = raw or ""
                if "," in raw[:64] and raw.startswith("data:"):
                    raw = raw.split(",", 1)[1]
                blobs.append(base64.b64decode(raw))
        if not any(blobs):
            raise ValueError("empty image")
        mode = "add" if data.get("mode") == "add" else "replace"
        engine = self._engine_or_none(p.get("engine") or None)
        p, warn = ds_project.set_reference(p, blobs, engine, mode=mode)
        n = len(ds_project.refs_of(p))
        msg = f"{n} reference photo(s)" if n > 1 else "reference saved"
        if engine is None and ds_project.needs_analysis(p):
            msg += ("; the engine is not running, the faces will be analysed at the "
                    "start of the run")
        return {"project": p, "warning": warn, "message": msg}

    def op_import_set(self, data):
        """An existing set as done cards (2026-12-13): path = a folder on this PC (its
        images and the .txt of the same name), or files = [{name, data}] from the page
        (data: a data URL for an image, the text itself for a .txt). mode "add" appends
        to an imported set, "replace" (the default) starts over. dataset_type sets the
        project's type (a set of photos is usually a style)."""
        p = self._project(data)
        if self.runner.state["running"] and self.runner.state["project"] == p["name"]:
            raise RuntimeError("the cards are locked while a run is in progress")
        if str(data.get("path") or "").strip():
            items = ds_project.read_set_folder(data["path"])
        else:
            files = data.get("files") or []
            caps, imgs = {}, []
            for f in files:
                name = os.path.basename(str(f.get("name") or ""))
                stem, ext = os.path.splitext(name)
                raw = f.get("data") or ""
                if ext.lower() in ds_project.CAPTION_EXTS:
                    if stem.lower() not in caps or ext.lower() == ".txt":
                        caps[stem.lower()] = raw
                elif ext.lower() in ds_project.IMPORT_EXTS:
                    if raw.startswith("data:") and "," in raw[:80]:
                        raw = raw.split(",", 1)[1]
                    imgs.append((name, base64.b64decode(raw)))
            imgs.sort(key=lambda x: x[0].lower())
            items = [(n, b, caps.get(os.path.splitext(n)[0].lower())) for n, b in imgs]
            if not items:
                raise ValueError("no image among the files (png, jpg, webp, bmp)")
        p, msg = ds_project.import_set(p, items, mode="add" if data.get("mode") == "add" else "replace",
                                       dataset_type=data.get("dataset_type"))
        return {"project": p, "message": msg}

    def op_card_recaption(self, data):
        """{name, index}: one card's caption from its image (vision model, type rules)."""
        p = self._project(data)
        if self.runner.state["running"] and self.runner.state["project"] == p["name"]:
            raise RuntimeError("the captions are locked while a run is in progress")
        r = ds_project.recaption_card(p["name"], int(data.get("index") or 0),
                                      self.config.get("ollama") or {})
        return dict(r, project=ds_project.load(p["name"]))

    def op_caption_strip(self, data):
        """{name, phrases: "a;b" or a list}: the phrases removed from every caption."""
        p = self._project(data)
        if self.runner.state["running"] and self.runner.state["project"] == p["name"]:
            raise RuntimeError("the captions are locked while a run is in progress")
        n = ds_project.strip_captions(p, data.get("phrases") or "")
        return {"project": ds_project.load(p["name"]), "changed": n,
                "message": f"{n} caption(s) changed"}

    def op_reference_edit(self, data):
        """{name, action: remove | main | clear, index}: one photo of the set."""
        p = self._project(data)
        if self.runner.state["running"] and self.runner.state["project"] == p["name"]:
            raise RuntimeError("the reference photos are locked while a run is in progress")
        p, msg = ds_project.edit_references(p, str(data.get("action") or ""),
                                            int(data.get("index") or 0))
        return {"project": p, "message": msg}

    def op_run(self, data):
        self._training_guard("rendering")
        if ds_lorascore.SCORER.state["running"]:
            raise RuntimeError("a LoRA scoring is using the engine: wait for it or cancel it")
        name = data.get("name")
        only = data.get("only")
        if only is not None:
            only = {int(i) for i in only}
        return self.runner.start(name, self.engines, self.config.get("ollama") or {},
                                 force=bool(data.get("force")), only=only,
                                 engine_name=data.get("engine") or None,
                                 seed=data.get("seed"),
                                 swap_engine=bool(data.get("swap_engine")),
                                 remake=data.get("remake") or None)

    def op_cancel(self, data):
        return {"cancelled": self.runner.cancel()}

    def op_status(self, data):
        return {"status": self.runner.status(), "training": ds_aitoolkit.trainer().status(),
                "lora_score": ds_lorascore.SCORER.status(),
                "autopilot": ds_autopilot.autopilot().status(),
                "recaption": dict(self.recap)}

    def op_recaption(self, data):
        """Every kept card captioned again with the current caption settings, in a
        thread (Ollama takes a few seconds per image). Not during a run (the cards
        change) nor a training (a vision model on the GPU next to it)."""
        p = self._project(data)
        if self.recap.get("running"):
            raise RuntimeError("a re-caption is already running")
        if self.runner.state["running"]:
            raise RuntimeError("wait for the run to finish before re-captioning")
        src = (p.get("settings") or {}).get("caption_source") or "prompt"
        if src != "prompt":
            self._training_guard("re-captioning with Ollama")
        name = p["name"]
        self.recap = {"running": True, "project": name, "done": 0, "total": 0, "ok": None,
                      "error": "", "source": src}

        def prog(n, total, idx):
            self.recap.update(done=n - 1, total=total, card=idx)

        def work():
            try:
                r = ds_project.recaption(name, self.config.get("ollama") or {}, prog)
                self.recap.update(ok=True, done=r["count"], total=r["count"], **r)
            except Exception as e:
                self.recap.update(ok=False, error=f"{type(e).__name__}: {e}")
                log(f"recaption '{name}': {self.recap['error']}")
            finally:
                self.recap["running"] = False

        threading.Thread(target=work, daemon=True, name="ds-recaption").start()
        return {"recaption": dict(self.recap)}

    def op_card_update(self, data):
        p = self._project(data)
        card = ds_project.update_card(p, data.get("index"), caption=data.get("caption"),
                                      status=data.get("status"), use_try=data.get("use_try"))
        return {"card": card}

    def op_export(self, data):
        p = self._project(data)
        if self.runner.state["running"] and self.runner.state["project"] == p["name"]:
            raise RuntimeError("wait for the run to finish before exporting")
        r = ds_project.export(p, size=data.get("size"), fmt=data.get("format"),
                              output_dir=self.config.get("output_dir"),
                              date_subfolders=bool(self.config.get("date_subfolders", True)))
        r["out_url"] = "/out/" + urllib.request.quote(r["zip_rel"])
        r["warnings"] = self._similar_warnings(p)
        return r

    def _similar_warnings(self, p):
        try:
            pairs = ds_similar.project_pairs(p, ds_project.project_dir(p["name"]))
        except Exception as e:
            log(f"similar cards: check failed ({type(e).__name__}: {e})")
            return []
        w = ds_similar.summary(pairs)
        if w:
            log(f"'{p['name']}': {w}")
        return [w] if w else []

    def op_image_meta(self, data):
        """What is known of one project image: its size, the "crispz" chunk the engine
        wrote in the PNG (the line it really rendered, seed, model...), and the card /
        try it belongs to (score, flags). For the viewer's Info and Compare."""
        p = self._project(data)
        rel = str(data.get("file") or "")
        root = ds_project.project_dir(p["name"])
        path = _safe_join(root, rel)
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(f"no such image in the project: {rel}")
        from PIL import Image
        with Image.open(path) as im:
            w, h = im.size
            raw = im.info.get("crispz") or ""
        try:
            chunk = json.loads(raw) if raw else {}
        except ValueError:
            chunk = {"raw": raw[:400]}
        card = None
        for c in p.get("cards") or []:
            for i, tr in enumerate(c.get("tries") or []):
                if tr.get("file") == rel:
                    card = {"index": c["index"], "try": i + 1, "tries": len(c["tries"]),
                            "kept": c.get("file") == rel, "status": c.get("status"),
                            "line": c.get("prompt"), "caption": c.get("caption"),
                            "seed": tr.get("seed"), "score": tr.get("score"),
                            "model": tr.get("model") or "", "prompt": tr.get("prompt"),
                            "flags": tr.get("flags") or [], "time_s": tr.get("time_s")}
            if card is None and c.get("file") == rel:
                card = {"index": c["index"], "kept": True, "status": c.get("status"),
                        "line": c.get("prompt"), "caption": c.get("caption"),
                        "seed": c.get("seed"), "score": c.get("score")}
        return {"file": rel, "width": w, "height": h, "bytes": os.path.getsize(path),
                "crispz": chunk, "card": card,
                "engine": p.get("engine"), "settings_model": (p.get("settings") or {}).get("model")}

    def op_similar(self, data):
        p = self._project(data)
        md = data.get("max_distance")
        pairs = ds_similar.project_pairs(p, ds_project.project_dir(p["name"]),
                                                        None if md in (None, "") else int(md))
        return {"pairs": pairs, "summary": ds_similar.summary(pairs),
                "max_distance": (p.get("settings") or {}).get("similar_max", 6) if md in (None, "")
                else int(md)}

    def op_project_clone(self, data):
        p = self._project(data)
        if self.runner.state["running"] and self.runner.state["project"] == p["name"]:
            raise RuntimeError("wait for the run to finish before cloning this project")
        new = ds_project.clone(p["name"], data.get("new_name"),
                               with_renders=bool(data.get("with_renders", True)))
        return {"project": new}

    def op_project_delete(self, data):
        p = self._project(data)
        name = p["name"]
        if self.runner.state["running"] and self.runner.state["project"] == name:
            raise RuntimeError(f"'{name}' is rendering: cancel the run first")
        if ds_lorascore.SCORER.state.get("running") and ds_lorascore.SCORER.state.get("project") == name:
            raise RuntimeError(f"'{name}' is being scored: cancel the scoring first")
        ap = ds_autopilot.autopilot().status()
        queued = [q[0] if isinstance(q, (list, tuple)) else q for q in ap.get("queue") or []]
        if (ap.get("running") and ap.get("project") == name) or name in queued:
            raise RuntimeError(f"'{name}' is in the autopilot or its queue: cancel it first")
        return {"deleted": ds_project.delete(name)}

    def op_aitk_status(self, data):
        return {"aitk": ds_aitoolkit.status(self.config)}

    def op_aitk_create(self, data):
        p = self._project(data)
        if self.runner.state["running"] and self.runner.state["project"] == p["name"]:
            raise RuntimeError("wait for the run to finish before creating the job")
        if not ds_aitoolkit.find_root(self.config.get("ai_toolkit_dir")):
            raise FileNotFoundError(ds_aitoolkit.status(self.config).get("error") or
                                    "set the AI-Toolkit folder in Settings first")
        root = ds_project.output_root(self.config.get("output_dir"))
        lot = str(data.get("lot") or "").strip()
        lot_path = _safe_join(root, lot) if lot else None
        exported = None
        if not lot_path or not os.path.isdir(lot_path):
            # no lot given (or it was moved): a fresh export, so the captions edited
            # since the last one are the ones trained on
            exported = self.op_export({"name": p["name"]})
            lot_path = exported["dir"]
            p = ds_project.load(p["name"])
        ckpt = data.get("checkpoint")
        if ckpt is None:
            ckpt = _checkpoint_of(p.get("settings") or {},
                                  data.get("preset") or (p.get("settings") or {}).get("auto_preset"))
        r = ds_aitoolkit.create_job(p, lot_path, self.config, preset=data.get("preset"),
                                    steps=data.get("steps"), checkpoint=ckpt)
        r["warnings"] = self._similar_warnings(p) + list(r.get("warnings") or [])
        p["last_aitk"] = {k: r[k] for k in ("job", "dataset_dir", "config_path", "command")}
        ds_project.save(p)
        if exported:
            r["exported"] = exported["lot"]
        return r

    def op_aitk_train(self, data):
        p = self._project(data)
        root = ds_aitoolkit.find_root(self.config.get("ai_toolkit_dir"))
        if not root:
            raise FileNotFoundError("set the AI-Toolkit folder in Settings first")
        job = str(data.get("job") or (p.get("last_aitk") or {}).get("job") or "").strip()
        if not job:
            raise ValueError("no AI-Toolkit job for this project yet: create it first")
        if self.runner.state["running"] or ds_lorascore.SCORER.state["running"]:
            raise RuntimeError("a dataset run or a LoRA scoring is in progress: the GPU is busy")
        gated = ds_aitoolkit.gated_repo_of(config_path=os.path.join(root, "config", job + ".yaml"))
        if gated:
            acc = ds_aitoolkit.check_hf_access(root, gated)
            if acc.get("ok") is False:
                raise PermissionError(acc["error"])
        # One GPU: the engine Dataset Studio started holds 15 to 30 GB. It is stopped
        # only when the user said so (stop_engine), never silently.
        busy = self.engines.alive_child()
        if busy is not None:
            if not data.get("stop_engine"):
                return {"ok": False, "engine_busy": busy.name,
                        "error": f"engine '{busy.name}' (started by Dataset Studio) holds the "
                                 f"GPU: stop it to train"}
            log(f"training: stopping engine '{busy.name}' first (GPU)")
            busy.stop()
            stopped = busy.name
        else:
            stopped = None
        warnings = []
        others = [e["name"] for e in self.engines.statuses()
                  if e.get("running") and not e.get("started_by_us")]
        if others:
            warnings.append(f"engine(s) {', '.join(others)} running outside Dataset Studio "
                            f"may hold GPU memory: close them if the training runs out of VRAM")
            for w in warnings:
                log(f"training: {w}")
        st = ds_aitoolkit.trainer().start(root, job, project=p["name"])
        return {"training": st, "warnings": warnings, "stopped_engine": stopped}

    def op_aitk_train_stop(self, data):
        return {"stopped": ds_aitoolkit.trainer().stop(),
                "training": ds_aitoolkit.trainer().status()}

    def _job_of(self, p, data):
        root = ds_aitoolkit.find_root(self.config.get("ai_toolkit_dir"))
        if not root:
            raise FileNotFoundError("set the AI-Toolkit folder in Settings first")
        job = str(data.get("job") or (p.get("last_aitk") or {}).get("job") or "").strip()
        if not job:
            raise ValueError("no AI-Toolkit job for this project yet")
        return root, job

    def _lora_engines(self):
        out = []
        for name, ec in (self.config.get("engines") or {}).items():
            d = ds_aitoolkit.engine_loras_dir(ec.get("dir"), ec.get("loras_dir"))
            if d:
                out.append({"name": name, "dir": ec.get("dir") or "", "loras_dir": d,
                            "exists": os.path.isdir(d)})
        return out

    @staticmethod
    def _arch_hint(arch):
        if arch == "flux2_klein_4b":
            return ("trained on Klein 4B: in crispz-klein pick the FLUX.2-klein-4B "
                    "checkpoint (on 9B the LoRA is skipped, hidden sizes differ)")
        if arch == "flux2_klein_9b":
            return ("trained on Klein 9B: in crispz-klein pick the FLUX.2-klein-9B "
                    "checkpoint (on 4B the LoRA is skipped)")
        return ""

    def _job_hint(self, root, job):
        """What the LoRA needs on the engine side: the Klein variant, or the app."""
        h = self._arch_hint(ds_aitoolkit.job_arch(root, job))
        if h:
            return h
        pk = ds_aitoolkit.preset_of_job(root, job)
        pr = ds_aitoolkit.PRESETS.get(pk) or {}
        if not pr:
            return ""
        eng = ds_aitoolkit.engine_for_preset(pk, self.config.get("engines"))
        return (f"trained on {pr['label']}: it runs in {pr.get('engine')}"
                + ("" if eng else f" (not in Settings: add it to copy and score the LoRA there)")
                + ("" if pr.get("tested") else "; this preset is not tested yet"))

    def _default_engine(self, p, root, job, names):
        """The engine to copy / score a job's LoRA in: the one running its model."""
        e = ds_aitoolkit.engine_for_preset(ds_aitoolkit.preset_of_job(root, job),
                                           self.config.get("engines"))
        if e and e in names:
            return e
        return ("klein" if "klein" in names else
                (p.get("engine") if p.get("engine") in names else (names[0] if names else "")))

    def op_lora_targets(self, data):
        p = self._project(data)
        root, job = self._job_of(p, data)
        engines = self._lora_engines()
        names = [e["name"] for e in engines]
        default = self._default_engine(p, root, job, names)
        return {"job": job, "loras": ds_aitoolkit.job_loras(root, job), "engines": engines,
                "default_engine": default, "hint": self._job_hint(root, job),
                "copied": (p.get("last_aitk") or {}).get("copied") or [],
                "default_prompts": ds_lorascore.TYPE_PROMPTS.get(
                    (p.get("settings") or {}).get("dataset_type")) or ds_lorascore.DEFAULT_PROMPTS,
                "dataset_type": (p.get("settings") or {}).get("dataset_type") or "character",
                "trigger": (p.get("settings") or {}).get("trigger_word") or "",
                "scores": [h for h in p.get("lora_scores") or [] if h.get("job") == job]}

    def op_lora_copy(self, data):
        p = self._project(data)
        root, job = self._job_of(p, data)
        loras = ds_aitoolkit.job_loras(root, job)
        if not loras:
            raise FileNotFoundError(f"no LoRA in {os.path.join(root, 'output', job)} yet: "
                                    f"train the job first")
        f = str(data.get("file") or "").strip()
        src = next((l for l in loras if l["file"] == f), None) if f else loras[0]
        if src is None:
            raise FileNotFoundError(f"no LoRA '{f}' in job '{job}'")
        eng = str(data.get("engine") or "").strip()
        target = next((e for e in self._lora_engines() if e["name"] == eng), None)
        if target is None:
            raise ValueError(f"engine '{eng}' has no install folder in Settings: "
                             f"its LoRA folder is unknown")
        r = ds_aitoolkit.copy_lora(src["path"], target["loras_dir"],
                                   meta=ds_aitoolkit.lora_meta_for(p, job))
        hint = self._job_hint(root, job)
        la = p.setdefault("last_aitk", {"job": job})
        la.setdefault("copied", [])
        la["copied"] = [c for c in la["copied"] if c.get("path") != r["path"]] + \
                       [{"engine": eng, "path": r["path"], "file": r["file"]}]
        ds_project.save(p)
        e = self.engines.by_name.get(eng)
        running = bool(e and e.caps(max_age=0))
        r.update(engine=eng, source=src["file"], hint=hint,
                 message=(f"{r['file']} {'copied to' if r['copied'] else 'already in'} "
                          f"{target['loras_dir']}"
                          + ("; refresh the LoRA list in the engine" if running else "")))
        return r

    def op_lora_score(self, data):
        p = self._project(data)
        root, job = self._job_of(p, data)
        self._training_guard("scoring a LoRA")
        if self.runner.state["running"]:
            raise RuntimeError("a dataset run is in progress: wait for it")
        names = [e["name"] for e in self._lora_engines()]
        eng = str(data.get("engine") or self._default_engine(p, root, job, names)).strip()
        ec = (self.config.get("engines") or {}).get(eng) or {}
        prompts = data.get("prompts")
        if isinstance(prompts, str):
            prompts = [l for l in prompts.splitlines()]
        files = data.get("files")
        if isinstance(files, str):
            files = [files]
        st = ds_lorascore.SCORER.start(
            p["name"], self.engines, eng or None, root, job, files or [], prompts=prompts,
            weight=float(data.get("weight") or 1.0), baseline=bool(data.get("baseline", True)),
            seed=int(data.get("seed") if data.get("seed") not in (None, "") else ds_lorascore.DEFAULT_SEED),
            loras_dir=ds_aitoolkit.engine_loras_dir(ec.get("dir"), ec.get("loras_dir")) if ec else None,
            switch_model=bool(data.get("switch_model", True)),
            swap_engine=bool(data.get("swap_engine")),
            size=tuple((ds_aitoolkit.PRESETS.get(ds_aitoolkit.preset_of_job(root, job)) or {})
                       .get("score_size") or ds_lorascore.DEFAULT_SIZE))
        return {"lora_score": st}

    def op_lora_keep_best(self, data):
        p = self._project(data)
        root, job = self._job_of(p, data)
        if ds_lorascore.SCORER.state["running"]:
            raise RuntimeError("wait for the LoRA scoring to finish")
        names = [e["name"] for e in self._lora_engines()]
        eng = str(data.get("engine") or self._default_engine(p, root, job, names)).strip()
        target = next((e for e in self._lora_engines() if e["name"] == eng), None)
        if target is None:
            raise ValueError(f"engine '{eng}' has no install folder in Settings")
        return ds_lorascore.keep_best(p["name"], root, job, target["loras_dir"])

    def op_lora_score_cancel(self, data):
        return {"cancelled": ds_lorascore.SCORER.cancel()}

    def _autopilot_opts(self, p, engine=None, to_lora=True):
        """to_lora False = the dataset step only (the queue follows each project's
        'Run goes all the way to the LoRA', 2026-11-20). One training per model ticked
        in 'Train on' (2026-12-10), each with its checkpoint checked here, before a
        card is rendered, and scored on its own engine."""
        s = p.get("settings") or {}
        if not p.get("reference"):
            raise ValueError(f"'{p['name']}': set a reference photo first")
        presets = ds_aitoolkit.normalize_presets(s.get("auto_presets"), s.get("auto_preset"))
        choice = str(s.get("auto_score_engine") or "").strip()
        if not s.get("auto_score", True):
            choice = ""
        trainings = []
        for pr in presets:
            ck = _checkpoint_of(s, pr)
            if to_lora:
                try:
                    ds_aitoolkit.checkpoint_for(pr, ck)
                except (ValueError, FileNotFoundError) as e:
                    raise type(e)(f"'{p['name']}', {ds_aitoolkit.PRESETS[pr]['label']}: {e}")
            # several models: each is scored on its own app ('auto'); one model keeps
            # the engine the user chose
            eng = self._score_engine_for("auto" if choice and len(presets) > 1 else choice, pr)
            trainings.append({"preset": pr, "checkpoint": ck, "score_engine": eng})
        first = trainings[0]
        return {"engine": engine or p.get("engine") or None, "to_lora": bool(to_lora),
                "trainings": trainings,
                "preset": first["preset"],
                "steps": int(s.get("auto_steps") or 1500),
                "score": bool(choice),
                "score_engine": first["score_engine"],
                "keep_best": bool(s.get("auto_keep_best", True)),
                "checkpoint": first["checkpoint"]}

    def _score_engine_for(self, choice, preset):
        """'auto' = the engine of Settings that runs the preset's model; '' = no score."""
        choice = str(choice or "").strip()
        if choice != "auto":
            return choice
        return ds_aitoolkit.engine_for_preset(preset, self.config.get("engines")) or ""

    def _autopilot_guard(self):
        if not ds_aitoolkit.find_root(self.config.get("ai_toolkit_dir")):
            raise FileNotFoundError("the autopilot needs the AI-Toolkit folder: set it in Settings")
        self._training_guard("starting the autopilot")
        if self.runner.state["running"] or ds_lorascore.SCORER.state["running"]:
            raise RuntimeError("a run or a LoRA scoring is in progress: wait for it")

    def _gate_check(self, opts_list):
        """Before the first card is rendered: the gated base of every preset asked."""
        root = ds_aitoolkit.find_root(self.config.get("ai_toolkit_dir"))
        presets = {t["preset"] for o in opts_list for t in (o.get("trainings") or [o])}
        for repo in sorted({ds_aitoolkit.gated_repo_of(pr) for pr in presets} - {None}):
            acc = ds_aitoolkit.check_hf_access(root, repo)
            if acc.get("ok") is False:
                raise PermissionError(acc["error"])

    def _dataset_engine_check(self, items):
        """Before anything starts: a project that still has cards to render needs a
        dataset engine that can EDIT (every card is an edit of the reference). A
        text-to-image app (crispz-ideogram, crispz-krea2) would fail each project after
        the engine swap (A/B queue of 2026-11-16). Unknown engines pass: the run asks
        them when they answer."""
        bad = []
        for name, o in items:
            p = ds_project.load(name)
            todo = ds_project.cards_to_render(p)
            if not todo:
                continue
            try:
                e = self.engines.get(o.get("engine"))
            except KeyError:
                continue
            if e.can_edit() is False:
                bad.append(f"'{name}' ({len(todo)} card(s) to render, engine '{e.name}')")
        if bad:
            ok = [n for n in self.engines.edit_capable()]
            raise ValueError(
                "these projects still have cards to render with an engine that cannot edit "
                "the reference photo (text to image only): " + ", ".join(bad) + ". Render the "
                "dataset with " + (", ".join(ok) if ok else "klein, flux3 or qwen-edit")
                + ", or, for an A/B of LoRAs, clone a finished project with 'keep the "
                "renders': the clones then have nothing to render and only the training "
                "preset and the scoring engine change.")

    def op_autopilot_queue(self, data):
        names = [str(n) for n in (data.get("names") or []) if str(n).strip()]
        if not names:
            raise ValueError("pick at least one project")
        self._autopilot_guard()
        items = []
        for n in names:
            p = ds_project.load(n)
            items.append((p["name"], self._autopilot_opts(
                p, to_lora=bool((p.get("settings") or {}).get("autopilot")))))
        self._dataset_engine_check(items)
        self._gate_check([o for _, o in items if o["to_lora"]])
        st = ds_autopilot.autopilot().start_queue(self, items)
        log(f"autopilot: queue of {len(items)} project(s) started")
        return {"autopilot": st}

    def op_autopilot_start(self, data):
        p = self._project(data)
        self._autopilot_guard()
        opts = self._autopilot_opts(p, data.get("engine"))
        self._dataset_engine_check([(p["name"], opts)])
        self._gate_check([opts])
        st = ds_autopilot.autopilot().start(self, p["name"], opts, queue=[], history=[])
        log(f"autopilot: '{p['name']}' started ({opts['preset']}, {opts['steps']} steps, "
            f"score on {opts['score_engine'] or 'none'})")
        return {"autopilot": st}

    def op_autopilot_resume(self, data):
        ap = ds_autopilot.autopilot()
        st = ap.status()
        self._autopilot_guard()
        p = ds_project.load(st.get("project") or "")
        self._gate_check([st.get("opts") or self._autopilot_opts(p)])
        return {"autopilot": ap.resume(self)}

    def op_autopilot_cancel(self, data):
        return {"cancelled": ds_autopilot.autopilot().cancel(self, all_=bool(data.get("all")))}

    def shutdown(self):
        self.engines.stop_all()


STUDIO = None


def _safe_join(root, rel):
    rel = posixpath.normpath("/" + rel.replace("\\", "/")).lstrip("/")
    path = os.path.abspath(os.path.join(root, *rel.split("/")))
    if not path.startswith(os.path.abspath(root) + os.sep) and path != os.path.abspath(root):
        return None
    return path


class Handler(BaseHTTPRequestHandler):
    server_version = f"crispz-dataset-studio/{APP_VERSION}"

    def log_message(self, fmt, *args):      # quiet: the studio log is enough
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        # The page may be gone by the time a long op answers (an engine launch, a
        # reload during a run): the browser dropped the connection, the op itself
        # finished. One log line instead of socketserver's traceback (WinError 10053,
        # 2026-11-16).
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            log(f"{self.command} {self.path.split('?', 1)[0]}: the page closed the connection "
                f"before the answer (reloaded or closed); the operation itself completed")

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def _file(self, path):
        if not path or not os.path.isfile(path):
            return self._send(404, b"not found", "text/plain")
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        with open(path, "rb") as fh:
            self._send(200, fh.read(), ctype)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            return self._file(os.path.join(ASSETS, "studio.html"))
        if path.startswith("/assets/"):
            return self._file(_safe_join(ASSETS, path[len("/assets/"):]))
        if path.startswith("/file/"):
            rest = path[len("/file/"):]
            if "/" not in rest:
                return self._send(404, b"not found", "text/plain")
            proj, rel = rest.split("/", 1)
            try:
                root = ds_project.project_dir(urllib.request.unquote(proj))
            except ValueError:
                return self._send(404, b"not found", "text/plain")
            return self._file(_safe_join(root, urllib.request.unquote(rel)))
        if path.startswith("/out/"):
            root = ds_project.output_root(STUDIO.config.get("output_dir"))
            return self._file(_safe_join(root, urllib.request.unquote(path[len("/out/"):])))
        if path == "/api/ping":
            return self._json({"ok": True, "tool": "crispz-dataset-studio",
                               "version": APP_VERSION, "code": CODE_STAMP})
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if not path.startswith("/api/"):
            return self._send(404, b"not found", "text/plain")
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        try:
            data = json.loads(raw.decode("utf-8")) if raw else {}
        except ValueError:
            return self._json({"ok": False, "error": "invalid JSON body"}, 400)
        self._json(STUDIO.op(path[len("/api/"):], data))


def _code_stamp():
    """The newest modification time (whole seconds) of the code this process serves: the
    app's .py files and the page. A running instance reports the stamp it started with;
    a newer one on disk means the code changed under it (a git pull)."""
    newest = 0
    for folder, ext in ((HERE, ".py"), (os.path.join(HERE, "assets"), ".html")):
        try:
            names = os.listdir(folder)
        except OSError:
            continue
        for n in names:
            if n.endswith(ext):
                try:
                    newest = max(newest, int(os.path.getmtime(os.path.join(folder, n))))
                except OSError:
                    pass
    return newest


CODE_STAMP = _code_stamp()


def already_running(port, timeout=1.5):
    """The /api/ping answer of a Dataset Studio already on that port, or None."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ping", timeout=timeout) as r:
            j = json.loads(r.read().decode("utf-8"))
    except Exception:
        return None
    return j if j.get("tool") == "crispz-dataset-studio" else None


def stale_reason(info, version=None, stamp=None):
    """Why the instance that answered the ping is not the code on disk, or None.

    2026-12-13: after a git pull, run.bat found the previous instance still on 8780 and
    only opened the browser on it. Mike saw the old version, thought his config.json was
    gone (it was not), and the new code never started. The version alone does not catch
    that (a pull under "Unreleased" keeps it), hence the code stamp. An instance from
    before this check sends no stamp: it is older by definition."""
    version = APP_VERSION if version is None else version
    stamp = _code_stamp() if stamp is None else stamp
    running = info.get("version") or "?"
    if running != version:
        return f"version {running} is running, {version} is on disk"
    code = info.get("code")
    if code is None:
        return "the running instance predates this check, so it is older than the code on disk"
    if int(code) < stamp:
        return "the code on disk changed after it started (git pull?)"
    return None


def _python_label():
    """The interpreter, and whether it is Dataset Studio's own .venv (2026-12-12: it used
    to borrow an engine's venv, which decided silently what the look score could do)."""
    exe = sys.executable
    own = os.path.normcase(os.path.abspath(os.path.join(HERE, ".venv")))
    if os.path.normcase(os.path.abspath(exe)).startswith(own + os.sep):
        return exe
    return exe + "  (not Dataset Studio's .venv: run install)"


def _banner(port):
    """The start banner: URL, each engine and whether it answers, ai-toolkit, projects."""
    engs = []
    for name, e in STUDIO.engines.by_name.items():
        try:
            up = bool(e.caps(max_age=0, timeout=1))
        except Exception:
            up = None
        try:
            prt = ds_engines._port_of(e.url)
        except Exception:
            prt = "?"
        engs.append((name, prt, up))
    try:
        aitk = ds_aitoolkit.find_root(STUDIO.config.get("ai_toolkit_dir"))
    except Exception:
        aitk = None
    try:
        n = len(ds_project.list_projects())
    except Exception:
        n = 0
    return ds_term.banner(APP_VERSION, f"http://127.0.0.1:{port}", engs, aitk, n,
                          python=_python_label(), look=ds_look.status_text())


def serve(port=DEFAULT_PORT, config=None, open_browser=True):
    global STUDIO
    STUDIO = Studio(config)
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    srv.daemon_threads = True
    print(_banner(port), flush=True)
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        log("stopping: closing the engine we started, if any")
        STUDIO.shutdown()
        srv.server_close()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ds_server", description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config()
    port = a.port or int(cfg.get("port") or DEFAULT_PORT)
    info = already_running(port)
    if info:
        why = stale_reason(info)
        if why:
            log(f"an OLDER Dataset Studio is still running at http://127.0.0.1:{port}: {why}")
            log("close its window (or Ctrl+C in it), then start again; nothing was opened")
            return 1
        log(f"already running at http://127.0.0.1:{port}, opening it")
        if not a.no_browser:
            webbrowser.open(f"http://127.0.0.1:{port}")
        return 0
    serve(port, cfg, open_browser=not a.no_browser)
    return 0


if __name__ == "__main__":
    sys.exit(main())
