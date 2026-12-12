"""crispz-dataset-studio - Autopilot: from the reference photo to a scored LoRA, hands off.

One Run with the project's Autopilot box ticked chains the steps the user otherwise
clicks one by one, each checked before the next:

    1. dataset   the run (ds_project.Runner); it must end complete: no pending or
                 failed card (a rejected one is fine), at least MIN_CARDS kept
    2. export    a fresh lot (the captions as they are now)
    3. job       ai-toolkit dataset + config (ds_aitoolkit.create_job), the project's
                 auto_preset / auto_steps
    4. training  the engine Dataset Studio started is stopped first (one GPU: ticking
                 Autopilot is the consent the manual button asks for), then run.py
    5. score     when a scoring engine is set (auto_score_engine, default klein): the
                 LoRA is copied into it and scored with and without (ds_lorascore),
                 the final LoRA and the two latest step saves, switching the engine's
                 Klein checkpoint when it can

A QUEUE runs several projects end to end, one after the other, each with its own
auto_* settings (a night batch). A project that fails or is cancelled does not stop
the queue: its result and reason are recorded and the next one starts. "Cancel all"
stops the project in flight and empties the queue.

Any step that fails stops the chain with its reason, said in the status and the log;
nothing is skipped silently. Cancel stops the step in flight (the run, the training,
the scoring). The chain is written to logs/autopilot.json: when Dataset Studio is
restarted during the training (which is detached and keeps going), the chain picks up
at the training and goes on to the score; any other step interrupted that way is
marked "interrupted" and the panel offers Resume (resume()), which restarts the chain
at that step with the rest of the queue (2026-11-02: a restart during prj11's dataset
left the queue prj12, prj13 stranded and the step shown as "running").
"""

import os
import json
import time
import threading

import ds_project
import ds_aitoolkit
import ds_lorascore
import ds_similar

APP_DIR = os.path.dirname(os.path.abspath(__file__))
STATE_PATH = os.path.join(APP_DIR, "logs", "autopilot.json")
MIN_CARDS = 5
STEPS = ("dataset", "export", "job", "training", "score")

_LOG_HOOK = None


def set_log_hook(fn):
    global _LOG_HOOK
    _LOG_HOOK = fn


def _log(msg):
    (_LOG_HOOK or (lambda s: print(s, flush=True)))(f"[autopilot] {msg}")


class Cancelled(Exception):
    pass


class Autopilot:
    def __init__(self, state_path=None, poll=2.0):
        self.state_path = state_path or STATE_PATH
        self.poll = poll
        self.lock = threading.Lock()
        self.thread = None
        self.cancel_flag = False
        self.cancel_all = False
        self.save_lock = threading.RLock()
        self.state = self._load()
        if self.state.get("running"):
            # the previous process died with the chain in flight: the step it was on
            # is not "running" any more, it was cut (shown as such, Resume offered)
            self.state["running"] = False
            cut = self.state.get("step") or "dataset"
            self.state["interrupted"] = cut
            steps = self.state.setdefault("steps", {})
            if steps.get(cut) == "running":
                steps[cut] = "interrupted"
            self.state["text"] = f"cut at the {cut} by a restart of Dataset Studio: Resume goes on"
            self._save()

    # -- persistence ------------------------------------------------------------
    def _load(self):
        try:
            with open(self.state_path, encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return {}

    def _save(self):
        # the request thread (queue start, cancel) and the chain thread both save
        with self.save_lock:
            os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
            tmp = self.state_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(self.state, fh, ensure_ascii=False, indent=1)
            os.replace(tmp, self.state_path)

    def status(self):
        return dict(self.state)

    def _say(self, text):
        self.state["text"] = text
        self.state["log"] = (self.state.get("log") or [])[-40:] + [time.strftime("%H:%M:%S ") + text]
        self._save()
        _log(text)

    def _step(self, name):
        self.state["step"] = name
        self.state["steps"][name] = "running"
        self._save()

    def _done(self, name, note=""):
        self.state["steps"][name] = "done"
        if note:
            self._say(f"{name}: {note}")
        self._save()

    def _check(self):
        if self.cancel_flag:
            raise Cancelled()

    # -- control ----------------------------------------------------------------
    # -- queue ------------------------------------------------------------------
    def start_queue(self, studio, items):
        """items = [(name, opts), ...]: runs them one after the other."""
        if not items:
            raise ValueError("the queue is empty")
        with self.lock:
            if self.state.get("running"):
                raise RuntimeError("the autopilot is already running: wait or cancel it")
        first, rest = items[0], items[1:]
        _log(f"queue: {len(items)} project(s): " + ", ".join(n for n, _ in items))
        return self.start(studio, first[0], first[1], queue=[list(x) for x in rest], history=[])

    def _next(self, studio):
        q = self.state.get("queue") or []
        if not q or self.cancel_all:
            if q:
                self._say(f"queue: cancelled, {len(q)} project(s) not started: "
                          + ", ".join(n for n, _ in q))
                self.state["queue"] = []
                self._save()
            return
        name, opts = q[0]
        try:
            self.start(studio, name, opts, queue=q[1:], history=self.state.get("history") or [])
        except Exception as e:
            self.state.setdefault("history", []).append(
                {"project": name, "ok": False, "error": f"not started: {e}"})
            self.state["queue"] = q[1:]
            self._save()
            self._next(studio)

    def start(self, studio, name, opts=None, resume_at=None, queue=None, history=None):
        with self.lock:
            if self.state.get("running"):
                raise RuntimeError(f"the autopilot is already running on "
                                   f"'{self.state.get('project')}'")
            self.cancel_flag = False
            if queue is not None or not resume_at:
                self.cancel_all = False
            prev = self.state if resume_at else {}
            self.state = {"running": True, "project": name, "opts": dict(opts or prev.get("opts") or {}),
                          "step": resume_at or "dataset", "text": "", "ok": None, "error": "",
                          "steps": dict(prev.get("steps") or {k: "pending" for k in STEPS}),
                          "log": list(prev.get("log") or []), "started": prev.get("started") or time.time(),
                          "finished": None, "job": prev.get("job"), "result": prev.get("result"),
                          "lot": prev.get("lot"),
                          "trainings": prev.get("trainings"), "train_idx": prev.get("train_idx") or 0,
                          "queue": queue if queue is not None else list(prev.get("queue") or []),
                          "history": history if history is not None else list(prev.get("history") or [])}
            if resume_at:
                self.state["log"].append(time.strftime("%H:%M:%S ") + f"resumed at the {resume_at}")
            self._save()
            self.thread = threading.Thread(target=self._run, args=(studio, name, resume_at),
                                           daemon=True, name="ds-autopilot")
            self.thread.start()
            return self.status()

    def resume(self, studio):
        """Restarts a chain cut by a restart of Dataset Studio at the step it was on,
        with the same project, settings and the rest of its queue. The dataset step
        renders only the cards not done yet; the training step relaunches the job,
        which ai-toolkit resumes from its last save."""
        st = self.state
        cut = st.get("interrupted")
        if st.get("running"):
            raise RuntimeError("the autopilot is already running")
        if not cut or not st.get("project"):
            raise ValueError("nothing to resume: no chain was cut by a restart")
        if cut == "training" and not st.get("job"):
            cut = "job"                          # no job was written yet
        if cut == "job" and st.get("job"):
            cut = "training"                     # the job exists: no second _v2
        _log(f"resuming '{st['project']}' at the {cut}"
             + (f", then {len(st.get('queue') or [])} queued project(s)" if st.get("queue") else ""))
        return self.start(studio, st["project"], resume_at=cut)

    def cancel(self, studio, all_=False):
        if not self.state.get("running"):
            if all_ and (self.state.get("queue") or self.state.get("interrupted")):
                # a cut chain: dropped with its queue, Resume is no longer offered
                self.state["queue"] = []
                if self.state.get("interrupted"):
                    self.state["steps"][self.state["interrupted"]] = "cancelled"
                    self.state["interrupted"] = None
                    self.state["text"] = "dropped after the restart"
                self._save()
                return True
            return False
        self.cancel_flag = True
        self.cancel_all = bool(all_)
        self._say("cancel requested: stopping the step in flight")
        step = self.state.get("step")
        if step == "dataset":
            studio.runner.cancel()
        elif step == "training":
            ds_aitoolkit.trainer().stop()
        elif step == "score":
            ds_lorascore.SCORER.cancel()
        return True

    def wait(self, timeout=None):
        if self.thread:
            self.thread.join(timeout)
        return not self.state.get("running")

    # -- the chain ----------------------------------------------------------------
    def _run(self, studio, name, resume_at):
        try:
            o = self.state["opts"]
            if not o.get("to_lora", True):
                if resume_at in (None, "dataset"):
                    self._check()
                    self._do_dataset(studio, name, o)
                self.state["ok"] = True
                # the project's 'Run goes all the way to the LoRA' is off: in a queue
                # its dataset is rendered and the chain stops there (2026-11-20)
                for k in STEPS[1:]:
                    self.state["steps"][k] = "skipped"
                self._say("finished: dataset only (the project's 'Run goes all the way to "
                          "the LoRA' is off)")
            else:
                self._chain(studio, name, o, resume_at)
        except Cancelled:
            self.state["ok"] = False
            self.state["error"] = "cancelled"
            self.state["steps"][self.state["step"]] = "cancelled"
            self._say(f"cancelled at the {self.state['step']}")
        except Exception as e:
            self.state["ok"] = False
            self.state["error"] = str(e) if isinstance(e, (RuntimeError, ValueError, FileNotFoundError)) \
                else f"{type(e).__name__}: {e}"
            self.state["steps"][self.state.get("step") or "dataset"] = "failed"
            self._say(f"stopped at the {self.state.get('step')}: {self.state['error']}")
        finally:
            self.state["running"] = False
            self.state["finished"] = time.time()
            self.state.setdefault("history", []).append(
                {"project": name, "ok": self.state.get("ok"), "error": self.state.get("error"),
                 "job": self.state.get("job"), "result": self.state.get("result"),
                 "trainings": self.state.get("trainings"),
                 "steps": dict(self.state.get("steps") or {})})
            self._save()
        self._next(studio)

    # One dataset, then one training per model ticked in 'Train on' (2026-12-10): job,
    # training and score for each, in the list's order. With several models a failed
    # one is recorded and the next starts (the night goes on); with one model a
    # failure stops the chain as before. The dataset and its export are done once.
    def _chain(self, studio, name, o, resume_at):
        trains = o.get("trainings") or [{"preset": o.get("preset"),
                                          "checkpoint": o.get("checkpoint") or "",
                                          "score_engine": o.get("score_engine") or ""}]
        n = len(trains)
        ts = self.state.get("trainings")
        if not ts or len(ts) != n:
            ts = [{"preset": t["preset"], "status": "pending",
                   "label": (ds_aitoolkit.PRESETS.get(t["preset"]) or {}).get("label", t["preset"])}
                  for t in trains]
            self.state["trainings"] = ts
        per = ("job", "training", "score")
        if resume_at in per:
            first, step_from = int(self.state.get("train_idx") or 0), resume_at
        else:
            for step in ("dataset", "export")[("dataset", "export").index(resume_at)
                                               if resume_at in ("dataset", "export") else 0:]:
                self._check()
                getattr(self, "_do_" + step)(studio, name, o)
            first, step_from = 0, None
        failed = []
        for i in range(first, n):
            t, row = trains[i], ts[i]
            self.state["train_idx"] = i
            ot = dict(o, preset=t["preset"], checkpoint=t.get("checkpoint") or "",
                      score_engine=t.get("score_engine") or "")
            begin = per.index(step_from) if (i == first and step_from) else 0
            if begin == 0:
                for k in per:
                    self.state["steps"][k] = "pending"
                self.state["result"] = None
            if n > 1:
                self._say(f"model {i + 1}/{n}: {row['label']}")
            row["status"] = "running"
            self._save()
            try:
                for step in per[begin:]:
                    self._check()
                    getattr(self, "_do_" + step)(studio, name, ot)
                row.update(status="done", job=self.state.get("job"),
                           result=dict(self.state.get("result") or {}))
            except Cancelled:
                row["status"] = "cancelled"
                raise
            except Exception as e:
                if n == 1:
                    row["status"] = "failed"
                    raise
                err = str(e) if isinstance(e, (RuntimeError, ValueError, FileNotFoundError, PermissionError)) \
                    else f"{type(e).__name__}: {e}"
                st = self.state.get("step") or "job"
                self.state["steps"][st] = "failed"
                row.update(status="failed", error=f"{st}: {err}", job=self.state.get("job"))
                failed.append(row["label"])
                self._say(f"{row['label']}: failed at the {st}: {err}"
                          + ("; next model" if i < n - 1 else ""))
            self._save()
        done = [r for r in ts if r.get("status") == "done"]
        if n > 1:
            scored = [r for r in done if (r.get("result") or {}).get("mean_lora") is not None]
            best = max(scored, key=lambda r: r["result"]["mean_lora"], default=None)
            self.state["result"] = dict(best["result"], preset=best["preset"]) if best else \
                (dict(done[-1].get("result") or {}) if done else None)
            for k in per:
                self.state["steps"][k] = "done" if done else "failed"
            self._say("models: " + ", ".join(
                r["label"] + (f" {r['result']['mean_lora']}" if (r.get("result") or {}).get("mean_lora") is not None
                              else (" failed" if r.get("status") == "failed" else " trained"))
                for r in ts))
        if failed:
            self.state["ok"] = False
            self.state["error"] = f"{len(failed)} of {n} model(s) failed: {', '.join(failed)}"
            self._say(f"finished with failures: {self.state['error']}")
            return
        self.state["ok"] = True
        r = self.state.get("result") or {}
        self._say("finished: " + (f"LoRA {r.get('lora')}" if r.get("lora") else "LoRA trained")
                  + (f", likeness {r['mean_lora']} with it, {r['mean_base']} without"
                     if r.get("mean_lora") is not None else "")
                  + (f" (best of {n}: {(ds_aitoolkit.PRESETS.get(r.get('preset')) or {}).get('label', r.get('preset'))})"
                     if n > 1 and r.get("preset") else ""))

    def _do_dataset(self, studio, name, o):
        self._step("dataset")
        r = studio.op("run", {"name": name, "engine": o.get("engine"), "swap_engine": True})
        if not r.get("ok"):
            raise RuntimeError(r.get("error"))
        if r.get("started"):
            self._say(f"dataset: rendering {r.get('total')} card(s)")
            while not studio.runner.wait(self.poll):
                pass
            st = studio.runner.status()
            if self.cancel_flag:
                raise Cancelled()
            if not st.get("ok"):
                raise RuntimeError(f"the run failed: {st.get('error') or st.get('text')}")
        p = ds_project.load(name)
        cards = p.get("cards") or []
        left = [c["index"] for c in cards if c.get("status") in ("pending", "failed", "rendering")]
        done = [c for c in cards if c.get("status") == "done"]
        if left:
            raise RuntimeError(f"the dataset is not complete: card(s) {', '.join(f'{i:03d}' for i in left)} "
                               f"failed or not rendered; fix them and run again")
        if len(done) < MIN_CARDS:
            raise RuntimeError(f"only {len(done)} card(s) kept: at least {MIN_CARDS} are needed "
                               f"to train a LoRA")
        low = [c for c in done if c.get("scored") is not False
               and (c.get("score") or 0) < int((p.get("settings") or {}).get("threshold") or 0)]
        self._done("dataset", f"{len(done)} card(s) kept"
                   + (f", {len(low)} below the likeness threshold (kept, review them later)"
                      if low else ""))
        try:
            w = ds_similar.summary(ds_similar.project_pairs(p, ds_project.project_dir(name)))
        except Exception:
            w = ""
        if w:
            # not a stop: the run goes on unattended; said so the user reviews later
            self._say(f"dataset: {w}")

    def _do_export(self, studio, name, o):
        self._step("export")
        r = studio.op("export", {"name": name})
        if not r.get("ok"):
            raise RuntimeError(r.get("error"))
        self.state["lot"] = r["lot"]
        self._done("export", f"{r['count']} pair(s) in {r['dir']}")

    def _do_job(self, studio, name, o):
        self._step("job")
        r = studio.op("aitk_create", {"name": name, "lot": self.state.get("lot"),
                                      "preset": o.get("preset"), "steps": o.get("steps"),
                                      "checkpoint": o.get("checkpoint") or ""})
        if not r.get("ok"):
            raise RuntimeError(r.get("error"))
        self.state["job"] = r["job"]
        for w in r.get("warnings") or []:
            self._say(f"job: {w}")
        self._done("job", f"{r['job']} ({r['pairs']} pair(s), {r['steps']} steps)")

    def _do_training(self, studio, name, o):
        self._step("training")
        tr = ds_aitoolkit.trainer()
        job = self.state.get("job")
        if not (tr.running() and tr.state.get("job") == job):
            if tr.state.get("job") == job and tr.state.get("result") == "done":
                pass                                  # resumed after it ended
            else:
                r = studio.op("aitk_train", {"name": name, "job": job, "stop_engine": True})
                if not r.get("ok"):
                    raise RuntimeError(r.get("error"))
                self._say(f"training: {job} started (the engine was stopped to free the GPU)"
                          if r.get("stopped_engine") else f"training: {job} started")
        while tr.running():
            self._check()
            pg = tr.status().get("progress") or {}
            if pg.get("total"):
                self.state["text"] = (f"training {job}: step {pg['step']}/{pg['total']}"
                                      + (f", {pg['eta']} left" if pg.get("eta") else ""))
            time.sleep(self.poll)
        self._check()
        st = tr.status()
        if st.get("result") != "done":
            raise RuntimeError(f"the training ended '{st.get('result')}'"
                               + (f" (exit {st.get('returncode')})" if st.get("returncode") is not None else "")
                               + f": see {st.get('log')}")
        self.state["result"] = {"lora": st.get("lora")}
        self._done("training", f"LoRA {st.get('lora')} in {st.get('minutes')} min")

    def _do_score(self, studio, name, o):
        self._step("score")
        eng = (o.get("score_engine") or "").strip()
        if not o.get("score", True) or not eng:
            self.state["steps"]["score"] = "skipped"
            pr = ds_aitoolkit.PRESETS.get(o.get("preset")) or {}
            self._say("score: skipped (" + ("turned off" if not o.get("score", True)
                                            else f"no engine for {pr.get('label', 'this model')} in "
                                                 f"Settings: add {pr.get('engine', 'its crispz app')} "
                                                 f"to score the LoRA") + ")")
            return
        try:
            proj = ds_project.load(name)
        except Exception:
            proj = None
        if proj is not None and not ds_project.is_character(proj):
            self.state["steps"]["score"] = "skipped"
            self._say(f"score: skipped ({proj['settings'].get('dataset_type')} dataset: the "
                      f"score is a face likeness, for a character only)")
            return
        job = self.state.get("job")
        t = studio.op("lora_targets", {"name": name, "job": job})
        if not t.get("ok"):
            raise RuntimeError(t.get("error"))
        if eng not in [e["name"] for e in t.get("engines") or []]:
            self.state["steps"]["score"] = "skipped"
            self._say(f"score: skipped (engine '{eng}' has no install folder in Settings)")
            return
        files = [l["file"] for l in (t.get("loras") or [])][:3]   # final + 2 latest saves
        r = studio.op("lora_score", {"name": name, "job": job, "engine": eng, "files": files,
                                     "switch_model": True, "swap_engine": True})
        if not r.get("ok"):
            raise RuntimeError(r.get("error"))
        self._say(f"score: {len(files)} LoRA file(s) on {eng}")
        while not ds_lorascore.SCORER.wait(self.poll):
            self._check()
            s = ds_lorascore.SCORER.status()
            self.state["text"] = f"score: {s.get('done')}/{s.get('total')} {s.get('text')}"
        self._check()
        s = ds_lorascore.SCORER.status()
        if not s.get("ok"):
            raise RuntimeError(f"the score failed: {s.get('error')}")
        res = s.get("results") or []
        final = next((x for x in res if x.get("final")), res[0] if res else None)
        best = max((x for x in res if x.get("mean_lora") is not None),
                   key=lambda x: x["mean_lora"], default=None)
        if final:
            self.state["result"] = dict(self.state.get("result") or {},
                                        mean_lora=final.get("mean_lora"),
                                        mean_base=final.get("mean_base"),
                                        best=best and best["lora"],
                                        best_mean=best and best["mean_lora"])
        self._done("score", (f"final {final.get('mean_lora')} vs {final.get('mean_base')} without"
                             if final else "done")
                   + (f"; best: {best['lora']} ({best['mean_lora']})"
                      if best and final and best is not final else ""))
        if o.get("keep_best", True) and best:
            k = studio.op("lora_keep_best", {"name": name, "job": job, "engine": eng})
            if not k.get("ok"):
                raise RuntimeError(f"keeping the best save: {k.get('error')}")
            self.state["result"] = dict(self.state.get("result") or {}, lora=k["path"],
                                        kept=k["best"], mean_lora=k["mean_lora"],
                                        mean_base=k["mean_base"])
            self._say(f"score: {k['best']} kept in {eng} as {k['file']}"
                      + (f", {len(k['removed'])} other copy(ies) removed" if k["removed"] else ""))
            if k.get("warning"):
                self._say(f"score: {k['warning']}")
            self._save()


AUTOPILOT = None


def autopilot():
    global AUTOPILOT
    if AUTOPILOT is None:
        AUTOPILOT = Autopilot()
    return AUTOPILOT
