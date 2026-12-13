"""ds_project + ds_likeness + ds_captions: a whole run against the fake engine, on
CPU, in a temporary projects folder."""

import os
import io
import json
import socket
import zipfile

import pytest
from PIL import Image

import ds_engines
import ds_quality
import ds_project
import ds_likeness
import ds_captions
import fake_engine


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture
def projects(tmp_path, monkeypatch):
    monkeypatch.setattr(ds_project, "PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setattr(ds_project, "RUNNER", ds_project.Runner())
    return tmp_path


@pytest.fixture
def engines():
    port = free_port()
    srv = fake_engine.start_in_thread(port)
    fake_engine.STATE.update({"edits": 0, "faces": 0, "delay": 0.0})
    reg = ds_engines.Engines({"engine": "fake", "engines": {
        "fake": {"url": f"http://127.0.0.1:{port}", "launch": False}}})
    yield reg
    srv.shutdown()


def png_bytes(color=(200, 60, 60), size=(48, 48)):
    b = io.BytesIO()
    Image.new("RGB", size, color).save(b, "PNG")
    return b.getvalue()


# ---------------------------------------------------------------- likeness
def test_likeness_scale_and_reasons():
    a = [1.0] * 512
    assert ds_likeness.score(a, [{"box": [0, 0, 10, 10], "embedding": a}])[0] == 100
    s, d = ds_likeness.score(a, [{"box": [0, 0, 10, 10], "embedding": [-1.0] * 512}])
    assert s == 0 and d["cosine"] == -1.0
    s, d = ds_likeness.score(a, [])
    assert s == 0 and "no face detected" in d["reason"]
    s, d = ds_likeness.score(None, [{"box": [0, 0, 1, 1], "embedding": a}])
    assert s == 0 and "reference" in d["reason"]
    big = {"box": [0, 0, 100, 100], "embedding": a}
    small = {"box": [0, 0, 5, 5], "embedding": a}
    assert ds_likeness.main_face([small, big]) is big


# ---------------------------------------------------------------- captions
def test_caption_compose_and_prompt_fallback(tmp_path):
    assert ds_captions.compose("a, b", "ohwx man", "prompt") == "ohwx man, a, b"
    assert ds_captions.compose("a", "", "both", "desc") == "a, desc"
    assert ds_captions.compose("a", "", "ollama", None) == "a"
    img = tmp_path / "x.png"
    img.write_bytes(png_bytes())
    # Ollama at an unreachable port: falls back to the prompt line and says so
    r = ds_captions.caption_for(str(img), "same person, smiling", {
        "caption_source": "ollama", "trigger_word": "zzz"},
        {"url": f"http://127.0.0.1:{free_port()}", "model": "x"})
    assert r["caption"] == "zzz, same person, smiling"
    assert r["source_used"] == "prompt" and "fell back" in r["warning"]


def test_split_line_and_engine_prompt():
    assert ds_project.split_line("a, b #noscore") == ("a, b", False, "marked #noscore")
    t, scored, why = ds_project.split_line("same person, rear view, walking away")
    assert not scored and "rear view" in why
    assert ds_project.split_line("same person, smiling") == ("same person, smiling", True, None)
    assert ds_project.engine_prompt("close-up #noscore", {"subject": " the same  woman, "}) \
        == "the same woman, close-up"
    assert ds_project.engine_prompt("close-up", {}) == "close-up"


def test_ollama_vision_filter(monkeypatch):
    monkeypatch.setattr(ds_captions, "ollama_models",
                        lambda url=None, timeout=4: ["qwen3.6:latest", "gemma4:26b",
                                                     "llava:13b", "old-vl:7b", "bert"])
    show = {"qwen3.6:latest": {"capabilities": ["completion", "tools"]},
            "gemma4:26b": {"capabilities": ["completion", "vision"]},
            "llava:13b": {"capabilities": ["completion", "vision"]},
            "old-vl:7b": {},                       # an old Ollama: no capabilities field
            "bert": {"capabilities": ["embedding"]}}
    assert ds_captions.ollama_vision_models(show=show) == ["llava:13b", "old-vl:7b", "gemma4:26b"]


class FakeOpenAI:
    """An OpenAI-compatible server (Unsloth Studio, LM Studio...): /v1/models and
    /v1/chat/completions behind a Bearer key."""

    def __init__(self, answer, key="sk-test"):
        import http.server
        import threading
        fake = self
        self.seen = []

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, obj, code=200):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def _refused(self):
                if self.headers.get("Authorization") != f"Bearer {key}":
                    self._json({"error": "bad key"}, 401)
                    return True

            def do_GET(self):
                if self._refused():
                    return
                if self.path != "/v1/models":
                    return self._json({}, 404)
                self._json({"data": [{"id": "gemma-vision"}, {"id": "other"}]})

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                if self._refused():
                    return
                if self.path != "/v1/chat/completions":
                    return self._json({}, 404)
                fake.seen.append(body)
                self._json({"choices": [{"message": {"role": "assistant", "content": answer}}]})

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()


def test_captions_from_an_openai_compatible_server(tmp_path):
    img = tmp_path / "x.png"
    img.write_bytes(png_bytes())
    o = FakeOpenAI("<think>hm</think>a woman,\n smiling, studio light")
    cfg = {"api": "openai", "url": o.url + "/v1/", "api_key": "sk-test"}   # /v1 or not: same
    assert ds_captions.openai_models(o.url, "sk-test") == ["gemma-vision", "other"]
    r = ds_captions.caption_for(str(img), "same person", {
        "caption_source": "both", "trigger_word": "tok"}, cfg)
    assert r["caption"] == "tok, same person, a woman, smiling, studio light"
    assert r["source_used"] == "ollama" and not r["warning"]
    sent = o.seen[-1]
    assert sent["model"] == "gemma-vision" and sent["stream"] is False     # first listed
    text, image = sent["messages"][0]["content"]
    assert "training caption" in text["text"]
    assert image["image_url"]["url"].startswith("data:image/png;base64,")
    # the chosen model is the one asked, and the artifact check goes the same way
    r = ds_quality.artifact_answer(str(img), dict(cfg, model="other"))
    assert r["ok"] and not r["flag"] and o.seen[-1]["model"] == "other"
    # a refused key: the prompt line, and the reason says where to look
    r = ds_captions.caption_for(str(img), "same person", {"caption_source": "ollama"},
                                dict(cfg, model="other", api_key="wrong"))
    assert r["caption"] == "same person" and "HTTP 401 (check the API key)" in r["warning"]
    assert ds_captions.openai_models(o.url, "wrong") == []
    o.srv.shutdown()
    # without "api": "openai" the same block is Ollama, as before
    assert ds_captions.api_of({"url": o.url}) == "ollama"
    assert ds_captions.api_of({"api": "OpenAI"}) == "openai"


# ---------------------------------------------------------------- project files
def test_create_load_settings_and_card_rebuild(projects):
    p = ds_project.create("My Hero!", engine="fake")
    assert p["name"] == "My-Hero" and len(p["cards"]) == 25
    assert p["cards"][0]["status"] == "pending"
    p = ds_project.update_settings(p, {"prompts": "one\n# c\n\ntwo", "threshold": 150,
                                       "width": 1000, "steps": ""})
    assert [c["prompt"] for c in p["cards"]] == ["one", "two"]
    assert p["settings"]["threshold"] == 100 and p["settings"]["width"] == 1000
    assert p["settings"]["steps"] is None
    p = ds_project.update_settings(p, {"model": " black-forest-labs/FLUX.2-klein-4B "})
    assert p["settings"]["model"] == "black-forest-labs/FLUX.2-klein-4B"
    p["cards"][0]["status"] = "done"
    p["cards"][0]["file"] = "cards/001_t1.png"
    ds_project.save(p)
    # an unchanged line keeps its render, a changed one resets
    p = ds_project.update_settings(ds_project.load("My-Hero"), {"prompts": ["one", "three"]})
    assert p["cards"][0]["status"] == "done" and p["cards"][1]["status"] == "pending"
    assert ds_project.list_projects()[0]["done"] == 1
    # picking the bundled set again under the SAME name restores its 25 lines
    p = ds_project.update_settings(ds_project.load("My-Hero"), {"promptset": "character-25"})
    assert len(p["cards"]) == 25
    with pytest.raises(FileExistsError):
        ds_project.create("My Hero")
    assert ds_project.list_promptsets()[0] == {"name": "character-25", "count": 25}


def test_set_reference_without_engine_then_embedding_at_run(projects, engines):
    p = ds_project.create("ref", engine="fake")
    p, warn = ds_project.set_reference(p, png_bytes(), engine=None)
    assert p["reference"] == "reference.png" and p["ref_embedding"] is None
    assert warn is None
    assert os.path.isfile(os.path.join(ds_project.project_dir("ref"), "reference.png"))
    stale = os.path.join(ds_project.project_dir("ref"), "cards", "001_t1.png")
    open(stale, "wb").write(png_bytes())
    p, warn = ds_project.set_reference(p, png_bytes(), engine=engines.get("fake"))
    assert len(p["ref_embedding"]) == 512 and p["ref_faces"] == 1
    assert not os.path.exists(stale)          # the old identity's renders are gone
    # a reference with no face says so
    p, warn = ds_project.set_reference(p, png_bytes((0, 0, 0)), engine=engines.get("fake"))
    assert p["ref_embedding"] is None and "no face" in warn


# ---------------------------------------------------------------- the run
def test_full_run_rerolls_and_resume(projects, engines):
    p = ds_project.create("run", engine="fake")
    ds_project.update_settings(p, {"prompts": ["same person, close-up",
                                               "same person, DRIFT far away",
                                               "same person, FAIL this one",
                                               "same person, DRIFT rear view #noscore"],
                                   "threshold": 90, "max_rerolls": 2, "width": 64, "height": 64,
                                   "trigger_word": "ohwx", "subject": "the hero"})
    p, _ = ds_project.set_reference(ds_project.load("run"), png_bytes(), engine=None)
    runner = ds_project.RUNNER
    r = runner.start("run", engines, {}, force=False)
    assert r["ok"] and r["started"] and r["total"] == 4
    assert runner.wait(60)
    st = runner.status()
    assert st["ok"] is True and st["done"] == 4, st
    p = ds_project.load("run")
    c1, c2, c3, c4 = p["cards"]
    # card 4: unscored -> one try only although it drifts, no threshold warning,
    # the caption carries the line without the mark and without the subject
    assert c4["status"] == "done" and len(c4["tries"]) == 1 and c4["scored"] is False
    assert not any("below" in w for w in c4["warnings"]) and c4["detail"]["unscored"]
    assert c4["caption"] == "ohwx, same person, DRIFT rear view"
    # the reference face was analysed at run start
    assert len(p["ref_embedding"]) == 512
    # card 1: same colour -> high likeness on the first try, caption = trigger + prompt
    assert c1["status"] == "done" and c1["score"] >= 90 and len(c1["tries"]) == 1
    assert c1["caption"] == "ohwx, same person, close-up"
    assert os.path.isfile(os.path.join(ds_project.project_dir("run"), c1["file"]))
    # card 2: drift -> all 3 tries below the threshold, best kept, a warning says so
    assert c2["status"] == "done" and len(c2["tries"]) == 3 and c2["score"] < 90
    assert any("below the threshold" in w for w in c2["warnings"])
    # card 3: the engine refused -> failed with its message, no silent skip
    assert c3["status"] == "failed" and "FAIL" in c3["error"]
    # resume: only the failed card is rendered again (still fails)
    n = fake_engine.STATE["edits"]
    r = runner.start("run", engines, {}, force=False)
    assert r["total"] == 1
    runner.wait(30)
    assert fake_engine.STATE["edits"] == n + 1
    # nothing to do once everything is done / only failed left? reject card 1 -> rendered again
    ds_project.update_card(ds_project.load("run"), 1, status="rejected")
    r = runner.start("run", engines, {}, force=False)
    assert r["total"] == 2          # the rejected one + the failed one (card 4 is done)
    runner.wait(30)
    p = ds_project.load("run")
    assert p["cards"][0]["status"] == "done" and len(p["cards"][0]["tries"]) == 2
    # the user can pick an earlier try back
    c = ds_project.update_card(p, 1, use_try=0)
    assert c["file"].endswith("001_t1.png")
    # only=[2] with force renders exactly card 2
    r = runner.start("run", engines, {}, force=True, only={2})
    assert r["total"] == 1
    runner.wait(30)
    # a re-roll after a subject change drops the tries of the old subject (their files
    # too), a re-roll with the same settings keeps them (the user may pick one back)
    p = ds_project.load("run")
    old_files = [t["file"] for t in p["cards"][0]["tries"]]
    assert len(old_files) == 2
    ds_project.update_settings(p, {"subject": "another hero"})
    runner.start("run", engines, {}, force=True, only={1})
    runner.wait(30)
    p = ds_project.load("run")
    assert len(p["cards"][0]["tries"]) == 1
    cards_dir = os.path.join(ds_project.project_dir("run"), "cards")
    assert [f for f in os.listdir(cards_dir) if f.startswith("001_")] == ["001_t1.png"]
    assert p["cards"][0]["tries"][0]["prompt"].startswith("another hero")
    runner.start("run", engines, {}, force=True, only={1})
    runner.wait(30)
    assert len(ds_project.load("run")["cards"][0]["tries"]) == 2
    # a forced run of the whole project starts every card from scratch, with the base
    # seed the tries are replayable: try t = seed + t - 1
    runner.start("run", engines, {}, force=True, seed=1000)
    runner.wait(60)
    p = ds_project.load("run")
    assert len(p["cards"][0]["tries"]) == 1 and p["cards"][0]["tries"][0]["seed"] == 1000
    assert [t["seed"] for t in p["cards"][1]["tries"]] == [1000, 1001, 1002]


def test_reference_size_and_fast_mode_reach_the_engine(projects, engines, monkeypatch):
    """size_mode 'reference' sends no width/height (the engine keeps the input's own
    size); 'fast' goes out as spec.fast to qwen-edit; both are absent otherwise."""
    monkeypatch.setattr(fake_engine, "TOOL", "crispz-qwen-edit")
    p = ds_project.create("sz", engine="fake")
    ds_project.update_settings(p, {"prompts": ["same person, close-up"], "max_rerolls": 0,
                                   "width": 96, "height": 64, "size_mode": "reference",
                                   "fast": "Lightning-8"})
    p, _ = ds_project.set_reference(ds_project.load("sz"), png_bytes(size=(40, 24)), engine=None)
    assert p["settings"]["fast"] == "lightning-8"
    runner = ds_project.RUNNER
    assert runner.start("sz", engines, {}, force=False)["ok"] and runner.wait(60)
    p = ds_project.load("sz")
    d = ds_project.project_dir("sz")
    spec = json.load(open(os.path.join(d, "cards", "last_spec.json")))
    assert "width" not in spec and "height" not in spec and spec["fast"] == "lightning-8"
    assert Image.open(os.path.join(d, p["cards"][0]["file"])).size == (40, 24)
    # back to a fixed size, no speed mode: the spec carries the size and no 'fast'
    ds_project.update_settings(p, {"size_mode": "fixed", "fast": "whatever"})
    assert ds_project.load("sz")["settings"]["fast"] == ""
    assert runner.start("sz", engines, {}, force=True)["ok"] and runner.wait(60)
    spec = json.load(open(os.path.join(d, "cards", "last_spec.json")))
    assert (spec["width"], spec["height"]) == (96, 64) and "fast" not in spec


def textured_png(size=(64, 64)):
    """A reference with structure (a flat colour has no variance to correlate)."""
    im = Image.new("RGB", size)
    im.putdata([((x * 7) % 256, (y * 5) % 256, ((x + y) * 3) % 256)
                for y in range(size[1]) for x in range(size[0])])
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


def test_copy_check_flags_the_reference_handed_back(projects, engines, tmp_path):
    ref = tmp_path / "ref.png"
    ref.write_bytes(textured_png())
    same = tmp_path / "same.png"
    Image.open(ref).resize((48, 48)).save(same)
    flat = tmp_path / "flat.png"
    Image.new("RGB", (48, 48), (10, 20, 30)).save(flat)
    assert ds_quality.copy_similarity(str(ref), str(same)) > 0.95
    assert ds_quality.copy_similarity(str(ref), str(flat)) == 0.0
    flags, detail = ds_quality.check(str(ref), str(same), {"copy_check": True}, {})
    assert flags and "copied back" in flags[0] and detail["copy_sim"] > 0.95
    assert ds_quality.check(str(ref), str(same), {"copy_check": False}, {}) == ([], {})
    # through a run: the fake engine hands the input back on COPY -> every try is
    # flagged, all re-rolls are spent, the card keeps the warning
    p = ds_project.create("cp", engine="fake")
    ds_project.update_settings(p, {"prompts": ["same person, COPY close-up"], "max_rerolls": 1,
                                   "threshold": 0, "width": 64, "height": 64})
    ds_project.set_reference(ds_project.load("cp"), textured_png(), engine=None)
    runner = ds_project.RUNNER
    assert runner.start("cp", engines, {}, force=False)["ok"] and runner.wait(60)
    c = ds_project.load("cp")["cards"][0]
    assert c["status"] == "done" and len(c["tries"]) == 2
    assert all(t["flags"] for t in c["tries"]) and c["tries"][0]["detail"]["copy_sim"] > 0.9
    assert any(w.startswith("kept try is flagged") for w in c["warnings"])


def test_fast_mode_is_not_sent_to_an_engine_without_speed_modes(projects, engines):
    """2026-11-17: a clone of a qwen-edit project kept Fast = Lightning 8; MiniMax
    refused every card. Only qwen-edit gets a speed mode; the others run without it,
    said once in the log."""
    p = ds_project.create("nofast", engine="fake")
    ds_project.update_settings(p, {"prompts": ["same person, a", "same person, b"],
                                   "max_rerolls": 0, "width": 64, "height": 64,
                                   "fast": "lightning-8"})
    ds_project.set_reference(ds_project.load("nofast"), png_bytes(), engine=None)
    runner = ds_project.RUNNER
    assert runner.start("nofast", engines, {}, force=False)["ok"] and runner.wait(60)
    d = ds_project.project_dir("nofast")
    spec = json.load(open(os.path.join(d, "cards", "last_spec.json")))
    assert "fast" not in spec
    assert ds_project.load("nofast")["settings"]["fast"] == "lightning-8"   # kept
    said = [l for l in runner.state["log"] if "speed mode" in l]
    assert len(said) == 1 and "ignored" in said[0]
    assert [c["status"] for c in ds_project.load("nofast")["cards"]] == ["done", "done"]


def test_a_run_stops_after_the_same_engine_error_three_times(projects, engines):
    p = ds_project.create("ferr", engine="fake")
    ds_project.update_settings(p, {"prompts": ["FAIL a", "FAIL b", "FAIL c", "FAIL d", "e"],
                                   "max_rerolls": 0, "width": 64, "height": 64})
    ds_project.set_reference(ds_project.load("ferr"), png_bytes(), engine=None)
    runner = ds_project.RUNNER
    assert runner.start("ferr", engines, {}, force=False)["ok"] and runner.wait(60)
    assert runner.state["ok"] is False and "3 cards in a row" in runner.state["error"]
    st = [c["status"] for c in ds_project.load("ferr")["cards"]]
    assert st == ["failed", "failed", "failed", "pending", "pending"]


def test_a_run_stops_after_tries_in_a_row_copied_back(projects, engines, tmp_path):
    """2026-11-16: an engine answered every edit with the reference itself; the run
    went on card after card. It now stops after copy_stop tries in a row, says why,
    and keeps what it rendered. A good try resets the count; 0 turns the stop off."""
    p = ds_project.create("stop", engine="fake")
    ds_project.update_settings(p, {"prompts": ["same person, COPY a", "same person, COPY b",
                                               "same person, COPY c", "same person, d"],
                                   "max_rerolls": 1, "threshold": 0, "width": 64,
                                   "height": 64, "copy_stop": 3})
    ds_project.set_reference(ds_project.load("stop"), textured_png(), engine=None)
    runner = ds_project.RUNNER
    assert runner.start("stop", engines, {}, force=False)["ok"] and runner.wait(60)
    st = runner.state
    assert st["ok"] is False and "in a row came back as the reference" in st["error"]
    cards = ds_project.load("stop")["cards"]
    # card 1: 2 copies, card 2: the 3rd copy stops it; cards 3 and 4 never rendered
    assert [c["status"] for c in cards] == ["done", "done", "pending", "pending"]
    assert len(cards[1]["tries"]) == 1
    # the stop turned off: every card is rendered
    p = ds_project.load("stop")
    ds_project.update_settings(p, {"copy_stop": 0})
    assert ds_project.load("stop")["settings"]["copy_stop"] == 0
    assert runner.start("stop", engines, {}, force=False)["ok"] and runner.wait(60)
    assert [c["status"] for c in ds_project.load("stop")["cards"]] == ["done"] * 4


def test_artifact_check_asks_ollama_and_prefers_a_clean_try(projects, engines, monkeypatch):
    answers = iter(["YES, the face is doubled", "No, clean"])
    asked = []
    monkeypatch.setattr(ds_captions, "describe",
                        lambda path, cfg, timeout=180, prompt=None:
                        (asked.append(prompt), {"ok": True, "caption": next(answers), "model": "llava"})[1])
    p = ds_project.create("art", engine="fake")
    ds_project.update_settings(p, {"prompts": ["same person, close-up"], "max_rerolls": 2,
                                   "threshold": 0, "width": 64, "height": 64, "artifact_check": True})
    ds_project.set_reference(ds_project.load("art"), png_bytes(), engine=None)
    runner = ds_project.RUNNER
    assert runner.start("art", engines, {}, force=False)["ok"] and runner.wait(60)
    c = ds_project.load("art")["cards"][0]
    assert asked and asked[0] == ds_quality.ARTIFACT_PROMPT
    # try 1 flagged -> a second try; try 2 clean -> kept, no re-roll, no warning
    assert len(c["tries"]) == 2 and c["tries"][0]["flags"] and not c["tries"][1]["flags"]
    assert c["file"] == c["tries"][1]["file"] and not c["warnings"]
    assert c["tries"][0]["detail"]["artifact"].startswith("YES")


def test_caption_takes_the_group_the_engine_drew(projects, engines):
    p = ds_project.create("grp", engine="fake")
    ds_project.update_settings(p, {"prompts": ["same person, {red|blue} coat"], "subject": "the same woman",
                                   "trigger_word": "ohwx", "threshold": 0, "width": 64, "height": 64})
    ds_project.set_reference(ds_project.load("grp"), png_bytes(), engine=None)
    runner = ds_project.RUNNER
    assert runner.start("grp", engines, {}, force=False, seed=1001)["ok"] and runner.wait(60)
    c = ds_project.load("grp")["cards"][0]
    meta = json.loads(Image.open(os.path.join(ds_project.project_dir("grp"), c["file"])).info["crispz"])
    assert meta["prompt"] == "the same woman, same person, blue coat"     # seed 1001 % 2
    assert c["prompt"] == "same person, {red|blue} coat"                  # the line stays the key
    assert c["caption"] == "ohwx, same person, blue coat"
    # no chunk (another engine's file): the raw line is kept
    bare = os.path.join(ds_project.project_dir("grp"), "bare.png")
    Image.new("RGB", (8, 8)).save(bare)
    assert ds_project.resolved_text(bare, "a {b|c}", {}) == "a {b|c}"
    assert ds_project.resolved_text(bare, "plain", {}) == "plain"


def test_run_refuses_without_reference_and_when_busy(projects, engines):
    ds_project.create("empty", engine="fake")
    r = ds_project.RUNNER.start("empty", engines, {})
    assert not r["ok"] and "reference" in r["error"]


def test_run_engine_down_is_reported(projects):
    reg = ds_engines.Engines({"engine": "down", "engines": {
        "down": {"url": f"http://127.0.0.1:{free_port()}", "launch": False}}})
    p = ds_project.create("down", engine="down")
    ds_project.set_reference(p, png_bytes(), engine=None)
    r = ds_project.RUNNER.start("down", reg, {})
    assert r["ok"] and r["started"]
    ds_project.RUNNER.wait(30)
    st = ds_project.RUNNER.status()
    assert st["ok"] is False and "start it by hand" in st["error"]


def test_cancel_stops_between_cards(projects, engines):
    fake_engine.STATE["delay"] = 0.4
    p = ds_project.create("cancel", engine="fake")
    ds_project.update_settings(p, {"prompts": [f"same person {i}" for i in range(6)],
                                   "threshold": 0, "max_rerolls": 0, "width": 16, "height": 16})
    ds_project.set_reference(ds_project.load("cancel"), png_bytes(), engine=None)
    runner = ds_project.RUNNER
    runner.start("cancel", engines, {})
    import time
    time.sleep(0.6)
    assert runner.cancel()
    runner.wait(30)
    st = runner.status()
    assert st["ok"] is False and st["done"] < 6 and any("cancelled" in l for l in st["log"])
    fake_engine.STATE["delay"] = 0.0


# ---------------------------------------------------------------- export
def test_export_pairs_resized_and_skips_rejected(projects, engines):
    p = ds_project.create("exp", engine="fake")
    ds_project.update_settings(p, {"prompts": ["a", "b", "c"], "threshold": 0,
                                   "max_rerolls": 0, "width": 128, "height": 64})
    ds_project.set_reference(ds_project.load("exp"), png_bytes(), engine=None)
    ds_project.RUNNER.start("exp", engines, {})
    ds_project.RUNNER.wait(30)
    p = ds_project.load("exp")
    ds_project.update_card(p, 2, status="rejected")
    ds_project.update_card(ds_project.load("exp"), 3, caption="  custom caption ")
    r = ds_project.export(ds_project.load("exp"), size=32, fmt="jpg",
                          output_dir=str(projects / "out"))
    assert r["count"] == 2 and r["skipped"] == [2]
    # the family layout: <out>/<date>/<project>_<stamp>/ + <lot>.zip beside it
    import time as _t
    day = _t.strftime("%Y-%m-%d")
    assert r["lot"].startswith(f"{day}/exp_") and r["zip_rel"] == r["lot"] + ".zip"
    assert os.path.isdir(r["dir"]) and r["zip"] == r["dir"] + ".zip"
    assert sorted(os.listdir(r["dir"])) == ["001.jpg", "001.txt", "003.jpg", "003.txt"]
    assert ds_project.load("exp")["last_export"]["lot"] == r["lot"]
    # a second export the same second is a new lot, the first one is untouched
    r2 = ds_project.export(ds_project.load("exp"), size=32, fmt="jpg",
                           output_dir=str(projects / "out"))
    assert r2["dir"] != r["dir"] and os.path.isdir(r["dir"]) and os.path.isfile(r["zip"])
    flat = ds_project.export(ds_project.load("exp"), output_dir=str(projects / "flat"),
                             date_subfolders=False)
    assert "/" not in flat["lot"] and flat["lot"].startswith("exp_")
    with zipfile.ZipFile(r["zip"]) as z:
        names = sorted(z.namelist())
        assert names == ["001.jpg", "001.txt", "003.jpg", "003.txt"]
        assert z.read("003.txt").decode().strip() == "custom caption"
        img = Image.open(io.BytesIO(z.read("001.jpg")))
        assert max(img.size) == 32 and img.size == (32, 16)


def test_ollama_is_skipped_for_the_rest_of_the_run_after_a_timeout(projects, engines, monkeypatch):
    """2026-11-28: a 31B vision model next to the engine timed out on every card
    (180 s each). After the first timeout the run goes on without Ollama, says so
    once, and reminds Re-caption at the end."""
    calls = []

    def slow(path, cfg, timeout=180, prompt=None):
        calls.append(path)
        return {"ok": False, "error": "Ollama: TimeoutError: timed out"}
    monkeypatch.setattr(ds_captions, "describe", slow)
    p = ds_project.create("olla", engine="fake")
    ds_project.update_settings(p, {"prompts": ["same person, a", "same person, b",
                                               "same person, c"],
                                   "max_rerolls": 0, "width": 64, "height": 64,
                                   "caption_source": "ollama", "trigger_word": "tok"})
    ds_project.set_reference(ds_project.load("olla"), png_bytes(), engine=None)
    runner = ds_project.RUNNER
    assert runner.start("olla", engines, {}, force=False)["ok"] and runner.wait(60)
    assert len(calls) == 1                                   # only the first card waited
    cards = ds_project.load("olla")["cards"]
    assert all(c["status"] == "done" for c in cards)
    assert all(c["caption"].startswith("tok, ") for c in cards)
    log = runner.state["log"]
    assert sum("Ollama timed out" in l for l in log) == 1
    assert any("Re-caption" in l and "reminder" in l for l in log)


def test_a_gpu_failure_restarts_the_engine_once_then_stops(projects, engines, monkeypatch):
    """2026-12-11: 'CUDA error: unknown error' (the GPU full with a 17 GB Ollama model
    next to the engine). The run restarts the engine it started and tries the card
    again; a second GPU failure stops the run with the reason."""
    calls = []
    monkeypatch.setattr(ds_engines.Engine, "started_by_us", lambda self: True)
    monkeypatch.setattr(ds_engines.Engine, "stop", lambda self, timeout=20: calls.append("stop") or {"ok": True})
    monkeypatch.setattr(ds_engines.Engine, "launch", lambda self, wait=True: calls.append("launch") or {"ok": True})
    p = ds_project.create("gpu", engine="fake")
    ds_project.update_settings(p, {"prompts": ["same person, a", "same person, b"],
                                   "max_rerolls": 0, "width": 64, "height": 64})
    ds_project.set_reference(ds_project.load("gpu"), png_bytes(), engine=None)
    runner = ds_project.RUNNER
    fake_engine.STATE["cuda_fail"] = 1                      # one failure: recovered
    assert runner.start("gpu", engines, {}, force=False)["ok"] and runner.wait(60)
    assert runner.state["ok"] is True and calls == ["stop", "launch"]
    assert [c["status"] for c in ds_project.load("gpu")["cards"]] == ["done", "done"]
    assert any("restarting fake" in l for l in runner.state["log"])
    calls.clear()
    fake_engine.STATE["cuda_fail"] = 2                      # fails again after the restart
    assert runner.start("gpu", engines, {}, force=True)["ok"] and runner.wait(60)
    assert runner.state["ok"] is False and "failed again after a restart" in runner.state["error"]
    assert calls == ["stop", "launch"]
    fake_engine.STATE["cuda_fail"] = 0


def test_ollama_models_are_unloaded_before_a_run(projects, engines, monkeypatch):
    unloaded = []
    monkeypatch.setattr(ds_captions, "ollama_loaded",
                        lambda url, timeout=4: [{"name": "qwen4-memoire:latest", "size_vram_gb": 17.0}])
    monkeypatch.setattr(ds_captions, "ollama_unload",
                        lambda url, name, timeout=30: unloaded.append((url, name)) or True)
    p = ds_project.create("oll", engine="fake")
    ds_project.update_settings(p, {"prompts": ["same person, a"], "max_rerolls": 0,
                                   "width": 64, "height": 64})
    ds_project.set_reference(ds_project.load("oll"), png_bytes(), engine=None)
    runner = ds_project.RUNNER
    cfg = {"url": "http://127.0.0.1:11434"}
    assert runner.start("oll", engines, cfg, force=False)["ok"] and runner.wait(60)
    assert unloaded == [("http://127.0.0.1:11434", "qwen4-memoire:latest")]
    assert any("qwen4-memoire:latest (17.0 GB) unloaded" in l for l in runner.state["log"])
    unloaded.clear()
    assert runner.start("oll", engines, dict(cfg, unload_before_run=False), force=True)["ok"] and runner.wait(60)
    assert unloaded == []


# ---------------------------------------------------------------- several reference photos
def test_several_references_average_the_identity_and_name_an_outlier(projects, engines):
    p = ds_project.create("multi", engine="fake")
    fake = engines.get("fake")
    p, warn = ds_project.set_reference(p, [png_bytes(), png_bytes((190, 70, 60))], engine=fake)
    assert p["references"] == ["reference.png", "reference_2.png"] and warn is None
    assert p["reference"] == "reference.png" and len(p["ref_analysis"]) == 2
    one = ds_likeness._norm(p["ref_analysis"]["reference.png"]["embedding"])
    assert ds_likeness.cosine(p["ref_embedding"], one) > 0.99
    # a third photo of someone else: added, named, the cards are kept
    stale = os.path.join(ds_project.project_dir("multi"), "cards", "001_t1.png")
    open(stale, "wb").write(png_bytes())
    p, warn = ds_project.set_reference(p, png_bytes((10, 200, 30)), engine=fake, mode="add")
    assert len(p["references"]) == 3 and "photo 3 does not look like the others" in warn
    assert p["ref_check"]["outliers"][0]["photo"] == 3 and os.path.exists(stale)
    # 4 at most: the fifth is left out and said, a sixth refused
    p, warn = ds_project.set_reference(p, [png_bytes(), png_bytes()], engine=None, mode="add")
    assert len(p["references"]) == 4 and "1 photo(s) left out" in warn
    with pytest.raises(ValueError, match="4 reference photos at most"):
        ds_project.set_reference(p, png_bytes(), engine=None, mode="add")
    # remove the outlier: the average follows without the engine
    p, msg = ds_project.edit_references(p, "remove", 2)
    assert p["references"] == ["reference.png", "reference_2.png", "reference_4.png"]
    assert not p["ref_check"]["outliers"]
    # make the second photo the main one (the edit input)
    p, msg = ds_project.edit_references(p, "main", 1)
    assert p["reference"] == "reference_2.png" and "main photo" in msg
    # clear: no photo, no identity, the cards are pending again
    p, msg = ds_project.edit_references(p, "clear")
    assert p["references"] == [] and p["reference"] == "" and p["ref_embedding"] is None
    assert not os.path.exists(stale)


def test_extra_photos_go_to_the_engine_within_its_limit(projects, engines, monkeypatch):
    monkeypatch.setitem(fake_engine.STATE, "faces", 0)
    p = ds_project.create("refs", engine="fake")
    ds_project.update_settings(p, {"prompts": ["same person, close-up"], "max_rerolls": 0,
                                   "threshold": 0})
    ds_project.set_reference(ds_project.load("refs"), [png_bytes()] * 4, engine=None)
    runner = ds_project.RUNNER
    assert runner.start("refs", engines, {}, force=False)["ok"] and runner.wait(60)
    d = ds_project.project_dir("refs")
    spec = json.load(open(os.path.join(d, "cards", "last_spec.json")))
    assert spec["input"].endswith("reference.png") and len(spec["refs"]) == 4
    p = ds_project.load("refs")
    assert len(p["ref_analysis"]) == 4 and p["ref_embedding"]      # analysed at run start
    # turned off: the main photo alone
    ds_project.update_settings(p, {"refs_extra": False})
    assert runner.start("refs", engines, {}, force=True)["ok"] and runner.wait(60)
    spec = json.load(open(os.path.join(d, "cards", "last_spec.json")))
    assert len(spec["refs"]) == 1
    assert any("not sent (turned off" in l for l in runner.status()["log"])


def test_a_style_dataset_is_generated_from_the_photos_with_a_look_score(projects, engines):
    p = ds_project.create("style", engine="fake")
    # the type brings its prompt set while the lines are the character set untouched
    p = ds_project.update_settings(p, {"dataset_type": "style"})
    assert p["settings"]["promptset"] == "style-25" and len(p["cards"]) == 25
    assert all(c["scored"] for c in p["cards"])       # no "rear view" guess without a face
    ds_project.update_settings(p, {"prompts": ["a lighthouse", "a cat seen from behind"],
                                   "threshold": 90, "max_rerolls": 2, "width": 64, "height": 64})
    ds_project.set_reference(ds_project.load("style"), [png_bytes(), png_bytes((60, 60, 200))],
                             engine=engines.get("fake"))
    p = ds_project.load("style")
    assert p["ref_embedding"] is None and not p.get("ref_analysis")
    n, g = fake_engine.STATE["faces"], len(fake_engine.STATE["gens"])
    runner = ds_project.RUNNER
    assert runner.start("style", engines, {}, force=False)["ok"] and runner.wait(60)
    p = ds_project.load("style")
    assert fake_engine.STATE["faces"] == n                 # no face call at all
    specs = fake_engine.STATE["gens"][g:]
    assert len(specs) == 2 and "input" not in specs[0] and len(specs[0]["refs"]) == 2
    assert "same art style as the reference" in specs[0]["prompt"]
    # the look threshold is 0: the score is shown, one try per card
    assert all(c["status"] == "done" and len(c["tries"]) == 1 and c["scored"]
               and c["detail"]["method"] == "pillow" for c in p["cards"])
    assert any("look score" in l for l in runner.status()["log"])
    # a look floor re-rolls; "edit" makes every card an edit of the main photo
    ds_project.update_settings(p, {"look_threshold": 100, "make_mode": "edit"})
    assert runner.start("style", engines, {}, force=True)["ok"] and runner.wait(60)
    p = ds_project.load("style")
    assert all(len(c["tries"]) == 3 for c in p["cards"])
    spec = json.load(open(os.path.join(ds_project.project_dir("style"), "cards", "last_spec.json")))
    assert spec["input"].endswith("reference.png")
    # an unknown type falls back to character; hand-edited lines are never replaced
    assert ds_project.update_settings(p, {"dataset_type": "pose"})["settings"]["dataset_type"] \
        == "character"
    assert ds_project.load("style")["settings"]["prompts"] == ["a lighthouse", "a cat seen from behind"]


def test_the_look_score_tells_a_palette_apart(tmp_path):
    import ds_look
    from PIL import ImageDraw
    def pic(name, bg, fg):
        im = Image.new("RGB", (96, 96), bg)
        d = ImageDraw.Draw(im)
        for i in range(0, 96, 12):
            d.line([(i, 0), (96 - i, 96)], fill=fg, width=2)
        im.save(tmp_path / name)
        return str(tmp_path / name)
    ref = pic("ref.png", (230, 200, 150), (60, 40, 30))
    same = pic("same.png", (225, 205, 145), (70, 45, 25))
    other = pic("other.png", (20, 40, 120), (240, 240, 255))
    sc = ds_look.Scorer([ref], "pillow")
    a, da = sc.score(same)
    b, _ = sc.score(other)
    assert a > 80 > 40 > b and da["closest_photo"] == 1
    # auto: the colour score for a style; DINO for an object, or a fallback that says
    # the colour score is a weak judge of an object
    assert ds_look.Scorer([ref], "auto", dataset_type="style").method == "pillow"
    said = []
    sc = ds_look.Scorer([ref], "auto", say=said.append, dataset_type="object")
    if ds_look.dino_available():
        assert sc.method == "dino"
    else:
        assert sc.method == "pillow" and "weak judge of an object" in said[0]


# ---------------------------------------------------------------- import of a set
def _set_folder(tmp_path, n=6, captions=True):
    d = tmp_path / "set"
    d.mkdir()
    for i in range(n):
        (d / f"photo{i}.jpg").write_bytes(png_bytes((20 * i, 40, 90)))
        if captions and i != n - 1:          # the last one has no caption
            (d / f"photo{i}.txt").write_text(f"a man on a street corner number {i}\n",
                                             encoding="utf-8")
    (d / "notes.md").write_text("ignored", encoding="utf-8")
    return d


def test_import_a_folder_makes_done_cards(projects, tmp_path):
    p = ds_project.create("arb", promptset="style-25")
    p["settings"]["trigger_word"] = "flshprt"
    items = ds_project.read_set_folder(str(_set_folder(tmp_path)))
    assert [n for n, _, _ in items] == [f"photo{i}.jpg" for i in range(6)]
    p, msg = ds_project.import_set(p, items, dataset_type="style")
    assert "6 image(s) imported" in msg and "1 without a caption" in msg
    assert p["settings"]["dataset_type"] == "style" and p["imported"]["count"] == 6
    c = p["cards"]
    assert all(x["status"] == "done" and x["imported"] for x in c)
    assert c[0]["caption"] == "flshprt, a man on a street corner number 0"
    assert c[5]["caption"] == "" and c[5]["prompt"] == "photo5"
    d = ds_project.project_dir("arb")
    assert all(os.path.isfile(os.path.join(d, x["file"])) for x in c)
    # no reference yet: up to 4 imported images, spread over the set, became them
    assert len(ds_project.refs_of(p)) == 4
    # nothing to render, even a rejected one
    c[1]["status"] = "rejected"
    assert ds_project.cards_to_render(p) == [] and ds_project.cards_to_render(p, force=True) == []


def test_an_imported_set_survives_prompt_changes_and_exports(projects, tmp_path):
    p = ds_project.create("arb2")
    p, _ = ds_project.import_set(p, ds_project.read_set_folder(str(_set_folder(tmp_path, 3))))
    p = ds_project.update_settings(p, {"promptset": "character-25", "prompts": "x\ny",
                                       "trigger_word": "t"})
    assert len(p["cards"]) == 3 and all(c["status"] == "done" for c in p["cards"])
    assert p["settings"]["prompts"][0].startswith("a man on a street corner")
    r = ds_project.export(p, output_dir=str(tmp_path / "out"))
    assert r["count"] == 3
    # the trigger word set after the import reaches the imported captions
    assert open(os.path.join(r["dir"], "001.txt"), encoding="utf-8").read().startswith(
        "t, a man on a street corner number 0")


def test_import_add_and_replace(projects, tmp_path):
    p = ds_project.create("arb3")
    f = str(_set_folder(tmp_path, 2))
    p, _ = ds_project.import_set(p, ds_project.read_set_folder(f))
    p, _ = ds_project.import_set(p, ds_project.read_set_folder(f), mode="add")
    assert [c["index"] for c in p["cards"]] == [1, 2, 3, 4]
    p, _ = ds_project.import_set(p, ds_project.read_set_folder(f))
    assert [c["index"] for c in p["cards"]] == [1, 2]
    assert sorted(os.listdir(os.path.join(ds_project.project_dir("arb3"), "cards"))) == \
        ["001_t1.png", "002_t1.png"]


def test_import_refuses_a_bad_image_before_touching_anything(projects, tmp_path):
    p = ds_project.create("arb4")
    with pytest.raises(ValueError, match="broken.jpg"):
        ds_project.import_set(p, [("ok.png", png_bytes(), "x"), ("broken.jpg", b"nope", "y")])
    assert ds_project.load("arb4").get("imported") is None
    with pytest.raises(FileNotFoundError):
        ds_project.read_set_folder(str(tmp_path / "nowhere"))
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no image"):
        ds_project.read_set_folder(str(tmp_path / "empty"))


def test_a_run_on_an_imported_set_renders_nothing(projects, tmp_path, engines):
    p = ds_project.create("arb5")
    ds_project.import_set(p, ds_project.read_set_folder(str(_set_folder(tmp_path, 2))))
    r = ds_project.RUNNER.start("arb5", engines, {})
    assert r["ok"] and r["started"] is False


# ---------------------------------------------------------------- remake from a card's own image
def _imported(tmp_path, name):
    p = ds_project.create(name)
    p["settings"].update({"trigger_word": "flshprt", "dataset_type": "style",
                          "width": 512, "height": 512})
    ds_project.save(p)
    p, _ = ds_project.import_set(p, ds_project.read_set_folder(str(_set_folder(tmp_path, 3))))
    return p


def test_remake_bigger_uses_the_cards_own_image(projects, tmp_path, engines):
    p = _imported(tmp_path, "rmk")
    r = ds_project.RUNNER.start("rmk", engines, {}, only={2}, remake={"mode": "bigger"})
    assert r["ok"] and r["started"]
    ds_project.RUNNER.wait(30)
    st = ds_project.RUNNER.status()
    assert st["ok"], st
    c = ds_project.load("rmk")["cards"][1]
    assert len(c["tries"]) == 2 and c["file"] == c["tries"][1]["file"] != c["tries"][0]["file"]
    assert c["tries"][1]["remake"] == "bigger"
    assert c["caption"] == "flshprt, a man on a street corner number 1"   # same content
    assert any("remake 'bigger' from its own image at 512x512" in l for l in st["log"])
    # the other cards are untouched
    assert all(len(x["tries"]) == 1 for x in ds_project.load("rmk")["cards"] if x["index"] != 2)


def test_remake_in_its_style_takes_a_new_line_and_the_try_menu_goes_back(projects, tmp_path,
                                                                         engines):
    p = _imported(tmp_path, "rmk2")
    n0 = len(fake_engine.STATE.get("gens") or [])
    r = ds_project.RUNNER.start("rmk2", engines, {}, only={1},
                                remake={"mode": "style", "prompt": "two children on a lawn"})
    assert r["ok"]
    ds_project.RUNNER.wait(30)
    assert ds_project.RUNNER.status()["ok"]
    spec = fake_engine.STATE["gens"][n0]
    d = ds_project.project_dir("rmk2")
    assert spec["refs"][0] == os.path.join(d, "cards", "001_t1.png")  # its own image first
    p = ds_project.load("rmk2")
    c = p["cards"][0]
    assert c["prompt"] == "two children on a lawn"
    assert c["caption"].startswith("flshprt") and "two children" in c["caption"]
    assert p["settings"]["prompts"][0] == "two children on a lawn"
    # back to the imported image: its caption and line come back with it
    c = ds_project.update_card(p, 1, use_try=0)
    assert c["caption"] == "flshprt, a man on a street corner number 0"
    assert ds_project.load("rmk2")["settings"]["prompts"][0].startswith("a man on a street")


def test_remake_refusals(projects, tmp_path, engines):
    _imported(tmp_path, "rmk3")
    R = ds_project.RUNNER
    assert "needs a line" in R.start("rmk3", engines, {}, only={1}, remake={"mode": "style"})["error"]
    assert "one card" in R.start("rmk3", engines, {}, only={1, 2}, remake={"mode": "bigger"})["error"]
    assert "remake mode" in R.start("rmk3", engines, {}, only={1}, remake={"mode": "x"})["error"]


# ---------------------------------------------------------------- normalize, trigger, phrase removal
def _mixed_set(tmp_path, name):
    d = tmp_path / "mixed"
    d.mkdir()
    for i, size in enumerate([(200, 300), (1200, 800), (300, 300)]):
        Image.new("RGB", size, (30 * i, 60, 90)).save(d / f"m{i}.png")
        (d / f"m{i}.txt").write_text(f"A black and white photograph of a man, grainy, scene {i}",
                                     encoding="utf-8")
    p = ds_project.create(name)
    p["settings"].update({"dataset_type": "style", "width": 1024, "height": 1024})
    ds_project.save(p)
    p, _ = ds_project.import_set(p, ds_project.read_set_folder(str(d)))
    return p


def test_normalize_redoes_the_small_images_only(projects, tmp_path, engines):
    p = _mixed_set(tmp_path, "norm")
    assert [c["index"] for c in ds_project.normalize_todo(p)] == [1, 3]
    assert len(ds_project.normalize_todo(p, only_small=False)) == 3
    r = ds_project.RUNNER.start("norm", engines, {}, only=set(),
                                remake={"mode": "bigger", "batch": True, "only_small": True})
    assert r["ok"] and r["total"] == 2
    ds_project.RUNNER.wait(30)
    st = ds_project.RUNNER.status()
    assert st["ok"], st
    assert any("normalize: 2 image(s)" in l for l in st["log"])
    cards = ds_project.load("norm")["cards"]
    assert [len(c["tries"]) for c in cards] == [2, 1, 2]
    # the original stays the source: a second normalize still finds the same small ones
    assert [c["index"] for c in ds_project.normalize_todo(ds_project.load("norm"))] == [1, 3]


def test_trigger_word_follows_on_an_imported_set(projects, tmp_path):
    p = _mixed_set(tmp_path, "trig")
    p = ds_project.update_settings(p, {"trigger_word": "flshprt"})
    assert all(c["caption"].startswith("flshprt, A black and white") for c in p["cards"])
    p = ds_project.update_settings(p, {"trigger_word": "zxq"})
    assert p["cards"][0]["caption"].startswith("zxq, A black and white")
    assert p["cards"][0]["tries"][0]["caption"].startswith("zxq, ")
    p = ds_project.update_settings(p, {"trigger_word": ""})
    assert p["cards"][0]["caption"].startswith("A black and white")


def test_strip_captions_keeps_the_trigger_and_tidies(projects, tmp_path):
    p = _mixed_set(tmp_path, "strip")
    p = ds_project.update_settings(p, {"trigger_word": "flshprt"})
    n = ds_project.strip_captions(p, "a black and white photograph of; GRAINY")
    assert n == 3
    c = ds_project.load("strip")["cards"][0]
    assert c["caption"] == "flshprt, A man, scene 0"
    assert c["tries"][0]["caption"] == "flshprt, A man, scene 0"
    with pytest.raises(ValueError):
        ds_project.strip_captions(p, " ; ")


# ---------------------------------------------------------------- per-card re-caption, style refs
def test_recaption_one_card_with_the_vision_model(projects, tmp_path, monkeypatch):
    p = _mixed_set(tmp_path, "rc")
    p = ds_project.update_settings(p, {"trigger_word": "flshprt"})
    asked = []

    def fake_describe(path, cfg, prompt=None):
        asked.append(prompt or "")
        return {"ok": True, "caption": "a man in a hat on a stoop"}
    monkeypatch.setattr(ds_captions, "describe", fake_describe)
    r = ds_project.recaption_card("rc", 2, {"url": "http://x", "model": "m"})
    assert r["card"]["caption"] == "flshprt, a man in a hat on a stoop"
    assert "style" in asked[0].lower()                       # the style type's rule went along
    p = ds_project.load("rc")
    assert p["cards"][1]["tries"][0]["caption"] == "flshprt, a man in a hat on a stoop"
    assert p["cards"][0]["caption"].startswith("flshprt, A black and white")   # others untouched
    # the vision model fails: the caption is kept, said
    monkeypatch.setattr(ds_captions, "describe", lambda *a, **k: {"ok": False, "error": "down"})
    r = ds_project.recaption_card("rc", 2, {"url": "http://x", "model": "m"})
    assert r["warning"] and r["card"]["caption"] == "flshprt, a man in a hat on a stoop"


def test_new_in_its_style_sends_other_images_of_the_set(projects, tmp_path, engines):
    p = _imported(tmp_path, "sr")
    p = ds_project.update_settings(p, {"style_refs": 2})
    n0 = len(fake_engine.STATE.get("gens") or [])
    ds_project.RUNNER.start("sr", engines, {}, only={2},
                            remake={"mode": "style", "prompt": "a dog on a porch"})
    ds_project.RUNNER.wait(30)
    assert ds_project.RUNNER.status()["ok"]
    refs = fake_engine.STATE["gens"][n0]["refs"]
    d = ds_project.project_dir("sr")
    assert refs[0] == os.path.join(d, "cards", "002_t1.png")       # the card's own first
    assert sorted(refs[1:]) == [os.path.join(d, "cards", "001_t1.png"),
                                os.path.join(d, "cards", "003_t1.png")]
    p = ds_project.update_settings(ds_project.load("sr"), {"style_refs": 0})
    n0 = len(fake_engine.STATE["gens"])
    ds_project.RUNNER.start("sr", engines, {}, only={3},
                            remake={"mode": "style", "prompt": "a car at night"})
    ds_project.RUNNER.wait(30)
    assert fake_engine.STATE["gens"][n0]["refs"] == [os.path.join(d, "cards", "003_t1.png")]
