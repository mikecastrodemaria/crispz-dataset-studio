"""ds_server: the JSON API and the file routes, over real HTTP, with the fake engine
behind it and a temporary config / projects folder."""

import os
import io
import json
import time
import socket
import base64
import threading
import urllib.error
import urllib.request

import pytest
from PIL import Image

import ds_server
import ds_project
import fake_engine


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture
def studio(tmp_path, monkeypatch):
    monkeypatch.setattr(ds_project, "PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setattr(ds_project, "RUNNER", ds_project.Runner())
    monkeypatch.setattr(ds_server, "CONFIG_PATH", str(tmp_path / "config.json"))
    eport = free_port()
    esrv = fake_engine.start_in_thread(eport)
    cfg = {"engine": "fake", "engines": {"fake": {"url": f"http://127.0.0.1:{eport}",
                                                   "launch": False}},
           "ollama": {"url": f"http://127.0.0.1:{free_port()}", "model": ""}, "port": 0,
           "output_dir": str(tmp_path / "out")}
    port = free_port()
    ds_server.STUDIO = ds_server.Studio(cfg)
    srv = ds_server.ThreadingHTTPServer(("127.0.0.1", port), ds_server.Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{port}"
    srv.shutdown()
    esrv.shutdown()


def post(base, op, data=None):
    req = urllib.request.Request(f"{base}/api/{op}", data=json.dumps(data or {}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def get(base, path):
    with urllib.request.urlopen(f"{base}{path}", timeout=10) as r:
        return r.status, r.headers.get("Content-Type"), r.read()


def data_url(color=(10, 200, 30)):
    b = io.BytesIO()
    Image.new("RGB", (40, 40), color).save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def test_spa_and_ping(studio):
    st, ct, body = get(studio, "/")
    assert st == 200 and "text/html" in ct and b"crispz Dataset Studio" in body
    st, _, body = get(studio, "/api/ping")
    assert json.loads(body)["tool"] == "crispz-dataset-studio"
    with pytest.raises(urllib.error.HTTPError):
        get(studio, "/assets/../ds_server.py")


def test_engines_and_config_round_trip(studio, tmp_path):
    r = post(studio, "engines")
    assert r["ok"] and r["engines"][0]["running"] and r["default"] == "fake"
    r = post(studio, "config_get")
    assert not r["exists"]
    cfg = r["config"]
    cfg["engines"]["second"] = {"url": "http://127.0.0.1:1", "dir": "", "launch": True}
    r = post(studio, "config_set", {"config": cfg})
    assert r["ok"] and {e["name"] for e in r["engines"]} == {"fake", "second"}
    assert os.path.isfile(str(tmp_path / "config.json"))
    r = post(studio, "engine_launch", {"name": "second"})
    assert not r["ok"] and "install folder" in r["error"]
    r = post(studio, "unknown_op")
    assert not r["ok"]


def test_models_of_an_openai_compatible_server(studio):
    from test_project import FakeOpenAI
    r = post(studio, "ollama_models")                 # Ollama, unreachable in the tests
    assert r["ok"] and r["models"] == [] and "api" not in r
    o = FakeOpenAI("x")
    cfg = post(studio, "config_get")["config"]
    cfg["ollama"] = {"api": "openai", "url": o.url, "api_key": "sk-test", "model": ""}
    assert post(studio, "config_set", {"config": cfg})["ok"]
    r = post(studio, "ollama_models")
    assert r["api"] == "openai" and r["models"] == ["gemma-vision", "other"]
    assert "can see images" in r["message"]
    cfg["ollama"]["api_key"] = ""
    post(studio, "config_set", {"config": cfg})
    r = post(studio, "ollama_models")
    assert r["models"] == [] and "API key refused" in r["message"]
    o.srv.shutdown()
    st, _, body = get(studio, "/")
    assert b'id="olApi"' in body and b'id="olKey"' in body


def test_project_flow_over_http(studio):
    r = post(studio, "project_new", {"name": "http test"})
    assert r["ok"] and r["project"]["name"] == "http-test" and r["project"]["engine"] == "fake"
    r = post(studio, "project_settings", {"name": "http-test", "settings": {
        "prompts": ["same person, one", "same person, two"], "threshold": 50,
        "max_rerolls": 1, "width": 32, "height": 32, "caption_source": "both",
        "trigger_word": "tok"}})
    assert r["ok"] and len(r["project"]["cards"]) == 2
    # the run refuses without a reference
    r = post(studio, "run", {"name": "http-test"})
    assert not r["ok"] and "reference" in r["error"]
    r = post(studio, "set_reference", {"name": "http-test", "path": r"C:\nope\missing.png"})
    assert not r["ok"] and "no such file" in r["error"]
    r = post(studio, "set_reference", {"name": "http-test", "data": data_url()})
    assert r["ok"] and r["project"]["ref_embedding"] and r["warning"] is None
    st, ct, body = get(studio, "/file/http-test/reference.png")
    assert st == 200 and ct == "image/png"
    r = post(studio, "run", {"name": "http-test"})
    assert r["ok"] and r["started"] and r["total"] == 2
    for _ in range(100):
        s = post(studio, "status")["status"]
        if not s["running"]:
            break
        time.sleep(0.1)
    assert s["ok"] is True and s["done"] == 2
    p = post(studio, "project_get", {"name": "http-test"})["project"]
    c = p["cards"][0]
    assert c["status"] == "done" and c["score"] >= 50
    # Ollama is unreachable in the tests: 'both' fell back to the prompt and said so
    assert c["caption"] == "tok, same person, one"
    assert any("fell back" in w for w in c["warnings"])
    st, ct, body = get(studio, f"/file/http-test/{c['file']}")
    assert st == 200 and ct == "image/png"
    r = post(studio, "card_update", {"name": "http-test", "index": 2, "status": "rejected",
                                     "caption": "edited"})
    assert r["ok"] and r["card"]["status"] == "rejected" and r["card"]["caption"] == "edited"
    r = post(studio, "export", {"name": "http-test", "size": 16, "format": "png"})
    assert r["ok"] and r["count"] == 1 and r["skipped"] == [2]
    assert r["out_url"] == "/out/" + r["zip_rel"] and r["lot"].count("/") == 1
    st, ct, body = get(studio, r["out_url"])
    assert st == 200 and body[:2] == b"PK"
    with pytest.raises(urllib.error.HTTPError) as ei:      # no walking out of the root
        get(studio, "/out/..%2Fconfig.json")
    assert ei.value.code == 404
    assert post(studio, "projects")["projects"][0]["done"] == 1
    assert post(studio, "promptsets")["promptsets"][0]["count"] == 25


def test_config_refuses_engines_sharing_a_port(studio):
    cfg = post(studio, "config_get")["config"]
    cfg["engines"]["moss"] = {"url": "http://127.0.0.1:7860", "dir": "D:/Github/crispz-moss"}
    cfg["engines"]["ideogram"] = {"url": "http://localhost:7860/", "dir": "D:/Github/crispz-ideogram"}
    r = post(studio, "config_set", {"config": cfg})
    assert not r["ok"] and "share the same port" in r["error"] and "7860" in r["error"]
    cfg["engines"]["ideogram"]["url"] = "http://127.0.0.1:7865"
    assert post(studio, "config_set", {"config": cfg})["ok"]
    cfg["engines"][" "] = {"url": "http://127.0.0.1:7866", "dir": "D:/Github/crispz-minimax"}
    r = post(studio, "config_set", {"config": cfg})
    assert not r["ok"] and "no name" in r["error"]


def test_a_dropped_connection_is_one_log_line(monkeypatch):
    lines = []
    monkeypatch.setattr(ds_server, "log", lines.append)
    h = ds_server.Handler.__new__(ds_server.Handler)
    h.command, h.path = "POST", "/api/engine_launch?x=1"
    h.send_response = h.send_header = h.end_headers = lambda *a, **k: None

    class W:
        def write(self, b):
            raise ConnectionAbortedError(10053, "aborted")
    h.wfile = W()
    h._send(200, b"{}")
    assert len(lines) == 1 and "POST /api/engine_launch" in lines[0] and "closed" in lines[0]


def test_delete_project_removes_its_folder_only(studio, tmp_path):
    """The Delete button (2026-11-17): the project's folder goes, refused while a run
    or the autopilot holds it; an unknown name or a path outside projects/ is refused."""
    assert post(studio, "project_new", {"name": "gone"})["ok"]
    assert post(studio, "project_new", {"name": "stays"})["ok"]
    d = ds_project.project_dir("gone")
    assert os.path.isdir(d)
    ds_server.STUDIO.runner.state.update({"running": True, "project": "gone"})
    try:
        r = post(studio, "project_delete", {"name": "gone"})
        assert not r["ok"] and "rendering" in r["error"] and os.path.isdir(d)
    finally:
        ds_server.STUDIO.runner.state.update({"running": False, "project": None})
    r = post(studio, "project_delete", {"name": "gone"})
    assert r["ok"] and r["deleted"] == "gone" and not os.path.exists(d)
    assert [p["name"] for p in post(studio, "projects")["projects"]] == ["stays"]
    assert not post(studio, "project_delete", {"name": "gone"})["ok"]
    assert not post(studio, "project_delete", {"name": "../projects"})["ok"]
    assert os.path.isdir(ds_project.project_dir("stays"))


def test_the_page_has_the_delete_button_and_the_loading_spinner(studio):
    _, _, body = get(studio, "/")
    assert b'id="delProj"' in body and b"project_delete" in body
    assert b"@keyframes spin" in body and b"showLoading(" in body


def test_home_list_stages_groups_and_hide(studio):
    """The project list (2026-11-28): stage, group label (the LoRA model by default,
    the user's group otherwise), hide / show; the page carries the home screen."""
    assert post(studio, "project_new", {"name": "a"})["ok"]
    assert post(studio, "project_new", {"name": "b"})["ok"]
    post(studio, "project_settings", {"name": "b", "settings": {"auto_preset": "moss"}})
    rows = {x["name"]: x for x in post(studio, "projects")["projects"]}
    assert rows["a"]["stage"] == "new" and rows["a"]["hidden"] is False
    assert rows["b"]["group_label"] == "MOSS-Image SFT" and rows["a"]["updated"]
    r = post(studio, "project_meta", {"name": "a", "hidden": True, "group": "  client  X "})
    assert r["ok"] and r["hidden"] is True and r["group"] == "client X"
    rows = {x["name"]: x for x in post(studio, "projects")["projects"]}
    assert rows["a"]["hidden"] and rows["a"]["group_label"] == "client X"
    r = post(studio, "project_meta", {"name": "a", "hidden": False, "group": ""})
    rows = {x["name"]: x for x in post(studio, "projects")["projects"]}
    assert not rows["a"]["hidden"] and rows["a"]["group_label"] == rows["a"]["preset_label"]
    _, _, body = get(studio, "/")
    assert b'id="home"' in body and b"project_meta" in body and b"IntersectionObserver" in body


def test_copy_lora_label_follows_the_jobs_model(studio):
    """2026-12-10: 'Copy LoRA to crispz-klein' on a MOSS LoRA, the label was fixed to
    klein whenever a 'klein' engine existed. It now reads the job's preset."""
    _, _, body = get(studio, "/")
    assert b"Copy LoRA to crispz-klein" not in body
    assert b"function loraPreset" in body and b"'Copy LoRA to '+pr.engine" in body


def test_train_on_grid_and_collapsible_sections(studio):
    """2026-12-10: Train on as a full-width grid of model chips with the chosen models
    listed under it (one checkpoint field each), and every side section foldable."""
    _, _, body = get(studio, "/")
    assert b'id="trainSel"' in body and b"tchip" in body and b"TSHORT" in body
    assert b"aside .box.closed" in body and b"ds.closed" in body and b"function sideSums" in body


def test_several_reference_photos_over_http(studio, tmp_path):
    assert post(studio, "project_new", {"name": "refs"})["ok"]
    r = post(studio, "set_reference", {"name": "refs", "data": [data_url(), data_url((20, 190, 40))]})
    assert r["ok"] and r["project"]["references"] == ["reference.png", "reference_2.png"]
    assert r["message"] == "2 reference photo(s)"
    f = tmp_path / "third.png"
    f.write_bytes(base64.b64decode(data_url().split(",", 1)[1]))
    r = post(studio, "set_reference", {"name": "refs", "path": f"{f};", "mode": "add"})
    assert r["ok"] and len(r["project"]["references"]) == 3
    r = post(studio, "reference_edit", {"name": "refs", "action": "main", "index": 2})
    assert r["ok"] and r["project"]["reference"] == "reference_3.png"
    r = post(studio, "reference_edit", {"name": "refs", "action": "remove", "index": 7})
    assert not r["ok"] and "no reference photo #8" in r["error"]
    r = post(studio, "projects")
    assert [x for x in r["projects"] if x["name"] == "refs"][0]["references"] == 3


def test_ping_reports_the_code_stamp(studio):
    st, _, body = get(studio, "/api/ping")
    j = json.loads(body)
    assert j["version"] == ds_server.APP_VERSION and j["code"] == ds_server.CODE_STAMP


def test_stale_reason_spots_an_older_instance():
    sr = ds_server.stale_reason
    # same version, same code: it is this code, just open it
    assert sr({"version": "0.2.0", "code": 100}, version="0.2.0", stamp=100) is None
    # another version
    assert "0.1.0 is running" in sr({"version": "0.1.0", "code": 100}, version="0.2.0", stamp=100)
    # a git pull under the same version: the code on disk is newer than the instance
    assert "git pull" in sr({"version": "0.2.0", "code": 90}, version="0.2.0", stamp=100)
    # an instance from before the stamp existed
    assert "predates" in sr({"version": "0.2.0"}, version="0.2.0", stamp=100)


def test_main_refuses_to_reuse_an_older_instance(monkeypatch):
    opened = []
    monkeypatch.setattr(ds_server, "load_config", lambda: {"port": 8780})
    monkeypatch.setattr(ds_server.webbrowser, "open", opened.append)
    monkeypatch.setattr(ds_server, "serve", lambda *a, **k: pytest.fail("must not serve"))
    monkeypatch.setattr(ds_server, "already_running",
                        lambda port: {"tool": "crispz-dataset-studio",
                                      "version": ds_server.APP_VERSION, "code": 0})
    assert ds_server.main([]) == 1 and opened == []
    monkeypatch.setattr(ds_server, "already_running",
                        lambda port: {"tool": "crispz-dataset-studio",
                                      "version": ds_server.APP_VERSION,
                                      "code": ds_server._code_stamp()})
    assert ds_server.main([]) == 0 and opened == ["http://127.0.0.1:8780"]


def test_import_set_from_the_page_and_from_a_folder(studio, tmp_path):
    post(studio, "project_new", {"name": "imp"})
    r = post(studio, "import_set", {"name": "imp", "dataset_type": "style", "files": [
        {"name": "b.png", "data": data_url((10, 10, 10))},
        {"name": "a.png", "data": data_url((200, 200, 200))},
        {"name": "a.txt", "data": "a woman with a hat"},
        {"name": "readme.md", "data": "skipped"}]})
    assert r["ok"] and "2 image(s) imported" in r["message"]
    c = r["project"]["cards"]
    assert [x["caption"] for x in c] == ["a woman with a hat", ""]
    assert r["project"]["settings"]["dataset_type"] == "style"
    d = tmp_path / "set"
    d.mkdir()
    import io as _io
    from PIL import Image as _Image
    b = _io.BytesIO()
    _Image.new("RGB", (32, 32), (5, 90, 5)).save(b, "PNG")
    (d / "x.png").write_bytes(b.getvalue())
    (d / "x.txt").write_text("twins side by side", encoding="utf-8")
    r = post(studio, "import_set", {"name": "imp", "path": str(d), "mode": "add"})
    assert r["ok"] and [x["index"] for x in r["project"]["cards"]] == [1, 2, 3]
    r = post(studio, "import_set", {"name": "imp", "files": [{"name": "n.txt", "data": "x"}]})
    assert not r["ok"] and "no image" in r["error"]
