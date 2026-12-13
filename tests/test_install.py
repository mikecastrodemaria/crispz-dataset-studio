"""run.sh / install.sh: Dataset Studio makes and uses its OWN .venv (2026-12-12)."""
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

needs_bash = pytest.mark.skipif(os.name == "nt" or not shutil.which("bash"),
                                reason="the .sh scripts; the .bat twins follow the same steps")


def _app(tmp_path):
    for f in ("run.sh", "install.sh", "config-sample.json"):
        shutil.copy2(os.path.join(HERE, f), tmp_path / f)
    # no network in a test: an empty requirements file, a server that says who runs it
    (tmp_path / "requirements.txt").write_text("")
    (tmp_path / "ds_server.py").write_text(
        "import sys\nprint('PY=' + sys.executable)\n")
    return tmp_path


@needs_bash
def test_run_makes_its_own_venv_and_runs_in_it(tmp_path):
    app = _app(tmp_path)
    # Pillow is needed by run.sh's check: the test venv borrows it from the system
    r = subprocess.run(["bash", "run.sh"], cwd=app, capture_output=True, text=True,
                       timeout=300, stdin=subprocess.DEVNULL,
                       env=dict(os.environ, PIP_NO_INDEX="1"))
    out = r.stdout + r.stderr
    assert (app / ".venv" / "bin" / "python").exists(), out
    assert "Creating Dataset Studio's .venv" in out
    assert (app / "config.json").exists()
    # not interactive: DINOv2 is not installed, and the way to add it is said
    assert "install.sh look" in out
    if "PY=" in out:                       # Pillow reachable from the new venv
        assert os.path.join(".venv", "bin", "python") in out.split("PY=")[1]
    else:                                  # a bare venv has no Pillow: said, no engine venv
        assert "Pillow missing for .venv/bin/python" in out


def test_the_banner_names_a_borrowed_interpreter_and_the_look_score(monkeypatch):
    sys.path.insert(0, HERE)
    import ds_server
    import ds_term
    import ds_look
    monkeypatch.setattr(ds_server.sys, "executable", "/x/crispz-klein/.venv/bin/python")
    assert "not Dataset Studio's .venv" in ds_server._python_label()
    own = os.path.join(ds_server.HERE, ".venv", "bin", "python")
    monkeypatch.setattr(ds_server.sys, "executable", own)
    assert ds_server._python_label() == own
    b = ds_term.banner("1", "http://x", [], None, 0, python=own, look=ds_look.status_text())
    assert "look score" in b
    assert ds_look.status_text().startswith("DINOv2") == ds_look.dino_installed()


def test_run_ps1_follows_run_bat():
    """No PowerShell on the CI box: the script is read, not run. It must take the
    same steps as run.bat, stay ASCII (Windows PowerShell 5 reads a BOM-less file as
    ANSI) and pass its arguments on."""
    raw = open(os.path.join(HERE, "run.ps1"), "rb").read()
    assert all(b < 128 for b in raw)
    src = raw.decode("ascii")
    for needed in ("$PSScriptRoot", "install.bat`\" auto", r".venv\Scripts\python.exe",
                   "import PIL", "ds_server.py @args", "PYTHONUTF8", "crispz-klein",
                   "Read-Host", "exit $code"):
        assert needed in src, needed
