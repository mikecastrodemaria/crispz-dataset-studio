"""crispz-dataset-studio - captions for the training pairs (NNN.txt).

Three sources, chosen per project ("caption_source"):
  "prompt"  : the prompt line itself, trigger word first. No model, always available.
              This is what the enzino 25-shot packs ship: the caption IS the prompt.
  "ollama"  : a local vision model (Ollama /api/generate with the image), the same
              service the family's Describe uses. keep_alive 0 by default: the GPU is
              shared with the drawing engine, the LLM must not stay resident.
  "both"    : the prompt line, then the Ollama description after a comma.
  "tags"    : Danbooru-style tags from the same Ollama vision model ("1girl, red hair,
              green eyes, smiling, ..."), for the SDXL anime checkpoints (Illustrious,
              Pony) that learnt on tags, not sentences (2026-11-02). An optional
              tag_prefix goes after the trigger word (Pony's "score_9, score_8_up").

The vision model behind "ollama", "both" and "tags" is Ollama by default, or any
OpenAI-compatible server (Unsloth Studio, LM Studio, llama.cpp, vLLM) when the
config's ollama block says "api": "openai" (2026-11-29).

Trigger word: prepended to every caption when set ("ohwx woman, ..."), the kohya /
ai-toolkit convention. Never raises: {ok, caption} or {ok: false, error, caption}
with the prompt fallback, so a dead Ollama never blocks a run (announced in the log).
"""

import json
import base64
import urllib.error
import urllib.request

DEFAULT_URL = "http://127.0.0.1:11434"
DESCRIBE = ("Describe this image for an image-generation training caption: one line, "
            "comma-separated phrases, concrete and visual (framing, pose, expression, "
            "clothing, setting, lighting). No names, no opinions, no preamble.")

# The caption rule of each dataset type (2026-12-12). A LoRA learns what the captions
# do NOT say: the trigger word takes it. A character's captions describe everything
# but the face; a style's describe the content and never the style; an object's or an
# outfit's describe the scene and the people around it, the object named by a plain
# word only; a concept's describe who and where, never the concept itself.
TYPE_RULES = {
    "style": ("Describe only the CONTENT: subjects, objects, setting, composition. Never "
              "mention the art style, medium, technique, colours, palette, brushwork, "
              "line work, lighting mood or texture."),
    "object": ("The main object is already known: name it with one plain word (the object, "
               "the jacket, the mug...) and do not describe its shape, colours, materials or "
               "details. Describe everything else: people, pose, setting, angle, lighting."),
    "concept": ("Describe who and where: the people, their clothing, the setting, the "
                "framing and the lighting. Do not describe the pose, action or effect that "
                "the image is about."),
}


TAGS = ("List Danbooru-style tags for this image, for an anime image-generation training "
        "caption: lowercase, comma-separated, spaces instead of underscores. Start with "
        "the count tag (1girl, 1boy, solo...), then hair, eyes, expression, clothing, pose, "
        "framing (portrait, upper body, full body...), background and lighting. Only "
        "visible things. No sentences, no names, no quality or rating tags, no preamble.")


def normalize_tags(text, max_words=5):
    """A tag line from a model answer: lowercase, spaces for underscores, no
    duplicates, no sentence a model slipped in (more than max_words words)."""
    import re
    out, seen = [], set()
    for t in re.split(r"[,\n]+", text or ""):
        if ":" in t:
            t = t.rsplit(":", 1)[1]          # "here are the tags: 1girl" -> "1girl"
        t = " ".join(t.replace("_", " ").strip(" .;:-*#\"'").lower().split())
        if not t or len(t.split()) > max_words or t in seen:
            continue
        seen.add(t)
        out.append(t)
    return ", ".join(out)


def _strip_thinking(text):
    """Some models leak <think>...</think> even with think=false."""
    import re
    return re.sub(r"<think>[\s\S]*?</think>", "", text or "").strip()


def _ollama(url, payload, timeout):
    req = urllib.request.Request(f"{url.rstrip('/')}/api/generate",
                                 data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    # A local service: system proxies are bypassed on purpose (the family rule).
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _get_json(url, path, payload=None, timeout=5, headers=None):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    full = f"{url.rstrip('/')}{path}"
    h = dict(headers or {})
    if payload is None:
        with opener.open(urllib.request.Request(full, headers=h), timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    h["Content-Type"] = "application/json"
    req = urllib.request.Request(full, data=json.dumps(payload).encode("utf-8"), headers=h)
    with opener.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


# -- OpenAI-compatible servers (Unsloth Studio, LM Studio, llama.cpp, vLLM) ---------
# "api": "openai" in the config's ollama block switches the caption model to
# /v1/chat/completions (the image as a data URL) with an optional Bearer key.
DEFAULT_OPENAI_URL = "http://127.0.0.1:8888"       # Unsloth's default port


def api_of(cfg):
    """"openai" or "ollama" (the default, and anything unknown)."""
    return "openai" if str((cfg or {}).get("api") or "").strip().lower() == "openai" else "ollama"


def _openai_base(url):
    """The server root: 'http://host:8888/v1/' and 'http://host:8888' are the same."""
    u = (url or DEFAULT_OPENAI_URL).strip().rstrip("/")
    return u[:-3].rstrip("/") if u.lower().endswith("/v1") else u


def _auth(api_key):
    k = (api_key or "").strip()
    return {"Authorization": f"Bearer {k}"} if k else {}


def openai_models(url=DEFAULT_OPENAI_URL, api_key="", timeout=4):
    """Every model the server lists (ids). This API does not say which ones see images."""
    try:
        j = _get_json(_openai_base(url), "/v1/models", timeout=timeout, headers=_auth(api_key))
        return [m.get("id") for m in j.get("data", []) if isinstance(m, dict) and m.get("id")]
    except Exception:
        return []


def _describe_openai(image_path, b64, cfg, prompt, timeout):
    import mimetypes
    url = _openai_base(cfg.get("url"))
    key = cfg.get("api_key") or ""
    model = cfg.get("model") or ""
    if not model:
        models = openai_models(url, key)
        if not models:
            return {"ok": False, "error": "OpenAI API: server not reachable, API key refused, "
                                          "or no model listed"}
        model = models[0]
    mime = mimetypes.guess_type(image_path)[0] or "image/png"
    payload = {"model": model, "stream": False, "messages": [{"role": "user", "content": [
        {"type": "text", "text": prompt or DESCRIBE},
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}]}]}
    try:
        j = _get_json(url, "/v1/chat/completions", payload, timeout=timeout, headers=_auth(key))
    except urllib.error.HTTPError as e:
        hint = " (check the API key)" if e.code in (401, 403) else ""
        return {"ok": False, "error": f"OpenAI API: HTTP {e.code}{hint}"}
    except Exception as e:
        return {"ok": False, "error": f"OpenAI API: {type(e).__name__}: {e}"}
    try:
        content = j["choices"][0]["message"].get("content")
    except (KeyError, IndexError, TypeError, AttributeError):
        content = ""
    if isinstance(content, list):                  # content parts instead of a string
        content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    text = " ".join(_strip_thinking(content or "").split())
    if not text:
        return {"ok": False, "error": f"OpenAI API ({model}): empty answer"}
    return {"ok": True, "caption": text, "model": model}


def ollama_loaded(url=DEFAULT_URL, timeout=4):
    """The models Ollama keeps in memory right now (/api/ps): [{name, size_vram_gb}].
    Empty when Ollama does not answer."""
    try:
        j = _get_json(url, "/api/ps", timeout=timeout)
    except Exception:
        return []
    out = []
    for m in j.get("models") or []:
        n = m.get("name") or m.get("model")
        if n:
            out.append({"name": n, "size_vram_gb": round((m.get("size_vram") or m.get("size") or 0) / 1e9, 1)})
    return out


def ollama_unload(url, name, timeout=30):
    """Asks Ollama to drop a model from memory now (keep_alive 0, no prompt)."""
    try:
        _ollama(url, {"model": name, "keep_alive": 0}, timeout)
        return True
    except Exception:
        return False


def ollama_models(url=DEFAULT_URL, timeout=4):
    """Every installed model (names)."""
    try:
        j = _get_json(url, "/api/tags", timeout=timeout)
        return [m.get("name") for m in j.get("models", []) if m.get("name")]
    except Exception:
        return []


# Names that are multimodal for sure, used when /api/show gives no capabilities (an
# old Ollama) and to put the reliable choices first. Same rule as the family's
# cz_ollama._ollama_vision_models: we trust Ollama's 'vision' capability, never the
# 'families' field (clip in a text model's family is a false positive).
_VISION_NAME = ("llava", "-vl", "vl:", "moondream", "minicpm-v", "bakllava",
                "llama3.2-vision", "llama-3.2-vision")


def ollama_vision_models(url=DEFAULT_URL, timeout=4, show=None):
    """The models that can look at an image, reliable ones first. `show` lets the
    tests inject /api/show answers ({name: info})."""
    names = ollama_models(url, timeout)
    vision = []
    for n in names:
        try:
            info = show[n] if show is not None else _get_json(url, "/api/show", {"model": n},
                                                                timeout=8)
            caps = [c.lower() for c in (info.get("capabilities") or [])]
            if "vision" in caps:
                vision.append(n)
            elif not info.get("capabilities") and any(k in n.lower() for k in _VISION_NAME):
                vision.append(n)
        except Exception:
            if any(k in n.lower() for k in _VISION_NAME):
                vision.append(n)
    vision.sort(key=lambda n: 0 if any(k in n.lower() for k in _VISION_NAME) else 1)
    return vision


def describe(image_path, cfg, timeout=180, prompt=None):
    """Ollama vision description of one image. cfg = {"url", "model", "keep_alive"}.
    prompt: another question for the same model (ds_quality's artifact check).
    With cfg["api"] == "openai" the same question goes to an OpenAI-compatible server
    (cfg["api_key"] as the Bearer key); keep_alive does not exist there."""
    if api_of(cfg) == "openai":
        try:
            with open(image_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("ascii")
        except OSError as e:
            return {"ok": False, "error": f"cannot read {image_path}: {e}"}
        return _describe_openai(image_path, b64, cfg, prompt, timeout)
    url = (cfg or {}).get("url") or DEFAULT_URL
    model = (cfg or {}).get("model") or ""
    if not model:
        models = ollama_vision_models(url)
        if not models:
            return {"ok": False, "error": "Ollama not reachable or no vision model installed"}
        model = models[0]
    try:
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
    except OSError as e:
        return {"ok": False, "error": f"cannot read {image_path}: {e}"}
    payload = {"model": model, "prompt": prompt or DESCRIBE, "images": [b64], "stream": False,
               "think": False, "keep_alive": (cfg or {}).get("keep_alive", 0)}
    try:
        j = _ollama(url, payload, timeout)
    except urllib.error.HTTPError as e:
        if e.code == 400:
            payload.pop("think", None)
            try:
                j = _ollama(url, payload, timeout)
            except Exception as e2:
                return {"ok": False, "error": f"Ollama: {e2}"}
        else:
            return {"ok": False, "error": f"Ollama: HTTP {e.code}"}
    except Exception as e:
        return {"ok": False, "error": f"Ollama: {type(e).__name__}: {e}"}
    text = _strip_thinking(j.get("response", ""))
    text = " ".join(text.split())
    if not text:
        return {"ok": False, "error": f"Ollama ({model}): empty answer"}
    return {"ok": True, "caption": text, "model": model}


def compose(prompt, trigger="", source="prompt", described=None, tag_prefix=""):
    """The final caption line from its parts."""
    parts = []
    t = (trigger or "").strip()
    if t:
        parts.append(t)
    p = " ".join((prompt or "").split())
    if source == "tags":
        if described:
            pre = (tag_prefix or "").strip().strip(",").strip()
            if pre:
                parts.append(pre)
            parts.append(described.strip())
        elif p:
            parts.append(p)      # fallback, the caller logs why
        return ", ".join(parts)
    if source in ("prompt", "both") and p:
        parts.append(p)
    if source in ("ollama", "both") and described:
        parts.append(described.strip())
    if source == "ollama" and not described and p:
        parts.append(p)          # fallback, the caller logs why
    return ", ".join(parts)


def caption_for(image_path, prompt, project_cfg, ollama_cfg):
    """{caption, source_used, warning?} for one card."""
    source = (project_cfg or {}).get("caption_source") or "prompt"
    trigger = (project_cfg or {}).get("trigger_word") or ""
    described, warning = None, None
    if source in ("ollama", "both", "tags"):
        rule = TYPE_RULES.get((project_cfg or {}).get("dataset_type"))
        ask = (TAGS if source == "tags" else DESCRIBE) + (" " + rule if rule else "")
        r = describe(image_path, ollama_cfg, prompt=ask if (rule or source == "tags") else None)
        if r.get("ok") and source == "tags":
            described = normalize_tags(r["caption"]) or None
            if not described:
                warning = "caption fell back to the prompt line: the model gave no usable tag"
        elif r.get("ok"):
            described = r["caption"]
        else:
            warning = f"caption fell back to the prompt line: {r.get('error')}"
    return {"caption": compose(prompt, trigger, source, described,
                               (project_cfg or {}).get("tag_prefix") or ""),
            "source_used": ("tags" if source == "tags" else "ollama") if described else "prompt",
            "warning": warning}
