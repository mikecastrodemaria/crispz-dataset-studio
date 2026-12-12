"""crispz-dataset-studio - hand a finished dataset to ai-toolkit (Ostris).

Everything stays on this PC: the lot (NNN.png + NNN.txt pairs) is copied into
ai-toolkit's datasets folder and a training config is written in its config folder,
the layout that worked on 2026-10-31 (docs/lora-klein-2026-10-31.md). Nothing is
started: the result carries the command line, the user launches it (from ai-toolkit's
own UI, which lists the new dataset, or from a terminal).

    <root>/datasets/<job>/      the pairs
    <root>/config/<job>.yaml    the job, run with: <python> run.py config/<job>.yaml

The setting `ai_toolkit_dir` may name the ai-toolkit folder itself, a folder inside
it (output, datasets, config: the path a user copies from the explorer) or the
Easy-Install folder above it: find_root walks up and down to the folder holding
run.py. `ai_toolkit_datasets_dir` overrides the datasets folder (ai-toolkit's UI has
its own setting for it).
"""

import os
import re
import json
import shutil

_LOG_HOOK = None


def set_log_hook(fn):
    global _LOG_HOOK
    _LOG_HOOK = fn


def _log(msg):
    line = f"[ai-toolkit] {msg}"
    (_LOG_HOOK or (lambda s: print(s, flush=True)))(line)


# The recipes of the report of 2026-10-31 (rank 16, adamw8bit, lr 1e-4, sigmoid,
# 1500 steps, samples every 250 at 832x1216). 4B: 17 GB of VRAM, 24 min on a 5090.
# 9B: transformer in qfloat8, 24 GB, 50 min; its base repo is gated on Hugging Face.
# Klein 4B / 9B: the recipe of the report of 2026-10-31, measured on the 5090.
# The others (2026-11-02) take the defaults ai-toolkit's own UI sets for that model
# (extensions_built_in/diffusion_models/ui.tsx, version of 2026-10-31): model repo,
# quantization, timestep type, sampler, sample steps and guidance, training adapters.
# They are marked untested until a training on the 5090 confirms them.
# "engine" = the crispz app the LoRA is scored in (matched against the engines of
# Settings by name or install folder); "switch" = the checkpoint that engine must run.
_SAMPLE = {"sampler": "flowmatch", "width": 1024, "height": 1024, "guidance": 4, "steps": 25}
PRESETS = {
    "klein4b": {"label": "FLUX.2 Klein 4B (base, free)", "arch": "flux2_klein_4b",
                "name_or_path": "black-forest-labs/FLUX.2-klein-base-4B",
                "model": {"quantize": False, "quantize_te": True},
                "sample": dict(_SAMPLE, width=832, height=1216),
                "tested": True, "engine": "crispz-klein",
                "note": "about 17 GB of VRAM, 0.8 s per step on a 5090"},
    "klein9b": {"label": "FLUX.2 Klein 9B (base, gated on HF)", "arch": "flux2_klein_9b",
                "name_or_path": "black-forest-labs/FLUX.2-klein-base-9B",
                "model": {"quantize": True, "qtype": "qfloat8", "quantize_te": True},
                "sample": dict(_SAMPLE, width=832, height=1216),
                "gated": True, "tested": True, "engine": "crispz-klein",
                "note": "about 24 GB of VRAM, 1.6 s per step; accept the licence on the "
                        "HF page with the account whose token is on this PC"},
    "flux3": {"label": "FLUX.3 Image Klein (base, gated)", "arch": "flux3",
              "name_or_path": "black-forest-labs/flux-3-image-klein-base",
              "model": {"quantize": True, "qtype": "convrot8", "quantize_te": True,
                        "qtype_te": "convrot8", "low_vram": True,
                        "model_kwargs": {"match_target_res": True}},
              "train": {"timestep_type": "shift"},
              "sample": dict(_SAMPLE, guidance=3.5, steps=28),
              "gated": True, "engine": "crispz-flux3",
              "note": "trained on the base, used on the distilled model in crispz-flux3; "
                      "FLUX Kommunity licence"},
    "zimage_turbo": {"label": "Z-Image Turbo (training adapter)", "arch": "zimage",
                     "name_or_path": "Tongyi-MAI/Z-Image-Turbo",
                     "model": {"quantize": True, "qtype": "qfloat8", "quantize_te": True,
                               "low_vram": True, "assistant_lora_path":
                               "ostris/zimage_turbo_training_adapter/"
                               "zimage_turbo_training_adapter_v2.safetensors"},
                     "train": {"timestep_type": "weighted", "unload_text_encoder": False},
                     "sample": dict(_SAMPLE, guidance=1, steps=9),
                     "engine": "crispz-studio",
                     "note": "for crispz-studio's Z-Image Turbo; the adapter keeps the LoRA "
                             "from undoing the distillation"},
    "qwen_image": {"label": "Qwen-Image", "arch": "qwen_image",
                   "name_or_path": "Qwen/Qwen-Image",
                   "model": {"quantize": True, "qtype": "qfloat8", "quantize_te": True,
                             "low_vram": True},
                   "train": {"timestep_type": "weighted"},
                   "sample": dict(_SAMPLE),
                   "engine": "crispz-qwen-edit",
                   "note": "for crispz-qwen-edit's txt2img (Qwen-Image base); a large model, "
                           "quantized to 8 bits"},
    "krea": {"label": "FLUX.1 Krea dev (gated)", "arch": "flux",
             "name_or_path": "black-forest-labs/FLUX.1-Krea-dev",
             "model": {"quantize": True, "quantize_te": True},
             "train": {},
             "sample": dict(_SAMPLE),
             "gated": True, "engine": "crispz-krea",
             "note": "for crispz-krea; FLUX.1 dev non-commercial licence"},
    "krea2_turbo": {"label": "Krea 2 Turbo (training adapter, gated)", "arch": "krea2",
                    "name_or_path": "krea/Krea-2-Turbo",
                    "model": {"quantize": True, "quantize_te": True, "low_vram": True,
                              "assistant_lora_path":
                              "ostris/krea2_turbo_training_adapter/"
                              "krea2_turbo_training_adapter_v1.safetensors"},
                    "train": {"timestep_type": "linear"},
                    "sample": dict(_SAMPLE, guidance=1, steps=9),
                    "gated": True, "engine": "crispz-krea2",
                    "note": "for crispz-krea2's Krea 2 Turbo"},
    # SDXL family: trained on the checkpoint the LoRA will be used with (Illustrious,
    # Pony... drifted too far from SDXL base for a base LoRA to hold), given as a
    # .safetensors path or a HF repo (sdxl_checkpoint); empty = SDXL base. Those
    # anime checkpoints learnt on tags: caption the dataset with "Ollama tags".
    "sdxl": {"label": "SDXL checkpoint (Illustrious, Pony...)", "arch": "sdxl",
             "name_or_path": "stabilityai/stable-diffusion-xl-base-1.0", "checkpoint": True,
             "model": {"quantize": False, "quantize_te": False},
             "train": {"noise_scheduler": "ddpm", "timestep_type": None},
             "sample": dict(_SAMPLE, sampler="ddpm", guidance=6),
             "engine": "crispz-sdxl",
             "note": "give the checkpoint (an Illustrious or Pony .safetensors, empty = SDXL "
                     "base) and caption with Ollama tags; no crispz SDXL engine yet, so no "
                     "score, and ArcFace is unreliable on anime faces anyway"},
    "ideogram4": {"label": "Ideogram 4 (experimental, gated)", "arch": "ideogram4",
                  "name_or_path": "ideogram-ai/ideogram-4-fp8",
                  "model": {"quantize": True, "quantize_te": True, "low_vram": True,
                            "unconditional_lora_path":
                            "ostris/ideogram_4_unconditional_lora/"
                            "ideogram_4_unconditional_lora_r16.safetensors"},
                  "train": {"timestep_type": "linear"},
                  "sample": dict(_SAMPLE),
                  "gated": True, "engine": "crispz-ideogram",
                  "note": "experimental in ai-toolkit; Ideogram 4 learnt on JSON captions and "
                          "the dataset's are plain text; non-commercial licence"},
    # 2026-11-16, ai-toolkit of 2026-11-13: MOSS-Image SFT (crispz-moss's model) and
    # MiniMax-H3-Image (crispz-minimax's; ai-toolkit's "minimax_h3" is the video model).
    "moss": {"label": "MOSS-Image SFT", "arch": "moss_image",
             "name_or_path": "OpenMOSS-Team/MOSS-Image-SFT",
             "model": {"quantize": True, "qtype": "convrot8", "quantize_te": True,
                       "qtype_te": "convrot8", "low_vram": True,
                       "model_kwargs": {"uncond_skip_layers": [22]}},
             # the LoRA stays off block 22, the one CFG's negative branch skips
             "network": {"network_kwargs": {"ignore_if_contains": ["layers.22."]}},
             "train": {"timestep_type": "shift"},
             "sample": dict(_SAMPLE, guidance=3, steps=30),
             "engine": "crispz-moss",
             "note": "for crispz-moss (MOSS-Image SFT, Apache 2.0: commercial use allowed); "
                     "Qwen3.5-9B text encoder, 8-bit"},
    # MOSS-Image Base, the model OpenMOSS publishes as the base for LoRAs (SFT is its
    # fine-tune: same DiT, same layer names). A LoRA trained here loads on SFT in
    # crispz-moss as it is; usually a little lower weight there (0.7 to 0.9). Scored on
    # whatever crispz-moss runs (SFT by default): the A/B of 2026-11-16 compares a
    # Base-trained and an SFT-trained LoRA on the same SFT renders.
    "moss_base": {"label": "MOSS-Image Base (LoRA used on SFT)", "arch": "moss_image",
                  "name_or_path": "OpenMOSS-Team/MOSS-Image-Base",
                  "model": {"quantize": True, "qtype": "convrot8", "quantize_te": True,
                            "qtype_te": "convrot8", "low_vram": True,
                            "model_kwargs": {"uncond_skip_layers": [22]}},
                  "network": {"network_kwargs": {"ignore_if_contains": ["layers.22."]}},
                  "train": {"timestep_type": "shift"},
                  "sample": dict(_SAMPLE, guidance=3, steps=30),
                  "engine": "crispz-moss",
                  "note": "MOSS-Image Base, the base OpenMOSS publishes for LoRAs (Apache 2.0); "
                          "the LoRA loads on SFT in crispz-moss, often at 0.7 to 0.9; scored "
                          "on the model crispz-moss runs (SFT by default)"},
    "minimax_image": {"label": "MiniMax-H3-Image (training adapter)", "arch": "minimax_h3_image",
                      "name_or_path": "Comfy-Org/MiniMax-H3-Image",
                      "model": {"quantize": True, "qtype": "convrot8", "quantize_te": True,
                                "qtype_te": "nvfp4", "low_vram": False,
                                "assistant_lora_path":
                                "ostris/minimax_h3_training_adapter/"
                                "minimax_h3_image_training_adapter_v1.safetensors"},
                      "network": {"network_kwargs": {"ignore_if_contains": ["adaln_proj"]}},
                      "train": {"timestep_type": "shift", "cache_text_embeddings": True},
                      "sample": dict(_SAMPLE, width=2048, height=2048, guidance=1, steps=6),
                      # trained for 4 to 20 MP: the 2K buckets, and a 2K score render
                      "res": (1024, 1536, 2048), "min_export": 2048,
                      "score_size": (1536, 2048),
                      "engine": "crispz-minimax",
                      "note": "for crispz-minimax; 6-step distilled, the adapter keeps the LoRA "
                              "from undoing it; made for 2K and more (export at 2048); about "
                              "38 GB to download; nvfp4 text encoder (Blackwell)"},
}
# Training on the user's own checkpoint (2026-11-20, read in ai-toolkit of 2026-11-18):
# how each arch takes it. "name_or_path": the file replaces the model (the text
# encoder, VAE and configs still come from the official repo, given as
# extras_name_or_path); "dit_path": MiniMax-H3 reads its DiT from model_kwargs.dit_path.
# Klein and Krea 2 read the file raw (no ComfyUI import): bf16 / fp16 only.
# Ideogram 4 loads from its HF repo or a diffusers folder only.
CKPT_MODE = {"klein4b": "name_or_path", "klein9b": "name_or_path", "flux3": "name_or_path",
             "zimage_turbo": "name_or_path", "qwen_image": "name_or_path",
             "krea": "name_or_path", "krea2_turbo": "name_or_path", "sdxl": "name_or_path",
             "moss": "name_or_path", "moss_base": "name_or_path",
             "minimax_image": "dit_path"}
CKPT_RAW_ONLY = {"klein4b", "klein9b", "krea2_turbo"}
CKPT_HINT = {
    "klein4b": "a FLUX.2 Klein 4B .safetensors in the original BFL layout, bf16",
    "klein9b": "a FLUX.2 Klein 9B .safetensors in the original BFL layout, bf16",
    "flux3": "a FLUX.3 Klein DiT .safetensors (bf16, or ComfyUI int8 / fp8)",
    "zimage_turbo": "a Z-Image .safetensors (bf16, or ComfyUI fp8 / int8)",
    "qwen_image": "a Qwen-Image .safetensors",
    "krea": "a FLUX.1 .safetensors",
    "krea2_turbo": "a Krea 2 .safetensors, bf16",
    "sdxl": "an Illustrious or Pony .safetensors (empty = SDXL base)",
    "moss": "a MOSS-Image DiT .safetensors (bf16 or ComfyUI int8 ConvRot, CivitAI)",
    "moss_base": "a MOSS-Image DiT .safetensors (bf16 or ComfyUI int8 ConvRot, CivitAI)",
    "minimax_image": "a MiniMax-H3-Image DiT .safetensors (bf16 or ComfyUI int8)",
}


def _quantized_file(path):
    """The quantization a .safetensors carries (from its header only), else None."""
    import json, struct
    try:
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            if n > 200 * 1024 * 1024:
                return None
            head = json.loads(fh.read(n).decode("utf-8"))
    except (OSError, ValueError, struct.error):
        return None
    dtypes = {v.get("dtype") for k, v in head.items() if isinstance(v, dict)}
    if any(k.endswith(".comfy_quant") or k == "scaled_fp8" or k.endswith(".weight_scale")
           for k in head):
        return "ComfyUI quantized"
    for d in ("F8_E4M3", "F8_E5M2", "I8", "U8"):
        if d in dtypes:
            return d
    return None


# Model families for the "Train on" list (2026-12-10): a project can train several
# models on one dataset, picked family by family (Klein 4B and 9B, MOSS SFT and Base...).
FAMILIES = [
    ("klein", "FLUX.2 Klein", ("klein4b", "klein9b")),
    ("flux3", "FLUX.3", ("flux3",)),
    ("zimage", "Z-Image", ("zimage_turbo",)),
    ("qwen", "Qwen-Image", ("qwen_image",)),
    ("krea", "Krea", ("krea", "krea2_turbo")),
    ("moss", "MOSS-Image", ("moss", "moss_base")),
    ("minimax", "MiniMax", ("minimax_image",)),
    ("ideogram", "Ideogram", ("ideogram4",)),
    ("sdxl", "SDXL", ("sdxl",)),
]
FAMILY_OF = {k: (fid, flabel) for fid, flabel, ks in FAMILIES for k in ks}


def normalize_presets(names, fallback=None):
    """A clean, ordered list of known presets (duplicates and unknown names out);
    the fallback (the former single 'Train on') when nothing is left."""
    out = []
    for n in names or []:
        n = str(n or "").strip()
        if n in PRESETS and n not in out:
            out.append(n)
    if not out:
        out = [fallback if fallback in PRESETS else DEFAULT_PRESET]
    return out


DEFAULT_PRESET = "klein4b"
DEFAULT_STEPS = 1500
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")


def _is_root(d):
    return os.path.isfile(os.path.join(d, "run.py")) and os.path.isdir(os.path.join(d, "toolkit"))


def find_root(path):
    """The ai-toolkit folder (the one holding run.py and toolkit/) from a setting that
    may point at it, inside it, or above it. None when nothing matches."""
    p = os.path.normpath(os.path.expanduser(str(path or "").strip().strip('"')))
    if not path or not str(path).strip() or not os.path.isdir(p):
        return None
    # the folder itself, then its parents (D:/.../AI-Toolkit/output -> AI-Toolkit)
    d = p
    while True:
        if _is_root(d):
            return d
        up = os.path.dirname(d)
        if up == d:
            break
        d = up
    # below it: the Easy-Install layout nests AI-Toolkit two levels down
    for sub in ("AI-Toolkit", "ai-toolkit", os.path.join("AI-Toolkit-Easy-Install", "AI-Toolkit")):
        c = os.path.join(p, sub)
        if _is_root(c):
            return c
    return None


def python_for(root):
    """ai-toolkit's own interpreter: its .venv (the Easy-Install python_embeded has no
    torch, report of 2026-10-31), else 'python'."""
    for rel in (os.path.join(".venv", "Scripts", "python.exe"), os.path.join(".venv", "bin", "python"),
                os.path.join("venv", "Scripts", "python.exe"), os.path.join("venv", "bin", "python")):
        c = os.path.join(root, rel)
        if os.path.isfile(c):
            return c
    return "python"


def status(cfg):
    """What the UI shows: configured or not, the root found, the presets."""
    raw = (cfg or {}).get("ai_toolkit_dir") or ""
    root = find_root(raw) if raw else None
    out = {"configured": bool(str(raw).strip()), "setting": raw, "root": root,
           "families": [{"id": fid, "label": fl, "presets": list(ks)} for fid, fl, ks in FAMILIES],
           "presets": [{"name": k, "label": v["label"], "note": v["note"],
                        "family": FAMILY_OF.get(k, ("other", "Other"))[0],
                        "checkpoint": k in CKPT_MODE, "checkpoint_hint": CKPT_HINT.get(k, ""),
                        "tested": bool(v.get("tested")), "engine": v.get("engine"),
                        "score_engine": engine_for_preset(k, (cfg or {}).get("engines"))}
                       for k, v in PRESETS.items()],
           "default_preset": DEFAULT_PRESET, "default_steps": DEFAULT_STEPS}
    if raw and not root:
        out["error"] = (f"no ai-toolkit found from '{raw}': point the setting at the folder "
                        f"that holds run.py")
    if root:
        out["datasets_dir"] = datasets_dir(root, cfg)
        out["python"] = python_for(root)
    return out


# Engine names people give in Settings for each family app (the install folder's
# name, crispz-<x>, always matches too).
_ENGINE_ALIASES = {"crispz-studio": ("studio", "zimage", "z-image", "crispz-zimage"),
                   "crispz-qwen-edit": ("qwen-edit", "qwen", "qwen-image"),
                   "crispz-klein": ("klein",), "crispz-flux3": ("flux3",),
                   "crispz-krea": ("krea",), "crispz-krea2": ("krea2",),
                   "crispz-sdxl": ("sdxl",), "crispz-ideogram": ("ideogram",),
                   "crispz-moss": ("moss",), "crispz-minimax": ("minimax",)}


def engine_for_preset(preset, engines):
    """The engine of Settings that runs the preset's model (its crispz app), by
    install folder name first, then by engine name; None when none is configured."""
    app = (PRESETS.get(preset) or {}).get("engine") or ""
    if not app:
        return None
    names = {app, app[len("crispz-"):]} | set(_ENGINE_ALIASES.get(app, ()))
    engines = engines or {}
    for name, ec in engines.items():
        d = os.path.basename(os.path.normpath(str((ec or {}).get("dir") or ""))).lower()
        if d == app:
            return name
    for name in engines:
        if name.lower() in names:
            return name
    return None


def preset_of_job(root, job):
    """The preset a job's config was written with (its base model), else None."""
    try:
        with open(os.path.join(root, "config", job + ".yaml"), encoding="utf-8") as fh:
            m = re.search(r'^\s*name_or_path:\s*"?([^"\n]+)"?', fh.read(), re.M)
    except OSError:
        return None
    repo = m.group(1).strip() if m else ""
    hit = next((k for k, v in PRESETS.items() if v["name_or_path"] == repo), None)
    if hit:
        return hit
    # a job on the user's own checkpoint: found by its architecture (the first preset of
    # that arch; MOSS SFT and Base share theirs)
    arch = job_arch(root, job)
    return next((k for k, v in PRESETS.items() if k in CKPT_MODE and v["arch"] == arch), None)


def datasets_dir(root, cfg=None):
    d = str((cfg or {}).get("ai_toolkit_datasets_dir") or "").strip().strip('"')
    return os.path.normpath(os.path.expanduser(d)) if d else os.path.join(root, "datasets")


def _slug(s):
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", str(s or "").strip()).strip("_-")
    return s[:60] or "dataset"


def job_name(root, ds_dir, base):
    """<base>_v1, or the next free vN: a job never overwrites a dataset, a config or
    an output folder of an earlier one."""
    base = _slug(base)
    n = 1
    while True:
        name = f"{base}_v{n}"
        if not (os.path.exists(os.path.join(ds_dir, name))
                or os.path.exists(os.path.join(root, "config", name + ".yaml"))
                or os.path.exists(os.path.join(root, "output", name))):
            return name
        n += 1


def _q(v):
    """A YAML scalar: JSON strings are valid YAML double-quoted strings."""
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    return json.dumps(str(v), ensure_ascii=False)


def _path(p):
    # forward slashes: a Windows path with backslashes in a quoted YAML string broke
    # ai-toolkit's parser (report of 2026-10-31, "unknown escape character")
    return str(p).replace("\\", "/")


def _yaml_kv(key, value, indent):
    pad = " " * indent
    if isinstance(value, dict):
        return [f"{pad}{key}:"] + [l for k, v in value.items() for l in _yaml_kv(k, v, indent + 2)]
    if isinstance(value, (list, tuple)):
        # a flow list: JSON is valid YAML ([22], ["layers.22."])
        return [f"{pad}{key}: {json.dumps(list(value), ensure_ascii=False)}"]
    return [f"{pad}{key}: {_q(value)}"]


# What the dataset type changes in the job (2026-12-12). ai-toolkit's
# train.content_or_style biases the timesteps sampled: "style" towards the low-noise
# end, where the rendering lives (texture, palette, line), "content" towards the
# high-noise end, where shapes and layout live. A style also gets a larger rank: a
# rendering is spread over the whole image, a face or an object is not.
TYPE_TRAIN = {
    "character": {"content_or_style": "balanced", "rank": 16},
    "style": {"content_or_style": "style", "rank": 32},
    "object": {"content_or_style": "content", "rank": 16},
    "concept": {"content_or_style": "balanced", "rank": 16},
}


def build_config(job, dataset_path, preset, steps, trigger, sample_prompts, resolutions,
                 name_or_path=None, dataset_type="character"):
    """name_or_path = the user's checkpoint (None = the preset's model): it goes where
    the arch reads it (CKPT_MODE), the official repo staying the source of the rest.
    dataset_type sets content_or_style and the rank (TYPE_TRAIN)."""
    pr = PRESETS[preset]
    tt = TYPE_TRAIN.get(dataset_type) or TYPE_TRAIN["character"]
    ckpt = name_or_path if name_or_path and name_or_path != pr["name_or_path"] else None
    model_kw = {k: v for k, v in pr.get("model", {}).items()}
    if ckpt and CKPT_MODE.get(preset) == "dit_path":
        model_kw["model_kwargs"] = dict(model_kw.get("model_kwargs") or {}, dit_path=_path(ckpt))
    tr = dict({"noise_scheduler": "flowmatch", "timestep_type": "sigmoid"}, **pr.get("train", {}))
    sm = dict(_SAMPLE, **pr.get("sample", {}))
    lines = [
        "# Written by crispz-dataset-studio. Run from the ai-toolkit folder:",
        f"#   python run.py config/{job}.yaml",
        f"# Preset: {pr['label']}" + ("" if pr.get("tested") else " (not tested yet on the 5090)"),
        f"# Dataset type: {dataset_type or 'character'} (content_or_style "
        f"{tt['content_or_style']}, rank {tt['rank']})",
        "job: extension",
        "config:",
        f"  name: {_q(job)}",
        "  process:",
        "    - type: \"sd_trainer\"",
        "      training_folder: \"output\"",
        "      device: \"cuda:0\"",
        f"      trigger_word: {_q(trigger)}",
        "      network:",
        "        type: \"lora\"",
        f"        linear: {int(tt['rank'])}",
        f"        linear_alpha: {int(tt['rank'])}",
    ]
    for k, v in pr.get("network", {}).items():
        lines += _yaml_kv(k, v, 8)
    lines += [
        "      save:",
        "        dtype: \"float16\"",
        "        save_every: 250",
        "        max_step_saves_to_keep: 6",
        "      datasets:",
        f"        - folder_path: {_q(_path(dataset_path))}",
        "          caption_ext: \"txt\"",
        "          caption_dropout_rate: 0.05",
        "          shuffle_tokens: false",
        "          cache_latents_to_disk: true",
        f"          resolution: [{', '.join(str(r) for r in resolutions)}]",
        "      train:",
        "        batch_size: 1",
        f"        steps: {int(steps)}",
        "        gradient_accumulation_steps: 1",
        "        train_unet: true",
        "        train_text_encoder: false",
        "        gradient_checkpointing: true",
        f"        noise_scheduler: {_q(tr['noise_scheduler'])}",
    ]
    if tr.get("timestep_type"):
        lines.append(f"        timestep_type: {_q(tr['timestep_type'])}")
    if tt["content_or_style"] != "balanced" and "content_or_style" not in tr:
        lines.append(f"        content_or_style: {_q(tt['content_or_style'])}")
    for k, v in tr.items():
        if k not in ("noise_scheduler", "timestep_type"):
            lines += _yaml_kv(k, v, 8)
    lines += [
        "        optimizer: \"adamw8bit\"",
        "        lr: 1e-4",
        "        dtype: \"bf16\"",
        "      model:",
        f"        name_or_path: {_q(_path(ckpt if ckpt and CKPT_MODE.get(preset) == 'name_or_path' else pr['name_or_path']))}",
        f"        arch: {_q(pr['arch'])}",
    ]
    if ckpt and CKPT_MODE.get(preset) == "name_or_path" and preset != "sdxl":
        lines.append(f"        extras_name_or_path: {_q(pr['name_or_path'])}")
    for k, v in model_kw.items():
        lines += _yaml_kv(k, v, 8)
    lines += [
        "      sample:",
        f"        sampler: {_q(sm['sampler'])}",
        "        sample_every: 250",
        f"        width: {int(sm['width'])}",
        f"        height: {int(sm['height'])}",
        "        prompts:",
    ]
    lines += [f"          - {_q(s)}" for s in sample_prompts]
    lines += [
        "        neg: \"\"",
        "        seed: 42",
        "        walk_seed: true",
        f"        guidance_scale: {_q(sm['guidance'])}",
        f"        sample_steps: {int(sm['steps'])}",
        "meta:",
        f"  name: {_q(job)}",
        "  version: \"1.0\"",
        "",
    ]
    return "\n".join(lines)


def _sample_prompts(captions, trigger, n=4):
    caps = [c for c in captions if c]
    if len(caps) > n:
        step = len(caps) / float(n)
        caps = [caps[int(i * step)] for i in range(n)]
    if not caps:
        t = trigger or "the subject"
        caps = [f"{t}, close-up portrait, facing the camera, plain grey background",
                f"{t}, full body, walking in a city street"]
    return caps


def checkpoint_for(preset, checkpoint):
    """The checkpoint a preset trains on: None (the official model) or the user's file
    / HF repo, checked: a local file must exist, a preset that cannot take one refuses
    by name, Klein and Krea 2 refuse a quantized file (read raw by ai-toolkit)."""
    pr = PRESETS[preset]
    c = str(checkpoint or "").strip().strip('"')
    if not c:
        return None
    if preset not in CKPT_MODE:
        raise ValueError(f"{pr['label']}: ai-toolkit loads it from its Hugging Face repo or "
                         f"a diffusers folder only, not from a checkpoint file; empty the "
                         f"Checkpoint field")
    local = c.lower().endswith((".safetensors", ".ckpt")) or "\\" in c or c[1:3] == ":/" \
        or c.startswith(("/", "."))
    if local:
        if not os.path.isfile(os.path.expanduser(c)):
            raise FileNotFoundError(f"checkpoint not found: {c}")
        q = _quantized_file(os.path.expanduser(c)) if preset in CKPT_RAW_ONLY else None
        if q:
            raise ValueError(f"{pr['label']}: the checkpoint is {q}, and ai-toolkit reads "
                             f"this model's file as is (no ComfyUI import): give the bf16 "
                             f"version of it")
    return c


def create_job(project, lot_dir, cfg, preset=None, steps=None, base_name=None, checkpoint=None):
    """Copies the lot into ai-toolkit's datasets folder and writes the job config.
    Returns {job, root, dataset_dir, config_path, command, pairs, preset, warnings}."""
    root = find_root((cfg or {}).get("ai_toolkit_dir"))
    if not root:
        raise FileNotFoundError("ai-toolkit folder not set or not found (Settings, "
                                "AI-Toolkit folder: the one that holds run.py)")
    preset = preset or DEFAULT_PRESET
    if preset not in PRESETS:
        raise ValueError(f"unknown preset '{preset}' (known: {', '.join(PRESETS)})")
    steps = int(steps or DEFAULT_STEPS)
    if not 50 <= steps <= 100000:
        raise ValueError("steps must be between 50 and 100000")
    ckpt = checkpoint_for(preset, checkpoint)
    model_path = ckpt or PRESETS[preset]["name_or_path"]
    if not lot_dir or not os.path.isdir(lot_dir):
        raise FileNotFoundError(f"export folder not found: {lot_dir}")
    images = sorted(f for f in os.listdir(lot_dir) if f.lower().endswith(IMAGE_EXTS))
    if not images:
        raise ValueError("the export holds no image: render and export the dataset first")
    warnings = []
    ds_root = datasets_dir(root, cfg)
    os.makedirs(ds_root, exist_ok=True)
    os.makedirs(os.path.join(root, "config"), exist_ok=True)
    s = project.get("settings") or {}
    job = job_name(root, ds_root, base_name or f"{project['name']}_{preset}")
    dst = os.path.join(ds_root, job)
    os.makedirs(dst)
    captions, missing = [], 0
    for f in images:
        shutil.copy2(os.path.join(lot_dir, f), os.path.join(dst, f))
        txt = os.path.splitext(f)[0] + ".txt"
        if os.path.isfile(os.path.join(lot_dir, txt)):
            shutil.copy2(os.path.join(lot_dir, txt), os.path.join(dst, txt))
            with open(os.path.join(lot_dir, txt), encoding="utf-8") as fh:
                captions.append(fh.read().strip())
        else:
            missing += 1
    if missing:
        warnings.append(f"{missing} image(s) without a caption file: ai-toolkit trains "
                        f"them on the trigger word alone")
    # The captions already start with the trigger word (ds_captions.compose): telling
    # ai-toolkit again would double it. Only when some caption lacks it is it passed.
    trig = (s.get("trigger_word") or "").strip()
    if not trig:
        warnings.append("no trigger word in the project: the LoRA has no keyword to call it")
        trigger = None
    elif all(c.lower().startswith(trig.lower()) for c in captions) and not missing:
        trigger = None
    else:
        trigger = trig
    size = int(s.get("export_size") or 1024)
    buckets = PRESETS[preset].get("res") or (512, 768, 1024)
    res = [r for r in buckets if r <= size] or [min(buckets)]
    if PRESETS[preset].get("min_export") and size < PRESETS[preset]["min_export"]:
        warnings.append(f"{PRESETS[preset]['label']} is made for {PRESETS[preset]['min_export']} px "
                        f"and more: set Export long side to {PRESETS[preset]['min_export']} "
                        f"(now {size}), lower resolutions train more artifacts")
    text = build_config(job, dst, preset, steps, trigger, _sample_prompts(captions, trig), res,
                        name_or_path=model_path,
                        dataset_type=s.get("dataset_type") or "character")
    cfg_path = os.path.join(root, "config", job + ".yaml")
    with open(cfg_path, "w", encoding="utf-8") as fh:
        fh.write(text)
    py = python_for(root)
    if py.startswith(root + os.sep):
        py = os.path.relpath(py, root)
    if os.name == "nt":
        # cmd.exe: /d to change drive too; PYTHONUTF8 as in the report of 2026-10-31
        command = f'cd /d "{root}" && set PYTHONUTF8=1 && "{py}" run.py config/{job}.yaml'
    else:
        command = f'cd "{root}" && PYTHONUTF8=1 "{py}" run.py config/{job}.yaml'
    if ckpt:
        warnings.append(f"trained on the checkpoint {os.path.basename(ckpt)}: score it on the "
                        f"same checkpoint (the engine's Model menu) or the LoRA is judged on "
                        f"another model")
    if PRESETS[preset].get("checkpoint"):
        if not ckpt:
            warnings.append("no checkpoint given: trained on SDXL base; for Illustrious or "
                            "Pony give their .safetensors (a base LoRA holds badly on them)")
        if (s.get("caption_source") or "prompt") != "tags":
            warnings.append("the captions are sentences: Illustrious and Pony learnt on tags, "
                            "caption with 'Ollama tags' and Re-caption before the job")
    if not PRESETS[preset].get("tested"):
        warnings.append(f"{PRESETS[preset]['label']}: preset not tested yet on the 5090 "
                        f"(ai-toolkit's own defaults)")
    if PRESETS[preset]["name_or_path"].endswith("9B"):
        warnings.append("FLUX.2-klein-base-9B is gated: accept its licence on Hugging Face "
                        "with the account whose token is on this PC before training")
    _log(f"job '{job}': {len(images)} pair(s) copied to {dst}, config {cfg_path} "
         f"({PRESETS[preset]['label']}, {steps} steps)")
    for w in warnings:
        _log(f"job '{job}': {w}")
    return {"job": job, "root": root, "dataset_dir": dst, "config_path": cfg_path,
            "model": model_path,
            "command": command, "pairs": len(images), "preset": preset, "steps": steps,
            "warnings": warnings}


# ----------------------------------------------------------------------------
# Training: run.py config/<job>.yaml in ai-toolkit's own interpreter
# ----------------------------------------------------------------------------
# One training at a time (one GPU). The process is detached from Dataset Studio:
# closing the studio does NOT stop a 50-minute training; its pid, log and job are
# kept in logs/training.json so the next start picks the status up again. Stop kills
# the whole process tree (the dataloader workers too).
#
# Progress: ai-toolkit prints a tqdm bar per step, "<job>:  17%|..| 250/1500 [03:20<..,
# 1.25it/s, lr: 1.0e-04 loss: 6.500e-01]"; the last bar whose total equals the job's
# steps is the training (the latent cache bars count images, not steps).
import time
import threading
import subprocess

import ds_engines

APP_DIR = os.path.dirname(os.path.abspath(__file__))
STATE_PATH = os.path.join(APP_DIR, "logs", "training.json")
_BAR = re.compile(r"(\d+)/(\d+)\s*\[([0-9:]+)?(?:<([0-9:?]+))?")
_LOSS = re.compile(r"loss:\s*([0-9.eE+-]+)")


def _hf_token():
    """HF_TOKEN for the gated 9B base: the environment, else the token file the
    huggingface CLI writes. ai-toolkit reads HF_TOKEN, and an empty value in its own
    settings was enough to lose the gated repo (report of 2026-10-31)."""
    t = (os.environ.get("HF_TOKEN") or "").strip()
    if t:
        return t
    home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    try:
        with open(os.path.join(home, "token"), encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError:
        return ""


def _steps_of(config_path):
    try:
        with open(config_path, encoding="utf-8") as fh:
            m = re.search(r"^\s*steps:\s*(\d+)", fh.read(), re.M)
        return int(m.group(1)) if m else None
    except OSError:
        return None


def parse_progress(text, total_steps=None):
    """{step, total, elapsed, eta, loss} from the tail of the log, or {}."""
    out = {}
    for chunk in re.split(r"[\r\n]+", text or ""):
        for m in _BAR.finditer(chunk):
            step, total = int(m.group(1)), int(m.group(2))
            if total_steps and total != total_steps:
                continue
            if not total_steps and total < 50:
                continue
            out = {"step": step, "total": total, "elapsed": m.group(3) or "",
                   "eta": m.group(4) or ""}
            lm = _LOSS.search(chunk)
            if lm:
                out["loss"] = lm.group(1)
    return out


def _tail(path, n=16000):
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - n))
            return fh.read().decode("utf-8", "replace")
    except OSError:
        return ""


def _last_lines(text, k=12):
    lines = [l.rstrip() for l in re.split(r"[\r\n]+", text) if l.strip()]
    return lines[-k:]


def _kill_tree(pid):
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(int(pid)), "/T", "/F"],
                       capture_output=True, timeout=30)
    else:
        import signal
        try:
            os.killpg(os.getpgid(int(pid)), signal.SIGTERM)
        except (OSError, ProcessLookupError):
            ds_engines._kill_pid(pid)


class Trainer:
    def __init__(self, state_path=None):
        self.state_path = state_path or STATE_PATH
        self.proc = None
        self.lock = threading.Lock()
        self.state = self._load()

    def _load(self):
        try:
            with open(self.state_path, encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return {}

    def _save(self):
        os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
        tmp = self.state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.state, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, self.state_path)

    def running(self):
        s = self.state
        if not s.get("pid") or s.get("finished"):
            return False
        if self.proc is not None:
            alive = self.proc.poll() is None
        else:
            alive = ds_engines._pid_alive(s["pid"])     # started by an earlier session
        if not alive:
            self._finish()
        return alive

    def _finish(self):
        s = self.state
        if s.get("finished"):
            return
        rc = self.proc.poll() if self.proc is not None else None
        s["finished"] = time.time()
        s["returncode"] = rc
        lora = os.path.join(s["root"], "output", s["job"], s["job"] + ".safetensors")
        s["lora"] = lora if os.path.isfile(lora) else ""
        if s.get("stopped"):
            s["result"] = "stopped"
        elif s["lora"] and rc in (0, None):
            s["result"] = "done"
        else:
            s["result"] = "failed"
        self._save()
        _log(f"training '{s['job']}': {s['result']}"
             + (f", LoRA {s['lora']}" if s["lora"] else "")
             + (f", exit code {rc}" if rc not in (0, None) else "")
             + f" (log {s['log']})")

    def start(self, root, job, project=None):
        with self.lock:
            if self.running():
                raise RuntimeError(f"training '{self.state['job']}' is already running")
            cfg_path = os.path.join(root, "config", job + ".yaml")
            if not os.path.isfile(cfg_path):
                raise FileNotFoundError(f"no config for job '{job}': {cfg_path}")
            os.makedirs(os.path.join(root, "output"), exist_ok=True)
            log_path = os.path.join(root, "output", job + ".dataset-studio.log")
            py = python_for(root)
            env = dict(os.environ)
            env["PYTHONUTF8"] = "1"
            env["PYTHONUNBUFFERED"] = "1"
            tok = _hf_token()
            if tok:
                env["HF_TOKEN"] = tok
            argv = [py, "run.py", f"config/{job}.yaml"]
            logf = open(log_path, "ab")
            logf.write(f"\n=== launched by crispz-dataset-studio {time.strftime('%Y-%m-%d %H:%M:%S')}"
                       f" :: {' '.join(argv)}\n".encode())
            logf.flush()
            kw = {}
            if os.name == "nt":
                kw["creationflags"] = (getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                                       | getattr(subprocess, "CREATE_NO_WINDOW", 0))
            else:
                kw["start_new_session"] = True
            try:
                self.proc = subprocess.Popen(argv, cwd=root, env=env, stdout=logf,
                                             stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL, **kw)
            except OSError as e:
                raise RuntimeError(f"cannot start ai-toolkit with {py}: {e}")
            finally:
                logf.close()
            self.state = {"job": job, "root": root, "project": project, "pid": self.proc.pid,
                          "log": log_path, "config": cfg_path, "steps": _steps_of(cfg_path),
                          "started": time.time(), "finished": None, "result": "running",
                          "hf_token": bool(tok)}
            self._save()
            _log(f"training '{job}' started (pid {self.proc.pid}, {py}), log {log_path}"
                 + ("" if tok else "; no Hugging Face token found: a gated base will fail"))
            return self.status()

    def stop(self):
        with self.lock:
            if not self.running():
                return False
            self.state["stopped"] = True
            _log(f"training '{self.state['job']}': stop requested (pid {self.state['pid']})")
            _kill_tree(self.state["pid"])
            if self.proc is not None:
                try:
                    self.proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
            self._finish()
            return True

    def status(self):
        s = dict(self.state)
        if not s.get("job"):
            return {"active": False}
        run = self.running()
        s = dict(self.state)
        text = _tail(s.get("log") or "")
        s.update(running=run, active=True, progress=parse_progress(text, s.get("steps")),
                 tail=_last_lines(text))
        s["minutes"] = round(((s.get("finished") or time.time()) - s["started"]) / 60.0, 1)
        return s


TRAINER = None


def trainer():
    global TRAINER
    if TRAINER is None:
        TRAINER = Trainer()
    return TRAINER


# ----------------------------------------------------------------------------
# The trained LoRA -> a family engine's LoRA folder
# ----------------------------------------------------------------------------
def engine_loras_dir(engine_dir, override=None):
    """The folder a crispz family app scans for LoRAs, with the app's own rule
    (crispz-klein cz_pipeline.LORAS_DIR): preferences.json 'loras_dir' (set from its
    UI), then config.txt / config-sample.txt 'loras_dir', then <app>/loras. The
    engine's 'loras_dir' in Dataset Studio's config wins over all of them."""
    if override and str(override).strip():
        return os.path.normpath(os.path.expanduser(str(override).strip()))
    if not engine_dir or not os.path.isdir(engine_dir):
        return None
    for f in ("preferences.json", "config.txt", "config-sample.txt"):
        try:
            with open(os.path.join(engine_dir, f), encoding="utf-8") as fh:
                d = (json.load(fh) or {}).get("loras_dir")
        except (OSError, ValueError, AttributeError):
            continue
        if d and str(d).strip():
            d = os.path.expanduser(str(d).strip())
            return os.path.normpath(d if os.path.isabs(d) else os.path.join(engine_dir, d))
    return os.path.join(engine_dir, "loras")


def job_loras(root, job):
    """The LoRA files of a job, final first, then the step saves newest first:
    [{file, path, step, size_mb}]."""
    d = os.path.join(root, "output", job)
    out = []
    if os.path.isdir(d):
        for f in os.listdir(d):
            if not f.endswith(".safetensors"):
                continue
            m = re.search(r"_(\d{6,})\.safetensors$", f)
            p = os.path.join(d, f)
            out.append({"file": f, "path": p, "step": int(m.group(1)) if m else None,
                        "final": f == job + ".safetensors",
                        "size_mb": round(os.path.getsize(p) / 1048576.0, 1)})
    out.sort(key=lambda x: (not x["final"], -(x["step"] or 0)))
    return out


def job_arch(root, job):
    try:
        with open(os.path.join(root, "config", job + ".yaml"), encoding="utf-8") as fh:
            m = re.search(r'^\s*arch:\s*"?([A-Za-z0-9_]+)', fh.read(), re.M)
        return m.group(1) if m else ""
    except OSError:
        return ""


def _same_file(a, b):
    if os.path.getsize(a) != os.path.getsize(b):
        return False
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while True:
            x, y = fa.read(1 << 20), fb.read(1 << 20)
            if x != y:
                return False
            if not x:
                return True


def _st_header(path):
    """(header length, header dict) of a safetensors file, or None when it is not one."""
    import struct
    try:
        with open(path, "rb") as fh:
            raw = fh.read(8)
            if len(raw) < 8:
                return None
            n = struct.unpack("<Q", raw)[0]
            if not 2 <= n <= 100 * 1024 * 1024:
                return None
            h = json.loads(fh.read(n).decode("utf-8"))
        return (n, h) if isinstance(h, dict) else None
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def _same_tensors(a, b):
    """The tensor data of two safetensors files is identical (headers may differ)."""
    ha, hb = _st_header(a), _st_header(b)
    if not ha or not hb:
        return _same_file(a, b)
    if os.path.getsize(a) - ha[0] != os.path.getsize(b) - hb[0]:
        return False
    with open(a, "rb") as fa, open(b, "rb") as fb:
        fa.seek(8 + ha[0])
        fb.seek(8 + hb[0])
        while True:
            x, y = fa.read(1 << 20), fb.read(1 << 20)
            if x != y:
                return False
            if not x:
                return True


def _write_with_meta(src, dst, meta):
    """src -> dst with `meta` merged into the header's __metadata__ (strings only).
    The tensor offsets are relative to the data block, so a longer header moves
    nothing; it is padded with spaces to 8 bytes, as the format recommends."""
    import struct
    n, h = _st_header(src)
    md = dict(h.get("__metadata__") or {})
    md.update({k: str(v) for k, v in meta.items() if v not in (None, "")})
    h["__metadata__"] = md
    hb = json.dumps(h, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    hb += b" " * (-len(hb) % 8)
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        fi.seek(8 + n)
        fo.write(struct.pack("<Q", len(hb)))
        fo.write(hb)
        shutil.copyfileobj(fi, fo, 1 << 20)


def read_lora_meta(path):
    h = _st_header(path)
    return dict((h[1].get("__metadata__") or {})) if h else {}


def copy_lora(src, dst_dir, meta=None):
    """Copies src into dst_dir under its own name. The same LoRA already there is
    left as is; another file under that name is never overwritten (_2, _3).
    meta = extra header metadata for the COPY (ai-toolkit's file is untouched):
    'trigger_words' is what crispz-klein shows as the LoRA's keywords
    (cz_pipeline.lora_keywords); ai-toolkit writes none when the captions carry the
    trigger word themselves. A file that is not a safetensors is copied as is.
    Returns {path, file, copied: bool, meta: bool}."""
    if not src or not os.path.isfile(src):
        raise FileNotFoundError(f"LoRA not found: {src}")
    os.makedirs(dst_dir, exist_ok=True)
    meta = {k: v for k, v in (meta or {}).items() if v not in (None, "")}
    with_meta = bool(meta) and _st_header(src) is not None
    if meta and not with_meta:
        _log(f"LoRA {os.path.basename(src)} is not a safetensors file: copied without "
             f"the trigger metadata")
    stem, ext = os.path.splitext(os.path.basename(src))
    dst, i = os.path.join(dst_dir, stem + ext), 2
    while os.path.exists(dst):
        if (_same_tensors(src, dst) if with_meta else _same_file(src, dst)):
            have = read_lora_meta(dst) if with_meta else {}
            if with_meta and any(have.get(k) != str(v) for k, v in meta.items()):
                _write_with_meta(dst, dst + ".tmp", meta)
                os.replace(dst + ".tmp", dst)
                _log(f"LoRA {os.path.basename(dst)} already in {dst_dir}: metadata updated "
                     f"({', '.join(meta)})")
            else:
                _log(f"LoRA {os.path.basename(dst)} already in {dst_dir} (same file)")
            return {"path": dst, "file": os.path.basename(dst), "copied": False,
                    "meta": with_meta}
        dst = os.path.join(dst_dir, f"{stem}_{i}{ext}")
        i += 1
    if with_meta:
        _write_with_meta(src, dst + ".tmp", meta)
    else:
        shutil.copy2(src, dst + ".tmp")
    os.replace(dst + ".tmp", dst)
    _log(f"LoRA copied: {src} -> {dst}"
         + (f" (metadata: {', '.join(f'{k}={v}' for k, v in meta.items())})" if with_meta else ""))
    return {"path": dst, "file": os.path.basename(dst), "copied": True, "meta": with_meta}


def lora_meta_for(project, job):
    """The metadata the copy carries: the trigger word and where the LoRA comes from."""
    trig = ((project or {}).get("settings") or {}).get("trigger_word") or ""
    return {"trigger_words": trig.strip(),
            "crispz_dataset_studio": json.dumps({"project": (project or {}).get("name"),
                                                 "job": job})}


# ----------------------------------------------------------------------------
# Gated base repos: checked BEFORE anything is rendered or trained
# ----------------------------------------------------------------------------
# FLUX.2-klein-base-9B is gated. Without the licence accepted by the account whose
# token is on this PC, ai-toolkit fails with a 403 only when it downloads the model:
# after the dataset, the export and the job (an autopilot night lost). The repo's
# metadata reads fine even without access, so only HfApi().auth_check is reliable
# (report of 2026-10-31). It runs in ai-toolkit's own interpreter: huggingface_hub
# is there, with the same token the training will use.
_AUTH_PROBE = r"""
import json, sys
try:
    from huggingface_hub import HfApi
    HfApi().auth_check(sys.argv[1])
    print(json.dumps({"ok": True}))
except Exception as e:
    print(json.dumps({"ok": False, "kind": type(e).__name__, "error": str(e)[:400]}))
"""
_AUTH_CACHE = {}
_BLOCKING = ("GatedRepoError", "RepositoryNotFoundError", "HfHubHTTPError", "HTTPError")


def gated_repo_of(preset=None, config_path=None):
    """The gated base repo a preset or a job config trains on, else None."""
    if preset in PRESETS:
        return PRESETS[preset]["name_or_path"] if PRESETS[preset].get("gated") else None
    try:
        with open(config_path, encoding="utf-8") as fh:
            m = re.search(r'^\s*name_or_path:\s*"?([^"\n]+)"?', fh.read(), re.M)
    except (OSError, TypeError):
        return None
    repo = m.group(1).strip() if m else ""
    return repo if any(p.get("gated") and p["name_or_path"] == repo for p in PRESETS.values()) else None


def _auth_probe(py, repo, env, timeout=90):
    try:
        out = subprocess.run([py, "-c", _AUTH_PROBE, repo], env=env, capture_output=True,
                             text=True, timeout=timeout).stdout.strip().splitlines()
        return json.loads(out[-1]) if out else {"ok": False, "kind": "NoAnswer", "error": "no output"}
    except subprocess.TimeoutExpired:
        return {"ok": False, "kind": "Timeout", "error": f"no answer in {timeout} s"}
    except (OSError, ValueError) as e:
        return {"ok": False, "kind": type(e).__name__, "error": str(e)}


def check_hf_access(root, repo, max_age=600):
    """{ok: True} when the token on this PC may download `repo`; {ok: False, error}
    when Hugging Face refuses (blocking); {ok: None, warning} when the check itself
    could not run (offline, no huggingface_hub): not blocking, said in the log."""
    hit = _AUTH_CACHE.get(repo)
    if hit and time.time() - hit < max_age:
        return {"ok": True, "cached": True}
    env = dict(os.environ)
    tok = _hf_token()
    if tok:
        env["HF_TOKEN"] = tok
    r = _auth_probe(python_for(root), repo, env)
    if r.get("ok"):
        _AUTH_CACHE[repo] = time.time()
        _log(f"Hugging Face access to {repo}: granted")
        return {"ok": True}
    kind = r.get("kind") or ""
    if kind in _BLOCKING or "401" in (r.get("error") or "") or "403" in (r.get("error") or ""):
        msg = (f"no access to the gated repo {repo}"
               + ("" if tok else " (no Hugging Face token found on this PC)")
               + f": accept its licence on https://huggingface.co/{repo} with the account "
                 f"whose token is on this PC, then try again")
        _log(msg)
        return {"ok": False, "error": msg}
    w = f"could not check the access to {repo} ({kind}: {r.get('error')}): going on"
    _log(w)
    return {"ok": None, "warning": w}
