# -*- coding: utf-8 -*-
"""
JAABE R1 – conditioning-overlap control experiment (Reviewer 2, comment 4).
Runs LOCALLY against the Stable Diffusion WebUI (秋叶 sd-webui-aki) API.

Before running:
  1. Put the models in the WebUI folders:
       models/Stable-diffusion/  urbanStreetview_v10 (*.safetensors)
       models/Lora/              street_sd15 (*.safetensors)  (the LoRA trained on the 400 calibration images)
       models/ControlNet/        control_v11p_sd15_seg_fp16 (*.safetensors / *.pth)
  2. Start the WebUI with the API enabled (秋叶启动器: 高级选项 → 启用 API；或命令行参数 --api).
  3. In a terminal:  python run_control.py inspect        (reads model-file headers: SD1.5 vs SD2.x; no WebUI needed)
                     python run_control.py check          (verifies models are visible)
                     python run_control.py calibrate      (40 images, ~20 min)
                     python run_control.py control        (1,754 images, overnight; resumable)
                     python run_control.py segment        (OneFormer ADE20K segmentation of all sets; resumable)
                     python run_control.py metrics        (writes control_metrics.csv)
     or simply:      python run_control.py all
Every step is resumable: existing output files are skipped.
"""
import base64, csv, io, json, os, sys, time, random
from pathlib import Path
import requests
from PIL import Image

API = os.environ.get("SD_API", "http://127.0.0.1:7860")
ROOT = Path(os.environ.get("JAABE_ROOT", "private_data"))  # folder holding the original images and archived outputs
SRC_IMG = ROOT / r"论文深化\任务包3-LoRA\测试原始图像"          # 1,754 original images
SRC_SEG = ROOT / r"论文深化\任务包3-LoRA\测试图像语义分割"      # their original ADE20K seg maps (ControlNet input)
MAIN_OUT = ROOT / r"论文深化\任务包3-LoRA\outputs"             # published one-step outputs (main condition)
WORK = ROOT / r"06_R1_REVISION\control_run"
SEED = 20261126

MAIN_PROMPT = ("healthy street, low-rise commercial street with shopfronts on both sides, mature leafy trees lining the sidewalks, "
               "well-maintained pedestrian zone with bike parking and benches, evenly spaced streetlights and overhead signage, "
               "small storefront signs with vibrant colors, sunny sky with soft ambient lighting")
MAIN_NEG = ("bare branches, dim storefronts, cluttered utility poles, chaotic shadow patches, broken pavements, messy signage, "
            "unstructured street layout")
NEUTRAL_PROMPT = "a street-level photograph of a street"
NEUTRAL_NEG = ""
BASE = dict(steps=20, cfg_scale=8.5, denoising_strength=0.75, width=1024, height=768, sampler_name="DPM++ 2M Karras",
            image_cfg_scale=1.5, resize_mode=1, batch_size=1, n_iter=1)


def b64_file(p, size=None):
    im = Image.open(p).convert("RGB")
    if size: im = im.resize(size)
    buf = io.BytesIO(); im.save(buf, format="PNG"); return base64.b64encode(buf.getvalue()).decode()


def get(path):
    r = requests.get(API + path, timeout=60); r.raise_for_status(); return r.json()


def find(items, key, needle):
    for it in items:
        if needle.lower() in json.dumps(it, ensure_ascii=False).lower(): return it[key] if key in it else it
    return None


SEG_MODULE = None


def models(report=False):
    """Selects the exact models from what the running WebUI reports (no fuzzy guessing)."""
    global SEG_MODULE
    cks = get("/sdapi/v1/sd-models"); loras = get("/sdapi/v1/loras")
    cn_list = get("/controlnet/model_list").get("model_list", [])
    try:
        mods = get("/controlnet/module_list?alias_names=true").get("module_list", [])
    except Exception:
        mods = []
    try:
        mods_internal = get("/controlnet/module_list?alias_names=false").get("module_list", [])
    except Exception:
        mods_internal = []
    ck = next((c for c in cks if "urbanstreetview" in (c.get("title", "") + c.get("model_name", "")).lower()), None)
    want = os.environ.get("LORA_NAME", "street_sd15").lower()
    lname = lambda l: (l.get("name", "") + "|" + l.get("alias", "")).lower()
    lora = (next((l for l in loras if want in (l.get("name", "").lower(), l.get("alias", "").lower())), None)
            or next((l for l in loras if want in lname(l)), None))
    cn = next((m for m in cn_list if "seg" in m.lower() and "v11p_sd15" in m.lower()), None)
    allmods = list(dict.fromkeys(mods + mods_internal))
    seg = next((m for m in ["seg_ofade20k", "oneformer_ade20k"] if m in allmods), None) or \
          next((m for m in allmods if "ofade20k" in m.lower() or ("oneformer" in m.lower() and "ade20k" in m.lower())), None)
    SEG_MODULE = seg
    if report:
        rep = dict(checkpoints=[{k: c.get(k) for k in ("title", "filename", "hash", "sha256")} for c in cks],
                   loras=[{"name": l.get("name"), "alias": l.get("alias"), "path": l.get("path")} for l in loras],
                   controlnet_models=cn_list, seg_like_modules=[m for m in allmods if "seg" in m.lower() or "ade" in m.lower()],
                   selected=dict(checkpoint=ck and ck.get("title"), checkpoint_file=ck and ck.get("filename"),
                                 lora=lora and lora.get("name"), lora_file=lora and lora.get("path"), controlnet=cn, seg_module=seg))
        json.dump(rep, open(WORK / "check_report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return (ck and ck.get("title")), (lora and lora.get("name")), cn, seg, ck, lora


def check():
    ck, lora, cn, seg, _, _ = models(report=True)
    print("checkpoint      :", ck); print("LoRA            :", lora, "(需要 street_sd15)")
    print("ControlNet seg  :", cn); print("seg preprocessor:", seg)
    print("详细清单已写入", WORK / "check_report.json")
    ok = all([ck, lora, cn, seg])
    print("\nREADY" if ok else "\nMISSING ITEMS – 见上方；check_report.json 中列出了 WebUI 识别到的全部模型"); return ok


def img2img(init_b64, prompt, neg, ck, cn_model, ctrl_b64, use_cn, seed):
    p = dict(BASE, init_images=[init_b64], prompt=prompt, negative_prompt=neg, seed=seed,
             override_settings={"sd_model_checkpoint": ck}, override_settings_restore_afterwards=False)
    if use_cn:
        p["alwayson_scripts"] = {"controlnet": {"args": [dict(enabled=True, image=ctrl_b64, module="none", model=cn_model, weight=1.0,
                                                              resize_mode="Crop and Resize", guidance_start=0.0, guidance_end=1.0,
                                                              control_mode="Balanced", pixel_perfect=False)]}}
    r = requests.post(API + "/sdapi/v1/img2img", json=p, timeout=600); r.raise_for_status()
    js = r.json(); info = json.loads(js.get("info", "{}")) if isinstance(js.get("info"), str) else {}
    return Image.open(io.BytesIO(base64.b64decode(js["images"][0]))), info


def run_condition(name, ids, prompt, neg, use_cn, lora_tag):
    ck, lora, cn, _, _, _ = models()
    out = WORK / name; out.mkdir(parents=True, exist_ok=True)
    log = WORK / f"{name}_log.csv"; new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new: w.writerow(["image", "seed", "checkpoint", "lora", "controlnet", "prompt", "negative", "seconds", "returned_seed"])
        for i, b in enumerate(ids):
            dst = out / f"{b}.png"
            if dst.exists(): continue
            t = time.time()
            ptxt = prompt + (f" <lora:{lora}:1>" if lora_tag else "")
            im, info = img2img(b64_file(SRC_IMG / f"{b}.jpg", (1024, 768)), ptxt, neg, ck, cn,
                               b64_file(SRC_SEG / f"seg_{b}.jpg", (1024, 768)), use_cn, SEED)
            im.save(dst)
            w.writerow([b, SEED, ck, lora if lora_tag else "", cn if use_cn else "off", ptxt, neg, round(time.time() - t, 1), info.get("seed", "")]); f.flush()
            el = time.time() - t; done_n = i + 1
            print(f"[{name}] {done_n}/{len(ids)} {b}  {el:.1f}s  (约剩 {el * (len(ids) - done_n) / 3600:.1f} h)")


def all_ids():
    return sorted(p.stem for p in SRC_IMG.glob("*.jpg"))


def calib_ids():
    ids = [l.strip() for l in open(Path(__file__).with_name("calibration_ids.txt"), encoding="utf-8") if l.strip()]
    return ids


def calibrate():
    ids = calib_ids()
    run_condition("CAL_main_CN_on", ids, MAIN_PROMPT, MAIN_NEG, True, True)
    run_condition("CAL_main_CN_off", ids, MAIN_PROMPT, MAIN_NEG, False, True)
    run_condition("CAL_main_CN_off_noLoRA", ids, MAIN_PROMPT, MAIN_NEG, False, False)


SD_DIR = Path(os.environ.get("SD_DIR", "stable-diffusion-webui"))


def st_header(p):
    """Reads only the JSON header of a .safetensors file (tensor names and shapes; no weights)."""
    with open(p, "rb") as f:
        n = int.from_bytes(f.read(8), "little"); h = json.loads(f.read(n))
    return h


def _inspect_file(p):
    e = {"path": str(p), "size_bytes": p.stat().st_size}
    if p.suffix == ".safetensors":
        h = st_header(p); meta = h.get("__metadata__", {}) or {}
        keys = [k for k in h if k != "__metadata__"]
        ctx = [h[k]["shape"] for k in keys if k.endswith("attn2.to_k.weight") and "diffusion_model" in k][:1]
        lora_k = [h[k]["shape"] for k in keys if ("attn2_to_k.lora_down" in k or "attn2.to_k.lora_down" in k)][:1]
        e.update(n_tensors=len(keys), openclip_text_encoder_SD2=any(k.startswith("cond_stage_model.model.") for k in keys),
                 clip_text_encoder_SD1=any(k.startswith("cond_stage_model.transformer.") for k in keys),
                 unet_cross_attn_context_dim=(ctx[0][1] if ctx else None), lora_attn2_to_k_down_shape=(lora_k[0] if lora_k else None),
                 metadata={k: meta[k] for k in meta if k.startswith("ss_") and k not in ("ss_tag_frequency", "ss_dataset_dirs", "ss_bucket_info", "ss_datasets")})
    return e


def inspect():
    """Identifies the architecture of the checkpoint, LoRA and ControlNet files (SD1.x vs SD2.x) from their headers."""
    rep = {}
    try:
        _, _, _, _, ck, lora = models()
        cks = get("/sdapi/v1/sd-models")
        files = [Path(ck["filename"])] if ck else []
        files += [Path(c["filename"]) for c in cks if "awportrait" in c.get("filename", "").lower()]
        if lora: files.append(Path(lora["path"]))
        sd_dir = Path(ck["filename"]).parents[2] if ck else SD_DIR
    except Exception as ex:
        print("API not reachable for inspect:", ex); files = []; sd_dir = SD_DIR
    for d in [sd_dir / "models" / "ControlNet", sd_dir / "extensions" / "sd-webui-controlnet" / "models"]:
        if d.exists(): files += [p for p in d.glob("*") if "seg" in p.name.lower()]
    for p in files:
        try: rep[p.name] = _inspect_file(p)
        except Exception as ex: rep[p.name] = {"error": str(ex)}
    out = WORK / "model_inspection.json"; json.dump(rep, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(rep, indent=1, ensure_ascii=False)[:3000]); print("written", out)


def control():
    use_cn = (WORK / "USE_CN.txt").read_text().strip() == "1" if (WORK / "USE_CN.txt").exists() else True
    print("ControlNet in control run:", use_cn)
    run_condition("CTRL_neutral_noLoRA", all_ids(), NEUTRAL_PROMPT, NEUTRAL_NEG, use_cn, False)


def control_lora():   # optional second control: neutral prompt WITH LoRA (separates prompt vs LoRA)
    use_cn = (WORK / "USE_CN.txt").read_text().strip() == "1" if (WORK / "USE_CN.txt").exists() else True
    run_condition("CTRL_neutral_LoRA", all_ids(), NEUTRAL_PROMPT, NEUTRAL_NEG, use_cn, True)


def detect(img_path):
    if SEG_MODULE is None: models()
    js = dict(controlnet_module=SEG_MODULE, controlnet_input_images=[b64_file(img_path, (1024, 768))], controlnet_processor_res=512)
    r = requests.post(API + "/controlnet/detect", json=js, timeout=300); r.raise_for_status()
    return Image.open(io.BytesIO(base64.b64decode(r.json()["images"][0])))


def segment():
    sets = {"SEG_original": (SRC_IMG, "*.jpg"), "SEG_main": (MAIN_OUT, "*.jpg")}
    for d in WORK.iterdir():
        if d.is_dir() and (d.name.startswith("CTRL_") or d.name.startswith("CAL_")): sets["SEG_" + d.name] = (d, "*.png")
    for name, (src, pat) in sets.items():
        out = WORK / name; out.mkdir(exist_ok=True)
        files = sorted(src.glob(pat))
        for i, p in enumerate(files):
            dst = out / f"{p.stem}.png"
            if dst.exists(): continue
            detect(p).save(dst); print(f"[{name}] {i + 1}/{len(files)} {p.stem}")


def metrics():
    sys.path.insert(0, str(Path(__file__).parent))
    from seg_metrics import load_bgr, class_masks, shares, indicators, sfi, colour_richness
    rows = []
    orig = WORK / "SEG_original"
    gen_dirs = {"main": MAIN_OUT}
    for d in WORK.iterdir():
        if d.is_dir() and (d.name.startswith("CTRL_") or d.name.startswith("CAL_")): gen_dirs[d.name] = d
    for cond, gdir in gen_dirs.items():
        sdir = WORK / ("SEG_main" if cond == "main" else "SEG_" + cond)
        if not sdir.exists(): continue
        for sp in sorted(sdir.glob("*.png")):
            b = sp.stem; op = orig / f"{b}.png"
            if not op.exists(): continue
            mo = class_masks(load_bgr(op)); mg = class_masks(load_bgr(sp, size=(mo["sky"].shape[1], mo["sky"].shape[0])))
            io_, ig = indicators(shares(mo)), indicators(shares(mg))
            gimg = next(iter(gdir.glob(b + ".*")), None)
            row = dict(condition=cond, image=b, CR_before=colour_richness(SRC_IMG / f"{b}.jpg"),
                       CR_after=colour_richness(gimg) if gimg else "")
            row.update({k + "_before": v for k, v in io_.items()}); row.update({k + "_after": v for k, v in ig.items()})
            row.update(sfi(mo, mg)); rows.append(row)
        print("metrics", cond, "done")
    with open(WORK / "control_metrics.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("written", WORK / "control_metrics.csv", len(rows), "rows")


def segtest():
    """Quick test of the segmentation endpoint and metric code on 2 images (does not interrupt a running job)."""
    ids = ["1000_0", "1000_180"]; out = WORK / "SEGTEST"; out.mkdir(exist_ok=True)
    for b in ids:
        detect(SRC_IMG / f"{b}.jpg").save(out / f"orig_{b}.png")
        g = WORK / "CTRL_neutral_noLoRA" / f"{b}.png"
        if g.exists(): detect(g).save(out / f"ctrl_{b}.png")
    sys.path.insert(0, str(Path(__file__).parent))
    from seg_metrics import load_bgr, class_masks, shares, indicators, sfi
    lines = []
    for b in ids:
        mo = class_masks(load_bgr(out / f"orig_{b}.png"))
        lines.append(f"{b} orig shares: " + json.dumps({k: v for k, v in shares(mo).items() if v > 0}))
        if (out / f"ctrl_{b}.png").exists():
            mg = class_masks(load_bgr(out / f"ctrl_{b}.png", size=(mo["sky"].shape[1], mo["sky"].shape[0])))
            lines.append(f"{b} SFI vs control: " + json.dumps(sfi(mo, mg)))
    (WORK / "SEGTEST_OK.txt").write_text("\n".join(lines), encoding="utf-8"); print("\n".join(lines)); print("SEGTEST OK")


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    step = sys.argv[1] if len(sys.argv) > 1 else "check"
    if step == "check": check()
    elif step == "inspect": inspect()
    elif step == "segtest": segtest()
    elif step == "calibrate": calibrate()
    elif step == "control": control()
    elif step == "control_lora": control_lora()
    elif step == "segment": segment()
    elif step == "metrics": metrics()
    elif step == "all":
        ok = check(); inspect()
        if ok:
            t0 = time.time(); calibrate(); control(); segment(); metrics()
            (WORK / "DONE.txt").write_text(f"finished in {(time.time() - t0) / 3600:.1f} h\n", encoding="utf-8")
