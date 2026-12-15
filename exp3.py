# =============================================================================
# exp3.py - experiments for the IJIES revision (paper 20267930)
#
# What is new compared with the submitted study
#   * one software stack and ONE warm-up / learning-rate schedule for every arm
#     (Ultralytics defaults: warm-up 3 epochs, final LR fraction 0.01, mixing shutdown in the last 10 epochs)
#   * ordering controls with identical exposure to each augmentation level:
#       cont  = L0 -> L1 -> L2 (one run)      rev  = L2 -> L1 -> L0 (one run)
#       shuf  = same epochs per level, epoch order shuffled (one run)
#       naive = three chained runs L0, L1, L2   L2restart = three chained runs, all L2 (cost of restarting)
#   * Dataset 2: photometric-only (P) and geometric-only (G) strength, and no-flip controls (_nf)
#   * evaluation on images never used for checkpoint selection:
#       D1 -> official test split (+ six corruptions of it)
#       D2 -> validation split divided into near-duplicate-aware halves: "select" (checkpoints) / "report"
#       D3 -> CCTSDB 2021 positive test set by condition, negative scenes (false positives), severity sweep
#   * per-image predictions saved (bootstrap CIs, size strata, error analysis), worker-side logging of the
#     transforms actually applied, LR of every parameter group, optimizer updates and EMA state
#
# Jobs (set JOB in the Kaggle cell): d2 (~9 h), d1 (~8 h), sweep (~8 h), d3a (~9 h), d3b (~10.5 h), d2x (~5 h) on "GPU T4 x2".
# =============================================================================
import os, sys, re, json, time, glob, shutil, hashlib, zipfile, subprocess, argparse, random, collections, gzip, platform
import xml.etree.ElementTree as ET
from copy import copy
from pathlib import Path

import numpy as np, pandas as pd, cv2

JOB = os.environ.get("EXP_JOB", "d2")
OUT = Path(os.environ.get("EXP_OUT", "/kaggle/working/exp3"))
TIME_LIMIT_H = float(os.environ.get("EXP_TIME_LIMIT_H", "11.2"))
CCTSDB_ROOT = os.environ.get("CCTSDB_ROOT", "/kaggle/input/cctsdb2021")
CCTSDB_GDRIVE = "https://drive.google.com/drive/folders/14Km2W-5hbixXDfz7WSqW_Rx7O5m8ZMFn"
SEEDS = [0, 1, 2]
CLEANUP = os.environ.get("EXP_CLEANUP", "1") == "1"

DATASETS = {
    "D2_traffic_signs_55cls": dict(yaml="/kaggle/input/traffic-signs/Traffic Signs/data.yaml", weights="yolov8s.pt",
                                   phases=(12, 18, 20), est_h=0.7),
    "D1_cardetection_15cls":  dict(yaml="/kaggle/input/cardetection/car/data.yaml", weights="yolov8n.pt",
                                   phases=(10, 15, 15), est_h=0.8),
    "D3_cctsdb2021":          dict(yaml=None, weights="yolov8s.pt", phases=(7, 11, 12), est_h=2.1),
}
COMMON = dict(imgsz=640, batch=16, optimizer="auto", deterministic=True, plots=True, patience=1000,
              verbose=False, exist_ok=True)

# ============================================================================ corruptions
def _rng(path, cond):
    return np.random.default_rng(int(hashlib.md5(f"{Path(path).name}|{cond}".encode()).hexdigest()[:8], 16))

def fog(img, beta, rng):
    h, w = img.shape[:2]
    depth = np.linspace(1.0, 0.3, h)[:, None]
    depth = depth + 0.03 * np.sin(np.linspace(0, np.pi, w))[None, :] * rng.uniform(-1, 1)
    t = np.exp(-beta * np.clip(depth, 0.1, 1.2))[..., None]
    A = 0.88 * 255
    return np.clip(img * t + A * (1 - t), 0, 255)

def rain(img, n_drops, length, rng):
    h, w = img.shape[:2]
    layer = np.zeros((h, w), np.float32)
    ang = np.deg2rad(rng.normal(8, 3))
    for _ in range(n_drops):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        L = int(rng.gamma(2.5, length / 2.5))
        cv2.line(layer, (x, y), (int(x + L * np.sin(ang)), int(y + L * np.cos(ang))), 1.0, 1)
    layer = cv2.GaussianBlur(layer, (3, 3), 0)[..., None]
    out = img * 0.85 + 0.15 * 200
    return np.clip(out * (1 - 0.6 * layer) + 220 * 0.6 * layer, 0, 255)

def low_light(img, rng):
    x = (img / 255.0) ** 2.0 * 0.55
    x = rng.poisson(x * 60) / 60.0 + rng.normal(0, 0.02, x.shape)
    return np.clip(x * 255, 0, 255)

def low_contrast(img, rng):
    m = img.mean(axis=(0, 1), keepdims=True)
    return np.clip(m + 0.4 * (img - m), 0, 255)

CORRUPTIONS = {
    "fog_light":    lambda im, r: fog(im, 0.8, r),
    "fog_heavy":    lambda im, r: fog(im, 2.0, r),
    "rain_light":   lambda im, r: rain(im, 250, 18, r),
    "rain_heavy":   lambda im, r: rain(im, 900, 30, r),
    "low_light":    low_light,
    "low_contrast": low_contrast,
}
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")

def write_yaml(root, names, val="images"):
    y = Path(root) / "data.yaml"
    y.write_text(json.dumps({"path": str(root), "train": val, "val": val, "nc": len(names), "names": list(names)}))
    return str(y)

def build_corrupted_sets(tag, img_dir, names, prefix=""):
    """Corrupt every image in img_dir (labels copied unchanged). Deterministic per file name."""
    from ultralytics.data.utils import img2label_paths
    imgs = sorted(p for p in glob.glob(os.path.join(img_dir, "*")) if p.lower().endswith(IMG_EXT))
    labels = img2label_paths(imgs)
    out = {}
    for cond, fn in CORRUPTIONS.items():
        root = OUT / "corrupted" / tag / cond
        if not (root / ".done").exists():
            (root / "images").mkdir(parents=True, exist_ok=True); (root / "labels").mkdir(parents=True, exist_ok=True)
            for ip, lp in zip(imgs, labels):
                im = cv2.imread(ip)
                if im is None: continue
                o = fn(im.astype(np.float32), _rng(ip, cond)).astype(np.uint8)
                cv2.imwrite(str(root / "images" / (Path(ip).stem + ".jpg")), o, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if os.path.exists(lp): shutil.copy(lp, root / "labels" / (Path(ip).stem + ".txt"))
            (root / ".done").touch()
        out[prefix + cond] = (write_yaml(root, names), "val")
    if imgs:
        s = Path(imgs[len(imgs) // 2]).stem
        tiles = [cv2.resize(cv2.imread(imgs[len(imgs) // 2]), (320, 320))] + \
                [cv2.resize(cv2.imread(str(OUT / "corrupted" / tag / c / "images" / f"{s}.jpg")), (320, 320)) for c in CORRUPTIONS]
        cv2.imwrite(str(OUT / f"{tag}_corruption_examples.jpg"), np.hstack(tiles))
    return out

# ============================================================================ CCTSDB 2021
WEATHER_KEYS = [("sunny", ("sunny", "sun", "晴")), ("cloudy", ("cloud", "overcast", "阴", "多云")),
                ("night", ("night", "夜")), ("rain", ("rain", "雨")), ("foggy", ("fog", "haz", "雾")),
                ("snow", ("snow", "雪"))]

def weather_of(path, root):
    try: parts = Path(path).relative_to(root).parts[:-1]
    except ValueError: parts = Path(path).parts[:-1]
    found = None
    for part in parts:                                   # closest folder wins
        toks = [t for t in re.split(r"[^0-9a-z一-鿿]+", part.lower()) if t]
        for cond, keys in WEATHER_KEYS:
            if any(t.startswith(k) for t in toks for k in keys if k.isascii()) or \
               any(k in part for k in keys if not k.isascii()):
                found = cond
    return found

def _extract(arc, dest):
    dest.mkdir(parents=True, exist_ok=True)
    low = arc.name.lower()
    try:
        if low.endswith((".zip", ".tar", ".tar.gz", ".tgz")):
            shutil.unpack_archive(str(arc), str(dest)); return True
    except Exception as e:
        print("  unpack failed:", arc, e)
    for cmd in (["7z", "x", "-y", f"-o{dest}", str(arc)], ["unrar", "x", "-o+", str(arc), str(dest) + "/"],
                ["bsdtar", "-xf", str(arc), "-C", str(dest)]):
        if shutil.which(cmd[0]) and subprocess.run(cmd, capture_output=True).returncode == 0:
            return True
    subprocess.run("apt-get -qq install -y p7zip-full unrar libarchive-tools > /dev/null 2>&1", shell=True)
    for cmd in (["7z", "x", "-y", f"-o{dest}", str(arc)], ["bsdtar", "-xf", str(arc), "-C", str(dest)]):
        if shutil.which(cmd[0]) and subprocess.run(cmd, capture_output=True).returncode == 0:
            return True
    print("  !! could not extract", arc); return False

CCTSDB_EXPECTED_COND = dict(sunny=400, cloudy=300, night=500, rain=160, foggy=40, snow=100)   # Zhang et al. 2022
CCTSDB_EXPECTED_TRAIN_INST = dict(prohibitory=13876, warning=4598, mandatory=8363)
CCTSDB_MIN_TEST, CCTSDB_MIN_TRAIN = 1400, 15000

def _rel_lower(p, roots):
    for r in roots:
        try: return str(Path(p).relative_to(r)).lower()
        except ValueError: pass
    return str(p).lower()

def cctsdb_index_images(roots):
    """stem -> image path, and stem -> role ('train' / 'test') taken from the folder the image came from."""
    images, role, dup = {}, {}, 0
    for r in roots:
        for p in r.rglob("*"):
            if p.suffix.lower() not in IMG_EXT: continue
            rel = _rel_lower(p, roots)
            if "negative" in rel: continue
            ro = "test" if re.search(r"(^|[^a-z])test", rel) else ("train" if re.search(r"(^|[^a-z])train", rel) else "unknown")
            if p.stem in images:
                dup += 1
                if role[p.stem] != "unknown" or ro == "unknown": continue
            images[p.stem] = p; role[p.stem] = ro
    if not any(v == "test" for v in role.values()):           # fall back to the official numbering
        num = lambda s: int(re.sub(r"\D", "", s) or -1)
        role = {s: ("test" if 18992 <= num(s) <= 20491 else "train") for s in images}
    c = collections.Counter(role.values())
    print(f"CCTSDB images: {len(images)} unique ({dict(c)}), duplicates skipped: {dup}", flush=True)
    return images, role

def cctsdb_parse_annotations(roots, images):
    """Assign every XML to the image it describes. Candidates are the XML file name and its <filename> tag;
    a candidate is accepted only if the image's real size equals the size recorded in the XML."""
    from PIL import Image
    size_cache = {}
    def real_size(s):
        if s not in size_cache:
            try: size_cache[s] = Image.open(images[s]).size
            except Exception: size_cache[s] = None
        return size_cache[s]
    PRI = {"main": 0, "weather": 1, "size": 2}
    best, cond_of = {}, {}
    stats = collections.defaultdict(collections.Counter)
    for r in roots:
        for x in r.rglob("*.xml"):
            rel = _rel_lower(x, roots)
            pkg = "weather" if ("weather" in rel or "environment" in rel) else ("size" if "size" in rel else "main")
            st = stats[pkg]; st["xml"] += 1
            try: t = ET.parse(x).getroot()
            except Exception: st["unreadable"] += 1; continue
            tag = Path(t.findtext("filename") or "").stem
            w = int(float(t.findtext("size/width") or 0)); h = int(float(t.findtext("size/height") or 0))
            cands = [c for c in dict.fromkeys([x.stem, tag]) if c and c in images]
            if not cands: st["no_image"] += 1; continue
            chosen = None
            for c in cands:
                if (w and h and real_size(c) == (w, h)) or not (w and h):
                    chosen = c; break
            if chosen is None: st["size_mismatch"] += 1; continue
            st["by_file_name" if chosen == x.stem else "by_tag_only"] += 1
            objs = []
            for o in t.findall("object"):
                name = (o.findtext("name") or "").strip().lower(); bb = o.find("bndbox")
                if bb is None or not name: continue
                v = [float(bb.findtext(k) or 0) for k in ("xmin", "ymin", "xmax", "ymax")]
                if v[2] <= v[0] or v[3] <= v[1]: st["bad_box"] += 1; continue
                objs.append((name, *v))
            W, H = real_size(chosen) or (w, h)
            prev = best.get(chosen)
            if prev is None or PRI[pkg] < prev[0]:
                best[chosen] = (PRI[pkg], objs, W, H)
            elif PRI[pkg] == prev[0] and len(objs) != len(prev[1]):
                st["conflicting_duplicate"] += 1
            if pkg == "weather":
                c = weather_of(x, next((rr for rr in roots if rr in x.parents), x.parent))
                if c: cond_of[chosen] = c
    for k, v in stats.items():
        print(f"CCTSDB xml [{k}]: {dict(v)}", flush=True)
    ann = {s: (o, W, H) for s, (_, o, W, H) in best.items()}
    names = sorted({o[0] for objs, _, _ in ann.values() for o in objs})
    return ann, cond_of, names

def cctsdb_validate(roots, images, role, ann, cond_of, train_all, test):
    rep, ok = {}, True
    n_test_img = sum(1 for v in role.values() if v == "test"); n_train_img = sum(1 for v in role.values() if v == "train")
    rep["test_images_annotated"] = f"{len(test)} of {n_test_img} (expected 1500)"
    rep["train_images_annotated"] = f"{len(train_all)} of {n_train_img} (expected 16356)"
    ok &= len(test) >= CCTSDB_MIN_TEST and len(train_all) >= CCTSDB_MIN_TRAIN
    cc = collections.Counter(cond_of[s] for s in test if s in cond_of)
    rep["test_conditions"] = {k: f"{cc.get(k, 0)} (expected {v})" for k, v in CCTSDB_EXPECTED_COND.items()}
    for k, v in CCTSDB_EXPECTED_COND.items():
        ok &= abs(cc.get(k, 0) - v) <= max(10, 0.15 * v)
    ci = collections.Counter(o[0] for s in train_all for o in ann[s][0])
    rep["train_instances"] = {k: f"{ci.get(k, 0)} (paper {v})" for k, v in CCTSDB_EXPECTED_TRAIN_INST.items()}
    tot, exp_tot = sum(ci.values()), sum(CCTSDB_EXPECTED_TRAIN_INST.values())
    ok &= abs(tot - exp_tot) <= 0.15 * exp_tot
    # independent cross-check against the TXT label files shipped with the dataset
    agree = n = 0
    for r in roots:
        for p in r.rglob("*.txt"):
            if "label" not in _rel_lower(p, roots) or p.stem not in ann: continue
            k = sum(1 for line in p.read_text(errors="ignore").splitlines() if line.strip())
            n += 1; agree += k == len(ann[p.stem][0])
    rep["txt_box_count_agreement"] = f"{agree}/{n}" + (f" ({agree / n:.1%})" if n else " (no txt labels found)")
    if n >= 500: ok &= agree / n >= 0.90
    print("\n===== CCTSDB VALIDATION =====")
    for k, v in rep.items(): print(f"  {k}: {v}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cctsdb_validation.json").write_text(json.dumps(dict(rep, passed=bool(ok)), indent=1, ensure_ascii=False))
    if ok:
        print("  -> PASSED\n", flush=True); return
    print("  -> FAILED. Diagnostic follows; NO training was started.\n")
    for r in roots:
        for d in sorted({p.parent for p in r.rglob("*") if p.is_file()})[:60]:
            fs = sorted(p.name for p in d.iterdir() if p.is_file())
            print(f"  {d} | {len(fs)} files | first {fs[:3]} | last {fs[-2:]}")
        for x in list(r.rglob("*.xml"))[:2] + [p for p in r.rglob("*.xml") if "weather" in _rel_lower(p, roots)][:2]:
            print("  --- xml sample", x, "|", re.sub(r"\s+", " ", x.read_text(errors="ignore"))[:500])
        for p in [p for p in r.rglob("*.txt") if "label" in _rel_lower(p, roots)][:3]:
            print("  --- txt sample", p, "|", p.read_text(errors="ignore")[:200].replace("\n", " / "))
    raise SystemExit("CCTSDB validation failed - send the log above. No GPU time was used for training.")

CCTSDB_REQUIRED = {"train_img.zip": 1.0e9, "test_img.zip": 2.5e8, "xml.zip": 5e6,
                   "Classification based on weather and environment.zip": 5e5}

def _required_ok(dl):
    missing = []
    for name, min_size in CCTSDB_REQUIRED.items():
        f = dl / name
        if not (f.exists() and f.stat().st_size >= min_size and zipfile.is_zipfile(f)):
            missing.append(name)
    return missing

def download_cctsdb(dl, attempts=4, timeout_s=1200):
    """gdown with a hard timeout and retries; a stalled Google Drive transfer can otherwise hang forever."""
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"])
    for k in range(1, attempts + 1):
        missing = _required_ok(dl) if dl.exists() else list(CCTSDB_REQUIRED)
        if not missing:
            print("CCTSDB download complete:", sorted(p.name for p in dl.iterdir()), flush=True); return
        print(f"[download] attempt {k}/{attempts}, still missing: {missing}", flush=True)
        for name in missing:                                  # remove partial / corrupt files before retrying
            if (dl / name).exists(): (dl / name).unlink()
        try:
            subprocess.run(["gdown", "--folder", CCTSDB_GDRIVE, "-O", str(dl), "--remaining-ok", "-c"],
                           timeout=timeout_s)
        except subprocess.TimeoutExpired:
            print(f"[download] timed out after {timeout_s // 60} min, retrying", flush=True)
        time.sleep(20 * k)
    missing = _required_ok(dl)
    if missing:
        raise SystemExit(f"CCTSDB download failed after {attempts} attempts (missing: {missing}). "
                         "Google Drive may be rate-limiting; try again later or upload CCTSDB as a Kaggle dataset "
                         "named 'cctsdb2021'. No training was started.")
    print("CCTSDB download complete.", flush=True)

def prepare_cctsdb():
    yolo = OUT / "cctsdb_yolo"
    meta_f = yolo / "meta.json"
    if meta_f.exists():
        return json.loads(meta_f.read_text())
    roots = []
    if Path(CCTSDB_ROOT).exists():
        roots.append(Path(CCTSDB_ROOT))
    else:
        dl = OUT.parent / "cctsdb_download"
        print("CCTSDB not found at", CCTSDB_ROOT, "- downloading from Google Drive (needs Internet ON)", flush=True)
        download_cctsdb(dl)
        roots.append(dl)
    raw = OUT.parent / "cctsdb_raw"                      # extract any archives found
    for r in list(roots):
        for arc in sorted(p for p in r.rglob("*") if p.is_file() and re.search(r"\.(zip|rar|7z|tar|tgz|tar\.gz)$", p.name, re.I)):
            dest = raw / re.sub(r"\W+", "_", arc.stem)
            if not (dest / ".done").exists():
                print("  extracting", arc.name)
                if _extract(arc, dest): (dest / ".done").touch()
    if raw.exists(): roots.append(raw)
    for r in list(roots):                                # nested archives (one level)
        for arc in sorted(p for p in r.rglob("*") if p.is_file() and re.search(r"\.(zip|rar|7z)$", p.name, re.I) and raw in p.parents):
            dest = arc.parent / (re.sub(r"\W+", "_", arc.stem) + "_x")
            if not (dest / ".done").exists() and _extract(arc, dest): (dest / ".done").touch()

    from PIL import Image
    images, role = cctsdb_index_images(roots)
    negs, seen_neg = [], set()                           # negative scenes (no signs) for the false-positive test
    for r in roots:
        for p in sorted(r.rglob("*")):
            if p.suffix.lower() in IMG_EXT and "negative" in _rel_lower(p, roots) and p.stem not in seen_neg:
                seen_neg.add(p.stem); negs.append(p)
    ann, cond_of, names = cctsdb_parse_annotations(roots, images)
    train_all = sorted(s for s in ann if role.get(s) == "train")
    test = sorted(s for s in ann if role.get(s) == "test")
    cctsdb_validate(roots, images, role, ann, cond_of, train_all, test)      # stops here if anything is off
    rng = random.Random(0); train = list(train_all); rng.shuffle(train)
    nval = max(1, len(train) // 10)
    splits = {"train": sorted(train[nval:]), "val": sorted(train[:nval]), "test_all": test}
    for c in sorted(set(cond_of.values())):
        ss = sorted(s for s in test if cond_of.get(s) == c)
        if ss: splits[f"test_{c}"] = ss
    for sp, ss in splits.items():
        (yolo / sp / "images").mkdir(parents=True, exist_ok=True); (yolo / sp / "labels").mkdir(parents=True, exist_ok=True)
        for s in ss:
            src = images[s]; dst = yolo / sp / "images" / src.name
            if not dst.exists(): os.symlink(src, dst)
            objs, w, h = ann[s]
            if not (w and h): w, h = Image.open(src).size
            lines = []
            for n, x0, y0, x1, y1 in objs:
                x0, x1 = max(0, x0), min(w, x1); y0, y1 = max(0, y0), min(h, y1)
                if x1 - x0 < 1 or y1 - y0 < 1: continue
                lines.append(f"{names.index(n)} {(x0+x1)/2/w:.6f} {(y0+y1)/2/h:.6f} {(x1-x0)/w:.6f} {(y1-y0)/h:.6f}")
            (yolo / sp / "labels" / (src.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
    data = {"path": str(yolo), "train": "train/images", "val": "val/images", "test": "test_all/images",
            "nc": len(names), "names": names}
    (yolo / "data.yaml").write_text(json.dumps(data))
    meta = {"yaml": str(yolo / "data.yaml"), "names": names,
            "counts": {sp: len(ss) for sp, ss in splits.items()},
            "instances": {sp: int(sum(len(ann[s][0]) for s in ss)) for sp, ss in splits.items()},
            "eval": {}}
    for sp in splits:
        if sp.startswith("test_"):
            meta["eval"][sp] = (write_yaml(yolo / sp, names), "val")
    if "test_sunny" in splits:
        meta["eval"].update(build_corrupted_sets("D3_cctsdb2021_sunny", str(yolo / "test_sunny" / "images"), names, prefix="syn_"))
    if negs:
        nd = yolo / "negatives" / "images"; nd.mkdir(parents=True, exist_ok=True)
        for p in negs:
            if not (nd / p.name).exists(): os.symlink(p, nd / p.name)
        meta["negatives_dir"] = str(nd)
    meta["negatives_count"] = len(negs)
    print("CCTSDB negative scenes:", len(negs), "(expected 500)", flush=True)
    meta_f.write_text(json.dumps(meta, indent=1))
    (OUT / "cctsdb_meta.json").write_text(json.dumps(meta, indent=1))
    print("CCTSDB splits:", meta["counts"]); print("CCTSDB instances:", meta["instances"])
    return meta

# ============================================================================ preparation
INPUT_ROOT = os.environ.get("EXP_INPUT_ROOT", "/kaggle/input")
MATCHERS = {   # how to recognise each dataset's data.yaml if it is not at the configured path
    "D1_cardetection_15cls":  lambda nc, names: nc == 15 and any("speed limit" in n.lower() for n in names),
    "D2_traffic_signs_55cls": lambda nc, names: nc == 55 and any(n.lower().startswith("forb_") for n in names),
}

def _yaml_info(p):
    try:
        import yaml
        d = yaml.safe_load(open(p, errors="ignore")) or {}
        names = d.get("names", [])
        names = list(names.values()) if isinstance(names, dict) else list(names)
        return int(d.get("nc", len(names)) or len(names)), [str(n) for n in names]
    except Exception:
        return -1, []

def resolve_yaml(ds):
    cfg = DATASETS[ds]["yaml"]
    if cfg and os.path.exists(cfg):
        return cfg
    found = sorted(glob.glob(os.path.join(INPUT_ROOT, "**", "data.yaml"), recursive=True) +
                   glob.glob(os.path.join(INPUT_ROOT, "**", "*.yaml"), recursive=True))
    for p in found:
        nc, names = _yaml_info(p)
        if MATCHERS[ds](nc, names):
            print(f"[{ds}] data.yaml found at {p}")
            return p
    msg = (f"\n\n!! Could not find the data.yaml of {ds}.\n"
           f"   Expected {cfg}, and no matching yaml under {INPUT_ROOT}.\n"
           f"   -> In the notebook's right panel click 'Add Input' and attach the dataset.\n"
           f"   yaml files currently visible: {found[:20]}\n")
    raise FileNotFoundError(msg)

def resolve_cctsdb_root():
    global CCTSDB_ROOT
    if Path(CCTSDB_ROOT).exists():
        return
    cands = [p for p in glob.glob(os.path.join(INPUT_ROOT, "**"), recursive=False) + glob.glob(os.path.join(INPUT_ROOT, "*", "*"))
             if os.path.isdir(p) and "cctsdb" in os.path.basename(p).lower()]
    if cands:
        CCTSDB_ROOT = sorted(cands, key=len)[0]
        print("CCTSDB found at", CCTSDB_ROOT)

# ============================================================================ revision-specific code
# (everything below this line is new for the revision; the corruption and CCTSDB code above is unchanged
#  from exp2 except that CCTSDB negative scenes are now collected for a false-positive test)

# ---------------------------------------------------------------- severity sweep on CCTSDB sunny images
def low_light_p(img, rng, gamma, gain):
    x = (img / 255.0) ** gamma * gain
    x = rng.poisson(x * 60) / 60.0 + rng.normal(0, 0.02, x.shape)
    return np.clip(x * 255, 0, 255)

SWEEP_NEW = {                       # levels not already covered by the six standard corruptions
    "sw_fog_b0.4":       lambda im, r: fog(im, 0.4, r),
    "sw_fog_b1.4":       lambda im, r: fog(im, 1.4, r),
    "sw_rain_n100":      lambda im, r: rain(im, 100, 12, r),
    "sw_rain_n500":      lambda im, r: rain(im, 500, 24, r),
    "sw_lowlight_g1.5":  lambda im, r: low_light_p(im, r, 1.5, 0.75),
    "sw_lowlight_g2.5":  lambda im, r: low_light_p(im, r, 2.5, 0.40),
    "sw_lowlight_g3.0":  lambda im, r: low_light_p(im, r, 3.0, 0.30),
}
SWEEP_DEF = {   # name -> (family, severity value, eval tag)
    "fog": [(0.4, "sw_fog_b0.4"), (0.8, "syn_fog_light"), (1.4, "sw_fog_b1.4"), (2.0, "syn_fog_heavy")],
    "rain": [(100, "sw_rain_n100"), (250, "syn_rain_light"), (500, "sw_rain_n500"), (900, "syn_rain_heavy")],
    "low_light": [(1.5, "sw_lowlight_g1.5"), (2.0, "syn_low_light"), (2.5, "sw_lowlight_g2.5"), (3.0, "sw_lowlight_g3.0")],
}

def build_sets(tag, img_dir, names, funcs, prefix=""):
    """Same as build_corrupted_sets, for an arbitrary dict of corruption functions."""
    from ultralytics.data.utils import img2label_paths
    imgs = sorted(p for p in glob.glob(os.path.join(img_dir, "*")) if p.lower().endswith(IMG_EXT))
    labels = img2label_paths(imgs)
    out = {}
    for cond, fn in funcs.items():
        root = OUT / "corrupted" / tag / cond
        if not (root / ".done").exists():
            (root / "images").mkdir(parents=True, exist_ok=True); (root / "labels").mkdir(parents=True, exist_ok=True)
            for ip, lp in zip(imgs, labels):
                im = cv2.imread(ip)
                if im is None: continue
                o = fn(im.astype(np.float32), _rng(ip, cond)).astype(np.uint8)
                cv2.imwrite(str(root / "images" / (Path(ip).stem + ".jpg")), o, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if os.path.exists(lp): shutil.copy(lp, root / "labels" / (Path(ip).stem + ".txt"))
            (root / ".done").touch()
        out[prefix + cond] = (write_yaml(root, names), "val")
    return out

# ---------------------------------------------------------------- near-duplicate detection (dHash)
def dhash(path):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None: return None
    s = cv2.resize(im, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (s[:, 1:] > s[:, :-1]).flatten()
    return np.uint64(int("".join("1" if b else "0" for b in bits), 2))

_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
def hamming_min(a, b, chunk=2048):
    """for each hash in a: minimum Hamming distance to any hash in b"""
    a = np.asarray(a, dtype=np.uint64); b = np.asarray(b, dtype=np.uint64); out = np.full(len(a), 64, np.uint8)
    bb = b.view(np.uint8).reshape(-1, 8)
    for i in range(0, len(a), chunk):
        x = (a[i:i + chunk, None] ^ b[None, :]).view(np.uint8).reshape(len(a[i:i + chunk]), len(b), 8)
        out[i:i + chunk] = _POP[x].sum(-1).min(1)
    return out

def image_list(d):
    return sorted(p for p in glob.glob(os.path.join(str(d), "*")) if p.lower().endswith(IMG_EXT))

def near_dup_report(name, train_dir, eval_dir):
    tr = [h for h in (dhash(p) for p in image_list(train_dir)) if h is not None]
    ev_paths = image_list(eval_dir); ev = [dhash(p) for p in ev_paths]
    keep = [i for i, h in enumerate(ev) if h is not None]
    dmin = hamming_min([ev[i] for i in keep], tr)
    rep = {"train_images": len(tr), "eval_images": len(ev_paths),
           "eval_with_train_neighbour_at_hamming<=": {str(t): int((dmin <= t).sum()) for t in (4, 8, 12)},
           "rule": "dHash 9x8 grayscale, 64 bits",
           "per_image_min_hamming": {Path(ev_paths[i]).stem: int(d) for i, d in zip(keep, dmin)}}   # lets results be split offline
    (OUT / "near_duplicates").mkdir(parents=True, exist_ok=True)
    (OUT / "near_duplicates" / f"{name}.json").write_text(json.dumps(rep, indent=1))
    print(f"[near-dup] {name}: {rep['eval_with_train_neighbour_at_hamming<=']} of {len(ev_paths)}", flush=True)
    return {Path(ev_paths[i]).stem: int(d) for i, d in zip(keep, dmin)}

def link_subset(paths, dst_root):
    from ultralytics.data.utils import img2label_paths
    (dst_root / "images").mkdir(parents=True, exist_ok=True); (dst_root / "labels").mkdir(parents=True, exist_ok=True)
    for p, lp in zip(paths, img2label_paths(paths)):
        d = dst_root / "images" / Path(p).name
        if not d.exists(): os.symlink(p, d)
        if os.path.exists(lp):
            dl = dst_root / "labels" / Path(lp).name
            if not dl.exists(): os.symlink(lp, dl)

def d2_grouped_split(info, names, thr=8, max_group_frac=0.25):
    """Split the Dataset 2 validation images into a checkpoint-selection half and a reporting half.
    Near-duplicate frames (dHash Hamming <= thr) are grouped first and every group goes to one half."""
    root = OUT / "d2split"
    if (root / "split.json").exists():
        return json.loads((root / "split.json").read_text())
    val = image_list(info["val"]); hs = [dhash(p) for p in val]
    n = len(val); parent = list(range(n))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    H = np.array([h if h is not None else np.uint64(0) for h in hs], dtype=np.uint64)
    D = np.stack([_POP[(H[i] ^ H).view(np.uint8).reshape(-1, 8)].sum(-1) for i in range(n)]) if n else np.zeros((0, 0))
    thr0 = thr
    while True:     # single-linkage chaining can merge unrelated frames; tighten the threshold if one group dominates
        parent = list(range(n))
        for i in range(n):
            for j in np.nonzero(D[i, i + 1:] <= thr)[0]:
                a, b = find(i), find(i + 1 + int(j))
                if a != b: parent[a] = b
        groups = collections.defaultdict(list)
        for i in range(n): groups[find(i)].append(i)
        biggest = max((len(g) for g in groups.values()), default=0)
        if biggest <= max_group_frac * n or thr <= 2: break
        print(f"[D2 split] largest group {biggest}/{n} at Hamming <= {thr}; tightening", flush=True); thr -= 2
    keys = sorted(groups, key=lambda k: min(groups[k])); random.Random(0).shuffle(keys)
    sel, rep = [], []
    for k in keys:
        (sel if len(sel) < n / 2 else rep).extend(groups[k])
    sel_p = [val[i] for i in sorted(sel)]; rep_p = [val[i] for i in sorted(rep)]
    link_subset(sel_p, root / "select"); link_subset(rep_p, root / "report")
    dmin = near_dup_report("D2_train_vs_report", info["train"], root / "report" / "images")
    nodup = [p for p in rep_p if dmin.get(Path(p).stem, 64) > thr]
    link_subset(nodup, root / "report_nodup")
    data = {"path": str(root), "train": info["train"], "val": str(root / "select" / "images"), "nc": len(names), "names": names}
    (root / "data.yaml").write_text(json.dumps(data))
    sizes = collections.Counter(len(g) for g in groups.values())
    from ultralytics.data.utils import img2label_paths
    def class_counts(paths):
        c = collections.Counter()
        for lp in img2label_paths(paths):
            if os.path.exists(lp):
                c.update(names[int(float(l.split()[0]))] for l in open(lp) if l.strip())
        return c
    cs, cr = class_counts(sel_p), class_counts(rep_p)
    out = {"yaml": str(root / "data.yaml"), "select": len(sel_p), "report": len(rep_p), "report_nodup": len(nodup),
           "groups": len(groups), "group_size_counts": {str(k): v for k, v in sorted(sizes.items())},
           "threshold_requested": thr0, "threshold": thr,
           "instances_select": dict(cs), "instances_report": dict(cr),
           "classes_missing_select": [c for c in names if cs[c] == 0], "classes_missing_report": [c for c in names if cr[c] == 0],
           "select_files": [Path(p).name for p in sel_p], "report_files": [Path(p).name for p in rep_p]}
    (root / "split.json").write_text(json.dumps(out, indent=1))
    (OUT / "near_duplicates").mkdir(parents=True, exist_ok=True)
    (OUT / "near_duplicates" / "D2_val_grouped_split.json").write_text(json.dumps(out, indent=1))
    print(f"[D2 split] {len(groups)} groups (Hamming <= {thr}) -> select {len(sel_p)}, report {len(rep_p)} "
          f"({len(nodup)} without train near-duplicate); classes missing in select {out['classes_missing_select']}, "
          f"in report {out['classes_missing_report']}", flush=True)
    return out

# ---------------------------------------------------------------- augmentation levels and arms
AUG_KEYS = ["hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective",
            "mosaic", "mixup", "copy_paste", "fliplr"]
DEF = dict(hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=0.0, translate=0.1, scale=0.5, shear=0.0, perspective=0.0,
           mosaic=1.0, mixup=0.0, copy_paste=0.0, fliplr=0.5)                     # Ultralytics defaults
L0 = dict(DEF, hsv_h=0.005, hsv_s=0.3, hsv_v=0.2, degrees=2.0, translate=0.05, scale=0.1, shear=1.0, perspective=0.0, mosaic=0.5, mixup=0.0)
L1 = dict(DEF, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=5.0, translate=0.1, scale=0.2, shear=2.0, perspective=0.0001, mosaic=0.8, mixup=0.1)
L2 = dict(DEF, hsv_h=0.025, hsv_s=0.9, hsv_v=0.6, degrees=8.0, translate=0.15, scale=0.3, shear=3.0, perspective=0.0002, mosaic=1.0, mixup=0.15)
L3 = dict(DEF, hsv_h=0.035, hsv_s=0.95, hsv_v=0.8, degrees=12.0, translate=0.2, scale=0.5, shear=5.0, perspective=0.0005, mosaic=1.0, mixup=0.3)
PHOTO = dict(DEF, hsv_h=L2["hsv_h"], hsv_s=L2["hsv_s"], hsv_v=L2["hsv_v"])         # default + strong photometric only
GEO = dict(DEF, degrees=L2["degrees"], translate=L2["translate"], shear=L2["shear"], perspective=L2["perspective"])  # default + strong geometric only
MIX = dict(DEF, scale=L2["scale"], mixup=L2["mixup"])                               # default + L2 scale range and MixUp only
LEVELS = {"DEF": DEF, "L0": L0, "L1": L1, "L2": L2, "L3": L3, "PHOTO": PHOTO, "GEO": GEO, "MIX": MIX}
SCHEDULE = dict(lrf=0.01, warmup_epochs=3.0, close_mosaic=10, cos_lr=False)      # identical for every arm

def arm_plan(arm, phases, seed):
    """returns ('single', [level per epoch], extra) or ('chain', [(level, epochs), ...], extra)"""
    P1, P2, P3 = phases; E = P1 + P2 + P3
    base, nf = (arm[:-3], True) if arm.endswith("_nf") else (arm, False)
    extra = {"fliplr": 0.0} if nf else {}
    cont = ["L0"] * P1 + ["L1"] * P2 + ["L2"] * P3
    if base == "default":   return "single", ["DEF"] * E, extra
    if base == "L2":        return "single", ["L2"] * E, extra
    if base == "P":         return "single", ["PHOTO"] * E, extra
    if base == "G":         return "single", ["GEO"] * E, extra
    if base == "M":         return "single", ["MIX"] * E, extra
    if base in ("L0", "L1", "L3"): return "single", [base] * E, extra
    if base == "cont":      return "single", cont, extra
    if base == "rev":       return "single", ["L2"] * P3 + ["L1"] * P2 + ["L0"] * P1, extra
    if base == "shuf":
        lv = list(cont); random.Random(1000 + seed).shuffle(lv); return "single", lv, extra
    if base == "naive":     return "chain", [("L0", P1), ("L1", P2), ("L2", P3)], extra
    if base == "L2restart": return "chain", [("L2", P1), ("L2", P2), ("L2", P3)], extra
    raise ValueError(arm)

D_ARMS_CORE = ["default", "L2", "cont", "rev", "shuf", "naive", "L2restart"]
D3_ARMS = ["default", "L2", "cont", "rev", "shuf"]
JOBS = {
    "d2":  [("D2_traffic_signs_55cls", a, s) for s in SEEDS for a in D_ARMS_CORE + ["P", "G"]],
    "d1":  [("D1_cardetection_15cls", a, s) for s in SEEDS for a in D_ARMS_CORE],
    "d3a": [("D3_cctsdb2021", a, 0) for a in D3_ARMS] + [("D3_cctsdb2021", a, 1) for a in ["default", "L2", "cont"]],
    "d3b": [("D3_cctsdb2021", a, 1) for a in ["rev", "shuf"]] + [("D3_cctsdb2021", a, 2) for a in D3_ARMS]
           + [("D2_traffic_signs_55cls", a, s) for s in SEEDS for a in ["default_nf", "L2_nf", "cont_nf"]],
    # seed 2 of the no-flip runs (skipped by the time guard in d3b)
    "nf2": [("D2_traffic_signs_55cls", a, 2) for a in ["default_nf", "L2_nf", "cont_nf"]],
    # two extra seeds for the key Dataset 2 arms (three seeds left every pre-specified contrast inconclusive)
    "d2x": [("D2_traffic_signs_55cls", a, s) for s in [3, 4] for a in ["default", "L2", "cont", "rev", "shuf", "L2restart", "P", "G"]],
    # strength sweep under the same schedule as every other arm (the submitted L0/L1/L3 runs used 1 warm-up epoch)
    "sweep": [("D2_traffic_signs_55cls", a, s) for s in SEEDS for a in ["L0", "L1", "L3", "M"]]
             + [("D1_cardetection_15cls", a, s) for s in SEEDS for a in ["L0", "L1", "L3"]],
}
ONLY = [t.strip() for t in os.environ.get("EXP_ONLY", "").split(",") if t.strip()]
def task_list(job):
    t = JOBS[job]
    return [x for x in t if f"{x[1]}_s{x[2]}" in ONLY] if ONLY else t

# ---------------------------------------------------------------- worker-side logging of effective transforms
SIG_FIELDS = {"Mosaic": ("p",), "MixUp": ("p",), "CutMix": ("p",), "CopyPaste": ("p",),
              "RandomPerspective": ("degrees", "translate", "scale", "shear", "perspective"),
              "RandomHSV": ("hgain", "sgain", "vgain"), "RandomFlip": ("direction", "p")}
def transform_signature(t, depth=0):
    if t is None or depth > 4: return []
    out = []
    name = type(t).__name__
    if name in SIG_FIELDS:
        vals = []
        for f in SIG_FIELDS[name]:
            v = getattr(t, f, None)
            vals.append(f"{f}={round(v, 5) if isinstance(v, float) else v}")
        out.append(f"{name}({','.join(vals)})")
    for attr in ("transforms", "pre_transform"):
        sub = getattr(t, attr, None)
        if isinstance(sub, (list, tuple)):
            for s in sub: out += transform_signature(s, depth + 1)
        elif sub is not None and attr == "pre_transform":
            out += transform_signature(sub, depth + 1)
    return out

def make_signed(dataset):
    base = dataset.__class__
    if getattr(base, "_signed", False): return
    class Signed(base):
        _signed = True
        def __getitem__(self, index):
            d = base.__getitem__(self, index)
            key = id(self.transforms)
            if getattr(self, "_sig_key", None) != key:
                seen, uniq = set(), []
                for s in transform_signature(self.transforms):
                    if s not in seen: seen.add(s); uniq.append(s)
                self._sig_key, self._sig = key, " | ".join(uniq)
            d["aug_sig"] = self._sig
            return d
    Signed.__name__ = base.__name__
    dataset.__class__ = Signed

def attach_logging(model, trace_path, epoch_offset, plan_levels):
    """per-epoch JSON lines: nominal level, effective transforms seen in the workers, objects per image,
    learning rate of every parameter group, momentum, optimizer updates and EMA state"""
    state = {"first_batch_logged": -1}
    def w(rec):
        with open(trace_path, "a") as f: f.write(json.dumps(rec) + "\n")
    def on_pretrain(tr):
        make_signed(tr.train_loader.dataset); tr.train_loader.reset()
        orig = tr.preprocess_batch
        def pb(batch):
            if state["first_batch_logged"] != tr.epoch:
                state["first_batch_logged"] = tr.epoch
                sig = sorted(set(batch.get("aug_sig", ()))) if isinstance(batch.get("aug_sig"), (list, tuple)) else []
                n_img = batch["img"].shape[0]
                w({"type": "batch0", "epoch": epoch_offset + tr.epoch, "local_epoch": tr.epoch,
                   "level": plan_levels[tr.epoch] if tr.epoch < len(plan_levels) else None,
                   "worker_transforms": sig, "objects_per_image": round(float(len(batch["cls"])) / n_img, 3)})
            return orig(batch)
        tr.preprocess_batch = pb
        w({"type": "setup", "epoch_offset": epoch_offset, "optimizer": type(tr.optimizer).__name__,
           "lr0_auto": tr.args.lr0, "warmup_epochs": tr.args.warmup_epochs, "warmup_bias_lr": tr.args.warmup_bias_lr,
           "lrf": tr.args.lrf, "close_mosaic": tr.args.close_mosaic, "nominal_batch": tr.args.nbs,
           "accumulate": getattr(tr, "accumulate", None), "ema_updates_at_start": int(tr.ema.updates),
           "param_groups": [{"lr": g["lr"], "initial_lr": g.get("initial_lr"), "weight_decay": g.get("weight_decay"),
                             "param_group": g.get("param_group")} for g in tr.optimizer.param_groups]})
    def on_batch_end(tr):
        it = getattr(tr, "_it_count", 0) + 1; tr._it_count = it
        if it % 25 == 1:
            w({"type": "iter", "epoch": epoch_offset + tr.epoch, "iter": it, "ema_updates": int(tr.ema.updates),
               "lr": [round(g["lr"], 8) for g in tr.optimizer.param_groups],
               "momentum": [round(g.get("momentum", g.get("betas", (0,))[0]), 5) for g in tr.optimizer.param_groups]})
    def on_epoch_end(tr):
        ema = tr.ema
        w({"type": "epoch", "epoch": epoch_offset + tr.epoch, "ema_updates": int(ema.updates),
           "ema_decay": round(float(ema.decay(ema.updates)), 6),
           "lr": [round(g["lr"], 8) for g in tr.optimizer.param_groups],
           "nominal": {k: getattr(tr.args, k) for k in AUG_KEYS}})
    model.add_callback("on_pretrain_routine_end", on_pretrain)
    model.add_callback("on_train_batch_end", on_batch_end)
    model.add_callback("on_train_epoch_end", on_epoch_end)

def schedule_callback(levels, extra):
    """switch augmentation level at the start of an epoch when the plan says so (single optimisation run)"""
    state = {"cur": levels[0]}
    def cb(tr):
        ep = tr.epoch
        if ep >= len(levels) or levels[ep] == state["cur"]: return
        state["cur"] = levels[ep]
        for k, v in dict(LEVELS[levels[ep]], **extra).items(): setattr(tr.args, k, v)
        hyp = copy(tr.args)
        if tr.args.close_mosaic and ep >= tr.epochs - tr.args.close_mosaic:
            hyp.mosaic = hyp.mixup = hyp.copy_paste = hyp.cutmix = 0.0        # never reopen mixing after the shutdown
        ds = tr.train_loader.dataset
        ds.transforms = ds.build_transforms(hyp=hyp)
        tr.train_loader.reset()
    return cb

# ---------------------------------------------------------------- ground truth for offline statistics
def write_gt(ds, splits, groups=None):
    """gt_<ds>.json.gz: per image stem -> [width, height, [[cls, cx, cy, w, h], ...]] for the base evaluation split(s).
    Corrupted copies keep file names, resolution and labels, so they share this ground truth.
    groups: optional {name: image_dir} membership lists (CCTSDB weather conditions)."""
    out = OUT / f"gt_{ds}.json.gz"
    if out.exists(): return
    data = {"splits": {}, "groups": {}}
    for name, img_dir in splits.items():
        recs = {}
        for f in image_list(str(img_dir)):
            f = Path(f); im = cv2.imread(str(f))
            if im is None: continue
            from ultralytics.data.utils import img2label_paths
            lab = Path(img2label_paths([str(f)])[0])
            rows = []
            if lab.exists():
                for line in lab.read_text().split("\n"):
                    v = line.split()
                    if len(v) >= 5: rows.append([int(float(v[0]))] + [round(float(x), 6) for x in v[1:5]])
            recs[f.stem] = [int(im.shape[1]), int(im.shape[0]), rows]
        data["splits"][name] = recs
        print(f"[gt] {ds}/{name}: {len(recs)} images, {sum(len(r[2]) for r in recs.values())} boxes", flush=True)
    for g, d in (groups or {}).items():
        data["groups"][g] = sorted(Path(f).stem for f in image_list(str(d)))
    with gzip.open(out, "wt") as fo: json.dump(data, fo)

def write_manifest(ds, splits):
    """manifest_<ds>.csv.gz: split, file name, size in bytes, MD5 - lets others rebuild exactly the same splits"""
    out = OUT / f"manifest_{ds}.csv.gz"
    if out.exists(): return
    rows = ["split,file,bytes,md5"]
    for name, d in splits.items():
        for f in image_list(str(d)):
            real = os.path.realpath(f)
            h = hashlib.md5(open(real, "rb").read()).hexdigest()
            rows.append(f"{name},{Path(f).name},{os.path.getsize(real)},{h}")
    with gzip.open(out, "wt") as fo: fo.write("\n".join(rows) + "\n")
    print(f"[manifest] {ds}: {len(rows) - 1} files in {len(splits)} splits", flush=True)

def compact_predictions(pj, dst, names_n):
    """predictions.json (COCO style, category_id = class + 1, xywh top-left in original pixels) -> compact npz"""
    rows = json.loads(Path(pj).read_text())
    key = lambda r: Path(r["file_name"]).stem if "file_name" in r else str(r["image_id"])   # stem keeps leading zeros
    ids = sorted({key(r) for r in rows})
    idx = {k: i for i, k in enumerate(ids)}
    a = np.array([[idx[key(r)], r["category_id"] - 1, r["score"], *r["bbox"]] for r in rows], dtype=np.float64) \
        if rows else np.zeros((0, 7))
    np.savez_compressed(dst, image_ids=np.array(ids), img=a[:, 0].astype(np.int32), cls=a[:, 1].astype(np.int16),
                        score=a[:, 2].astype(np.float32), xywh=a[:, 3:7].astype(np.float32), nc=np.int32(names_n))

# ---------------------------------------------------------------- preparation
def prepare(job):
    from ultralytics.data.utils import check_det_dataset
    prep = {}
    for ds in sorted({t[0] for t in JOBS[job]}):
        if ds == "D3_cctsdb2021":
            resolve_cctsdb_root()
            m = prepare_cctsdb()
            yolo = Path(m["yaml"]).parent; names = m["names"]
            evals = {"clean_val": (m["yaml"], "val")}
            evals["test_all"] = (write_yaml(yolo / "test_all", names), "val")
            evals.update({k: tuple(v) for k, v in m["eval"].items()})
            evals.update(build_sets("D3_cctsdb2021_sunny", str(yolo / "test_sunny" / "images"), names, SWEEP_NEW))
            near_dup_report("D3_train_vs_test", yolo / "train" / "images", yolo / "test_all" / "images")
            preds = ["test_all"] + [k for k in evals if k.startswith(("syn_", "sw_"))]
            write_manifest(ds, dict({d.name: d / "images" for d in sorted(yolo.iterdir()) if (d / "images").is_dir()}))
            write_gt(ds, {"test_all": yolo / "test_all" / "images"},
                     {d.name[5:]: d / "images" for d in sorted(yolo.glob("test_*")) if d.name != "test_all"})
            prep[ds] = dict(yaml=m["yaml"], evals=evals, names=names, preds=preds, full=["test_all"],
                            negatives=m.get("negatives_dir"), bench=str(yolo / "test_all" / "images"))
        elif ds == "D1_cardetection_15cls":
            y = resolve_yaml(ds); info = check_det_dataset(y)
            names = [info["names"][i] for i in range(len(info["names"]))]
            evals = {"clean_val": (y, "val"), "clean_test": (y, "test")}
            corr = build_corrupted_sets("D1_test", info["test"], names); evals.update(corr)
            near_dup_report("D1_train_vs_test", info["train"], info["test"])
            write_manifest(ds, {"train": info["train"], "val": info["val"], "test": info["test"]})
            write_gt(ds, {"clean_test": info["test"]})
            preds = ["clean_test"] + list(corr)
            prep[ds] = dict(yaml=y, evals=evals, names=names, preds=preds, full=["clean_test"], bench=info["test"])
        else:
            y0 = resolve_yaml(ds); info = check_det_dataset(y0)
            names = [info["names"][i] for i in range(len(info["names"]))]
            sp = d2_grouped_split(info, names); root = OUT / "d2split"
            evals = {"clean_select": (sp["yaml"], "val"),
                     "clean_report": (write_yaml(root / "report", names), "val"),
                     "clean_report_nodup": (write_yaml(root / "report_nodup", names), "val")}
            corr = build_corrupted_sets("D2_report", str(root / "report" / "images"), names); evals.update(corr)
            write_manifest(ds, {"train": info["train"], "val": info["val"], "select": root / "select" / "images",
                                "report": root / "report" / "images", "report_nodup": root / "report_nodup" / "images"})
            write_gt(ds, {"clean_report": root / "report" / "images", "clean_report_nodup": root / "report_nodup" / "images"})
            preds = ["clean_report"] + list(corr)
            prep[ds] = dict(yaml=sp["yaml"], evals=evals, names=names, preds=preds, full=["clean_report", "clean_report_nodup"],
                            bench=str(root / "report" / "images"))
    (OUT / f"prep_{job}.json").write_text(json.dumps(prep, indent=1))
    return prep

# ---------------------------------------------------------------- training
def train_run(ds, arm, seed, data_yaml, device, workers):
    from ultralytics import YOLO
    spec = DATASETS[ds]; phases = spec["phases"]
    run_dir = OUT / "runs" / ds / f"{arm}_s{seed}"
    final = run_dir / "final.pt"
    if final.exists(): return final
    shutil.rmtree(run_dir, ignore_errors=True); run_dir.mkdir(parents=True)
    kind, plan, extra = arm_plan(arm, phases, seed)
    kw = dict(COMMON, **SCHEDULE, data=data_yaml, seed=seed, project=str(run_dir), device=device, workers=workers)
    trace = run_dir / "trace.jsonl"
    (run_dir / "plan.json").write_text(json.dumps({"arm": arm, "kind": kind, "plan": plan, "extra": extra,
                                                   "levels": {k: LEVELS[k] for k in set(plan if kind == "single" else [p[0] for p in plan])},
                                                   "schedule": SCHEDULE, "common": COMMON}, indent=1))
    t0 = time.time()
    if kind == "single":
        m = YOLO(spec["weights"])
        attach_logging(m, trace, 0, plan)
        m.add_callback("on_train_epoch_start", schedule_callback(plan, extra))
        m.train(epochs=len(plan), name="single", **kw, **dict(LEVELS[plan[0]], **extra))
        shutil.copy(run_dir / "single" / "weights" / "best.pt", final)
    else:
        w, off = spec["weights"], 0
        for k, (lv, ep) in enumerate(plan, 1):
            m = YOLO(w)
            attach_logging(m, trace, off, [lv] * ep)
            m.train(epochs=ep, name=f"phase{k}", **kw, **dict(LEVELS[lv], **extra))
            w = str(run_dir / f"phase{k}" / "weights" / "best.pt"); off += ep
        shutil.copy(w, final)
    (run_dir / "train_hours.txt").write_text(f"{(time.time() - t0) / 3600:.4f}")
    return final

def negatives_fp(m, neg_dir, device):
    imgs = image_list(neg_dir)
    if not imgs: return None
    per = {}
    for i in range(0, len(imgs), 32):
        for r in m.predict(imgs[i:i + 32], conf=0.001, iou=0.7, imgsz=640, device=device, verbose=False, max_det=300):
            c = r.boxes.conf.cpu().numpy() if len(r.boxes) else np.zeros(0)
            per[Path(r.path).stem] = [round(float(x), 4) for x in np.sort(c)[::-1][:20]]
    res = {"images": len(per)}
    for t in (0.25, 0.5):
        k = [sum(1 for x in v if x >= t) for v in per.values()]
        res[f"conf{t}"] = {"images_with_fp": int(sum(1 for x in k if x > 0)), "fp_total": int(sum(k)),
                           "fp_per_image": round(sum(k) / max(1, len(k)), 4)}
    return res, per

def evaluate(final, ds, arm, seed, prep, device):
    from ultralytics import YOLO
    out_json = final.parent / "eval.json"
    if out_json.exists(): return json.loads(out_json.read_text())
    m = YOLO(str(final)); p = prep[ds]
    res = {"dataset": ds, "config": arm, "seed": seed, "train_hours": float((final.parent / "train_hours.txt").read_text())}
    for tag, (y, split) in p["evals"].items():
        full = tag in p["full"]; save = tag in p["preds"]
        r = m.val(data=y, split=split, batch=16, imgsz=640, plots=full, save_json=save, verbose=False, seed=seed,
                  device=device, project=str(final.parent / "val"), name=tag, exist_ok=True)
        res[tag] = dict(map50=float(r.box.map50), map=float(r.box.map), p=float(r.box.mp), r=float(r.box.mr),
                        ms_inference=float(r.speed["inference"]), ms_pre=float(r.speed["preprocess"]),
                        ms_post=float(r.speed["postprocess"]))
        if full:
            names = r.names
            res[f"per_class_{tag}"] = {names[int(c)]: dict(map50=float(r.box.class_result(i)[2]), map=float(r.box.class_result(i)[3]),
                                                           support=int(r.nt_per_class[int(c)]) if hasattr(r, "nt_per_class") else None)
                                       for i, c in enumerate(r.box.ap_class_index)}
            np.save(final.parent / f"confusion_matrix_{tag}.npy", r.confusion_matrix.matrix)
            (final.parent / "class_names.json").write_text(json.dumps([names[i] for i in range(len(names))]))
        if save:
            pj = final.parent / "val" / tag / "predictions.json"
            if pj.exists():
                compact_predictions(pj, final.parent / f"pred_{tag}.npz", len(r.names))
                pj.unlink()
        shutil.rmtree(final.parent / "val" / tag / "labels", ignore_errors=True)
    if p.get("negatives"):
        nf = negatives_fp(m, p["negatives"], device)
        if nf:
            res["negatives"] = nf[0]
            with gzip.open(final.parent / "negatives_scores.json.gz", "wt") as f: json.dump(nf[1], f)
    out_json.write_text(json.dumps(res, indent=1))
    return res

def latency_benchmark(job, prep, device):
    """batch-1 end-to-end latency (pre + inference + post) for each architecture used in this job"""
    from ultralytics import YOLO
    import torch
    out = OUT / f"latency_{job}.json"
    if out.exists(): return
    rows = {}
    for ds, p in prep.items():
        f = OUT / "runs" / ds / "default_s0" / "final.pt"
        if not f.exists(): continue
        m = YOLO(str(f)); imgs = image_list(p["bench"])[:120]
        if len(imgs) < 30: continue
        sp = []
        for i, im in enumerate(imgs):
            r = m.predict(im, imgsz=640, device=device, verbose=False)[0]
            if i >= 20: sp.append((r.speed["preprocess"], r.speed["inference"], r.speed["postprocess"]))
        a = np.array(sp)
        rows[ds] = {"weights": DATASETS[ds]["weights"], "images": len(sp), "batch": 1, "imgsz": 640,
                    "ms_pre": round(float(a[:, 0].mean()), 3), "ms_inference": round(float(a[:, 1].mean()), 3),
                    "ms_post": round(float(a[:, 2].mean()), 3), "ms_total": round(float(a.sum(1).mean()), 3),
                    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    out.write_text(json.dumps(rows, indent=1)); print("[latency]", json.dumps(rows), flush=True)

def environment_info(job):
    import torch, ultralytics
    info = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "ultralytics": ultralytics.__version__, "numpy": np.__version__,
            "opencv": cv2.__version__, "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "job": job, "time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
            "pip_freeze": subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.split("\n")}
    (OUT / f"environment_{job}.json").write_text(json.dumps(info, indent=1))
    print("[environment]", json.dumps({k: v for k, v in info.items() if k != "pip_freeze"}), flush=True)

# ---------------------------------------------------------------- scheduler (one worker process per GPU)
def done_hours(ds):
    hs = [float(p.read_text()) for p in (OUT / "runs" / ds).glob("*/train_hours.txt")] if (OUT / "runs" / ds).exists() else []
    return float(np.median(hs)) if hs else None

def worker(job, device, n_workers):
    prep = json.loads((OUT / f"prep_{job}.json").read_text())
    start = float(os.environ["EXP_START"])
    workers = max(2, (os.cpu_count() or 4) // max(1, n_workers))
    claims = OUT / "claims"; claims.mkdir(exist_ok=True)
    for ds, arm, seed in task_list(job):
        tag = f"{ds}__{arm}__s{seed}"
        if (OUT / "runs" / ds / f"{arm}_s{seed}" / "eval.json").exists(): continue
        est = done_hours(ds) or DATASETS[ds]["est_h"]
        elapsed = (time.time() - start) / 3600
        if elapsed + est * 1.15 + 0.2 > TIME_LIMIT_H:
            print(f"[worker {device}] skip {tag}: not enough time left ({elapsed:.2f} h used, ~{est:.2f} h needed)", flush=True); continue
        try:
            fd = os.open(claims / f"{tag}.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
        except FileExistsError:
            continue
        print(f"\n[worker {device}] ===== {tag} =====", flush=True)
        try:
            final = train_run(ds, arm, seed, prep[ds]["yaml"], device, workers)
            res = evaluate(final, ds, arm, seed, prep, device)
            compact = {k: ({m: round(x, 5) for m, x in v.items()} if isinstance(v, dict) and "map50" in v else v)
                       for k, v in res.items() if not k.startswith("per_class")}
            print("[result] " + json.dumps(compact, separators=(",", ":")), flush=True)
            print(f"[worker {device}] finished {tag}", flush=True)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"[worker {device}] FAILED {tag}: {e}", flush=True)

def carry_over():
    """copy finished runs (eval.json + small files) from an attached earlier output, folder or zip"""
    if not Path(INPUT_ROOT).exists(): return
    pat = re.compile(r"(?:^|/)exp3/(runs/[^/]+/[^/]+)/(.+)$")
    n = 0
    def take(rel_run, rest, data):
        nonlocal n
        dst = OUT / rel_run / rest
        if (OUT / rel_run / "eval.json").exists() and rest == "eval.json": return
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists(): dst.write_bytes(data); n += rest == "eval.json"
    for f in Path(INPUT_ROOT).rglob("*"):
        if not f.is_file(): continue
        s = str(f)
        m = pat.search(s)
        if m and not s.endswith(".pt"):
            take(m.group(1), m.group(2), f.read_bytes())
        elif f.suffix == ".zip" and ("exp3" in f.name or f.name == "_output_.zip"):
            try:
                with zipfile.ZipFile(f) as z:
                    for name in z.namelist():
                        mm = pat.search(name)
                        if mm and not name.endswith(".pt") and not name.endswith("/"):
                            take(mm.group(1), mm.group(2), z.read(name))
            except zipfile.BadZipFile:
                pass
    # a run only counts as finished if its eval.json arrived; drop partial folders
    for d in (OUT / "runs").glob("*/*") if (OUT / "runs").exists() else []:
        if not (d / "eval.json").exists(): shutil.rmtree(d, ignore_errors=True)
    if n: print(f"[carry-over] {n} finished runs taken from attached input", flush=True)

def summarize(job):
    rows = [json.loads(p.read_text()) for p in OUT.glob("runs/*/*/eval.json")]
    recs = []
    for r in rows:
        for k, v in r.items():
            if isinstance(v, dict) and "map50" in v:
                recs.append(dict(dataset=r["dataset"], config=r["config"], seed=r["seed"], split=k, map50=v["map50"] * 100,
                                 map=v["map"] * 100, p=v["p"] * 100, r=v["r"] * 100, ms=v["ms_inference"], train_h=r["train_hours"]))
    if not recs: print("no results yet"); return
    df = pd.DataFrame(recs); df.to_csv(OUT / f"all_results_long_{job}.csv", index=False)
    agg = df.groupby(["dataset", "split", "config"]).agg(map50_mean=("map50", "mean"), map50_sd=("map50", "std"),
                                                         map_mean=("map", "mean"), map_sd=("map", "std"), n=("seed", "nunique")).round(2)
    with pd.option_context("display.max_rows", 2000, "display.width", 220):
        print(agg.to_string())
        print("\nPER-SEED RESULTS"); print(df.sort_values(["dataset", "config", "seed", "split"]).round(3).to_csv(index=False))

def keep_weights(job):
    dst = OUT.parent / f"exp3_{job}_weights"
    for f in OUT.glob("runs/*/*/final.pt"):
        d = dst / f.parent.parent.name; d.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, d / f"{f.parent.name}.pt")
    if dst.exists():
        shutil.make_archive(str(dst), "zip", str(dst)); shutil.rmtree(dst)

def cleanup(keep):
    for p in list(OUT.parent.iterdir()):
        if p.name in keep: continue
        try: shutil.rmtree(p) if p.is_dir() else p.unlink()
        except Exception as e: print("[cleanup] could not remove", p, e)
    print("[cleanup] kept:", sorted(p.name for p in OUT.parent.iterdir()), flush=True)

def main(job):
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("EXP_START", str(time.time()))
    environment_info(job)
    carry_over()
    shutil.rmtree(OUT / "claims", ignore_errors=True)
    print(f"Job {job}: {len(task_list(job))} runs planned. Preparing data ...", flush=True)
    prep = prepare(job)
    try:
        import torch; n_gpu = torch.cuda.device_count()
    except Exception:
        n_gpu = 0
    devices = [str(i) for i in range(n_gpu)] or [os.environ.get("EXP_CPU_DEVICE", "cpu")]
    print(f"Launching {len(devices)} worker(s) on devices {devices}", flush=True)
    (OUT / "logs").mkdir(exist_ok=True)
    procs = []
    for d in devices:
        logf = open(OUT / "logs" / f"worker_{d}.log", "a")
        procs.append((subprocess.Popen([sys.executable, os.path.abspath(__file__), "--worker", "--job", job, "--device", d,
                                        "--n-workers", str(len(devices))], stdout=logf, stderr=subprocess.STDOUT,
                                       env=dict(os.environ)), logf, d))
    seen, last_beat = set(), time.time()
    def echo():
        for _, _, d in procs:
            for line in open(OUT / "logs" / f"worker_{d}.log", errors="ignore"):
                if (line.startswith(("[worker", "[result]")) or "Traceback" in line) and (d, line) not in seen:
                    seen.add((d, line)); print(line.rstrip(), flush=True)
    while any(p.poll() is None for p, _, _ in procs):
        time.sleep(60); echo()
        if time.time() - last_beat >= 1800:
            last_beat = time.time()
            print(f"[heartbeat] {(time.time() - float(os.environ['EXP_START'])) / 3600:.1f} h elapsed, "
                  f"{len(list(OUT.glob('runs/*/*/eval.json')))} runs finished", flush=True)
    for _, f, _ in procs: f.close()
    echo()
    try: latency_benchmark(job, prep, devices[0])
    except Exception as e: print("[latency] failed:", e)
    summarize(job)
    keep_weights(job)
    zpath = OUT.parent / f"exp3_{job}_results.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in OUT.rglob("*"):
            keep_img = f.suffix not in {".jpg", ".png"} or f.name.endswith("_examples.jpg")   # training plots made d2 425 MB
            if f.is_file() and keep_img and f.suffix in {".csv", ".json", ".jsonl", ".npy", ".npz", ".txt", ".gz", ".jpg", ".png", ".log", ".yaml"} \
                    and not any(x in f.parts for x in ("corrupted", "cctsdb_yolo", "d2split", "val", "claims")):
                z.write(f, f.relative_to(OUT.parent))
    if CLEANUP:
        cleanup({zpath.name, "exp3.py", f"exp3_{job}_weights.zip"})
    print(f"\nDone. Results: {zpath}", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--job", default=JOB)
    ap.add_argument("--device", default="0")
    ap.add_argument("--n-workers", type=int, default=1)
    a = ap.parse_args()
    if a.worker: worker(a.job, a.device, a.n_workers)
    else: main(a.job)
