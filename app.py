import base64
import io
import json
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel
from torchvision import models, transforms

# ===================== PATHS & CONFIG =====================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "mobilenet_ljk.pth"
MASTER_DIR = BASE_DIR / "data" / "master"
ROI_CONFIG_PATH = MASTER_DIR / "roi_config.json"
MASTER_IMG_PATH = MASTER_DIR / "master_kunci.jpg"
MASTER_KEY_PATH = MASTER_DIR / "master_key.json"

DATASET_DIR = BASE_DIR / "data" / "dataset"
DATASET_0_DIR = DATASET_DIR / "0_kosong"
DATASET_1_DIR = DATASET_DIR / "1_silang"
RAW_DATA_DIR = BASE_DIR / "data" / "raw_data"

OUTPUT_DIR = BASE_DIR / "output"
OVERLAY_DIR = OUTPUT_DIR / "overlays"
EXCEL_PATH = OUTPUT_DIR / "rekap_nilai.xlsx"
STATIC_DIR = BASE_DIR / "static"

for d in [MASTER_DIR, DATASET_0_DIR, DATASET_1_DIR, RAW_DATA_DIR, OVERLAY_DIR, STATIC_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Threshold probabilitas "Tanya Aku" (Human-in-the-Loop)
CONF_LOW = 0.30   # < 0.30 = yakin kosong
CONF_HIGH = 0.75  # >= 0.75 = yakin silang; 0.30 - 0.75 = ragu (tanya user)
MIN_HOMOGRAPHY_INLIERS = 15

OPTION_LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]

DEFAULT_ROI_CONFIG = {
    "crop_size": 96,
    "blocks": [
        {
            "id": "B1",
            "name": "Kolom 1",
            "rows": 15,
            "cols": 5,
            "skipFirstCol": False,
            "padX": 4,
            "padY": 4,
            "offX": 0,
            "offY": 0,
            "corners": [
                {"nx": 0.12, "ny": 0.15},
                {"nx": 0.48, "ny": 0.15},
                {"nx": 0.48, "ny": 0.85},
                {"nx": 0.12, "ny": 0.85},
            ],
        }
    ],
}


# ===================== LOAD MODEL =====================
def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


DEVICE = get_device()
MODEL = None
IMG_SIZE = 96
CLASSES = ["0_kosong", "1_silang"]

INFER_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_model():
    global MODEL, IMG_SIZE, CLASSES, INFER_TF
    if not MODEL_PATH.exists():
        print(f"[WARNING] Model belum ditemukan di {MODEL_PATH}")
        return
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
    CLASSES = ckpt.get("classes", ["0_kosong", "1_silang"])
    IMG_SIZE = int(ckpt.get("img_size", 96))

    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, len(CLASSES))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    MODEL = model

    INFER_TF = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    print(f"[OK] Model dimuat dari {MODEL_PATH} | Device: {DEVICE} | Classes: {CLASSES} | Size: {IMG_SIZE}")


load_model()

# ===================== FASTAPI APP =====================
app = FastAPI(title="OMR Scanner Local HTTPS")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

PENDING_SCANS: Dict[str, dict] = {}

MASTER_CACHE: Dict[str, Any] = {
    "mtime": 0.0,
    "bgr": None,
    "orb_scale": 1.0,
    "kp": None,
    "des": None,
}
ORB_FAST = cv2.ORB_create(nfeatures=1500)


def get_cached_master() -> Tuple[np.ndarray, float, Any, Any]:
    if not MASTER_IMG_PATH.exists():
        raise HTTPException(status_code=400, detail="Master kunci jawaban belum diupload.")
    mtime = MASTER_IMG_PATH.stat().st_mtime
    if MASTER_CACHE["bgr"] is None or MASTER_CACHE["mtime"] != mtime:
        bgr = cv2.imread(str(MASTER_IMG_PATH))
        if bgr is None:
            raise HTTPException(status_code=400, detail="master_kunci.jpg tidak dapat dibaca.")
        h, w = bgr.shape[:2]
        max_dim = 800
        scale = min(1.0, max_dim / max(h, w))
        small = cv2.resize(bgr, (int(w * scale), int(h * scale))) if scale < 1.0 else bgr
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        kp, des = ORB_FAST.detectAndCompute(gray, None)
        MASTER_CACHE.update({"mtime": mtime, "bgr": bgr, "orb_scale": scale, "kp": kp, "des": des})
    return MASTER_CACHE["bgr"], MASTER_CACHE["orb_scale"], MASTER_CACHE["kp"], MASTER_CACHE["des"]


# ===================== HELPERS: IMAGE & GEOMETRY =====================
def decode_image(file_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="File gambar tidak valid atau rusak.")
    return img


def encode_jpg_b64(img_bgr: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def load_roi_config(allow_default: bool = False) -> dict:
    if not ROI_CONFIG_PATH.exists() or ROI_CONFIG_PATH.stat().st_size == 0:
        if allow_default:
            return json.loads(json.dumps(DEFAULT_ROI_CONFIG))
        raise HTTPException(
            status_code=400,
            detail="Kotak ROI belum diatur. Atur kotak cek di Tab Master Kunci lalu simpan terlebih dahulu.",
        )
    try:
        with open(ROI_CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or not data.get("blocks"):
            raise ValueError("Blocks kosong")
        return data
    except Exception:
        if allow_default:
            return json.loads(json.dumps(DEFAULT_ROI_CONFIG))
        raise HTTPException(
            status_code=400,
            detail="File roi_config.json rusak/kosong. Silakan atur ulang kotak cek di Tab Master Kunci.",
        )


def save_roi_config(data: dict):
    with open(ROI_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_master_key() -> Optional[dict]:
    if not MASTER_KEY_PATH.exists() or MASTER_KEY_PATH.stat().st_size == 0:
        return None
    try:
        with open(MASTER_KEY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def save_master_key(data: dict):
    with open(MASTER_KEY_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def get_dataset_counts() -> Tuple[int, int]:
    c0 = len([f for f in DATASET_0_DIR.glob("*.png")])
    c1 = len([f for f in DATASET_1_DIR.glob("*.png")])
    return c0, c1


def get_raw_data_count() -> int:
    return len([f for f in RAW_DATA_DIR.glob("*.jpg")])


def save_raw_photo(img_bgr: np.ndarray, prefix: str = "photo") -> str:
    """Simpan foto mentah ke data/raw_data/ untuk kebutuhan development selanjutnya."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_prefix = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in prefix)[:40] or "photo"
    fname = f"{ts}_{safe_prefix}_{uuid.uuid4().hex[:6]}.jpg"
    cv2.imwrite(str(RAW_DATA_DIR / fname), img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return fname


def save_crops_to_dataset(
    analyzed: List[dict],
    final_answers: Dict[str, Optional[str]],
    manual_qnums: set,
    prefix: str,
) -> Dict[str, int]:
    """
    Simpan potongan kotak jawaban siswa ke data/dataset/0_kosong & 1_silang untuk re-training.
    Jika suatu nomor soal dicek manual (misal ada coretan batal), opsi lain yang tinta/prob-nya
    >= CONF_LOW TIDAK disimpan ke 0_kosong agar dataset kosong tetap bersih.
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    saved_0 = 0
    saved_1 = 0
    skipped = 0

    for item in analyzed:
        q_num = item["q_num"]
        q_str = str(q_num)
        jawab = final_answers.get(q_str)
        is_manual = q_num in manual_qnums
        crops = item.get("crops", {})
        probs = item.get("probs", {})

        for letter, pil_img in crops.items():
            fname = f"{ts}_{prefix}_Q{q_num:02d}_{letter}_{uuid.uuid4().hex[:4]}.png"
            if jawab == letter:
                pil_img.save(str(DATASET_1_DIR / fname))
                saved_1 += 1
            else:
                if is_manual and probs.get(letter, 0.0) >= CONF_LOW:
                    skipped += 1
                    continue
                pil_img.save(str(DATASET_0_DIR / fname))
                saved_0 += 1

    return {"saved_0": saved_0, "saved_1": saved_1, "skipped": skipped}


def align_student_to_master(
    student_bgr: np.ndarray,
    raise_on_fail: bool = True,
    min_inliers: int = MIN_HOMOGRAPHY_INLIERS,
) -> Tuple[Optional[np.ndarray], int, Optional[np.ndarray]]:
    master_bgr, scale_m, kp_m, des_m = get_cached_master()
    h_s, w_s = student_bgr.shape[:2]
    max_dim = 800
    scale_s = min(1.0, max_dim / max(h_s, w_s))
    small_s = cv2.resize(student_bgr, (int(w_s * scale_s), int(h_s * scale_s))) if scale_s < 1.0 else student_bgr
    gray_s = cv2.cvtColor(small_s, cv2.COLOR_BGR2GRAY)

    kp_s, des_s = ORB_FAST.detectAndCompute(gray_s, None)

    if des_m is None or des_s is None or len(kp_m) < 10 or len(kp_s) < 10:
        if raise_on_fail:
            raise HTTPException(status_code=422, detail="Fitur gambar terlalu sedikit/buram. Pastikan cahaya cukup.")
        return None, 0, None

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(des_s, des_m, k=2)

    good = []
    for pair in matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < 0.75 * n.distance:
                good.append(m)

    if len(good) < min_inliers:
        if raise_on_fail:
            raise HTTPException(
                status_code=422,
                detail=f"Posisi kertas kurang pas ({len(good)} titik cocok). Paskan dengan bayangan overlay lalu jepret ulang.",
            )
        return None, len(good), None

    src_pts = np.float32([kp_s[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_m[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H_small, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if H_small is None or mask is None:
        if raise_on_fail:
            raise HTTPException(status_code=422, detail="Gagal menghitung Homography. Coba foto lebih tegak lurus.")
        return None, 0, None

    inliers = int(mask.ravel().sum())
    if inliers < min_inliers:
        if raise_on_fail:
            raise HTTPException(
                status_code=422,
                detail=f"Alignment kurang akurat ({inliers} inliers). Pastikan seluruh tabel terlihat jelas.",
            )
        return None, inliers, None

    S_s = np.diag([scale_s, scale_s, 1.0])
    S_m_inv = np.diag([1.0 / scale_m, 1.0 / scale_m, 1.0])
    H_full = S_m_inv @ H_small @ S_s

    h_m, w_m = master_bgr.shape[:2]
    aligned = cv2.warpPerspective(student_bgr, H_full, (w_m, h_m), flags=cv2.INTER_LINEAR)
    return aligned, inliers, H_full


def get_block_homography(blk: dict, img_w: int, img_h: int) -> np.ndarray:
    corners = blk["corners"]
    dst_pts = np.float32([[c["nx"] * img_w, c["ny"] * img_h] for c in corners])
    src_pts = np.float32([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    return cv2.getPerspectiveTransform(src_pts, dst_pts)


def apply_h_pts(H: np.ndarray, uv_pts: List[Tuple[float, float]]) -> np.ndarray:
    arr = np.float32(uv_pts).reshape(-1, 1, 2)
    out = cv2.perspectiveTransform(arr, H).reshape(-1, 2)
    return out


def extract_questions_and_crops(img_bgr: np.ndarray, roi_cfg: dict, include_strips: bool = True) -> List[dict]:
    img_h, img_w = img_bgr.shape[:2]
    crop_size = int(roi_cfg.get("crop_size", IMG_SIZE))
    questions = []
    q_counter = 1

    for blk in roi_cfg.get("blocks", []):
        if len(blk.get("corners", [])) != 4:
            continue
        rows = int(blk["rows"])
        cols = int(blk["cols"])
        skip_first = bool(blk.get("skipFirstCol", False))
        start_col = 1 if skip_first else 0

        col_splits = blk.get("colSplits")
        if not col_splits or len(col_splits) != cols + 1:
            col_splits = [i / cols for i in range(cols + 1)]
        row_splits = blk.get("rowSplits")
        if not row_splits or len(row_splits) != rows + 1:
            row_splits = [i / rows for i in range(rows + 1)]

        pad_x = float(blk.get("padX", blk.get("pad", 4))) / 100.0
        pad_y = float(blk.get("padY", blk.get("pad", 4))) / 100.0
        off_x = float(blk.get("offX", 0)) / 100.0
        off_y = float(blk.get("offY", 0)) / 100.0

        H = get_block_homography(blk, img_w, img_h)

        for r in range(rows):
            r0, r1 = row_splits[r], row_splits[r + 1]
            rh = r1 - r0
            opts = []
            row_all_pts = []

            for c in range(start_col, cols):
                c0, c1 = col_splits[c], col_splits[c + 1]
                cw = c1 - c0
                u0 = c0 + cw * (pad_x + off_x)
                u1 = c1 - cw * (pad_x - off_x)
                v0 = r0 + rh * (pad_y + off_y)
                v1 = r1 - rh * (pad_y - off_y)

                quad = apply_h_pts(H, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
                row_all_pts.append(quad)

                dst_sq = np.float32([
                    [0, 0],
                    [crop_size - 1, 0],
                    [crop_size - 1, crop_size - 1],
                    [0, crop_size - 1],
                ])
                M_cell = cv2.getPerspectiveTransform(quad.astype(np.float32), dst_sq)
                cell_bgr = cv2.warpPerspective(img_bgr, M_cell, (crop_size, crop_size))
                cell_rgb = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2RGB)

                opt_idx = c - start_col
                letter = OPTION_LETTERS[opt_idx] if opt_idx < len(OPTION_LETTERS) else str(opt_idx + 1)
                opts.append({
                    "letter": letter,
                    "pil": Image.fromarray(cell_rgb),
                    "quad": quad,
                })

            if not row_all_pts:
                continue

            strip_b64 = ""
            if include_strips:
                all_pts = np.vstack(row_all_pts)
                rx0 = int(all_pts[:, 0].min())
                ry0 = int(all_pts[:, 1].min())
                rx1 = int(all_pts[:, 0].max())
                ry1 = int(all_pts[:, 1].max())
                row_h = max(16, ry1 - ry0)

                pad_left = max(24, int(row_h * 1.4))
                pad_right = max(18, int(row_h * 0.6))
                pad_v = max(16, int(row_h * 0.75))

                x_min = max(0, rx0 - pad_left)
                y_min = max(0, ry0 - pad_v)
                x_max = min(img_w, rx1 + pad_right)
                y_max = min(img_h, ry1 + pad_v)
                strip_bgr = img_bgr[y_min:y_max, x_min:x_max].copy()
                if strip_bgr.size > 0:
                    # Tandai area baris aktif agar langsung jelas saat konteks diperluas
                    cv2.rectangle(
                        strip_bgr,
                        (max(0, rx0 - x_min - 3), max(0, ry0 - y_min - 3)),
                        (min(strip_bgr.shape[1] - 1, rx1 - x_min + 3), min(strip_bgr.shape[0] - 1, ry1 - y_min + 3)),
                        (11, 158, 245),
                        2,
                    )
                    strip_b64 = encode_jpg_b64(strip_bgr, quality=90)

            questions.append({
                "q_num": q_counter,
                "block_name": blk.get("name", blk.get("id", "Blok")),
                "row_idx": r + 1,
                "options": opts,
                "row_strip_b64": strip_b64,
            })
            q_counter += 1

    return questions


def run_batch_inference(questions: List[dict], keep_crops: bool = False) -> List[dict]:
    if MODEL is None:
        raise HTTPException(
            status_code=500,
            detail=f"Model belum tersedia di {MODEL_PATH}. Pastikan mobilenet_ljk.pth sudah disalin.",
        )

    tensors = []
    index_map = []
    for qi, q in enumerate(questions):
        for oi, opt in enumerate(q["options"]):
            tensors.append(INFER_TF(opt["pil"]))
            index_map.append((qi, oi))

    if not tensors:
        return []

    batch = torch.stack(tensors).to(DEVICE)
    with torch.no_grad():
        logits = MODEL(batch)
        probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()

    for idx, (qi, oi) in enumerate(index_map):
        questions[qi]["options"][oi]["prob"] = float(probs[idx])

    results = []
    for q in questions:
        opts = q["options"]
        confident = [o for o in opts if o["prob"] >= CONF_HIGH]
        uncertain = [o for o in opts if CONF_LOW <= o["prob"] < CONF_HIGH]
        active = [o for o in opts if o["prob"] >= CONF_LOW]

        needs_review = False
        reason = ""
        predicted = None

        if len(active) > 1:
            needs_review = True
            letters = ", ".join(f"{o['letter']}({int(o['prob']*100)}%)" for o in active)
            reason = f"Terdeteksi >1 kotak terisi/ralat: {letters}"
            best = max(active, key=lambda o: o["prob"])
            predicted = best["letter"]
        elif len(uncertain) == 1:
            needs_review = True
            o = uncertain[0]
            reason = f"Kurang yakin pada opsi {o['letter']} ({int(o['prob']*100)}%)"
            predicted = o["letter"] if o["prob"] >= 0.5 else None
        elif len(confident) == 1:
            predicted = confident[0]["letter"]
        else:
            predicted = None

        entry = {
            "q_num": q["q_num"],
            "predicted": predicted,
            "needs_review": needs_review,
            "reason": reason,
            "row_strip_b64": q["row_strip_b64"],
            "probs": {o["letter"]: round(o["prob"], 4) for o in opts},
            "quads": {o["letter"]: o["quad"] for o in opts},
        }
        if needs_review:
            option_crops = {}
            for o in opts:
                bgr_crop = cv2.cvtColor(np.array(o["pil"]), cv2.COLOR_RGB2BGR)
                option_crops[o["letter"]] = encode_jpg_b64(bgr_crop, quality=90)
            entry["option_crops"] = option_crops
        if keep_crops:
            entry["crops"] = {o["letter"]: o["pil"] for o in opts}
        results.append(entry)

    return results


def evaluate_master_image(roi_cfg: dict) -> dict:
    if not MASTER_IMG_PATH.exists():
        return {"ok": True, "has_master": False, "total_questions": 0, "answers": {}, "review_items": []}

    img_bgr = cv2.imread(str(MASTER_IMG_PATH))
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="master_kunci.jpg tidak bisa dibaca.")

    questions = extract_questions_and_crops(img_bgr, roi_cfg, include_strips=True)
    analyzed = run_batch_inference(questions, keep_crops=False)

    answers = {str(a["q_num"]): a["predicted"] for a in analyzed}
    review_items = [
        {
            "q_num": a["q_num"],
            "predicted": a["predicted"],
            "reason": a["reason"],
            "row_strip_b64": a["row_strip_b64"],
            "options": list(a["probs"].keys()),
        }
        for a in analyzed
        if a["needs_review"] or a["predicted"] is None
    ]

    save_master_key({
        "updated_at": datetime.now().isoformat(),
        "answers": answers,
    })

    return {
        "ok": True,
        "has_master": True,
        "total_questions": len(analyzed),
        "answers": answers,
        "review_items": review_items,
    }


def draw_overlay_proof(
    aligned_bgr: np.ndarray,
    analyzed: List[dict],
    master_answers: Dict[str, Optional[str]],
    final_answers: Dict[str, Optional[str]],
    manual_qnums: set,
) -> Tuple[np.ndarray, dict]:
    vis = aligned_bgr.copy()
    benar = 0
    salah = 0
    kosong = 0
    total_kunci = 0
    detail_rows = []

    for item in analyzed:
        q_str = str(item["q_num"])
        kunci = master_answers.get(q_str)
        jawab = final_answers.get(q_str)
        quads = item["quads"]

        if kunci is not None:
            total_kunci += 1

        is_correct = (kunci is not None and jawab == kunci)
        if jawab is None:
            kosong += 1
        elif is_correct:
            benar += 1
        else:
            salah += 1

        if jawab and jawab in quads:
            pts = quads[jawab].astype(np.int32).reshape((-1, 1, 2))
            color = (34, 197, 94) if is_correct else (68, 68, 239)
            if item["q_num"] in manual_qnums:
                cv2.polylines(vis, [pts], True, (11, 158, 245), 4)
            cv2.polylines(vis, [pts], True, color, 2)

        if not is_correct and kunci and kunci in quads:
            pts_k = quads[kunci].astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts_k], True, (255, 180, 0), 2)

        detail_rows.append({
            "no": item["q_num"],
            "jawaban": jawab or "-",
            "kunci": kunci or "-",
            "benar": is_correct,
            "manual": item["q_num"] in manual_qnums,
        })

    skor = round((benar / total_kunci) * 100, 2) if total_kunci > 0 else 0.0
    summary = {
        "benar": benar,
        "salah": salah,
        "kosong": kosong,
        "total_soal": total_kunci,
        "skor": skor,
        "detail": detail_rows,
    }
    return vis, summary


def append_to_excel(student_name: str, summary: dict, manual_qnums: List[int], overlay_filename: str):
    row = {
        "Waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Nama Siswa": student_name,
        "Skor": summary["skor"],
        "Benar": summary["benar"],
        "Salah": summary["salah"],
        "Kosong": summary["kosong"],
        "Total Soal": summary["total_soal"],
        "Cek Manual (No Soal)": ", ".join(map(str, sorted(manual_qnums))) if manual_qnums else "-",
        "File Bukti": overlay_filename,
    }
    new_df = pd.DataFrame([row])
    if EXCEL_PATH.exists() and EXCEL_PATH.stat().st_size > 0:
        try:
            old_df = pd.read_excel(EXCEL_PATH, engine="openpyxl")
            df = pd.concat([old_df, new_df], ignore_index=True)
        except Exception:
            df = new_df
    else:
        df = new_df
    df.to_excel(EXCEL_PATH, index=False, engine="openpyxl")


# ===================== API ENDPOINTS =====================
@app.get("/")
def serve_index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/status")
def api_status():
    roi_ok = ROI_CONFIG_PATH.exists() and ROI_CONFIG_PATH.stat().st_size > 0
    master_key = load_master_key()
    ds_0, ds_1 = get_dataset_counts()
    return {
        "model_loaded": MODEL is not None,
        "device": str(DEVICE),
        "roi_ready": roi_ok,
        "master_image_ready": MASTER_IMG_PATH.exists() and MASTER_IMG_PATH.stat().st_size > 0,
        "master_key_ready": master_key is not None,
        "total_questions": len(master_key["answers"]) if master_key else 0,
        "dataset_0_count": ds_0,
        "dataset_1_count": ds_1,
        "raw_data_count": get_raw_data_count(),
    }


@app.get("/api/roi")
def api_get_roi():
    return load_roi_config(allow_default=True)


class SaveRoiReq(BaseModel):
    crop_size: int = 96
    blocks: List[Dict[str, Any]]
    reextract_master: bool = True


@app.post("/api/save-roi")
def api_save_roi(req: SaveRoiReq):
    roi_cfg = {"crop_size": req.crop_size, "blocks": req.blocks}
    save_roi_config(roi_cfg)
    if req.reextract_master and MASTER_IMG_PATH.exists():
        return evaluate_master_image(roi_cfg)
    return {"ok": True, "has_master": MASTER_IMG_PATH.exists(), "total_questions": 0, "answers": {}, "review_items": []}


@app.get("/api/master-image")
def api_get_master_image():
    if not MASTER_IMG_PATH.exists():
        raise HTTPException(status_code=404, detail="Master kunci jawaban belum diupload.")
    return FileResponse(str(MASTER_IMG_PATH), media_type="image/jpeg")


@app.get("/api/master-key")
def api_get_master_key():
    mk = load_master_key()
    if mk is None:
        return {"answers": {}}
    return mk


@app.post("/api/upload-master")
async def api_upload_master(file: UploadFile = File(...)):
    img_bgr = decode_image(await file.read())
    save_raw_photo(img_bgr, "master")
    cv2.imwrite(str(MASTER_IMG_PATH), img_bgr)
    MASTER_CACHE["mtime"] = 0.0

    roi_cfg = load_roi_config(allow_default=True)
    if not ROI_CONFIG_PATH.exists() or ROI_CONFIG_PATH.stat().st_size == 0:
        save_roi_config(roi_cfg)

    return evaluate_master_image(roi_cfg)


class SaveMasterKeyReq(BaseModel):
    answers: Dict[str, Optional[str]]


@app.post("/api/save-master-key")
def api_save_master_key(req: SaveMasterKeyReq):
    save_master_key({
        "updated_at": datetime.now().isoformat(),
        "answers": req.answers,
    })
    return {"ok": True, "total_questions": len(req.answers)}


@app.post("/api/scan")
async def api_scan_student(
    file: UploadFile = File(...),
    student_name: str = Form("Siswa"),
    use_alignment: bool = Form(True),
    save_to_dataset: bool = Form(True),
):
    student_bgr = decode_image(await file.read())
    clean_name_preview = student_name.strip() or "Siswa"
    save_raw_photo(student_bgr, f"scan_{clean_name_preview}")

    roi_cfg = load_roi_config(allow_default=False)
    master_key = load_master_key()
    if not MASTER_IMG_PATH.exists() or master_key is None:
        raise HTTPException(status_code=400, detail="Foto Master Kunci & atur kotaknya terlebih dahulu di Tab 2.")

    master_bgr, _, _, _ = get_cached_master()

    inliers = 0
    if use_alignment:
        aligned_bgr, inliers, _ = align_student_to_master(student_bgr, raise_on_fail=True)
    else:
        h_m, w_m = master_bgr.shape[:2]
        aligned_bgr = cv2.resize(student_bgr, (w_m, h_m))

    questions = extract_questions_and_crops(aligned_bgr, roi_cfg, include_strips=True)
    analyzed = run_batch_inference(questions, keep_crops=save_to_dataset)

    review_items = [
        {
            "q_num": a["q_num"],
            "predicted": a["predicted"],
            "reason": a["reason"],
            "row_strip_b64": a["row_strip_b64"],
            "options": list(a["probs"].keys()),
            "probs": a["probs"],
            "option_crops": a.get("option_crops", {}),
        }
        for a in analyzed
        if a["needs_review"]
    ]

    if review_items:
        scan_id = uuid.uuid4().hex[:10]
        PENDING_SCANS[scan_id] = {
            "student_name": student_name.strip() or "Siswa",
            "aligned_bgr": aligned_bgr,
            "analyzed": analyzed,
            "inliers": inliers,
            "save_to_dataset": save_to_dataset,
        }
        return {
            "status": "needs_review",
            "scan_id": scan_id,
            "student_name": student_name,
            "inliers": inliers,
            "review_items": review_items,
        }

    final_answers = {str(a["q_num"]): a["predicted"] for a in analyzed}
    vis_bgr, summary = draw_overlay_proof(
        aligned_bgr, analyzed, master_key["answers"], final_answers, set()
    )

    clean_name = student_name.strip() or "Siswa"
    safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in clean_name)
    fname = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{safe_name}.jpg"
    cv2.imwrite(str(OVERLAY_DIR / fname), vis_bgr)
    append_to_excel(clean_name, summary, [], fname)

    ds_saved = {"saved_0": 0, "saved_1": 0, "skipped": 0}
    if save_to_dataset:
        ds_saved = save_crops_to_dataset(analyzed, final_answers, set(), safe_name)

    return {
        "status": "done",
        "student_name": clean_name,
        "inliers": inliers,
        "summary": summary,
        "dataset_saved": ds_saved,
        "overlay_b64": encode_jpg_b64(vis_bgr, quality=82),
    }


class ConfirmScanReq(BaseModel):
    scan_id: str
    overrides: Dict[str, Optional[str]]


@app.post("/api/confirm-scan")
def api_confirm_scan(req: ConfirmScanReq):
    sess = PENDING_SCANS.pop(req.scan_id, None)
    if sess is None:
        raise HTTPException(status_code=404, detail="Sesi scan tidak ditemukan atau sudah kedaluwarsa.")

    master_key = load_master_key()
    analyzed = sess["analyzed"]
    final_answers = {str(a["q_num"]): a["predicted"] for a in analyzed}

    manual_qnums = set()
    for k, v in req.overrides.items():
        final_answers[str(k)] = v if v else None
        manual_qnums.add(int(k))

    vis_bgr, summary = draw_overlay_proof(
        sess["aligned_bgr"], analyzed, master_key["answers"], final_answers, manual_qnums
    )

    student_name = sess["student_name"]
    safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in student_name)
    fname = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{safe_name}.jpg"
    cv2.imwrite(str(OVERLAY_DIR / fname), vis_bgr)
    append_to_excel(student_name, summary, list(manual_qnums), fname)

    ds_saved = {"saved_0": 0, "saved_1": 0, "skipped": 0}
    if sess.get("save_to_dataset", True):
        ds_saved = save_crops_to_dataset(analyzed, final_answers, manual_qnums, safe_name)

    return {
        "status": "done",
        "student_name": student_name,
        "inliers": sess["inliers"],
        "summary": summary,
        "dataset_saved": ds_saved,
        "overlay_b64": encode_jpg_b64(vis_bgr, quality=82),
    }


@app.get("/api/rekap")
def api_rekap():
    ds_0, ds_1 = get_dataset_counts()
    rows = []
    if EXCEL_PATH.exists() and EXCEL_PATH.stat().st_size > 0:
        try:
            df = pd.read_excel(EXCEL_PATH, engine="openpyxl").fillna("-")
            rows = df.to_dict(orient="records")
        except Exception:
            rows = []
    return {
        "rows": rows,
        "dataset_0_count": ds_0,
        "dataset_1_count": ds_1,
        "raw_data_count": get_raw_data_count(),
    }


@app.get("/api/download-excel")
def api_download_excel():
    if not EXCEL_PATH.exists() or EXCEL_PATH.stat().st_size == 0:
        raise HTTPException(status_code=404, detail="Belum ada data rekap nilai.")
    return FileResponse(
        str(EXCEL_PATH),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename="rekap_nilai.xlsx",
    )


@app.get("/api/download-dataset")
def api_download_dataset():
    """Download semua potongan kotak yang terkumpul (0_kosong & 1_silang) sebagai ZIP untuk re-training di Colab."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in DATASET_0_DIR.glob("*.png"):
            zf.write(f, arcname=f"dataset_ljk/0_kosong/{f.name}")
        for f in DATASET_1_DIR.glob("*.png"):
            zf.write(f, arcname=f"dataset_ljk/1_silang/{f.name}")
        if ROI_CONFIG_PATH.exists() and ROI_CONFIG_PATH.stat().st_size > 0:
            zf.write(ROI_CONFIG_PATH, arcname="dataset_ljk/roi_config.json")
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=dataset_ljk_tambahan.zip"},
    )
