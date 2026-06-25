import csv
import argparse
import logging
import sys
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path
from tqdm import tqdm

# Logging
Path("../output").mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("../output/extraction.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)
log = logging.getLogger(__name__)

# Konstanta
mp_hands      = mp.solutions.hands
IMAGE_EXTS    = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CSV_HEADER    = ["label"] + [coord + str(i)
                              for i in range(21)
                              for coord in ("x", "y", "z")]


# ══════════════════════════════════════════════════════════════════════════════
#  EKSTRAKSI LANDMARK SATU GAMBAR
# ══════════════════════════════════════════════════════════════════════════════

def extract_landmarks(image_path: Path, hands_detector) -> list | None:
    """
    Baca gambar → deteksi tangan → return list 63 float (x,y,z × 21 titik).
    Koordinat dinormalisasi:
      1. Relatif terhadap wrist (titik 0) → menghilangkan posisi global di frame
      2. Dibatasi oleh median jarak landmark ke wrist → menghilangkan ukuran relatif (jarak tangan ke kamera)

    Return None jika gambar rusak atau tangan tidak terdeteksi.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        log.debug(f"Gagal baca: {image_path}")
        return None

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result  = hands_detector.process(img_rgb)

    if not result.multi_hand_landmarks:
        return None

    hand = result.multi_hand_landmarks[0]           # Ambil tangan pertama
    wrist = hand.landmark[0]                        # Titik 0 = pergelangan

    # Tahap 1: wrist-relative normalization
    raw_coords = []
    for lm in hand.landmark:
        raw_coords.extend([
            lm.x - wrist.x,   # relatif x
            lm.y - wrist.y,   # relatif y
            lm.z - wrist.z,   # relatif z (depth)
        ])

    # Tahap 2: scale normalization (bagi dengan median jarak ke wrist)
    distances = [np.sqrt(raw_coords[i]**2 + raw_coords[i+1]**2 + raw_coords[i+2]**2)
                 for i in range(0, len(raw_coords), 3)]
    median_dist = np.median(distances)

    if median_dist <= 1e-6:
        # Tangan terlalu kecil / landmark tertumpuk, abaikan sample ini
        return None

    flat = [v / median_dist for v in raw_coords]
    return flat                                     # 63 nilai (normalized)


# ══════════════════════════════════════════════════════════════════════════════
#  PROSES SATU SPLIT (train / val)
# ══════════════════════════════════════════════════════════════════════════════

def process_split(split_dir: Path, output_csv: Path, hands_detector) -> dict:
    """
    Loop semua subfolder (kelas) dalam split_dir.
    Tulis hasil ke output_csv.
    Return dict statistik.
    """
    # Kumpulkan semua kelas (nama folder)
    class_dirs = sorted([d for d in split_dir.iterdir() if d.is_dir()])
    if not class_dirs:
        log.warning(f"Tidak ada subfolder kelas di: {split_dir}")
        return {}

    class_names = [d.name for d in class_dirs]
    log.info(f"  Split : {split_dir.name}")
    log.info(f"  Kelas : {class_names}")

    stats = {
        "total": 0, "berhasil": 0, "gagal": 0,
        "per_kelas": {}
    }

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)

        for cls_dir in class_dirs:
            label = cls_dir.name
            images = [p for p in cls_dir.iterdir()
                      if p.is_file() and p.suffix.lower() in IMAGE_EXTS]

            ok = fail = 0
            for img_path in tqdm(images, desc=f"  {label:>3}", leave=False, unit="img"):
                stats["total"] += 1
                landmarks = extract_landmarks(img_path, hands_detector)
                if landmarks is not None:
                    writer.writerow([label] + landmarks)
                    ok   += 1
                    stats["berhasil"] += 1
                else:
                    fail += 1
                    stats["gagal"]   += 1

            stats["per_kelas"][label] = {"ok": ok, "fail": fail}
            pct = ok / max(ok + fail, 1) * 100
            log.info(f"    {label:>4}: {ok:>4} berhasil / {ok+fail:<4} total ({pct:.0f}%)")

    log.info(f"  → Disimpan: {output_csv}")
    return stats


# ══════════════════════════════════════════════════════════════════════════════
#  FUNGSI UTAMA
# ══════════════════════════════════════════════════════════════════════════════

def run(dataset_path: str, output_dir: str, use_val: bool = True):
    dataset_path = Path(dataset_path)
    output_dir   = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    images_root = dataset_path / "images"
    if not images_root.exists():
        # Fallback: mungkin user arahkan langsung ke root dataset
        images_root = dataset_path
    
    # Validasi folder train
    train_dir = images_root / "train"
    if not train_dir.exists():
        log.error(
            f"Folder train tidak ditemukan: {train_dir}\n"
            f"Pastikan path mengarah ke folder yang berisi 'images/train/'"
        )
        sys.exit(1)

    log.info("=" * 60)
    log.info("BISINDO Landmark Extractor")
    log.info("=" * 60)
    log.info(f"Dataset root : {dataset_path}")
    log.info(f"Images root  : {images_root}")
    log.info(f"Output dir   : {output_dir}")

    # ── MediaPipe sekali inisialisasi untuk semua gambar ──────────────────────
    with mp_hands.Hands(
        static_image_mode=True,          # Gambar statis, bukan video
        max_num_hands=2,
        min_detection_confidence=0.5,
        model_complexity=1               # 0=cepat, 1=akurat
    ) as hands:

        all_rows = []                    # Untuk file gabungan

        # ── Proses TRAIN ──────────────────────────────────────────────────────
        log.info("\n[1/2] Memproses split TRAIN ...")
        train_csv = output_dir / "landmarks_train.csv"
        stats_train = process_split(train_dir, train_csv, hands)

        # Baca kembali untuk gabungan
        with open(train_csv, encoding="utf-8") as f:
            all_rows += list(csv.reader(f))[1:]  # skip header

        # ── Proses VAL ────────────────────────────────────────────────────────
        val_dir = images_root / "val"
        stats_val = {}
        if use_val and val_dir.exists():
            log.info("\n[2/2] Memproses split VAL ...")
            val_csv = output_dir / "landmarks_val.csv"
            stats_val = process_split(val_dir, val_csv, hands)

            with open(val_csv, encoding="utf-8") as f:
                all_rows += list(csv.reader(f))[1:]
        else:
            log.info("\n[2/2] Folder val tidak ditemukan, dilewati.")

        # ── Tulis file gabungan ───────────────────────────────────────────────
        all_csv = output_dir / "landmarks_all.csv"
        with open(all_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADER)
            writer.writerows(all_rows)
        log.info(f"\n[✓] File gabungan: {all_csv} ({len(all_rows)} baris)")

    # ── Ringkasan Akhir ───────────────────────────────────────────────────────
    total_ok   = stats_train.get("berhasil", 0) + stats_val.get("berhasil", 0)
    total_fail = stats_train.get("gagal", 0)    + stats_val.get("gagal", 0)
    total_all  = total_ok + total_fail

    log.info("\n" + "=" * 60)
    log.info("RINGKASAN EKSTRAKSI")
    log.info("=" * 60)
    log.info(f"Total gambar diproses : {total_all}")
    log.info(f"Berhasil diekstrak    : {total_ok}  ({total_ok/max(total_all,1)*100:.1f}%)")
    log.info(f"Gagal (no hand)       : {total_fail}")
    log.info(f"File output:")
    log.info(f"  landmarks_train.csv → untuk training")
    log.info(f"  landmarks_val.csv   → untuk validasi")
    log.info(f"  landmarks_all.csv   → gabungan (pakai ini untuk training final)")
    log.info("=" * 60)

    # Peringatan jika success rate rendah
    if total_all > 0 and total_ok / total_all < 0.7:
        log.warning(
            "⚠️  Success rate < 70%! Kemungkinan penyebab:\n"
            "   - Gambar terlalu gelap / background kompleks\n"
            "   - Tangan terlalu kecil di frame\n"
            "   - Coba naikkan --confidence menjadi 0.3"
        )

    # Peringatan dataset tidak seimbang
    all_stats = {**stats_train.get("per_kelas", {})}
    for k, v in stats_val.get("per_kelas", {}).items():
        if k in all_stats:
            all_stats[k]["ok"] += v["ok"]
        else:
            all_stats[k] = v

    if all_stats:
        counts = [v["ok"] for v in all_stats.values()]
        mn, mx = min(counts), max(counts)
        if mx > mn * 2:
            log.warning(
                f"⚠️  Dataset tidak seimbang! Min={mn}, Max={mx}\n"
                "   Saat training nanti, gunakan class_weight='balanced'"
            )


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Ekstraksi MediaPipe Landmark dari dataset BISINDO"
    )
    parser.add_argument(
        "--dataset", required=True,
        help="Path ke folder bisindo/ (yang berisi images/ dan labels/)"
    )
    parser.add_argument(
        "--output", default="../data/",
        help="Folder output CSV (default: ../data/)"
    )
    parser.add_argument(
        "--no-val", action="store_true",
        help="Skip folder val (hanya proses train)"
    )
    parser.add_argument(
        "--confidence", type=float, default=0.5,
        help="Min detection confidence MediaPipe (default: 0.5)"
    )
    args = parser.parse_args()

    run(args.dataset, args.output, use_val=not args.no_val)


if __name__ == "__main__":
    main()