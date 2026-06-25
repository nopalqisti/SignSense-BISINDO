import cv2
import argparse
import sys
import time
from pathlib import Path
from datetime import datetime

# ─── Konfigurasi ──────────────────────────────────────────────────────────────
DIGITS          = [str(i) for i in range(10)]   # ['0','1',...,'9']
TARGET_TRAIN    = 200    # target gambar per angka di train
TARGET_VAL      = 50     # target gambar per angka di val
HOLD_INTERVAL   = 0.15   # jeda antar foto saat mode hold (detik)

WHITE = (255, 255, 255)
GRAY  = (180, 180, 180)
DARK  = (30,  30,  30)
GREEN = (0,   200, 80)
RED   = (0,   60,  220)
DIM   = (100, 100, 100)


# ─── Helper ───────────────────────────────────────────────────────────────────

def count_existing(folder: Path) -> int:
    if not folder.exists():
        return 0
    return sum(1 for f in folder.iterdir()
               if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"})


def make_dirs(dataset_path: Path, digit: str):
    train_dir = dataset_path / "images" / "train" / digit
    val_dir   = dataset_path / "images" / "val"   / digit
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    return train_dir, val_dir


def save_image(frame, folder: Path, digit: str, count: int) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    filename = f"digit_{digit}_{count:04d}.jpg"
    path = folder / filename
    cv2.imwrite(str(path), frame)
    return path


def draw_ui(frame, digit: str, digit_idx: int,
            count_train: int, count_val: int,
            is_hold: bool, split: str, flash: bool):
    h, w = frame.shape[:2]

    # Panel atas
    cv2.rectangle(frame, (0, 0), (w, 90), DARK, -1)

    # Angka besar di tengah
    label = f"Angka : {digit}"
    (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 1.6, 2)
    cv2.putText(frame, label, (w//2 - tw//2, 55),
                cv2.FONT_HERSHEY_DUPLEX, 1.6, GREEN, 2, cv2.LINE_AA)

    # Progress digit
    prog = f"{digit_idx + 1} / {len(DIGITS)}"
    cv2.putText(frame, prog, (15, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, GRAY, 1)

    # Split aktif
    split_color = (0, 180, 60) if split == "train" else (0, 180, 220)
    cv2.putText(frame, f"Split: {split}", (w - 130, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, split_color, 1)

    # Flash saat capture
    if flash:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (255, 255, 255), -1)
        cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

    # Indikator HOLD
    if is_hold:
        cv2.rectangle(frame, (0, 88), (w, 100), (0, 0, 180), -1)
        cv2.putText(frame, "HOLD - merekam otomatis...",
                    (15, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.38, WHITE, 1)

    # Panel bawah
    panel_h = 110
    cv2.rectangle(frame, (0, h - panel_h), (w, h), DARK, -1)
    cv2.line(frame, (0, h - panel_h), (w, h - panel_h), (60, 60, 60), 1)

    # Progress bar train
    bar_w_area = w - 40
    pct_train = min(count_train / TARGET_TRAIN, 1.0)
    pct_val   = min(count_val   / TARGET_VAL,   1.0)

    cv2.putText(frame, f"Train: {count_train}/{TARGET_TRAIN}",
                (20, h - panel_h + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, GRAY, 1)
    cv2.rectangle(frame, (20, h - panel_h + 28), (w - 20, h - panel_h + 38),
                  (55, 55, 55), -1)
    cv2.rectangle(frame, (20, h - panel_h + 28),
                  (20 + int(bar_w_area * pct_train), h - panel_h + 38),
                  (0, 180, 60), -1)

    cv2.putText(frame, f"Val  : {count_val}/{TARGET_VAL}",
                (20, h - panel_h + 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, GRAY, 1)
    cv2.rectangle(frame, (20, h - panel_h + 64), (w - 20, h - panel_h + 74),
                  (55, 55, 55), -1)
    cv2.rectangle(frame, (20, h - panel_h + 64),
                  (20 + int(bar_w_area * pct_val), h - panel_h + 74),
                  (0, 160, 210), -1)

    # Status selesai
    if count_train >= TARGET_TRAIN and count_val >= TARGET_VAL:
        cv2.putText(frame, "Selesai! Tekan N untuk lanjut.",
                    (20, h - panel_h + 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 1)
    elif count_train >= TARGET_TRAIN:
        cv2.putText(frame, "Train selesai. Tekan T untuk switch ke Val.",
                    (20, h - panel_h + 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 220), 1)

    # Kontrol
    controls = [
        ("SPACE", "Foto"),
        ("H",     "Hold"),
        ("S",     "Stop"),
        ("T",     "Train/Val"),
        ("N",     "Lanjut"),
        ("B",     "Kembali"),
        ("Q",     "Keluar"),
    ]
    for i, (key, desc) in enumerate(controls):
        x = 8 + i * (w // len(controls))
        cv2.putText(frame, f"[{key}]", (x, h - 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (140, 140, 140), 1)
        cv2.putText(frame, desc, (x, h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, DIM, 1)

    return frame


# ─── Fungsi Utama ─────────────────────────────────────────────────────────────

def run(dataset_path: str, camera_id: int):
    dataset_path = Path(dataset_path)

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"[ERROR] Kamera {camera_id} tidak bisa dibuka.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 800)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    digit_idx  = 0
    split      = "train"   # mulai dari train
    is_hold    = False
    last_hold  = 0.0
    flash      = False
    flash_time = 0.0

    print("Kamera aktif. Mulai merekam dataset angka BISINDO.")
    print(f"Target: {TARGET_TRAIN} gambar/angka (train) + {TARGET_VAL} gambar/angka (val)")
    print("Kontrol: SPACE=foto | H=hold | S=stop | T=train/val | N=lanjut | B=kembali | Q=keluar\n")

    while digit_idx < len(DIGITS):
        digit = DIGITS[digit_idx]
        train_dir, val_dir = make_dirs(dataset_path, digit)
        save_dir = train_dir if split == "train" else val_dir

        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)

        count_train = count_existing(train_dir)
        count_val   = count_existing(val_dir)
        count_cur   = count_train if split == "train" else count_val
        target_cur  = TARGET_TRAIN if split == "train" else TARGET_VAL

        # Simpan frame BERSIH (sebelum draw_ui) untuk dataset
        clean_frame = frame.copy()

        # Flash timer
        if flash and (time.time() - flash_time > 0.08):
            flash = False

        # Hold mode — auto capture pakai clean_frame
        if is_hold:
            now = time.time()
            if now - last_hold >= HOLD_INTERVAL and count_cur < target_cur:
                save_image(clean_frame, save_dir, digit, count_cur + 1)
                last_hold = now
                flash      = True
                flash_time = now
                count_train = count_existing(train_dir)
                count_val   = count_existing(val_dir)
                count_cur   = count_train if split == "train" else count_val

                # Auto stop jika target tercapai
                if count_cur >= target_cur:
                    is_hold = False
                    print(f"  [{digit}] {split} selesai ({count_cur} gambar)")

        frame = draw_ui(frame, digit, digit_idx,
                        count_train, count_val, is_hold, split, flash)

        cv2.imshow("BISINDO - Perekaman Dataset Angka", frame)

        key = cv2.waitKey(10) & 0xFF   # 10ms agar keypress lebih responsif

        if key == ord("q"):
            break

        elif key == ord(" "):
            # Manual capture satu foto pakai clean_frame
            count_cur = count_existing(save_dir)
            if count_cur < target_cur:
                save_image(clean_frame, save_dir, digit, count_cur + 1)
                flash      = True
                flash_time = time.time()
                print(f"  [{digit}/{split}] {count_cur + 1} gambar")

        elif key == ord("h"):
            is_hold = True
            print(f"  [{digit}/{split}] Hold mode aktif")

        elif key == ord("s"):
            is_hold = False
            print(f"  [{digit}/{split}] Hold mode berhenti")

        elif key == ord("t"):
            # Toggle train/val
            is_hold = False
            split = "val" if split == "train" else "train"
            print(f"  Ganti ke split: {split}")

        elif key == ord("n"):
            # Lanjut angka berikutnya
            is_hold = False
            count_t = count_existing(train_dir)
            count_v = count_existing(val_dir)
            print(f"  [{digit}] Train: {count_t} | Val: {count_v} -> lanjut ke angka berikutnya")
            digit_idx += 1
            split = "train"

        elif key == ord("b"):
            # Kembali ke angka sebelumnya
            is_hold = False
            if digit_idx > 0:
                digit_idx -= 1
                split = "train"
                print(f"  Kembali ke angka: {DIGITS[digit_idx]}")

    cap.release()
    cv2.destroyAllWindows()

    # Ringkasan akhir
    print("\n" + "="*50)
    print("RINGKASAN HASIL PEREKAMAN")
    print("="*50)
    total_train = total_val = 0
    for d in DIGITS:
        t_dir = dataset_path / "images" / "train" / d
        v_dir = dataset_path / "images" / "val"   / d
        ct    = count_existing(t_dir)
        cv    = count_existing(v_dir)
        total_train += ct
        total_val   += cv
        status = "selesai" if ct >= TARGET_TRAIN and cv >= TARGET_VAL else "belum selesai"
        print(f"  Angka {d}: train={ct:>3}  val={cv:>3}  [{status}]")

    print(f"\nTotal train : {total_train}")
    print(f"Total val   : {total_val}")
    print("\nLangkah selanjutnya:")
    print("  1. python scripts\\01_extract_landmarks_final.py --dataset dataset\\bisindo")
    print("  2. python scripts\\02_train_model.py --data data\\landmarks_all.csv --output models\\ --smote")
    print("="*50)


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Perekaman dataset angka BISINDO")
    parser.add_argument("--dataset", default=r"dataset\bisindo",
                        help="Path ke folder bisindo (berisi images/)")
    parser.add_argument("--camera", type=int, default=0,
                        help="ID kamera (default: 0)")
    parser.add_argument("--target-train", type=int, default=200,
                        help="Target gambar per angka untuk train (default: 200)")
    parser.add_argument("--target-val", type=int, default=50,
                        help="Target gambar per angka untuk val (default: 50)")
    args = parser.parse_args()

    global TARGET_TRAIN, TARGET_VAL
    TARGET_TRAIN = args.target_train
    TARGET_VAL   = args.target_val

    run(args.dataset, args.camera)


if __name__ == "__main__":
    main()