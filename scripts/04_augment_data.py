import cv2
import argparse
import logging
import sys
import numpy as np
from pathlib import Path
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def flip_horizontal(img):
    return cv2.flip(img, 1)


def rotate(img, angle):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def adjust_brightness(img, factor):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def zoom(img, scale):
    h, w = img.shape[:2]
    new_h, new_w = int(h * scale), int(w * scale)
    resized = cv2.resize(img, (new_w, new_h))
    if scale > 1.0:
        start_y = (new_h - h) // 2
        start_x = (new_w - w) // 2
        return resized[start_y:start_y+h, start_x:start_x+w]
    else:
        pad_y = (h - new_h) // 2
        pad_x = (w - new_w) // 2
        canvas = np.zeros_like(img)
        canvas[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = resized
        return canvas


def add_gaussian_noise(img, std=8.0):
    """Tambah Gaussian noise ringan ke gambar (simulasi noise kamera)."""
    noise = np.random.normal(0, std, img.shape).astype(np.float32)
    noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy


def zoom_jitter(img, base_scale, jitter):
    """Zoom dengan jitter random: base_scale ± jitter."""
    scale = base_scale + np.random.uniform(-jitter, jitter)
    return zoom(img, scale)


def augment_class(cls_dir: Path, multiplier: int = 3):
    """
    Augmentasi semua gambar di folder kelas.
    multiplier = berapa kali lipat data yang diinginkan.
    """
    images = [f for f in cls_dir.iterdir()
              if f.is_file() and f.suffix.lower() in IMAGE_EXTS
              and "_aug_" not in f.stem]

    if not images:
        log.warning(f"Tidak ada gambar di: {cls_dir}")
        return 0

    log.info(f"  Kelas {cls_dir.name}: {len(images)} gambar asli -> target {len(images) * multiplier}")

    # Daftar transformasi yang akan diterapkan bergantian
    # 2 transformasi baru ditambahkan: gaussian noise + zoom jitter
    transforms = [
        ("flip",       lambda img: flip_horizontal(img)),
        ("rot+10",     lambda img: rotate(img, 10)),
        ("rot-10",     lambda img: rotate(img, -10)),
        ("rot+15",     lambda img: rotate(img, 15)),
        ("rot-15",     lambda img: rotate(img, -15)),
        ("bright+",    lambda img: adjust_brightness(img, 1.3)),
        ("bright-",    lambda img: adjust_brightness(img, 0.75)),
        ("zoom+",      lambda img: zoom(img, 1.15)),
        ("zoom-",      lambda img: zoom(img, 0.85)),
        ("fliprot",    lambda img: rotate(flip_horizontal(img), 8)),
        ("gauss",      lambda img: add_gaussian_noise(img, std=6.0)),
        ("zoom_jit",   lambda img: zoom_jitter(img, 1.0, 0.15)),
    ]

    count = 0
    needed = len(images) * (multiplier - 1)
    transform_cycle = [transforms[i % len(transforms)] for i in range(needed)]

    for i, img_path in enumerate(tqdm(images, desc=f"  {cls_dir.name}", leave=False)):
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        # Tentukan transform untuk gambar ini
        tf_name, tf_fn = transform_cycle[i % len(transform_cycle)]

        aug_img = tf_fn(img)
        out_name = f"{img_path.stem}_aug_{tf_name}{img_path.suffix}"
        out_path = cls_dir / out_name
        cv2.imwrite(str(out_path), aug_img)
        count += 1

    return count


def run(dataset_path: str, target_classes: list, multiplier: int, splits: list):
    dataset_path = Path(dataset_path)
    images_root  = dataset_path / "images"
    if not images_root.exists():
        images_root = dataset_path

    total_added = 0

    for split in splits:
        split_dir = images_root / split
        if not split_dir.exists():
            continue

        log.info(f"\nProses split: {split}")

        for cls_name in target_classes:
            cls_dir = split_dir / cls_name.upper()
            if not cls_dir.exists():
                log.warning(f"  Folder tidak ditemukan: {cls_dir}")
                continue
            added = augment_class(cls_dir, multiplier)
            total_added += added
            log.info(f"    +{added} gambar augmentasi")

    log.info("\n" + "="*55)
    log.info(f"Total gambar ditambahkan : {total_added}")
    log.info("Langkah selanjutnya:")
    log.info("  1. Jalankan ulang ekstraksi landmark:")
    log.info("     python scripts\\01_extract_landmarks_final.py --dataset dataset\\bisindo")
    log.info("  2. Jalankan ulang training:")
    log.info("     python scripts\\02_train_model.py --data data\\landmarks_all.csv --output models\\")
    log.info("="*55)


def main():
    parser = argparse.ArgumentParser(description="Augmentasi data untuk huruf lemah BISINDO")
    parser.add_argument(
        "--dataset", required=True,
        help="Path ke folder bisindo (berisi images/)"
    )
    parser.add_argument(
        "--target", nargs="+",
        default=["A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
                 "K", "L", "M", "N", "O", "P", "R", "S", "T", "U",
                 "W", "X", "Y", "Z"],
        help="Daftar huruf yang akan diaugmentasi (default: SEMUA 24 huruf, kecuali Q yang sering bentrok dengan J)"
    )
    parser.add_argument(
        "--multiplier", type=int, default=3,
        help="Berapa kali lipat data yang diinginkan (default: 3)"
    )
    parser.add_argument(
        "--splits", nargs="+", default=["train", "val"],
        help="Split yang diproses (default: train val)"
    )
    args = parser.parse_args()

    log.info("="*55)
    log.info("BISINDO Data Augmentation")
    log.info("="*55)
    log.info(f"Dataset   : {args.dataset}")
    log.info(f"Target    : {args.target}")
    log.info(f"Multiplier: {args.multiplier}x")

    run(args.dataset, args.target, args.multiplier, args.splits)


if __name__ == "__main__":
    main()
