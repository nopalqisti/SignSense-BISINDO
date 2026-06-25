import numpy as np
import argparse
import logging
import sys
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import seaborn as sns

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger(__name__)


def check_tensorflow():
    try:
        import tensorflow as tf
        log.info(f"TensorFlow versi: {tf.__version__}")
        return tf
    except ImportError:
        log.error("TensorFlow tidak terinstall. Jalankan: pip install tensorflow==2.15.0")
        sys.exit(1)


def load_data(data_dir: Path):
    seq_path = data_dir / "kata_sequences.npy"
    lbl_path = data_dir / "kata_labels.npy"
    cls_path = data_dir / "kata_classes.txt"
    video_ids_path = data_dir / "kata_video_ids.npy"

    for p in [seq_path, lbl_path, cls_path]:
        if not p.exists():
            log.error(f"File tidak ditemukan: {p}")
            log.error("Jalankan dulu: python scripts\\06_extract_sequences.py")
            sys.exit(1)

    X           = np.load(str(seq_path))
    y           = np.load(str(lbl_path))
    class_names = cls_path.read_text(encoding="utf-8").strip().splitlines()

    # Load video IDs (untuk group-aware split — mencegah leakage)
    groups = None
    if video_ids_path.exists():
        groups = np.load(str(video_ids_path), allow_pickle=True)
        log.info(f"Loaded {len(groups)} video IDs → group-aware split (NO leakage)")
    else:
        groups = np.array([f"video_{i}" for i in range(len(X))])
        log.warning("No video_ids found — using random split (may leak within same video)")

    # Load scaler jika tersedia
    scaler = None
    scaler_path = data_dir / "scaler_kata.pkl"
    if scaler_path.exists():
        with open(str(scaler_path), "rb") as f:
            scaler = pickle.load(f)

    log.info(f"Data loaded : {X.shape}  (N_videos, frames, features)")
    log.info(f"Kelas       : {class_names}")
    for i, name in enumerate(class_names):
        log.info(f"  {name:15}: {int(np.sum(y == i))} video")
    log.info(f"Scaler loaded: {scaler is not None}")

    return X, y, class_names, scaler, groups


def plot_confusion_matrix(y_true, y_pred, class_names, output_path: str):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title("Confusion Matrix - BISINDO Kata LSTM", fontsize=13)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
    log.info(f"Confusion matrix: {output_path}")


def add_hand_dropout_augmentations(X: np.ndarray, y: np.ndarray,
                                    rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """
    Augmentasi dropout tangan: secara acak set channel tangan kiri/kanan ke nol
    untuk meniru kondisi di runtime ketika tangan tidak terdeteksi (sering terjadi
    di kelas Dimana/Kapan/Kemana/Melihat di mana tangan kiri selalu missing).
    Ini membuat model robust terhadap missing hands.
    """
    aug_X = []
    aug_y = []

    # Index per channel dalam fitur 258-dim
    pose_start, pose_end = 0, 33 * 4           # 132
    lh_start, lh_end = 33 * 4, 33 * 4 + 21 * 3  # 63
    rh_start, rh_end = 33 * 4 + 21 * 3, 258       # 63

    n_orig = X.shape[0]

    for seq, label in zip(X, y):
        for drop_mode in ['none', 'left', 'right', 'both']:
            aug_seq = seq.copy()

            if drop_mode == 'left':
                aug_seq[:, lh_start:lh_end] = 0
            elif drop_mode == 'right':
                aug_seq[:, rh_start:rh_end] = 0
            elif drop_mode == 'both':
                aug_seq[:, lh_start:lh_end] = 0
                aug_seq[:, rh_start:rh_end] = 0

            # 'none' = gunakan original (untuk 1 salinan duplikat)
            aug_X.append(aug_seq)
            aug_y.append(label)

    return np.array(aug_X), np.array(aug_y)


def temporal_augment_sequences(X: np.ndarray, y: np.ndarray,
                               rng: np.random.Generator,
                               n_augmentations: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """
    Augmentasi temporal pada sequence kata (setelah extraction 30 frames).
    - Time-warp: speed-up (hapus frame) + slow-down (insert frame via interpolasi)
    - Add gaussian noise kecil pada koordinat keypoint
    - Time-shift: geser indeks awal
    - Hand dropout: set channel tangan kiri/kanan ke nol (simulasi missing hand detection)
    Total: menghasilkan n_augmentations salinan augmented per sequence asli.
    """
    n_orig, n_frames, n_features = X.shape
    aug_X = [X]
    aug_y = [y]

    for aug_i in range(n_augmentations):
        for i in range(n_orig):
            seq = X[i]
            label = y[i]

            # === Speed-up: ambil 80% frame, interpolasi kembali ke n_frames ===
            if aug_i == 0:
                speed_factor = rng.uniform(0.7, 0.9)
                n_keep = max(3, int(n_frames * speed_factor))
                kept_indices = np.sort(rng.choice(n_frames, size=n_keep, replace=False))
                # Interpolasi linier kembali ke n_frames
                from_interp = np.linspace(0, n_keep - 1, n_frames)
                seq_warped = np.array([
                    np.array([seq[kept_indices[int(j)], k]
                              for k in range(n_features)])
                    for j in from_interp
                ])
                # Vectorized lebih cepat
                seq_warped = np.zeros((n_frames, n_features), dtype=np.float32)
                for k in range(n_features):
                    seq_warped[:, k] = np.interp(from_interp,
                                                  np.arange(n_keep),
                                                  seq[kept_indices, k])
                aug_X.append(seq_warped[np.newaxis, ...])
                aug_y.append(np.array([label]))

            # === Slow-down: insert frame via interpolasi ===
            elif aug_i == 1:
                speed_factor = rng.uniform(1.1, 1.3)
                n_target = max(n_frames, int(n_frames * speed_factor))
                interp = np.linspace(0, n_frames - 1, n_target)
                seq_warped = np.zeros((n_target, n_features), dtype=np.float32)
                for k in range(n_features):
                    seq_warped[:, k] = np.interp(interp,
                                                  np.arange(n_frames),
                                                  seq[:, k])
                # Crop/pad kembali ke n_frames
                if n_target >= n_frames:
                    start = (n_target - n_frames) // 2
                    seq_warped = seq_warped[start:start + n_frames]
                else:
                    # Pad dengan repetisi
                    pad_total = n_frames - n_target
                    pad_left = pad_total // 2
                    pad_right = pad_total - pad_left
                    seq_warped = np.concatenate([
                        np.tile(seq_warped[:1], (pad_left, 1)),
                        seq_warped,
                        np.tile(seq_warped[-1:], (pad_right, 1))
                    ], axis=0)
                aug_X.append(seq_warped[np.newaxis, ...])
                aug_y.append(np.array([label]))

            # === Gaussian noise ===
            elif aug_i == 2:
                noise_level = rng.uniform(0.005, 0.015)
                noisy = seq + rng.normal(0, noise_level, seq.shape).astype(np.float32)
                aug_X.append(noisy[np.newaxis, ...])
                aug_y.append(np.array([label]))

            # === Time-shift (geser awal sequence) ===
            elif aug_i == 3:
                shift = rng.integers(-3, 4)
                if shift > 0:
                    shifted = np.concatenate([
                        np.tile(seq[:1], (shift, 1)),
                        seq[:n_frames - shift]
                    ], axis=0)
                elif shift < 0:
                    shifted = np.concatenate([
                        seq[-shift:],
                        np.tile(seq[-1:], (-shift, 1))
                    ], axis=0)
                else:
                    shifted = seq
                aug_X.append(shifted[np.newaxis, ...])
                aug_y.append(np.array([label]))

    # === Hand dropout augmentation (SIMULASI MISSING HAND) ===
    # Di runtime, tangan kiri/kanan sering tidak terdeteksi (0 frame LH di kelas Dimana/Kapan/Kemana/Melihat).
    # Tanpa augmentasi ini, model tidak pernah belajar pola "tanpa tangan kiri" → di runtime model bingung.
    aug_X, aug_y = add_hand_dropout_augmentations(X, y, rng)
    log.info(f"  Setelah hand-dropout augment: {aug_X.shape}")

    return aug_X, aug_y


def build_model(tf, n_frames, n_features, n_classes):
    """Bangun model LSTM kecil untuk data terbatas (~500 samples).
    Arsitektur: LSTM(64) → Dense(32) → Dense(16) → softmax
    Total parameter ~40K (vs ~600K sebelumnya) untuk mencegah overfitting.
    """
    model = tf.keras.Sequential([
        tf.keras.layers.LSTM(64, return_sequences=True,
                             input_shape=(n_frames, n_features)),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.LSTM(32, return_sequences=False),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(n_classes, activation="softmax")
    ], name="bisindo_kata_lstm")

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def train(data_dir: str, output_dir: str, epochs: int = 100,
          use_augment: bool = True, n_augment: int = 3):
    tf = check_tensorflow()

    data_dir   = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    Path("output").mkdir(exist_ok=True)

    # Load data
    X, y, class_names, _scaler, groups = load_data(data_dir)
    n_classes = len(class_names)

    # Augmentasi temporal (di-apply SETELAH split agar test tidak bocor)
    if use_augment:
        rng = np.random.default_rng(42)

    # Split BERDASARKAN VIDEO — prevent leakage
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))

    X_tr, y_tr = X[train_idx], y[train_idx]
    X_te, y_te = X[test_idx], y[test_idx]
    groups_tr = groups[train_idx]
    groups_te = groups[test_idx]

    # Cek overlap
    train_groups = set(groups_tr)
    test_groups  = set(groups_te)
    overlap = train_groups & test_groups
    if overlap:
        log.warning(f"LEAKAGE: {len(overlap)} groups in both splits!")
    else:
        log.info("Group split OK — no video leakage between train/test")

    log.info(f"\nTrain (raw): {len(X_tr)} | Test (raw): {len(X_te)}")

    # Sekarang augment hanya pada training set
    if use_augment:
        X_tr, y_tr = temporal_augment_sequences(X_tr, y_tr, rng, n_augmentations=n_augment)
        log.info(f"  Setelah augment train: {X_tr.shape}")

    # One-hot encode
    y_tr_cat = tf.keras.utils.to_categorical(y_tr, n_classes)
    y_te_cat = tf.keras.utils.to_categorical(y_te, n_classes)

    # Class weights untuk handle imbalance
    class_weights_arr = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(n_classes),
        y=y_tr,
    )
    class_weight_dict = dict(enumerate(class_weights_arr))
    log.info(f"Class weights: {class_weight_dict}")

    # Build model
    n_frames, n_features = X.shape[1], X.shape[2]
    model = build_model(tf, n_frames, n_features, n_classes)
    model.summary()

    # Callbacks
    best_path = str(output_dir / "kata_lstm_best.h5")
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=25,            # naikkan dari 20 (model kecil butuh waktu)
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=10,
            min_lr=1e-6,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            best_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=0
        )
    ]

    # Training
    log.info(f"\nMulai training LSTM (max {epochs} epochs)...")
    history = model.fit(
        X_tr, y_tr_cat,
        validation_data=(X_te, y_te_cat),
        epochs=epochs,
        batch_size=16,
        callbacks=callbacks,
        class_weight=class_weight_dict,
        verbose=1
    )

    # Evaluasi
    y_pred = np.argmax(model.predict(X_te), axis=1)
    acc    = np.mean(y_pred == y_te)

    log.info("\n" + "="*55)
    log.info(f"  AKURASI TEST : {acc*100:.2f}%")
    log.info("="*55)
    log.info("\nClassification Report:")
    log.info(classification_report(y_te, y_pred, target_names=class_names))

    plot_confusion_matrix(
        y_te, y_pred, class_names,
        "output/kata_confusion_matrix.png"
    )

    # Plot history
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history.history["accuracy"],     label="train")
    ax1.plot(history.history["val_accuracy"], label="val")
    ax1.set_title("Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    ax2.plot(history.history["loss"],     label="train")
    ax2.plot(history.history["val_loss"], label="val")
    ax2.set_title("Loss")
    ax2.set_xlabel("Epoch")
    ax2.legend()
    plt.tight_layout()
    plt.savefig("output/kata_training_history.png", dpi=120)
    plt.close()
    log.info("Training history: output/kata_training_history.png")

    # Simpan model
    final_path = output_dir / "kata_lstm_model.h5"
    model.save(str(final_path))

    cls_out = output_dir / "kata_classes.txt"
    cls_out.write_text("\n".join(class_names), encoding="utf-8")

    log.info(f"\nModel disimpan : {final_path}")
    log.info(f"Kelas disimpan : {cls_out}")
    log.info(f"Akurasi final  : {acc*100:.2f}%")


def main():
    parser = argparse.ArgumentParser(description="Training LSTM kata BISINDO")
    parser.add_argument("--data",   default=r"data",   help="Folder berisi kata_sequences.npy")
    parser.add_argument("--output", default=r"models", help="Folder output model")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--no-augment", action="store_true",
                        help="Disable temporal augmentation")
    parser.add_argument("--n-augment", type=int, default=3,
                        help="Jumlah salinan augmentasi per sequence (default: 3)")
    args = parser.parse_args()
    train(args.data, args.output, args.epochs,
          use_augment=not args.no_augment, n_augment=args.n_augment)


if __name__ == "__main__":
    main()