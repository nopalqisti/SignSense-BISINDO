import cv2
import numpy as np
import argparse
import logging
import sys
import pickle
import mediapipe as mp
from pathlib import Path
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger(__name__)

mp_holistic = mp.solutions.holistic
N_FRAMES    = 30
N_POSE      = 33 * 4   # x, y, z, visibility
N_HAND      = 21 * 3   # x, y, z
N_FEATURES  = N_POSE + N_HAND + N_HAND  # 132 + 63 + 63 = 258


def extract_keypoints(results) -> np.ndarray:
    """
    Ekstrak semua keypoint dari hasil holistic.
    Pose di-normalisasi relatif terhadap pose landmark 0 (hidung, pusat wajah) —
    ini menghilangkan efek posisi global tubuh di frame. Tangan tetap memakai
    koordinat absolut (wrist di pose akan jadi referensi posisi).
    Jika bagian tubuh tidak terdeteksi, isi dengan nol.
    Return: array shape (258,)
    """
    # Pose: 33 landmark x (x, y, z, visibility) — relative terhadap hidung (idx 0)
    if results.pose_landmarks:
        nose = results.pose_landmarks.landmark[0]
        pose = []
        for lm in results.pose_landmarks.landmark:
            pose.extend([
                lm.x - nose.x,   # x relative ke hidung
                lm.y - nose.y,   # y relative ke hidung
                lm.z - nose.z,   # z relative ke hidung
                lm.visibility,
            ])
        pose = np.array(pose, dtype=np.float32)
    else:
        pose = np.zeros(N_POSE, dtype=np.float32)

    # Tangan kiri: 21 landmark x (x, y, z) — wrist-relative
    if results.left_hand_landmarks:
        lh_wrist = results.left_hand_landmarks.landmark[0]
        lh_raw = []
        for lm in results.left_hand_landmarks.landmark:
            lh_raw.extend([lm.x - lh_wrist.x, lm.y - lh_wrist.y, lm.z - lh_wrist.z])
        lh = np.array(lh_raw, dtype=np.float32)
    else:
        lh = np.zeros(N_HAND, dtype=np.float32)

    # Tangan kanan: 21 landmark x (x, y, z) — wrist-relative
    if results.right_hand_landmarks:
        rh_wrist = results.right_hand_landmarks.landmark[0]
        rh_raw = []
        for lm in results.right_hand_landmarks.landmark:
            rh_raw.extend([lm.x - rh_wrist.x, lm.y - rh_wrist.y, lm.z - rh_wrist.z])
        rh = np.array(rh_raw, dtype=np.float32)
    else:
        rh = np.zeros(N_HAND, dtype=np.float32)

    return np.concatenate([pose, lh, rh])  # (258,)


def extract_sequence_from_video(video_path: Path, holistic) -> np.ndarray | None:
    """
    Baca video -> ambil N_FRAMES frame merata -> ekstrak keypoint tiap frame.
    Return array shape (N_FRAMES, N_FEATURES) atau None jika gagal.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < 5:
        cap.release()
        return None

    # Pilih frame merata dari seluruh durasi
    indices = np.linspace(0, total_frames - 1, N_FRAMES, dtype=int)

    sequence = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            sequence.append(np.zeros(N_FEATURES))
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results   = holistic.process(frame_rgb)
        keypoints = extract_keypoints(results)
        sequence.append(keypoints)

    cap.release()

    seq_array = np.array(sequence, dtype=np.float32)  # (30, 258)

    # Tolak jika pose tidak terdeteksi di lebih dari 80% frame
    zero_frames = np.sum(np.all(seq_array[:, :N_POSE] == 0, axis=1))
    if zero_frames > N_FRAMES * 0.8:
        return None

    return seq_array


def run(dataset_path: str, output_dir: str):
    dataset_path = Path(dataset_path)
    output_dir   = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    class_dirs  = sorted([d for d in dataset_path.iterdir() if d.is_dir()])
    class_names = [d.name for d in class_dirs]

    log.info("="*55)
    log.info("Ekstraksi Sequence - MediaPipe HOLISTIC")
    log.info("="*55)
    log.info(f"Dataset   : {dataset_path}")
    log.info(f"Kelas     : {class_names}")
    log.info(f"Fitur/frame: {N_FEATURES} (pose={N_POSE}, tangan kiri={N_HAND}, kanan={N_HAND})")

    all_sequences = []
    all_labels    = []
    all_video_ids = []  # track video source for group-aware split

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as holistic:

        for cls_idx, cls_dir in enumerate(class_dirs):
            label  = cls_dir.name
            videos = sorted(cls_dir.glob("*.mp4"))
            ok = fail = 0

            for vid_idx, video_path in enumerate(tqdm(videos, desc=f"  {label:15}", leave=False)):
                seq = extract_sequence_from_video(video_path, holistic)
                if seq is not None:
                    # Ambil satu representative sequence per video
                    # Jika video panjang (>N_FRAMES), extract_sequence sudah potong jadi N_FRAMES frame
                    all_sequences.append(seq)
                    all_labels.append(cls_idx)
                    all_video_ids.append(f"{cls_dir.name}_{vid_idx:03d}")
                    ok += 1
                else:
                    fail += 1

            pct = ok / max(ok + fail, 1) * 100
            log.info(f"  {label:15}: {ok:>3}/{ok+fail:<3} berhasil ({pct:.0f}%)")

    if not all_sequences:
        log.error("Tidak ada sequence yang berhasil diekstrak.")
        sys.exit(1)

    X = np.array(all_sequences, dtype=np.float32)
    y = np.array(all_labels,    dtype=np.int32)

    # ── StandardScaler: fit pada data, transform semua data ─────────────────────
    log.info("\nMenerapkan StandardScaler pada fitur holistic...")
    n_frames_seq, n_features = X.shape[1], X.shape[2]
    X_flat = X.reshape(-1, n_features)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_flat).reshape(X.shape)
    log.info(f"  Scaler fitted on {X_flat.shape[0]} feature vectors ({n_features} features)")

    # Save scaled data
    seq_path = output_dir / "kata_sequences.npy"
    lbl_path = output_dir / "kata_labels.npy"
    cls_path = output_dir / "kata_classes.txt"
    scaler_path = output_dir / "scaler_kata.pkl"
    video_ids_path = output_dir / "kata_video_ids.npy"  # untuk group-aware split

    np.save(str(seq_path), X_scaled)
    np.save(str(lbl_path), y)
    np.save(str(video_ids_path), np.array(all_video_ids))
    cls_path.write_text("\n".join(class_names), encoding="utf-8")
    with open(str(scaler_path), "wb") as f:
        pickle.dump(scaler, f)
    log.info(f"  Scaler saved : {scaler_path}")
    log.info(f"  Scaled data  : {seq_path}")
    log.info(f"  Video IDs    : {video_ids_path}")

    log.info("\n" + "="*55)
    log.info("HASIL EKSTRAKSI")
    log.info("="*55)
    log.info(f"Total video    : {len(X)} (1 sequence/video, NO duplication)")
    log.info(f"Shape          : {X.shape}  (N_videos, frames, features)")
    log.info(f"Unique videos  : {len(set(all_video_ids))}  (semua unik → bisa split aman)")
    log.info(f"Per kelas      :")
    from collections import Counter
    for cname in class_names:
        cnt = sum(1 for v in all_video_ids if v.startswith(cname))
        log.info(f"  {cname:15}: {cnt} video")
    log.info(f"Output         : {output_dir}")
    log.info("Langkah selanjutnya:")
    log.info("  python scripts\\06_extract_sequences.py --dataset dataset\\dataset_kata --output data\\")
    log.info("  python scripts\\07_train_lstm.py --data data\\")


def main():
    parser = argparse.ArgumentParser(description="Ekstraksi sequence BISINDO dengan Holistic")
    parser.add_argument("--dataset", default=r"dataset\dataset_kata")
    parser.add_argument("--output",  default=r"data")
    parser.add_argument("--frames",  type=int, default=30)
    args = parser.parse_args()

    global N_FRAMES
    N_FRAMES = args.frames

    run(args.dataset, args.output)


if __name__ == "__main__":
    main()