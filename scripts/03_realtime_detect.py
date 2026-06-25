import cv2
import pickle
import argparse
import sys
import numpy as np
import mediapipe as mp
from pathlib import Path
from collections import deque, Counter
from datetime import datetime

# ══════════════════════════════════════════════════════════════════════════════
#  KONSTANTA
# ══════════════════════════════════════════════════════════════════════════════
WHITE = (255, 255, 255)
GRAY  = (180, 180, 180)
DARK  = (30,  30,  30)
GREEN = (0,   210, 90)
DIM   = (100, 100, 100)
BLUE  = (200, 130, 0)

mp_hands    = mp.solutions.hands
mp_holistic = mp.solutions.holistic

BUFFER_SIZE          = 10
CONFIDENCE_THRESHOLD = 0.65
N_FRAMES             = 30
N_POSE               = 33 * 4
N_HAND               = 21 * 3
N_FEATURES_WORD      = N_POSE + N_HAND + N_HAND  # 258


def load_letter_model(models_dir):
    model_file = models_dir / "bisindo_mlp_model.pkl"
    if not model_file.exists():
        model_file = models_dir / "bisindo_rf_model.pkl"
    if not model_file.exists():
        print(f"[ERROR] Model huruf tidak ditemukan di: {models_dir}")
        sys.exit(1)
    with open(model_file, "rb") as f:
        model = pickle.load(f)
    with open(models_dir / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(models_dir / "label_encoder.pkl", "rb") as f:
        le = pickle.load(f)
    print(f"Model huruf/angka : {model_file.name}")
    return model, scaler, le


def load_word_model(models_dir):
    model_path = models_dir / "kata_lstm_model.h5"
    cls_path   = models_dir / "kata_classes.txt"
    if not model_path.exists() or not cls_path.exists():
        return None, None
    try:
        # Coba tf_keras dulu (TF 2.16+), lalu fallback ke tf.keras (TF <=2.15)
        try:
            import tf_keras as keras_compat
        except ImportError:
            import tensorflow as _tf
            keras_compat = _tf.keras
        model       = keras_compat.models.load_model(str(model_path), compile=False)
        class_names = cls_path.read_text(encoding="utf-8").strip().splitlines()
        print(f"Model kata        : {model_path.name}")
        print(f"Kelas kata        : {class_names}")
        return model, class_names
    except Exception as e:
        print(f"[WARNING] Model kata gagal dimuat: {e}")
        return None, None


def extract_holistic_keypoints(results) -> np.ndarray:
    """Ekstrak pose + tangan kiri + kanan dari hasil holistic.
    Normalisasi: pose nose-relative + tangan wrist-relative.
    """
    # Pose: 33 landmark x (x, y, z, visibility) — relative terhadap hidung (idx 0)
    if results.pose_landmarks:
        nose = results.pose_landmarks.landmark[0]
        pose = []
        for lm in results.pose_landmarks.landmark:
            pose.extend([
                lm.x - nose.x,
                lm.y - nose.y,
                lm.z - nose.z,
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

    return np.concatenate([pose, lh, rh])


class BISINDODetector:
    def __init__(self, models_dir: str):
        models_dir = Path(models_dir)

        self.letter_model, self.scaler, self.le = load_letter_model(models_dir)
        self.word_model, self.word_classes       = load_word_model(models_dir)

        # Load scaler untuk fitur holistic (kata)
        self.word_scaler = None
        scaler_path = models_dir / "scaler_kata.pkl"
        fallback_scaler_path = Path("data") / "scaler_kata.pkl"
        
        if scaler_path.exists():
            with open(scaler_path, "rb") as f:
                self.word_scaler = pickle.load(f)
        elif fallback_scaler_path.exists():
            with open(fallback_scaler_path, "rb") as f:
                self.word_scaler = pickle.load(f)

        self.has_word_model = self.word_model is not None

        self.pred_buffer  = deque(maxlen=BUFFER_SIZE)
        self.prob_buffer  = deque(maxlen=BUFFER_SIZE)
        self.seq_buffer   = deque(maxlen=N_FRAMES)
        self.word_pred_buffer = deque(maxlen=5)  # voting buffer untuk kata

        self.current_word   = []
        self.word_history   = []
        self.last_added     = ""
        self.mode           = "letter"
        self.last_word_pred = ""
        self.last_word_conf = 0.0
        self.word_cooldown  = 0

        # Mode huruf: pakai Hands
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )

        # Mode kata: pakai Holistic — dinaikkan confidence threshold
        self.holistic = mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5
        )

    def extract_hand_landmarks(self, frame_rgb):
        """Untuk mode huruf/angka — hanya tangan.
        Normalisasi: wrist-relative + scale (median-distance).
        """
        result = self.hands.process(frame_rgb)
        if not result.multi_hand_landmarks:
            return None, None
        hand  = result.multi_hand_landmarks[0]
        wrist = hand.landmark[0]

        # Tahap 1: wrist-relative
        raw_coords = []
        for lm in hand.landmark:
            raw_coords.extend([
                lm.x - wrist.x,
                lm.y - wrist.y,
                lm.z - wrist.z,
            ])

        # Tahap 2: scale normalization via median distance
        distances = [np.sqrt(raw_coords[i]**2 + raw_coords[i+1]**2 + raw_coords[i+2]**2)
                     for i in range(0, len(raw_coords), 3)]
        median_dist = np.median(distances)

        if median_dist <= 1e-6:
            return None, None

        flat = [v / median_dist for v in raw_coords]
        return flat, result.multi_hand_landmarks

    def extract_holistic_frame(self, frame_rgb):
        """Untuk mode kata — pose + tangan."""
        results   = self.holistic.process(frame_rgb)
        keypoints = extract_holistic_keypoints(results)
        return keypoints, results

    def predict_letter(self, flat):
        X = np.array(flat).reshape(1, -1)
        X = self.scaler.transform(X)
        if hasattr(self.letter_model, "predict_proba"):
            probs = self.letter_model.predict_proba(X)[0]
            idx   = np.argmax(probs)
            conf  = probs[idx]
        else:
            idx  = self.letter_model.predict(X)[0]
            conf = 1.0
        return self.le.inverse_transform([idx])[0], conf

    def stable_letter_prediction(self):
        # Filter out empty/None entries (frame dengan deteksi gagal)
        valid = [(label, prob) for label, prob in zip(self.pred_buffer, self.prob_buffer)
                 if label and prob > 0]
        if len(valid) < BUFFER_SIZE // 2:
            return "", 0.0

        valid_labels, valid_probs = zip(*valid)
        counts = Counter(valid_labels)
        label, cnt = counts.most_common(1)[0]
        conf = np.mean([p for p in valid_probs if p > 0])
        stability = cnt / len(valid_labels)

        # Threshold dikurangi sedikit: 0.5 dan 0.5 (dari 0.65 dan 0.6)
        # Karena frame yang kosong sudah difilter, sisa signal lebih reliable
        if stability >= 0.5 and conf >= 0.5:
            return label, round(float(conf * stability), 3)
        return "", 0.0

    def predict_word(self):
        if not self.has_word_model or len(self.seq_buffer) < N_FRAMES:
            return "", 0.0
        seq = np.array(self.seq_buffer, dtype=np.float32)
        # SCALER WAJIB diterapkan: data training (kata_sequences.npy) adalah
        # hasil scaler.fit_transform(raw_features). Jadi scaler transformasi
        # dilakukan sekali saat preprocessing, bukan saat training. Runtime
        # extraction menghasilkan raw features yang harus discale sama.
        if self.word_scaler is not None:
            n_frames, n_features = seq.shape
            seq_scaled = self.word_scaler.transform(seq.reshape(-1, n_features)).reshape(seq.shape)
        else:
            seq_scaled = seq
        seq_input = seq_scaled[np.newaxis, ...]
        # model.predict() mengembalikan numpy array di semua versi TF/Keras
        probs = self.word_model.predict(seq_input, verbose=0)[0]
        idx   = np.argmax(probs)
        return self.word_classes[idx], float(probs[idx])

    def stable_word_prediction(self):
        """Voting buffer untuk kata: butuh ≥3 dari 5 prediksi terakhir dengan label sama.
        Return label + confidence rata-rata dari prediksi yang setuju.
        """
        if len(self.word_pred_buffer) < 3:
            return "", 0.0, []
        counts = Counter(self.word_pred_buffer)
        label, cnt = counts.most_common(1)[0]
        if cnt < 3:
            return "", 0.0, []
        # Confidence berdasarkan fraksi voting × confidence terakhir
        conf = float(cnt / len(self.word_pred_buffer)) * self.last_word_conf
        # Frame terakhir yang memberi label ini
        matching_frames = [i for i, l in enumerate(self.word_pred_buffer) if l == label]
        return label, conf, matching_frames

    def add_letter(self, letter):
        if letter and letter != self.last_added:
            self.current_word.append(letter)
            self.last_added = letter

    def backspace(self):
        if self.current_word:
            self.current_word.pop()

    def confirm_word(self):
        if self.current_word:
            self.word_history.append("".join(self.current_word))
            self.current_word = []
            self.last_added   = ""

    def clear_all(self):
        self.current_word   = []
        self.last_added     = ""
        self.last_word_pred = ""
        self.last_word_conf = 0.0
        self.pred_buffer.clear()
        self.prob_buffer.clear()
        self.seq_buffer.clear()
        self.word_pred_buffer.clear()

    def draw_hand_landmarks(self, frame, hand_landmarks_list):
        """Landmark merah untuk mode huruf."""
        if not hand_landmarks_list:
            return
        h, w = frame.shape[:2]
        for hand_lms in hand_landmarks_list:
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lms.landmark]
            for conn in mp_hands.HAND_CONNECTIONS:
                cv2.line(frame, pts[conn[0]], pts[conn[1]], (190, 190, 190), 1, cv2.LINE_AA)
            for pt in pts:
                cv2.circle(frame, pt, 5, (0, 0, 200), -1, cv2.LINE_AA)
                cv2.circle(frame, pt, 5, (255, 255, 255), 1, cv2.LINE_AA)

    def draw_holistic_landmarks(self, frame, results):
        """Landmark pose + tangan untuk mode kata."""
        mp_drawing = mp.solutions.drawing_utils
        h, w = frame.shape[:2]

        # Gambar pose (titik-titik tubuh) — garis abu tipis
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame, results.pose_landmarks,
                mp_holistic.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(180,180,180), thickness=1, circle_radius=2),
                mp_drawing.DrawingSpec(color=(150,150,150), thickness=1)
            )

        # Tangan kiri — merah
        if results.left_hand_landmarks:
            pts = [(int(lm.x * w), int(lm.y * h))
                   for lm in results.left_hand_landmarks.landmark]
            for conn in mp_hands.HAND_CONNECTIONS:
                cv2.line(frame, pts[conn[0]], pts[conn[1]], (190,190,190), 1, cv2.LINE_AA)
            for pt in pts:
                cv2.circle(frame, pt, 4, (0, 0, 200), -1, cv2.LINE_AA)
                cv2.circle(frame, pt, 4, (255,255,255), 1, cv2.LINE_AA)

        # Tangan kanan — merah
        if results.right_hand_landmarks:
            pts = [(int(lm.x * w), int(lm.y * h))
                   for lm in results.right_hand_landmarks.landmark]
            for conn in mp_hands.HAND_CONNECTIONS:
                cv2.line(frame, pts[conn[0]], pts[conn[1]], (190,190,190), 1, cv2.LINE_AA)
            for pt in pts:
                cv2.circle(frame, pt, 4, (0, 0, 200), -1, cv2.LINE_AA)
                cv2.circle(frame, pt, 4, (255,255,255), 1, cv2.LINE_AA)

    def draw_ui_letter(self, frame, label, conf, hand_landmarks_list):
        h, w = frame.shape[:2]
        self.draw_hand_landmarks(frame, hand_landmarks_list)

        cv2.rectangle(frame, (0, 0), (w, 80), DARK, -1)
        if label:
            (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 2.2, 2)
            cv2.putText(frame, label, (w//2 - tw//2, 60),
                        cv2.FONT_HERSHEY_DUPLEX, 2.2, GREEN, 2, cv2.LINE_AA)
            bar_w = int((w - 40) * min(conf, 1.0))
            cv2.rectangle(frame, (20, 72), (w-20, 78), (55,55,55), -1)
            bar_color = (0,190,70) if conf > 0.8 else (0,160,210)
            cv2.rectangle(frame, (20, 72), (20 + bar_w, 78), bar_color, -1)
            cv2.putText(frame, f"{int(conf*100)}%", (w-55,77),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, GRAY, 1)
        else:
            cv2.putText(frame, "Tunjukkan isyarat...", (20, 52),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, GRAY, 1, cv2.LINE_AA)

        panel_h = 100
        cv2.rectangle(frame, (0, h-panel_h), (w, h), DARK, -1)
        cv2.line(frame, (0, h-panel_h), (w, h-panel_h), (60,60,60), 1)

        word_str = "".join(self.current_word) or "-"
        cv2.putText(frame, "Kata:", (20, h-panel_h+28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, GRAY, 1)
        cv2.putText(frame, word_str, (80, h-panel_h+28),
                    cv2.FONT_HERSHEY_DUPLEX, 0.85, GREEN, 1)

        history_str = " ".join(self.word_history[-5:]) or "-"
        cv2.putText(frame, "Kalimat:", (20, h-panel_h+56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, GRAY, 1)
        cv2.putText(frame, history_str, (100, h-panel_h+56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, WHITE, 1)

        controls = [("SPACE","Tambah"),("ENTER","Selesai"),("BACK","Hapus"),
                    ("C","Clear"),("2","Mode Kata"),("Q","Keluar")]
        for i, (key, desc) in enumerate(controls):
            x = 8 + i * (w // len(controls))
            cv2.putText(frame, f"[{key}]", (x, h-26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (140,140,140), 1)
            cv2.putText(frame, desc, (x, h-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, DIM, 1)

        cv2.putText(frame, "MODE: HURUF/ANGKA", (15, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREEN, 1)
        cv2.putText(frame, datetime.now().strftime("%H:%M:%S"),
                    (w-80, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, DIM, 1)
        return frame

    def draw_ui_word(self, frame, label, conf, results):
        h, w = frame.shape[:2]
        self.draw_holistic_landmarks(frame, results)

        cv2.rectangle(frame, (0, 0), (w, 80), DARK, -1)

        buf_pct = len(self.seq_buffer) / N_FRAMES
        cv2.rectangle(frame, (20, 72), (w-20, 78), (55,55,55), -1)
        cv2.rectangle(frame, (20, 72), (20+int((w-40)*buf_pct), 78), (100,100,180), -1)

        if label and conf > 0.6:
            (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 1.6, 2)
            cv2.putText(frame, label, (w//2 - tw//2, 58),
                        cv2.FONT_HERSHEY_DUPLEX, 1.6, BLUE, 2, cv2.LINE_AA)
            cv2.putText(frame, f"{int(conf*100)}%", (w-55, 77),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, GRAY, 1)
        else:
            cv2.putText(frame, "Lakukan isyarat kata...", (20, 52),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, GRAY, 1, cv2.LINE_AA)

        panel_h = 80
        cv2.rectangle(frame, (0, h-panel_h), (w, h), DARK, -1)
        cv2.line(frame, (0, h-panel_h), (w, h-panel_h), (60,60,60), 1)

        history_str = " ".join(self.word_history[-5:]) or "-"
        cv2.putText(frame, "Terdeteksi:", (20, h-panel_h+28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, GRAY, 1)
        cv2.putText(frame, history_str, (120, h-panel_h+28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, WHITE, 1)

        if self.word_classes:
            cv2.putText(frame, "  |  ".join(self.word_classes),
                        (20, h-panel_h+55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, DIM, 1)

        controls = [("SPACE","Simpan kata"),("C","Clear"),("1","Mode Huruf"),("Q","Keluar")]
        for i, (key, desc) in enumerate(controls):
            x = 8 + i * (w // len(controls))
            cv2.putText(frame, f"[{key}]", (x, h-14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (140,140,140), 1)
            cv2.putText(frame, desc, (x, h-2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, DIM, 1)

        cv2.putText(frame, "MODE: KATA", (15, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, BLUE, 1)
        cv2.putText(frame, datetime.now().strftime("%H:%M:%S"),
                    (w-80, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, DIM, 1)
        return frame


def run(models_dir: str, camera_id: int):
    detector = BISINDODetector(models_dir)

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"[ERROR] Kamera {camera_id} tidak bisa dibuka.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 800)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Kamera aktif.")
    print("1=huruf/angka | 2=kata | SPACE=tambah/simpan | ENTER=selesai | C=clear | Q=keluar\n")

    if not detector.has_word_model:
        print("[INFO] Model kata belum ada. Jalankan script 06 dan 07 dulu.")

    holistic_results = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame     = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if detector.mode == "letter":
            flat, hand_lms = detector.extract_hand_landmarks(frame_rgb)
            if flat is not None:
                label, conf = detector.predict_letter(flat)
                detector.pred_buffer.append(label)
                detector.prob_buffer.append(conf)
            else:
                detector.pred_buffer.clear()
                detector.prob_buffer.clear()
            stable_label, stable_conf = detector.stable_letter_prediction()
            frame = detector.draw_ui_letter(frame, stable_label, stable_conf, hand_lms)

        else:
            keypoints, holistic_results = detector.extract_holistic_frame(frame_rgb)
            detector.seq_buffer.append(keypoints)

            if len(detector.seq_buffer) == N_FRAMES and detector.word_cooldown <= 0:
                w_label, w_conf = detector.predict_word()
                if w_conf > 0.6:
                    detector.last_word_pred = w_label
                    detector.last_word_conf = w_conf
                    detector.word_cooldown  = 15
            elif detector.word_cooldown > 0:
                detector.word_cooldown -= 1

            # Buat dummy results jika holistic_results None
            if holistic_results is None:
                class DummyResults:
                    pose_landmarks = None
                    left_hand_landmarks = None
                    right_hand_landmarks = None
                holistic_results = DummyResults()

            frame = detector.draw_ui_word(
                frame, detector.last_word_pred, detector.last_word_conf, holistic_results
            )

        cv2.imshow("BISINDO Real-time Detector", frame)
        key = cv2.waitKey(10) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("1"):
            detector.mode = "letter"
            detector.seq_buffer.clear()
            print("[MODE] Huruf/Angka")
        elif key == ord("2"):
            if detector.has_word_model:
                detector.mode = "word"
                detector.pred_buffer.clear()
                detector.prob_buffer.clear()
                print("[MODE] Kata")
            else:
                print("[INFO] Model kata belum ada. Jalankan script 06 dan 07 dulu.")
        elif key == ord("c"):
            detector.clear_all()
        elif detector.mode == "letter":
            stable_label, _ = detector.stable_letter_prediction()
            if key == ord(" ") and stable_label:
                detector.add_letter(stable_label)
            elif key == 13 and detector.current_word:
                detector.confirm_word()
            elif key == 8:
                detector.backspace()
        elif detector.mode == "word":
            if key == ord(" ") and detector.last_word_pred:
                detector.word_history.append(detector.last_word_pred)
                detector.last_word_pred = ""
                detector.seq_buffer.clear()
                print(f"[KATA] Disimpan: {detector.word_history[-1]}")

    cap.release()
    cv2.destroyAllWindows()

    if detector.word_history:
        print(f"\nKata terdeteksi: {' '.join(detector.word_history)}")
    print("Sesi selesai.")


def main():
    parser = argparse.ArgumentParser(description="BISINDO Real-time Detector")
    parser.add_argument("--models", default=r"models")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    run(args.models, args.camera)


if __name__ == "__main__":
    main()