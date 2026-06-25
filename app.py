import cv2
import json
import os
import importlib.util
from flask import Flask, render_template, Response, jsonify, request
import threading



# Import BISINDODetector secara dinamis karena nama file diawali angka
spec = importlib.util.spec_from_file_location("detect", "scripts/03_realtime_detect.py")
detect = importlib.util.module_from_spec(spec)
spec.loader.exec_module(detect)
BISINDODetector = detect.BISINDODetector
N_FRAMES = detect.N_FRAMES

app = Flask(__name__)

# Inisialisasi detector
detector = BISINDODetector("models")
camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 800)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Thread-safe lock untuk kamera
lock = threading.Lock()

# State untuk fitur Auto-Confirm (Dwell Time)
auto_confirm_enabled = False
dwell_counter = 0
last_dwell_label = ""
DWELL_THRESHOLD = 60 # Sekitar 2 detik untuk huruf

word_dwell_counter = 0
last_dwell_word = ""
WORD_DWELL_THRESHOLD = 60 # Sekitar 2 detik untuk kata (voting buffer sudah membuat label stabil)
DWELL_COOLDOWN = -15 # Cooldown sebelum huruf yang sama terdeteksi lagi

def gen_frames():
    global detector, auto_confirm_enabled, dwell_counter, last_dwell_label
    global word_dwell_counter, last_dwell_word
    
    while True:
        with lock:
            success, frame = camera.read()
            if not success:
                break
            
            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Proses deteksi
            if detector.mode == "letter":
                flat, hand_lms = detector.extract_hand_landmarks(frame_rgb)
                if flat is not None:
                    label, conf = detector.predict_letter(flat)
                    detector.pred_buffer.append(label)
                    detector.prob_buffer.append(conf)
                else:
                    # TIDAK menghapus buffer — append empty string.
                    # stable_letter_prediction akan filter entry kosong.
                    # Ini mencegah 1 frame gagal menghapus 9 frame history.
                    detector.pred_buffer.append("")
                    detector.prob_buffer.append(0.0)

                # Gambar landmark saja tanpa UI bawaan
                detector.draw_hand_landmarks(frame, hand_lms)
                
                # Auto-confirm logic (Dwell Time)
                stable_label, conf = detector.stable_letter_prediction()
                if auto_confirm_enabled and stable_label:
                    if stable_label == last_dwell_label:
                        if dwell_counter >= 0:
                            dwell_counter += 1
                        if dwell_counter >= DWELL_THRESHOLD:
                            detector.add_letter(stable_label)
                            dwell_counter = DWELL_COOLDOWN # Set cooldown
                    else:
                        last_dwell_label = stable_label
                        dwell_counter = 0
                elif not stable_label:
                    last_dwell_label = ""
                    dwell_counter = 0
            else:
                keypoints, holistic_results = detector.extract_holistic_frame(frame_rgb)
                detector.seq_buffer.append(keypoints)

                # Prediksi hanya jika buffer sudah penuh dan cooldown habis
                # cooldown mencegah prediksi berganti-ganti setiap frame (~30fps)
                if len(detector.seq_buffer) == N_FRAMES and detector.word_cooldown <= 0:
                    w_label, w_conf = detector.predict_word()

                    # HAPUS filtering confidence — LSTM per-sequence menghasilkan
                    # confidence 0.1–0.7 bahkan untuk kelas yang benar.
                    # Threshold 0.6/0.3 hanya menyaring prediksi yang BENAR tapi tidak yakin.
                    # Biarkan voting buffer (≥3 dari 5 sama) yang menyaring, bukan threshold.
                    detector.last_word_pred = w_label
                    detector.last_word_conf = w_conf

                    # Voting buffer: tambahkan label ke buffer untuk stabilitas
                    detector.word_pred_buffer.append(w_label)

                    # Auto-confirm untuk kata
                    if auto_confirm_enabled:
                        if w_label == last_dwell_word:
                            word_dwell_counter += 1
                            if word_dwell_counter >= WORD_DWELL_THRESHOLD:
                                detector.word_history.append(w_label)
                                detector.seq_buffer.clear()
                                detector.word_pred_buffer.clear()
                                word_dwell_counter = 0
                                last_dwell_word = ""
                        else:
                            last_dwell_word = w_label
                            word_dwell_counter = 0
                    elif detector.word_cooldown <= 0:
                        # Set cooldown — hanya tampilkan 1 prediksi per ~1 detik
                        # agar user bisa membaca label yang terdeteksi
                        detector.word_cooldown = 30

                if not auto_confirm_enabled and detector.word_cooldown > 0:
                    detector.word_cooldown -= 1

                # Pastikan holistic_results tidak None (menghindari error jika tidak ada deteksi)
                if holistic_results is None:
                    class DummyResults:
                        pose_landmarks = None
                        left_hand_landmarks = None
                        right_hand_landmarks = None
                    holistic_results = DummyResults()

                detector.draw_holistic_landmarks(frame, holistic_results)

            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/status', methods=['GET'])
def get_status():
    global auto_confirm_enabled, dwell_counter, DWELL_THRESHOLD, word_dwell_counter, WORD_DWELL_THRESHOLD
    
    if detector.mode == "letter":
        label, conf = detector.stable_letter_prediction()
        progress = max(0, min(100, int((dwell_counter / DWELL_THRESHOLD) * 100))) if dwell_counter > 0 else 0
    else:
        # Pakai voting buffer (5 frame) agar label tidak berubah-ubah tiap frame.
        # Tanpa voting, label di-update tiap ~33ms sehingga user melihat teks
        # yang "loncat-loncat" walau model sebenarnya benar.
        label, conf, _ = detector.stable_word_prediction()
        if not label:
            label = detector.last_word_pred
            conf  = detector.last_word_conf
        progress = max(0, min(100, int((word_dwell_counter / WORD_DWELL_THRESHOLD) * 100))) if word_dwell_counter > 0 else 0
        
    return jsonify({
        "mode": detector.mode,
        "current_prediction": label,
        "confidence": conf,
        "current_word": "".join(detector.current_word),
        "history": " ".join(detector.word_history[-5:]),
        "has_word_model": detector.has_word_model,
        "auto_confirm": auto_confirm_enabled,
        "dwell_progress": progress
    })

@app.route('/api/control', methods=['POST'])
def control():
    global auto_confirm_enabled
    data = request.json
    action = data.get('action')
    
    if action == "toggle_auto":
        auto_confirm_enabled = not auto_confirm_enabled
    
    if action == "change_mode":
        target = data.get('mode')
        if target == "word" and detector.has_word_model:
            detector.mode = "word"
            detector.pred_buffer.clear()
            detector.prob_buffer.clear()
            detector.word_pred_buffer.clear()
            detector.seq_buffer.clear()
        elif target == "letter":
            detector.mode = "letter"
            detector.seq_buffer.clear()
            detector.word_pred_buffer.clear()
    elif action == "clear":
        detector.clear_all()
    elif action == "space":
        if detector.mode == "letter":
            label, _ = detector.stable_letter_prediction()
            if label:
                detector.add_letter(label)
        elif detector.mode == "word":
            if detector.last_word_pred:
                detector.word_history.append(detector.last_word_pred)
                detector.last_word_pred = ""
                detector.seq_buffer.clear()
    elif action == "confirm":
        if detector.mode == "letter":
            detector.confirm_word()
    elif action == "backspace":
        if detector.mode == "letter":
            detector.backspace()
            
    return jsonify({"status": "ok"})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, threaded=True)
