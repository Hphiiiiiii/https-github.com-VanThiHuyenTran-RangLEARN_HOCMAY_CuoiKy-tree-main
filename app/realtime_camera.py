import os
import sys
from collections import deque, Counter

import cv2
import yaml
import joblib
import numpy as np
import mediapipe as mp
import torch
import torch.nn as nn

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from utils.landmarks import (
    extract_static_features,
    build_dynamic_sequence,
    compute_motion_energy,
)
from utils.scoring import GestureScorer


class SequenceClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, arch: str = "LSTM", dropout: float = 0.3):
        super().__init__()
        self.arch = arch
        rnn_cls = nn.LSTM if arch == "LSTM" else nn.RNN
        self.rnn = rnn_cls(input_dim, hidden_dim, num_layers=2, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :])


def load_config() -> dict:
    cfg_path = os.path.join(ROOT_DIR, "configs", "config.yaml")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {
        "paths": {"models_dir": "models", "processed_dir": "Data/processed"},
        "data": {"seq_len": 30, "mirror_mode": True},
    }


def load_static_artifacts(models_dir: str):
    static_dir = os.path.join(ROOT_DIR, models_dir, "static")
    scaler_path = os.path.join(static_dir, "scaler_static.pkl")
    le_path = os.path.join(static_dir, "label_encoder_static.pkl")
    all_path = os.path.join(static_dir, "all_static_models.pkl")
    best_path = os.path.join(static_dir, "best_static.pkl")

    if not (os.path.exists(scaler_path) and os.path.exists(le_path)):
        return None

    scaler = joblib.load(scaler_path)
    le = joblib.load(le_path)

    models_dict = {}
    if os.path.exists(all_path):
        loaded_all = joblib.load(all_path)
        if isinstance(loaded_all, dict):
            candidate_keys = [
                "Random_Forest", "XGBoost", "kNN", "SVM",
                "ANN_MLP", "Decision_Tree", "AdaBoost", "Gaussian_NB",
            ]
            for k in candidate_keys:
                if k in loaded_all:
                    models_dict[k] = loaded_all[k]
    if os.path.exists(best_path):
        models_dict["Best_Static"] = joblib.load(best_path)

    if not models_dict:
        return None

    print(f"[OK] Da nap {len(models_dict)} mo hinh TINH ({list(models_dict.keys())}) - {len(le.classes_)} nhan.")
    return {"models": models_dict, "names": list(models_dict.keys()), "scaler": scaler, "le": le}


def load_dynamic_artifacts(models_dir: str):
    dyn_dir = os.path.join(ROOT_DIR, models_dir, "dynamic")
    pt_path = os.path.join(dyn_dir, "best_lstm.pt")
    scaler_path = os.path.join(dyn_dir, "scaler_dynamic.pkl")
    le_path = os.path.join(dyn_dir, "label_encoder_dynamic.pkl")

    if not (os.path.exists(pt_path) and os.path.exists(scaler_path) and os.path.exists(le_path)):
        return None

    scaler = joblib.load(scaler_path)
    le = joblib.load(le_path)
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)

    model = SequenceClassifier(
        input_dim=ckpt["input_dim"],
        hidden_dim=ckpt["hidden_dim"],
        num_classes=ckpt["num_classes"],
        arch=ckpt.get("arch", "LSTM"),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    print(f"[OK] Da nap mo hinh DONG ({ckpt.get('arch', 'LSTM')}) - {len(le.classes_)} nhan.")
    return {"model": model, "scaler": scaler, "le": le, "input_dim": int(ckpt["input_dim"])}


def darken_region(frame: np.ndarray, y1: int, y2: int, alpha: float = 0.78):
    roi = frame[y1:y2, :]
    bg = np.full_like(roi, (20, 25, 35))
    cv2.addWeighted(bg, alpha, roi, 1.0 - alpha, 0, dst=roi)


def draw_hud(frame, mode_str, active_branch, pred_label, conf, top3_str, score_info, text_buffer, buf_len, seq_len, mirror_on):
    h, _ = frame.shape[:2]

    darken_region(frame, 0, min(132, h))
    darken_region(frame, max(0, h - 62), h)

    mirror_txt = "ON" if mirror_on else "OFF"
    cv2.putText(
        frame,
        f"MODE: {mode_str} | {active_branch} | FRAME: {buf_len}/{seq_len} | FLIP: {mirror_txt}",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (180, 220, 255),
        1,
    )

    label_color = (0, 255, 120) if conf >= 0.55 else (0, 200, 255)
    cv2.putText(
        frame,
        f"KY HIEU: {pred_label} ({conf * 100:.1f}%)",
        (12, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        label_color,
        2,
    )

    cv2.putText(
        frame,
        f"TOP 3: {top3_str}",
        (12, 88),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (210, 210, 210),
        1,
    )

    score_val = score_info.get("score", 0.0)
    grade_str = score_info.get("grade", "")
    cv2.putText(
        frame,
        f"DIEM CHUAN: {score_val:.1f}/100 ({grade_str})",
        (12, 118),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 230, 100),
        2,
    )

    cv2.putText(
        frame,
        "[M] Mode | [N] Model | [F] Guong | [SPACE] Dong | [ENTER] Chot | [BKSP] Xoa | [C] Xoa het | [Q] Thoat",
        (12, h - 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (190, 205, 220),
        1,
    )
    joined_text = "".join(text_buffer) if text_buffer else "[Nhan ENTER de chot ky tu]"
    cv2.putText(
        frame,
        f"CHUOI: {joined_text}",
        (12, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
    )


def main():
    cfg = load_config()
    models_dir = cfg.get("paths", {}).get("models_dir", "models")
    proc_dir = cfg.get("paths", {}).get("processed_dir", "Data/processed")
    data_cfg = cfg.get("data", {})
    seq_len = int(data_cfg.get("seq_len", 30))

    static_art = load_static_artifacts(models_dir)
    dyn_art = load_dynamic_artifacts(models_dir)

    if static_art is None and dyn_art is None:
        print("[LOI] Chua co mo hinh nao trong models/. Hay train truoc!")
        return

    proc_abs = os.path.join(ROOT_DIR, proc_dir)
    template_path = os.path.join(proc_abs, "golden_templates.pkl")
    scorer = GestureScorer(template_path=template_path, processed_dir=proc_abs)

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.65,
        min_tracking_confidence=0.65,
    )

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        hands.close()
        print("[LOI] Khong mo duoc Webcam (index 0)!")
        return

    modes = ["AUTO", "STATIC", "DYNAMIC"]
    mode_idx = 0
    static_model_idx = 0
    mirror_mode = bool(data_cfg.get("mirror_mode", True))

    pts_buffer = deque(maxlen=seq_len)
    static_vote_buffer = deque(maxlen=7)
    dynamic_vote_buffer = deque(maxlen=5)

    pred_label = "---"
    pred_conf = 0.0
    top3_str = "---"
    active_branch = "CHO TAY..."
    score_info = {"score": 0.0, "grade": "---"}
    text_buffer = []

    force_dynamic_capture = False
    auto_dynamic_active = False
    missing_frames = 0
    MAX_MISSING_FRAMES = 6

    MOTION_HIGH_THRESHOLD = 0.22
    MOTION_LOW_THRESHOLD = 0.14

    print("\n=== BAT DAU NHAN DIEN WEBCAM ===")
    print("Phim tat: [N] Doi model tinh | [F] Lat guong | [M] Doi Mode | [SPACE] Bat ky hieu dong | [Q] Thoat")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if mirror_mode:
                frame = cv2.flip(frame, 1)

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_rgb.flags.writeable = False
            results = hands.process(frame_rgb)
            current_mode = modes[mode_idx]

            if results.multi_hand_landmarks:
                missing_frames = 0
                hand_lm = results.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)

                pts = np.array([[p.x, p.y, p.z] for p in hand_lm.landmark], dtype=np.float32)
                pts_buffer.append(pts)

                recent_pts = list(pts_buffer)[-10:]
                motion_energy = compute_motion_energy(recent_pts)

                if current_mode == "DYNAMIC":
                    use_dynamic = True
                elif current_mode == "STATIC":
                    use_dynamic = False
                    auto_dynamic_active = False
                else:
                    if static_art is None or force_dynamic_capture:
                        auto_dynamic_active = True
                    elif motion_energy > MOTION_HIGH_THRESHOLD:
                        auto_dynamic_active = True
                    elif motion_energy < MOTION_LOW_THRESHOLD:
                        auto_dynamic_active = False
                    use_dynamic = auto_dynamic_active

                if use_dynamic and dyn_art is not None:
                    static_vote_buffer.clear()
                    if len(pts_buffer) >= seq_len:
                        seq_90, _, _ = build_dynamic_sequence(
                            list(pts_buffer), target_len=seq_len, trim=force_dynamic_capture
                        )
                        if seq_90 is not None and seq_90.shape[1] == dyn_art["input_dim"]:
                            active_branch = f"DYNAMIC ({dyn_art['model'].arch})"
                            seq_90 = np.nan_to_num(seq_90, nan=0.0, posinf=0.0, neginf=0.0)
                            seq_scaled = dyn_art["scaler"].transform(seq_90).reshape(1, seq_len, -1)

                            with torch.no_grad():
                                logits = dyn_art["model"](torch.tensor(seq_scaled, dtype=torch.float32))
                                probs = torch.softmax(logits, dim=1).numpy()[0]

                            top3_idx = np.argsort(probs)[::-1][:3]
                            top3_str = " | ".join([f"{dyn_art['le'].classes_[i]}:{probs[i]*100:.0f}%" for i in top3_idx])
                            best_idx = int(top3_idx[0])
                            raw_label = str(dyn_art["le"].classes_[best_idx])
                            raw_conf = float(probs[best_idx])

                            dynamic_vote_buffer.append((raw_label, raw_conf))
                            top_label, _ = Counter([x[0] for x in dynamic_vote_buffer]).most_common(1)[0]
                            avg_conf = float(np.mean([x[1] for x in dynamic_vote_buffer if x[0] == top_label]))

                            pred_label = top_label
                            pred_conf = avg_conf
                            score_info = scorer.score(seq_90, pred_label, mode="dynamic")

                        if force_dynamic_capture:
                            force_dynamic_capture = False
                            pts_buffer.clear()
                    else:
                        active_branch = f"GOM FRAME ({len(pts_buffer)}/{seq_len})"

                elif static_art is not None:
                    dynamic_vote_buffer.clear()
                    m_name = static_art["names"][static_model_idx]
                    clf = static_art["models"][m_name]
                    active_branch = f"STATIC ({m_name})"

                    feat_78, _, _ = extract_static_features(pts)
                    feat_78 = np.nan_to_num(feat_78, nan=0.0, posinf=0.0, neginf=0.0)
                    x_in = static_art["scaler"].transform(feat_78.reshape(1, -1))

                    if hasattr(clf, "predict_proba"):
                        probs = clf.predict_proba(x_in)[0]
                        top3_idx = np.argsort(probs)[::-1][:3]
                        top3_str = " | ".join([f"{static_art['le'].classes_[i]}:{probs[i]*100:.0f}%" for i in top3_idx])
                        best_idx = int(top3_idx[0])
                        raw_label = str(static_art["le"].classes_[best_idx])
                        raw_conf = float(probs[best_idx])
                    else:
                        best_idx = int(clf.predict(x_in)[0])
                        raw_label = str(static_art["le"].classes_[best_idx])
                        raw_conf = 1.0
                        top3_str = raw_label

                    static_vote_buffer.append((raw_label, raw_conf))
                    top_label, _ = Counter([x[0] for x in static_vote_buffer]).most_common(1)[0]
                    avg_conf = float(np.mean([x[1] for x in static_vote_buffer if x[0] == top_label]))

                    pred_label = top_label
                    pred_conf = avg_conf
                    score_info = scorer.score(feat_78, pred_label, mode="static")
            else:
                missing_frames += 1
                if missing_frames > MAX_MISSING_FRAMES:
                    active_branch = "KHONG THAY TAY"
                    auto_dynamic_active = False
                    pts_buffer.clear()
                    static_vote_buffer.clear()
                    dynamic_vote_buffer.clear()
                else:
                    active_branch = f"GIU DAU TAY ({len(pts_buffer)}/{seq_len})"

            draw_hud(
                frame,
                current_mode,
                active_branch,
                pred_label,
                pred_conf,
                top3_str,
                score_info,
                text_buffer,
                len(pts_buffer),
                seq_len,
                mirror_mode,
            )
            cv2.imshow("Nhan Dien Ngon Ngu Ky Hieu Tieng Viet", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("n"), ord("N")) and static_art is not None:
                static_model_idx = (static_model_idx + 1) % len(static_art["names"])
                static_vote_buffer.clear()
            elif key in (ord("f"), ord("F")):
                mirror_mode = not mirror_mode
                pts_buffer.clear()
                static_vote_buffer.clear()
                dynamic_vote_buffer.clear()
            elif key in (ord("m"), ord("M")):
                mode_idx = (mode_idx + 1) % len(modes)
                auto_dynamic_active = False
                pts_buffer.clear()
                static_vote_buffer.clear()
                dynamic_vote_buffer.clear()
            elif key == 32:
                pts_buffer.clear()
                dynamic_vote_buffer.clear()
                force_dynamic_capture = True
            elif key == 13:
                if pred_label != "---":
                    text_buffer.append(f"[{pred_label}]" if len(pred_label) > 1 else pred_label)
            elif key == 8:
                if text_buffer:
                    text_buffer.pop()
            elif key in (ord("c"), ord("C")):
                text_buffer.clear()
    finally:
        cap.release()
        hands.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()