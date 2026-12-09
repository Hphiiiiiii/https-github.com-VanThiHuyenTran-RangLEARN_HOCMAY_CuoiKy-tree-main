import os
import json
import time
import yaml
import cv2
import mediapipe as mp
import cv2

# Thêm cv2.CAP_DSHOW trên Windows để nhận độ phân giải và lấy nét tốt hơn
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)  # Bật tự động lấy nét (nếu cam hỗ trợ)


def load_configs():
    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(cfg["paths"]["label_map"], "r", encoding="utf-8") as f:
        label_map = json.load(f)
    return cfg, label_map


def get_next_index(folder: str, prefix: str) -> int:
    existing = [f for f in os.listdir(folder) if f.startswith(prefix) and f.endswith(".mp4")]
    return len(existing) + 1


def main():
    cfg, label_map = load_configs()
    fps = cfg["data"]["fps"]
    flip_mirror = cfg["camera"]["flip_mirror"]

    print("=== CONG CU QUAY DU LIEU VSL ===")
    person_id = input("Nhap ten thanh vien (Tran / Nhu / Vy / Phi): ").strip()
    if not person_id:
        print("Ten thanh vien khong duoc de trong!")
        return

    mode = input("Chon loai cu chi (static / dynamic): ").strip().lower()
    if mode not in ["static", "dynamic"]:
        print("Chi nhap 'static' hoac 'dynamic'!")
        return

    valid_labels = list(label_map[mode].keys())
    print(f"Danh sach ma nhan hop le ({mode}): {', '.join(valid_labels)}")
    label = input("Nhap ma nhan muon quay (VD: A, AW, Dau_Sac): ").strip()
    if label not in valid_labels:
        print(f"Ma nhan '{label}' khong co trong configs/label_map.json!")
        return

    duration = 2.0 if mode == "dynamic" else 4.0
    countdown = 1.5
    save_dir = os.path.join(cfg["paths"]["raw_dir"], person_id, mode, label)
    os.makedirs(save_dir, exist_ok=True)

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, fps)

    prefix = f"{label}_{person_id}_"
    last_saved = None

    print(f"\n[SAN SANG] Quay cho {person_id} | {mode}/{label} ({duration}s/clip)")
    print("Phim tat: [SPACE] Quay | [R] Xoa clip vua quay | [Q] Thoat\n")

    with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.6) as hands:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if flip_mirror:
                frame = cv2.flip(frame, 1)

            preview = frame.copy()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)
            hand_ok = False
            if res.multi_hand_landmarks:
                hand_ok = True
                for hlm in res.multi_hand_landmarks:
                    mp_draw.draw_landmarks(preview, hlm, mp_hands.HAND_CONNECTIONS)

            count = len([f for f in os.listdir(save_dir) if f.endswith(".mp4")])
            color = (0, 255, 0) if hand_ok else (0, 0, 255)
            cv2.putText(preview, f"{person_id} | {mode}/{label} | Da co: {count} clips",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(preview, f"Hand: {hand_ok} | SPACE: Quay | R: Xoa cuoi | Q: Thoat",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            cv2.imshow("VSL Data Recorder", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r") and last_saved and os.path.exists(last_saved):
                os.remove(last_saved)
                print(f"[DA XOA] {last_saved}")
                last_saved = None
            elif key == ord(" "):
                t0 = time.time()
                while time.time() - t0 < countdown:
                    ret, f = cap.read()
                    if not ret:
                        break
                    if flip_mirror:
                        f = cv2.flip(f, 1)
                    remain = countdown - (time.time() - t0)
                    cv2.putText(f, f"CHUAN BI... {remain:.1f}s", (160, 240),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3)
                    cv2.imshow("VSL Data Recorder", f)
                    cv2.waitKey(1)

                idx = get_next_index(save_dir, prefix)
                out_path = os.path.join(save_dir, f"{prefix}{idx:02d}.mp4")
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(out_path, fourcc, fps, (640, 480))

                n_frames = int(fps * duration)
                for i in range(n_frames):
                    ret, f = cap.read()
                    if not ret:
                        break
                    if flip_mirror:
                        f = cv2.flip(f, 1)
                    writer.write(f)

                    disp = f.copy()
                    cv2.circle(disp, (30, 30), 12, (0, 0, 255), -1)
                    cv2.putText(disp, f"REC {i+1}/{n_frames}", (55, 38),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    cv2.imshow("VSL Data Recorder", disp)
                    cv2.waitKey(1)

                writer.release()
                last_saved = out_path
                print(f"[DA LUU] {out_path}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()