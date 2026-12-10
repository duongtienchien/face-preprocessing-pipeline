
import cv2
import numpy as np
import time
import os
import csv

from datetime import datetime

from preprocess import FacePreprocessor
from inference import (
    prepare_input,
    load_model,
    predict,
    DEVICE,
    EMOTIONS
)


# ==========================================
# 1. CAU HINH HE THONG
# ==========================================

MODELS = [
    "Custom CNN",
    "MobileNetV2",
    "Mini-Xception"
]

MODEL_KEYS = [
    "custom_cnn",
    "mobilenet",
    "minixception"
]

model_index = 0
use_dip = True

# Bo nho dem cac mo hinh
model_cache = {}

# Ten cua so ung dung
WINDOW_NAME = "Emotion Recognition - Linh"

# Mau giao dien BGR
BG = (28, 23, 18)
PANEL = (45, 37, 30)
GREEN = (170, 220, 75)
WHITE = (245, 245, 245)
GRAY = (170, 170, 170)
YELLOW = (80, 200, 240)
BLUE = (190, 130, 70)

FONT = cv2.FONT_HERSHEY_SIMPLEX

# Thu muc luu ket qua
os.makedirs("screenshots", exist_ok=True)
os.makedirs("logs", exist_ok=True)


# ==========================================
# 2. HAM HIEN THI VAN BAN
# ==========================================

def text(img, content, x, y,
         color=WHITE, scale=0.55, thickness=1):

    cv2.putText(
        img,
        str(content),
        (x, y),
        FONT,
        scale,
        color,
        thickness,
        cv2.LINE_AA
    )


# ==========================================
# 3. HAM VE BANG GIAO DIEN
# ==========================================

def draw_panel(img, x, y, w, h):

    cv2.rectangle(
        img,
        (x, y),
        (x + w, y + h),
        PANEL,
        -1
    )


# ==========================================
# 4. HAM NAP VA QUAN LY MO HINH
# ==========================================

def get_model(index, dip):

    model_key = MODEL_KEYS[index]

    cache_key = (model_key, dip)

    if cache_key not in model_cache:

        print("============================")
        print("Dang nap model:", model_key)
        print("DIP:", "ON" if dip else "OFF")

        model_cache[cache_key] = load_model(
            model_key,
            apply_dip=dip
        )

        print("Nap model thanh cong!")
        print("============================")

    return model_cache[cache_key]


# ==========================================
# 5. HAM VE BIEU DO 7 CAM XUC
# ==========================================

def draw_emotion_bars(img, probabilities):

    text(
        img,
        "EMOTION PROBABILITIES",
        875, 260,
        WHITE, 0.55
    )

    best_index = (
        int(np.argmax(probabilities))
        if probabilities is not None
        else -1
    )

    for i, emotion in enumerate(EMOTIONS):

        y = 295 + i * 47

        color = (
            GREEN if i == best_index
            else WHITE
        )

        # Ten cam xuc
        text(
            img,
            emotion.capitalize(),
            875, y, color
        )

        # Nen thanh xac suat
        cv2.rectangle(
            img,
            (875, y + 9),
            (1155, y + 21),
            (75, 65, 55),
            -1
        )

        if probabilities is not None:

            probability = float(probabilities[i])

            text(
                img,
                f"{probability * 100:.1f}%",
                1090, y, color
            )

            bar_width = int(
                280 * np.clip(probability, 0, 1)
            )

            bar_color = (
                GREEN if i == best_index
                else BLUE
            )

            if bar_width > 0:

                cv2.rectangle(
                    img,
                    (875, y + 9),
                    (875 + bar_width, y + 21),
                    bar_color,
                    -1
                )

        else:

            text(
                img,
                "--%",
                1110, y, GRAY
            )


# ==========================================
# 6. HAM VE KHUNG KHUON MAT
# ==========================================

def draw_face_box(display, detection,
                  emotion, confidence):

    if detection is None:
        return

    h, w = display.shape[:2]

    bbox = (
        detection.location_data
        .relative_bounding_box
    )

    x1 = max(0, int(bbox.xmin * w))
    y1 = max(0, int(bbox.ymin * h))

    x2 = min(
        w - 1,
        int((bbox.xmin + bbox.width) * w)
    )

    y2 = min(
        h - 1,
        int((bbox.ymin + bbox.height) * h)
    )

    if x2 <= x1 or y2 <= y1:
        return

    cv2.rectangle(
        display,
        (x1, y1),
        (x2, y2),
        GREEN,
        2
    )

    label = (
        f"{emotion.upper()} {confidence:.1f}%"
        if emotion is not None
        else "Face detected"
    )

    text(
        display,
        label,
        x1,
        max(25, y1 - 10),
        GREEN,
        0.7,
        2
    )


# ==========================================
# 7. HAM LUU KET QUA NHAN DIEN
# ==========================================

def save_result(hud, model_name, dip,
                emotion, probabilities, fps):

    # Khong luu khi khong co ket qua du doan
    if emotion is None or probabilities is None:

        print("Khong co khuon mat de luu!")
        return False

    now = datetime.now()

    timestamp = now.strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    # Duong dan anh
    image_path = (
        f"screenshots/result_{timestamp}.png"
    )

    # Duong dan CSV
    csv_path = "logs/recognition_results.csv"

    # Tinh do tin cay
    confidence = float(
        np.max(probabilities) * 100
    )

    # Tieu de cac cot
    headers = [
        "Time",
        "Model",
        "DIP",
        "FPS",
        "Predicted_Emotion",
        "Confidence_Percent"
    ]

    headers += [
        name.capitalize() + "_Percent"
        for name in EMOTIONS
    ]

    headers.append("Image_Path")

    # Du lieu can luu
    row = [
        now.isoformat(timespec="milliseconds"),
        model_name,
        "ON" if dip else "OFF",
        round(fps, 2),
        emotion.capitalize(),
        round(confidence, 2)
    ]

    row += [
        round(float(p) * 100, 2)
        for p in probabilities
    ]

    row.append(image_path)

    # Kiem tra file CSV da co hay chua
    try:

        write_header = (
            not os.path.exists(csv_path)
            or os.path.getsize(csv_path) == 0
        )

        # Luu anh giao dien
        if not cv2.imwrite(image_path, hud):

            print("Loi luu hinh anh!")
            return False

        # Ghi ket qua vao CSV
        with open(
            csv_path,
            "a",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            if write_header:
                writer.writerow(headers)

            writer.writerow(row)

        print("============================")
        print("DA LUU KET QUA THANH CONG")
        print("Thoi gian:", now)
        print("Model:", model_name)
        print("DIP:", "ON" if dip else "OFF")
        print("Emotion:", emotion)
        print(f"Confidence: {confidence:.2f}%")
        print(f"FPS: {fps:.2f}")
        print("Image:", image_path)
        print("CSV:", csv_path)
        print("============================")

        return True

    except (OSError, csv.Error, cv2.error) as error:

        print("Loi luu ket qua:", error)
        print("Kiem tra anh tai:", image_path)
        return False


# ==========================================
# 8. HAM CHAY UNG DUNG CHINH
# ==========================================

def main():

    global model_index
    global use_dip

    pre = None
    cap = None

    fps = 0.0
    frame_count = 0

    face_no_dip = None
    face_with_dip = None

    save_message = ""
    save_message_until = 0

    try:

        # Khoi tao pipeline cua Chien
        pre = FacePreprocessor(
            static_image_mode=False
        )

        # Nap mo hinh mac dinh
        model = get_model(
            model_index,
            use_dip
        )

        # Mo webcam
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():

            raise RuntimeError(
                "Khong the mo webcam!"
            )

        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_NORMAL
        )

        cv2.resizeWindow(
            WINDOW_NAME,
            1200, 800
        )

        previous_time = time.perf_counter()

        print("UNG DUNG DA KHOI DONG")
        print("1: Custom CNN")
        print("2: MobileNetV2")
        print("3: Mini-Xception")
        print("D: Bat/tat DIP")
        print("S: Luu ket qua PNG va CSV")
        print("Q: Thoat")

        # ==================================
        # 9. VONG LAP WEBCAM REALTIME
        # ==================================

        while True:

            ret, frame = cap.read()

            if not ret:

                print("Khong doc duoc webcam!")
                break

            frame_bgr = cv2.flip(frame, 1)

            frame_count += 1

            emotion = None
            probabilities = None
            confidence = 0.0
            input_tensor = None
            detection = None

            # ==============================
            # PIPELINE BAT BUOC CUA CHIEN
            # ==============================

            face = pre.process(
                frame_bgr,
                apply_dip=use_dip
            )

            if face is not None:

                # Chuan hoa dau vao CNN
                input_tensor = prepare_input(
                    face,
                    MODEL_KEYS[model_index]
                )

                # Du doan bang model cua Hieu
                emotion, probabilities = predict(
                    model,
                    input_tensor
                )

                if probabilities is not None:

                    confidence = float(
                        np.max(probabilities) * 100
                    )

                # Lay bounding box de hien thi
                detection = pre._detect_largest(
                    frame_bgr
                )

                # Cap nhat anh so sanh moi 5 frame
                if (
                    frame_count % 5 == 0
                    or face_no_dip is None
                    or face_with_dip is None
                ):

                    face_no_dip, face_with_dip = (
                        pre.process_both(frame_bgr)
                    )

            else:

                # Xoa ket qua cu khi mat khuon mat
                face_no_dip = None
                face_with_dip = None

            # ==============================
            # 10. TINH FPS
            # ==============================

            current_time = time.perf_counter()

            current_fps = 1 / max(
                current_time - previous_time,
                0.000001
            )

            fps = (
                current_fps if fps == 0
                else 0.9 * fps + 0.1 * current_fps
            )

            previous_time = current_time

            # ==============================
            # 11. TAO GIAO DIEN HUD
            # ==============================

            hud = np.full(
                (800, 1200, 3),
                BG,
                dtype=np.uint8
            )

            text(
                hud,
                "FACIAL EMOTION RECOGNITION",
                25, 38,
                WHITE, 0.95, 2
            )

            text(
                hud,
                "Digital Image Processing & CNN",
                25, 65, GRAY
            )

            text(
                hud,
                f"FPS: {fps:.1f}",
                25, 105,
                GREEN, 0.7, 2
            )

            text(
                hud,
                f"DEVICE: {str(DEVICE).upper()}",
                240, 105, WHITE
            )

            text(
                hud,
                "DIP INPUT: ON" if use_dip
                else "DIP INPUT: OFF",
                470, 105,
                GREEN if use_dip else YELLOW
            )

            # Thong bao luu ket qua
            if time.perf_counter() < save_message_until:

                text(
                    hud,
                    save_message,
                    875, 105,
                    GREEN if save_message == "Saved!"
                    else YELLOW,
                    0.6, 2
                )

            # ==============================
            # 12. HIEN THI WEBCAM
            # ==============================

            draw_panel(
                hud, 20, 125, 820, 500
            )

            display = cv2.resize(
                frame_bgr,
                (800, 480)
            )

            if face is not None:

                draw_face_box(
                    display,
                    detection,
                    emotion,
                    confidence
                )

            else:

                text(
                    display,
                    "No face detected",
                    20, 40,
                    YELLOW, 0.7, 2
                )

            hud[135:615, 30:830] = display

            # ==============================
            # 13. SO SANH ANH DIP
            # ==============================

            text(
                hud,
                "WITHOUT DIP",
                40, 645,
                GREEN if not use_dip else WHITE,
                0.5
            )

            text(
                hud,
                "WITH DIP",
                220, 645,
                GREEN if use_dip else WHITE,
                0.5
            )

            if (
                face_no_dip is not None
                and face_with_dip is not None
            ):

                no_dip = cv2.resize(
                    face_no_dip,
                    (120, 120)
                )

                with_dip = cv2.resize(
                    face_with_dip,
                    (120, 120)
                )

                hud[655:775, 40:160] = no_dip

                hud[655:775, 220:340] = with_dip

                # Danh dau anh dang duoc su dung
                if use_dip:

                    cv2.rectangle(
                        hud,
                        (218, 653),
                        (341, 776),
                        GREEN,
                        2
                    )

                else:

                    cv2.rectangle(
                        hud,
                        (38, 653),
                        (161, 776),
                        GREEN,
                        2
                    )

            # ==============================
            # 14. THONG TIN DAU VAO CNN
            # ==============================

            if input_tensor is not None:

                text(
                    hud,
                    "Input tensor ready",
                    380, 670, GREEN
                )

                text(
                    hud,
                    str(list(input_tensor.shape)),
                    380, 700, GRAY
                )

                text(
                    hud,
                    "Selected: WITH DIP"
                    if use_dip
                    else "Selected: WITHOUT DIP",
                    380, 730, WHITE
                )

                text(
                    hud,
                    "CNN inference active",
                    380, 760, GREEN
                )

            else:

                text(
                    hud,
                    "Waiting for face...",
                    380, 690, YELLOW
                )

            # ==============================
            # 15. BANG DU DOAN CNN
            # ==============================

            draw_panel(
                hud, 855, 125, 325, 650
            )

            text(
                hud,
                "SELECTED MODEL",
                875, 150, GRAY
            )

            text(
                hud,
                MODELS[model_index],
                875, 178,
                GREEN, 0.65, 2
            )

            if emotion is not None:

                text(
                    hud,
                    emotion.upper(),
                    875, 211,
                    GREEN, 0.85, 2
                )

                text(
                    hud,
                    f"Confidence: {confidence:.1f}%",
                    875, 237,
                    WHITE, 0.55
                )

            else:

                text(
                    hud,
                    "Waiting for face",
                    875, 215, YELLOW
                )

            # Ve bieu do 7 cam xuc
            draw_emotion_bars(
                hud,
                probabilities
            )

            # ==============================
            # 16. HUONG DAN PHIM DIEU KHIEN
            # ==============================

            text(
                hud,
                "1/2/3: Select model",
                875, 650, WHITE, 0.5
            )

            text(
                hud,
                "D: Toggle DIP",
                875, 680, WHITE, 0.5
            )

            text(
                hud,
                "S: Save PNG and CSV",
                875, 710, WHITE, 0.5
            )

            text(
                hud,
                "Q: Exit",
                875, 740, WHITE, 0.5
            )

            # Hien thi giao dien
            cv2.imshow(
                WINDOW_NAME,
                hud
            )

            key = cv2.waitKey(1) & 0xFF

            # ==============================
            # 17. XU LY BAN PHIM
            # ==============================

            if key in (ord("q"), ord("Q"), 27):
                break

            # Thoat khi dong cua so
            if cv2.getWindowProperty(
                WINDOW_NAME,
                cv2.WND_PROP_VISIBLE
            ) < 1:
                break

            new_index = model_index
            new_dip = use_dip

            # Chon Custom CNN
            if key == ord("1"):

                new_index = 0

            # Chon MobileNetV2
            elif key == ord("2"):

                new_index = 1

            # Chon Mini-Xception
            elif key == ord("3"):

                new_index = 2

            # Bat/tat DIP
            elif key in (ord("d"), ord("D")):

                new_dip = not use_dip

            # Luu ket qua
            elif key in (ord("s"), ord("S")):

                success = save_result(
                    hud,
                    MODELS[model_index],
                    use_dip,
                    emotion,
                    probabilities,
                    fps
                )

                if success:

                    save_message = "Saved!"

                else:

                    save_message = "Not saved!"

                save_message_until = (
                    time.perf_counter() + 3
                )

            # ==============================
            # 18. CHUYEN DOI MODEL VA DIP
            # ==============================

            if (
                new_index != model_index
                or new_dip != use_dip
            ):

                try:

                    new_model = get_model(
                        new_index,
                        new_dip
                    )

                    # Chi thay doi khi nap thanh cong
                    model = new_model
                    model_index = new_index
                    use_dip = new_dip

                    # Xoa anh so sanh cu
                    face_no_dip = None
                    face_with_dip = None

                    # Dat lai FPS sau khi doi model
                    fps = 0.0

                    previous_time = (
                        time.perf_counter()
                    )

                    print("============================")
                    print("MODEL:", MODELS[model_index])
                    print(
                        "DIP:",
                        "ON" if use_dip else "OFF"
                    )
                    print("============================")

                except Exception as error:

                    print("Loi chuyen model:", error)

    except KeyboardInterrupt:

        print("Da dung ung dung!")

    finally:

        # Giai phong tai nguyen
        if cap is not None:
            cap.release()

        if pre is not None:
            pre.detector.close()

        cv2.destroyAllWindows()

        model_cache.clear()

        print("============================")
        print("DA DONG UNG DUNG")
        print("Anh: screenshots/")
        print("CSV: logs/recognition_results.csv")
        print("============================")


# ==========================================
# 19. CHAY CHUONG TRINH
# ==========================================

if __name__ == "__main__":

    main()
