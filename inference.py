
import os
import cv2
import torch
import numpy as np

from torchvision import transforms

from models.cnn_model import CustomCNN
from models.minixception_model import MiniXception
from models.mobilenet_model import MobileNetV2FER


# =====================================
# 1. CAU HINH
# =====================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EMOTIONS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

MODEL_KEYS = [
    "custom_cnn",
    "mobilenet",
    "minixception"
]

WEIGHTS = {
    "custom_cnn": {
        True: "weights/best_custom_cnn_with_dip.pth",
        False: "weights/best_custom_cnn_no_dip.pth"
    },

    "mobilenet": {
        True: "weights/best_mobilenet_with_dip.pth",
        False: "weights/best_mobilenet_no_dip.pth"
    },

    "minixception": {
        True: "weights/best_minixception_with_dip.pth",
        False: "weights/best_minixception_no_dip.pth"
    }
}


# =====================================
# 2. CHUAN HOA DU LIEU
# =====================================

NORMALIZE = {
    "custom_cnn": transforms.Normalize(
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5]
    ),

    "minixception": transforms.Normalize(
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5]
    ),

    "mobilenet": transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
}


def prepare_input(face_bgr, model_key):

    if face_bgr is None:
        return None

    if model_key not in NORMALIZE:
        raise ValueError(
            f"Model khong hop le: {model_key}"
        )

    # BGR sang RGB
    face_rgb = cv2.cvtColor(
        face_bgr,
        cv2.COLOR_BGR2RGB
    )

    # uint8 0-255 sang float32 0-1
    image = torch.from_numpy(
        np.ascontiguousarray(face_rgb)
    ).permute(2, 0, 1).float() / 255.0

    # Chuan hoa rieng tung mo hinh
    image = NORMALIZE[model_key](image)

    # Them batch dimension
    return image.unsqueeze(0).to(DEVICE)


# =====================================
# 3. KHOI TAO MO HINH
# =====================================

def create_model(model_key):

    if model_key == "custom_cnn":
        return CustomCNN(num_classes=7)

    elif model_key == "mobilenet":
        return MobileNetV2FER(pretrained=False)

    elif model_key == "minixception":
        return MiniXception(num_classes=7)

    raise ValueError(
        f"Khong tim thay mo hinh: {model_key}"
    )


# =====================================
# 4. LOAD MODEL VA TRONG SO
# =====================================

def load_model(model_key, apply_dip=True):

    if model_key not in WEIGHTS:
        raise ValueError(
            f"Model khong hop le: {model_key}"
        )

    weight_path = WEIGHTS[model_key][apply_dip]

    if not os.path.exists(weight_path):
        raise FileNotFoundError(
            f"Khong tim thay trong so: {weight_path}"
        )

    model = create_model(model_key)

    state_dict = torch.load(
        weight_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    return model


# =====================================
# 5. DU DOAN CAM XUC
# =====================================

@torch.inference_mode()
def predict(model, input_tensor):

    if input_tensor is None:
        return None, None

    logits = model(input_tensor)

    probabilities = torch.softmax(
        logits,
        dim=1
    )[0]

    confidence, predicted_index = torch.max(
        probabilities,
        dim=0
    )

    emotion = EMOTIONS[predicted_index.item()]

    probabilities = probabilities.cpu().numpy()

    return emotion, probabilities


# =====================================
# 6. KIEM TRA INFERENCE
# =====================================

if __name__ == "__main__":

    print("DEVICE:", DEVICE)

    for key in MODEL_KEYS:

        for dip in [False, True]:

            try:

                model = load_model(key, dip)

                print(
                    f"[OK] {key} | DIP={dip}"
                )

                del model

            except Exception as error:

                print(
                    f"[ERROR] {key} | DIP={dip}: {error}"
                )

    print("Hoan tat kiem tra inference!")
