
from pathlib import Path
from ultralytics import YOLO
import cv2


# Locate the project folders
BASE_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_PATH = BASE_DIR / "weights" / "best.pt"

# Finding classes
CLASS_NAMES = {
    0: "Pneumothorax",
    1: "Cardiomegaly",
    2: "Consolidation",
    3: "Edema",
    4: "Pleural_Effusion"
}


class YoloSegmentationPredictor:

    def __init__(self, confidence=0.05, image_size=640, device="cpu"):

        if not WEIGHTS_PATH.exists():
            raise FileNotFoundError(
                f"Model weights not found: {WEIGHTS_PATH}"
            )

        self.model = YOLO(str(WEIGHTS_PATH))
        self.confidence = confidence
        self.image_size = image_size
        self.device = device

    def predict(self, image_path):

        image_path = str(image_path)

        results = self.model.predict(
            source=image_path,
            imgsz=self.image_size,
            conf=self.confidence,
            device=self.device,
            verbose=False
        )

        result = results[0]
        predictions = []

        if result.boxes is None or result.masks is None:
            return predictions

        for index, box in enumerate(result.boxes):

            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())

            mask = result.masks.data[index].cpu().numpy()

            predictions.append({
                "class_id": class_id,
                "finding": CLASS_NAMES.get(
                    class_id, "Unknown"
                ),
                "confidence": round(confidence, 4),
                "mask": mask.tolist()
            })

        return predictions
