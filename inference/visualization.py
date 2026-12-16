
from pathlib import Path
import cv2
import numpy as np


CLASS_COLORS = {
    0: (255, 0, 0),       # Pneumothorax
    1: (0, 255, 0),       # Cardiomegaly
    2: (0, 165, 255),     # Consolidation
    3: (255, 0, 255),     # Edema
    4: (0, 255, 255)      # Pleural Effusion
}


def visualize_predictions(image_path, predictions, output_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    overlay = image.copy()

    for prediction in predictions:

        class_id = prediction["class_id"]
        finding = prediction["finding"]
        confidence = prediction["confidence"]

        color = CLASS_COLORS.get(class_id, (255, 255, 255))

        mask = np.array(prediction["mask"], dtype=np.float32)

        # Resize mask to match original X-ray dimensions
        mask = cv2.resize(
            mask,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

        binary_mask = (mask > 0.5).astype(np.uint8)

        # Apply transparent mask overlay
        overlay[binary_mask == 1] = (
            0.5 * overlay[binary_mask == 1]
            + 0.5 * np.array(color)
        ).astype(np.uint8)

        # Extract and draw polygon contours
        contours, _ = cv2.findContours(
            binary_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        cv2.drawContours(
            overlay,
            contours,
            -1,
            color,
            2
        )

        # Add finding label and confidence
        if contours:
            x, y, w, h = cv2.boundingRect(
                max(contours, key=cv2.contourArea)
            )

            label = f"{finding}: {confidence:.2f}"

            cv2.putText(
                overlay,
                label,
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2
            )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(output_path), overlay)

    return str(output_path)
