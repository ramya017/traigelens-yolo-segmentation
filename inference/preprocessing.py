
from pathlib import Path
import cv2


SUPPORTED_FORMATS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}


def validate_image(image_path):

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    if image_path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(
            "Unsupported image format."
        )

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            "Unable to read the image."
        )

    height, width = image.shape[:2]

    if height == 0 or width == 0:
        raise ValueError("Image is empty.")

    return {
        "image_path": str(image_path),
        "width": width,
        "height": height,
        "channels": image.shape[2] if len(image.shape) == 3 else 1
    }
