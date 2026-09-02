# =============================================================================
#  FILE     : src/detect/data_loader.py
#  MODULE   : detect
#  STATUS   : IN DEVELOPMENT
#  LOCKED ON: (not locked)
# -----------------------------------------------------------------------------
#  PURPOSE
#      Read one dataset sample from disk: the image and its box labels.
#
#  INTRODUCTION
#      The dataset on disk is a pile of .jpg files next to a pile of .txt
#      files. The network cannot read either one. It only accepts numbers in
#      an exact shape. This file is the translator between the two:
#
#          data/images/train/xxx.jpg  ->  float32 array (3, 128, 128)
#          data/labels/train/xxx.txt  ->  list of box dicts
#
#      Two details drive every choice made here:
#
#      1. SHAPE. models/weights.py builds kernels shaped
#         (out_channels, in_channels, height, width), so the colour channel
#         comes FIRST. A .jpg read by PIL gives (height, width, channels)
#         instead, so the axes must be reordered.
#
#      2. SCALE. Pixels arrive as whole numbers 0-255. He initialization in
#         models/weights.py assumes inputs near unit size, so the pixels are
#         divided by 255 to land in 0.0-1.0.
#
#      This file does NOT run the network, does NOT draw, does NOT train and
#      does NOT loop over the dataset. It reads exactly one sample.
#
#  CONTENTS
#      - load_image() : one .jpg  -> float32 array (3, 128, 128) in 0.0-1.0
#      - read_label() : one .txt  -> list of dicts, one per box
#
#  DEPENDS ON (what this file needs)
#      - numpy, PIL
#      - models/weights.py, for INPUT_SIZE and INPUT_CHANNELS
#
#  USED BY (who needs this file)
#      - (nothing yet - the box drawing step and the training loop come later)
#
#  RUN STANDALONE
#      From the repository root:
#          python -m src.detect.data_loader
# =============================================================================

import numpy as np
from PIL import Image

from models.weights import INPUT_SIZE, INPUT_CHANNELS

# A .jpg pixel is a whole number 0-255. Dividing by this maximum rescales it
# to 0.0-1.0, the range He initialization in models/weights.py was sized for.
PIXEL_MAX = 255.0

# One label line holds exactly these 5 numbers, in this order.
VALUES_PER_LABEL_LINE = 5


def load_image(image_path: str) -> np.ndarray:
    """
    WHAT IT DOES
        Read one .jpg and turn it into the array the network expects.

    HOW IT WORKS (step by step)
        1. Open the file and force RGB, so a greyscale .jpg still gives 3
           channels instead of 1.
        2. Resize to INPUT_SIZE x INPUT_SIZE.
        3. Convert to a float32 array of shape (height, width, channels).
        4. Divide by PIXEL_MAX to move the values into 0.0-1.0.
        5. Move the channel axis to the front, giving (channels, height, width).

    PARAMETERS
        image_path (str): path to the .jpg file.
                          Example: "data/images/train/00001bcc92282a38.jpg"

    RETURNS
        np.ndarray: float32, shape (INPUT_CHANNELS, INPUT_SIZE, INPUT_SIZE),
                    every value between 0.0 and 1.0.

    EXAMPLE
        load_image("data/images/train/00001bcc92282a38.jpg").shape
        -> (3, 128, 128)

    NOTES
        The resize ignores the original aspect ratio, so a wide photo gets
        squashed horizontally. Real YOLO pads the image to a square first
        (letterboxing) to avoid this. Kept simple on purpose for now.
    """
    image = Image.open(image_path).convert("RGB")
    image = image.resize((INPUT_SIZE, INPUT_SIZE))

    pixels = np.asarray(image, dtype=np.float32)
    pixels = pixels / PIXEL_MAX

    # (height, width, channels) -> (channels, height, width)
    return np.transpose(pixels, (2, 0, 1))


def read_label(label_path: str) -> list[dict]:
    """
    WHAT IT DOES
        Read one YOLO-format .txt label file and return one dict per box.

    HOW IT WORKS (step by step)
        1. Read the whole file and split it into lines.
        2. Skip blank lines: an image with no person has an empty label file.
        3. Split each line on spaces; it must hold exactly 5 numbers.
        4. Cast the class to int and the 4 coordinates to float.

    PARAMETERS
        label_path (str): path to the .txt file.
                          Example: "data/labels/train/00001bcc92282a38.txt"

    RETURNS
        list[dict]: each dict has keys 'class_id', 'cx', 'cy', 'w', 'h'.
                    An image with no person returns an empty list.

    RAISES
        ValueError: a line does not hold 5 numbers -> corrupt label file.

    EXAMPLE
        read_label("data/labels/train/00001bcc92282a38.txt")
        -> [{'class_id': 0, 'cx': 0.2689, 'cy': 0.5412, 'w': 0.5263, 'h': 0.9146}]

    NOTES
        The 4 coordinates are fractions of the image, not pixels. 'cx' and 'cy'
        are the box centre, not its top-left corner. Multiply by the image
        width and height to get pixels.
    """
    with open(label_path, "r") as label_file:
        lines = label_file.read().splitlines()

    boxes = []

    for line in lines:
        parts = line.split()

        if len(parts) == 0:
            continue

        if len(parts) != VALUES_PER_LABEL_LINE:
            raise ValueError(f"{label_path}: expected 5 numbers, got {len(parts)}")

        boxes.append({
            "class_id": int(parts[0]),
            "cx": float(parts[1]),
            "cy": float(parts[2]),
            "w": float(parts[3]),
            "h": float(parts[4]),
        })

    return boxes


if __name__ == "__main__":
    # Run from the repository root with:
    #     python -m src.detect.data_loader
    SAMPLE_NAME = "00001bcc92282a38"
    SAMPLE_IMAGE = f"data/images/train/{SAMPLE_NAME}.jpg"
    SAMPLE_LABEL = f"data/labels/train/{SAMPLE_NAME}.txt"

    pixels = load_image(SAMPLE_IMAGE)

    print("IMAGE")
    print("  file  :", SAMPLE_IMAGE)
    print("  shape :", pixels.shape, "(channels, height, width)")
    print("  dtype :", pixels.dtype)
    print("  range : %.3f to %.3f" % (pixels.min(), pixels.max()))
    print()

    boxes = read_label(SAMPLE_LABEL)

    print("LABEL")
    print("  file  :", SAMPLE_LABEL)
    print("  boxes :", len(boxes))

    for box_number, box in enumerate(boxes, start=1):
        print(f"  box {box_number}: class={box['class_id']}"
              f"  centre=({box['cx']:.3f}, {box['cy']:.3f})"
              f"  size=({box['w']:.3f}, {box['h']:.3f})")
