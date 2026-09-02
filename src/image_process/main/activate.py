# =============================================================================
#  FILE     : src/image_process/main/activate.py
#  MODULE   : image_process / main
#  STATUS   : IN DEVELOPMENT
#  LOCKED ON: (not locked)
# -----------------------------------------------------------------------------
#  PURPOSE
#      Delete every negative number a convolution layer produced.
#
#  INTRODUCTION
#      This file used to read conv.jpg, apply ReLU and write activate.jpg.
#      Measured on the real files, that version changed exactly 0 pixels: the
#      np.clip(0, 255) needed to save a .jpg had already removed every
#      negative value before ReLU ever saw it.
#
#      It now takes an array and returns an array, so the negatives survive
#      long enough to be removed on purpose:
#
#          (16, 128, 128) with 84838 negatives  ->  those 84838 become 0
#
#      Why the network needs this at all: conv is a multiply-and-add, which is
#      a straight line. Stacking four straight lines gives another straight
#      line, so four conv layers without ReLU would be no stronger than one.
#      ReLU is the bend between them, and bends are what let the network
#      describe a shape as complicated as a person.
#
#      ReLU has no weights of its own, so training never changes what it does.
#
#      This file does NOT convolve, does NOT pool, does NOT train. It only
#      applies the activation.
#
#  CONTENTS
#      - relu() : array of any shape -> same shape, negatives replaced by 0
#
#  DEPENDS ON (what this file needs)
#      - numpy
#      - src/image_process/main/conv_filter.py  (standalone test only)
#      - src/detect/data_loader.py              (standalone test only)
#      - models/weights.py                      (standalone test only)
#
#  USED BY (who needs this file)
#      - (nothing yet - the full forward pass comes later)
#
#  RUN STANDALONE
#      From the repository root:
#          python -m src.image_process.main.activate
# =============================================================================

import numpy as np

from models.weights import create_weights
from src.detect.data_loader import load_image
from src.image_process.main.conv_filter import conv2d, save_feature_map

# Which feature map gets written to disk for a visual check.
FEATURE_MAP_TO_SAVE = 0

# Where the standalone test reads from and writes to, relative to the repo root.
SAMPLE_IMAGE = "data/images/train/00001bcc92282a38.jpg"
BEFORE_IMAGE = "src/progress/before_relu.jpg"
AFTER_IMAGE = "src/progress/after_relu.jpg"


def relu(x):
    """
    WHAT IT DOES
        Replace every negative number with 0 and leave the rest untouched.

    PARAMETERS
        x (np.ndarray): any shape. In this network it is (channels, height,
                        width), the output of a convolution layer.

    RETURNS
        np.ndarray: same shape and dtype as x, with every value below 0
                    replaced by 0. The input array is not modified.

    EXAMPLE
        relu(np.array([-2.4, 0.0, 2.7], dtype=np.float32))
        -> array([0. , 0. , 2.7], dtype=float32)

    NOTES
        np.maximum compares element by element, so the shape of x does not
        matter. The same one line works on a 2D exercise image and on a 4D
        batch of feature maps.
    """
    return np.maximum(0, x)


if __name__ == "__main__":
    # Run from the repository root with:
    #     python -m src.image_process.main.activate
    x = load_image(SAMPLE_IMAGE)
    weights = create_weights()

    convolved = conv2d(x, weights["conv1_kernel"], weights["conv1_bias"])
    activated = relu(convolved)

    negative_count = int((convolved < 0).sum())
    total_count = convolved.size

    print("Shape          :", convolved.shape, "(unchanged by ReLU)")
    print("Before ReLU    : %.3f to %.3f" % (convolved.min(), convolved.max()))
    print("After  ReLU    : %.3f to %.3f" % (activated.min(), activated.max()))
    print("Values erased  : %d of %d (%.1f%%)"
          % (negative_count, total_count, 100 * negative_count / total_count))

    # Two side outputs for the eye only. Nothing ever reads them back: the
    # array above is what the next layer receives.
    save_feature_map(convolved[FEATURE_MAP_TO_SAVE], BEFORE_IMAGE)
    save_feature_map(activated[FEATURE_MAP_TO_SAVE], AFTER_IMAGE)
    print("Saved:", BEFORE_IMAGE)
    print("Saved:", AFTER_IMAGE)
