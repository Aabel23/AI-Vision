# =============================================================================
#  FILE     : src/image_process/main/pooling.py
#  MODULE   : image_process / main
#  STATUS   : IN DEVELOPMENT
#  LOCKED ON: (not locked)
# -----------------------------------------------------------------------------
#  PURPOSE
#      Shrink every feature map by keeping only the strongest value in each
#      small square.
#
#  INTRODUCTION
#      This file used to be a single-image exercise: read activate.jpg, pool
#      it, write pooled.jpg. It now pools what a convolution layer produces,
#      which differs in two ways:
#
#          exercise version              network version
#          ----------------              ---------------
#          x   (768, 1024)   one map     x   (16, 128, 128)  sixteen maps
#          reads and writes .jpg files   takes and returns arrays
#
#      Every map is pooled on its own. The number of maps never changes, only
#      their height and width:
#
#          (16, 128, 128)  ->  (16, 64, 64)
#
#      Four such layers halve 128 four times and land on the 8 x 8 grid that
#      models/weights.py predicts boxes on.
#
#      Why keep the maximum and throw the other three values away: a large
#      value means the filter found what it was looking for somewhere in that
#      square. Keeping it says "the feature is present around here" while
#      dropping the exact pixel it sat on, which is what makes the network
#      tolerant to a person shifting slightly.
#
#      This file does NOT convolve, does NOT activate, does NOT train.
#      It only pools.
#
#  CONTENTS
#      - max_pool2d() : (channels, H, W) -> (channels, H/2, W/2)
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
#          python -m src.image_process.main.pooling
# =============================================================================

import numpy as np

from models.weights import create_weights
from src.detect.data_loader import load_image
from src.image_process.main.conv_filter import conv2d, save_feature_map

# A 2 x 2 window moved 2 pixels at a time covers the image with no overlap and
# no gap, which halves both height and width exactly. models/weights.py counts
# on that: 128 halved four times gives its GRID_SIZE of 8.
POOL_SIZE = 2
POOL_STRIDE = 2

# Which of the pooled maps gets written to disk for a visual check.
FEATURE_MAP_TO_SAVE = 0

# Where the standalone test reads from and writes to, relative to the repo root.
SAMPLE_IMAGE = "data/images/train/00001bcc92282a38.jpg"
OUTPUT_IMAGE = "src/progress/pooled_0.jpg"


def max_pool2d(x, pool_size=POOL_SIZE, stride=POOL_STRIDE):
    """
    WHAT IT DOES
        Replace every pool_size x pool_size square with its largest value,
        one feature map at a time.

    HOW IT WORKS (step by step)
        1. Work out the output height and width from the window and the step.
        2. Walk the maps one by one; each is pooled independently of the rest.
        3. For every output position, cut the square of the input it covers.
        4. Write the largest number in that square to the output.

    PARAMETERS
        x (np.ndarray)  : input, shape (channels, height, width).
        pool_size (int) : side of the square window. Default POOL_SIZE.
        stride (int)    : how far the window moves each step. Default
                          POOL_STRIDE. Equal to pool_size means no overlap.

    RETURNS
        np.ndarray: float32, shape (channels, out_height, out_width). The
                    channel count is unchanged; height and width are halved
                    when stride is 2.

    EXAMPLE
        max_pool2d(np.zeros((16, 128, 128), dtype=np.float32)).shape
        -> (16, 64, 64)

    NOTES
        Pooling has no weights, so training never changes what it does. It is
        pure arithmetic on whatever the layer before it produced.
    """
    channels = x.shape[0]
    height = x.shape[1]
    width = x.shape[2]

    out_height = (height - pool_size) // stride + 1
    out_width = (width - pool_size) // stride + 1

    output = np.zeros((channels, out_height, out_width), dtype=np.float32)

    for channel in range(channels):
        for i in range(out_height):
            for j in range(out_width):

                # The square of the input this output position covers.
                region = x[channel,
                           i * stride: i * stride + pool_size,
                           j * stride: j * stride + pool_size]
                output[channel, i, j] = np.max(region)

    return output


if __name__ == "__main__":
    # Run from the repository root with:
    #     python -m src.image_process.main.pooling
    x = load_image(SAMPLE_IMAGE)
    weights = create_weights()

    convolved = conv2d(x, weights["conv1_kernel"], weights["conv1_bias"])
    pooled = max_pool2d(convolved)

    print("Image shape  :", x.shape)
    print("Conv shape   :", convolved.shape)
    print("Pooled shape :", pooled.shape)
    print("Conv range   : %.3f to %.3f" % (convolved.min(), convolved.max()))
    print("Pooled range : %.3f to %.3f" % (pooled.min(), pooled.max()))

    # ReLU belongs between conv and pool and is still missing: activate.py has
    # not been upgraded yet, so this chain is deliberately incomplete.

    save_feature_map(pooled[FEATURE_MAP_TO_SAVE], OUTPUT_IMAGE)
    print("Saved:", OUTPUT_IMAGE)
