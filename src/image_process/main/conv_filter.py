# =============================================================================
#  FILE     : src/image_process/main/conv_filter.py
#  MODULE   : image_process / main
#  STATUS   : IN DEVELOPMENT
#  LOCKED ON: (not locked)
# -----------------------------------------------------------------------------
#  PURPOSE
#      Run one convolution layer of the person-detection network.
#
#  INTRODUCTION
#      This file used to be a single-kernel exercise: one grey image in, one
#      grey image out, kernel typed by hand. It now performs the real thing a
#      network layer does, which differs in three ways:
#
#          exercise version              network version
#          ----------------              ---------------
#          x       (768, 1024)           x       (3, 128, 128)   RGB
#          kernel  (4, 4)      one       kernel  (16, 3, 3, 3)   sixteen
#          output  (768, 1024) one map   output  (16, 128, 128)  sixteen maps
#          no bias                       one bias per filter
#
#      Each of the 16 filters looks at ALL 3 input channels at once and
#      produces ONE output map. Sixteen filters therefore give sixteen maps,
#      which become the 16 input channels of the next layer.
#
#      The kernel is no longer typed by hand. It comes from
#      models/weights.py, where it starts as He-scaled random noise that
#      training will later reshape.
#
#      This file does NOT train, does NOT pool, does NOT apply an activation.
#      It only convolves.
#
#  CONTENTS
#      - conv2d() : (channels_in, H, W) -> (channels_out, H, W)
#
#  DEPENDS ON (what this file needs)
#      - numpy, PIL
#      - models/weights.py          for the kernels and biases
#      - src/detect/data_loader.py  for the input image
#
#  USED BY (who needs this file)
#      - (nothing yet - the full forward pass comes later)
#
#  RUN STANDALONE
#      From the repository root:
#          python -m src.image_process.main.conv_filter
# =============================================================================

import numpy as np
from PIL import Image

from models.weights import create_weights
from src.detect.data_loader import load_image, PIXEL_MAX

# Which of the 16 output maps gets written to disk for a visual check.
FEATURE_MAP_TO_SAVE = 0

# Where the standalone test reads from and writes to, relative to the repo root.
SAMPLE_IMAGE = "data/images/train/00001bcc92282a38.jpg"
OUTPUT_IMAGE = "src/progress/feature_0.jpg"


def conv2d(x, kernel, bias):
    """
    WHAT IT DOES
        Slide every filter over the whole image and return one output map
        per filter.

    HOW IT WORKS (step by step)
        1. Read how many filters there are and how wide one kernel is.
        2. Pad the height and the width only. The channel axis must NOT be
           padded: extra channels would be colours that do not exist.
        3. For every filter, for every output position, cut out the region
           under the kernel across ALL input channels at once.
        4. Multiply the region by that filter and add the products together,
           then add the filter's bias.

    PARAMETERS
        x (np.ndarray)     : input, shape (channels_in, height, width).
        kernel (np.ndarray): filters, shape (channels_out, channels_in,
                             kernel_size, kernel_size).
        bias (np.ndarray)  : one number per filter, shape (channels_out,).

    RETURNS
        np.ndarray: float32, shape (channels_out, height, width). Height and
                    width are unchanged because of the padding in step 2.

    EXAMPLE
        conv2d(np.zeros((3, 128, 128), dtype=np.float32),
               np.zeros((16, 3, 3, 3), dtype=np.float32),
               np.zeros(16, dtype=np.float32)).shape
        -> (16, 128, 128)

    NOTES
        A plain triple loop, one numpy call per output pixel. Slow on purpose:
        every step stays visible. Roughly 1.75 seconds for a 16-filter layer
        on a 128 x 128 image.
    """
    channels_out = kernel.shape[0]
    kernel_size = kernel.shape[2]
    pad = kernel_size // 2

    # ((0,0), (pad,pad), (pad,pad)) reads as: pad 0 on the channel axis,
    # pad on both sides of height, pad on both sides of width.
    padded = np.pad(x, ((0, 0), (pad, pad), (pad, pad)), mode="edge")

    height = x.shape[1]
    width = x.shape[2]
    output = np.zeros((channels_out, height, width), dtype=np.float32)

    for filter_number in range(channels_out):
        for i in range(height):
            for j in range(width):

                # Region under the kernel, across every input channel.
                region = padded[:, i:i + kernel_size, j:j + kernel_size]
                weighted_sum = np.sum(region * kernel[filter_number])
                output[filter_number, i, j] = weighted_sum + bias[filter_number]

    return output


def save_feature_map(feature_map, output_path):
    """
    WHAT IT DOES
        Write one feature map to disk as a viewable grey .jpg.

    PARAMETERS
        feature_map (np.ndarray): 2D array, shape (height, width). Its values
                                  are unbounded and often negative.
        output_path (str)       : where to write the .jpg.

    RETURNS
        None. The file is written as a side effect.

    EXAMPLE
        save_feature_map(np.zeros((128, 128), dtype=np.float32), "out.jpg")

    NOTES
        The values are stretched so the smallest becomes 0 and the largest
        becomes 255. This is for the eye only: nothing downstream ever reads
        this file, so no information is lost from the network.
    """
    lowest = feature_map.min()
    highest = feature_map.max()

    stretched = (feature_map - lowest) / (highest - lowest) * PIXEL_MAX
    Image.fromarray(stretched.astype(np.uint8)).save(output_path)


if __name__ == "__main__":
    # Run from the repository root with:
    #     python -m src.image_process.main.conv_filter
    x = load_image(SAMPLE_IMAGE)
    weights = create_weights()

    print("Input  shape:", x.shape)
    print("Kernel shape:", weights["conv1_kernel"].shape)
    print("Bias   shape:", weights["conv1_bias"].shape)

    y = conv2d(x, weights["conv1_kernel"], weights["conv1_bias"])

    print("Output shape:", y.shape)
    print("Output range: %.3f to %.3f" % (y.min(), y.max()))

    save_feature_map(y[FEATURE_MAP_TO_SAVE], OUTPUT_IMAGE)
    print("Saved:", OUTPUT_IMAGE)
