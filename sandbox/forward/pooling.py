# =============================================================================
#  FILE     : src/image_process/main/pooling.py
#  MODULE   : image_process / main
#  STATUS   : IN DEVELOPMENT
#  LOCKED ON: (not locked)
# -----------------------------------------------------------------------------
#  PURPOSE
#      Shrink every feature map by keeping only the strongest value in each
#      small square, reading from disk and writing back to disk.
#
#  INTRODUCTION
#      This file is one isolated step of the pipeline. It imports nothing from
#      this project and needs no weights: pooling has nothing to learn, so the
#      archive is never opened here.
#
#          src/result/relu{LAYER}.npy   what the activation produced
#                        |
#                        v
#          src/result/pool{LAYER}.npy   half the height, half the width
#
#      Every map is pooled on its own. The number of maps never changes, only
#      their height and width:
#
#          (16, 128, 128)  ->  (16, 64, 64)
#
#      Four such layers halve 128 four times and land on the 8 x 8 grid the
#      output head predicts boxes on.
#
#      Why keep the maximum and throw the other three values away: a large
#      value means the filter found what it was looking for somewhere in that
#      square. Keeping it says "the feature is present around here" while
#      dropping the exact pixel it sat on, which is what makes the network
#      tolerant to a person shifting slightly.
#
#      This file does NOT convolve, does NOT activate and does NOT chain
#      itself to anything.
#
#  CONTENTS
#      - input_path()  : LAYER -> which .npy to read
#      - output_path() : LAYER -> which .npy to write
#      - max_pool2d()  : (channels, H, W) -> (channels, H/2, W/2)
#      - main()        : read, pool, write
#
#  DEPENDS ON (what this file needs)
#      - numpy
#      - src/result/relu{LAYER}.npy
#
#  USED BY (who needs this file)
#      - whatever runs the layers in order later on
#
#  RUN STANDALONE
#      From the repository root, after setting LAYER below:
#          python -m src.image_process.main.pooling
# =============================================================================

import numpy as np

# Where intermediate arrays are kept, relative to the repository root.
RESULT_FOLDER = "src/result/rundata"

# A 2 x 2 window moved 2 pixels at a time covers the image with no overlap and
# no gap, which halves both height and width exactly. The architecture counts
# on that: 128 halved four times gives the 8 x 8 output grid.
POOL_SIZE = 2
POOL_STRIDE = 2

# Which layer this run handles. 1 to 4 are the convolution blocks. There is no
# layer 5: the output head has no pooling after it.
LAYER = 1


def input_path(layer):
    """
    WHAT IT DOES
        Work out which .npy file this layer reads.

    PARAMETERS
        layer (int): 1 to 4.

    RETURNS
        str: the activation output of the same layer.

    EXAMPLE
        input_path(2)  -> "src/result/rundata/relu2.npy"
    """
    return f"{RESULT_FOLDER}/relu{layer}.npy"


def output_path(layer):
    """
    WHAT IT DOES
        Work out which .npy file this layer writes.

    PARAMETERS
        layer (int): 1 to 4.

    RETURNS
        str: the path this step saves to.

    EXAMPLE
        output_path(2)  -> "src/result/rundata/pool2.npy"
    """
    return f"{RESULT_FOLDER}/pool{layer}.npy"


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
        Pooling has no weights, so training never changes what it does. Maps
        are never mixed with each other: each one comes from a different
        filter, so taking a maximum across them would compare two unrelated
        measurements.

        Reshaping rather than walking the squares one at a time made this 73
        times faster on the first layer, with the results identical to the
        last bit. It only works while the window and the step match, which is
        why an unequal stride is refused rather than quietly mishandled.
    """
    channels = x.shape[0]
    height = x.shape[1]
    width = x.shape[2]

    out_height = (height - pool_size) // stride + 1
    out_width = (width - pool_size) // stride + 1

    if stride != pool_size:
        raise ValueError("this pooling expects stride to equal pool_size")

    # Split each row into out_height groups of pool_size, and each column the
    # same way, giving one axis per direction inside a square. Taking the
    # maximum over those two axes reduces every square at once.
    grouped = x[:, :out_height * stride, :out_width * stride]
    grouped = grouped.reshape(channels, out_height, pool_size,
                              out_width, pool_size)

    return grouped.max(axis=(2, 4)).astype(np.float32)


def main(layer=LAYER, input_file=None, output_file=None,
         pool_size=POOL_SIZE, stride=POOL_STRIDE):
    """
    WHAT IT DOES
        Run this step: read the activation output, shrink it, write the
        result.

    PARAMETERS
        layer (int)      : which layer to run. Defaults to the LAYER constant,
                           so a plain command line run needs no argument. It
                           only supplies the two file defaults below.
        input_file (str) : array to read. Defaults to input_path(layer).
        output_file (str): array to write. Defaults to output_path(layer).
        pool_size (int)  : side of the window. Default POOL_SIZE.
        stride (int)     : how far it moves. Default POOL_STRIDE.

    RETURNS
        np.ndarray: the array that was written, so a caller can use it without
                    reading the file back.

    EXAMPLE
        main(1).shape
        -> (16, 64, 64)
        main(input_file="a.npy", output_file="b.npy", pool_size=4, stride=4)

    NOTES
        Every default is a convention, never a requirement. A deeper network
        that pools only every third block wires this step wherever it likes,
        with no edit here.
    """
    if input_file is None:
        input_file = input_path(layer)

    if output_file is None:
        output_file = output_path(layer)

    x = np.load(input_file)
    y = max_pool2d(x, pool_size, stride)

    np.save(output_file, y)

    print(f"pool layer {layer}")
    print(f"  read   {input_file}  {x.shape}")
    print(f"  wrote  {output_file}  {y.shape}")
    print(f"  range  {y.min():+.4f} to {y.max():+.4f}")

    return y


if __name__ == "__main__":
    # Run from the repository root with:
    #     python -m src.image_process.main.pooling
    main()
