# =============================================================================
#  FILE     : src/image_process/main/activate.py
#  MODULE   : image_process / main
#  STATUS   : 🔒 LEGACY — LOCKED
#  LOCKED ON: 2026-09-02
# -----------------------------------------------------------------------------
#  PURPOSE
#      Delete every negative number one convolution layer produced, reading
#      from disk and writing back to disk.
#
#  INTRODUCTION
#      This file is one isolated step of the pipeline. It imports nothing from
#      this project and it needs no weights at all: ReLU has nothing to learn,
#      so the archive is never opened here.
#
#          src/progress/conv{LAYER}.npy   what the convolution produced
#                        |
#                        v
#          src/progress/relu{LAYER}.npy   the same array with negatives gone
#
#      LAYER at the top decides which layer this run handles, and picks both
#      file names from it.
#
#      Why the network needs this at all: convolution is a multiply-and-add,
#      which is a straight line. Stacking four straight lines gives another
#      straight line, so four conv layers without ReLU would be no stronger
#      than one. ReLU is the bend between them.
#
#      An earlier version of this file read conv.jpg and wrote activate.jpg.
#      Measured on the real files, it changed exactly 0 pixels: the clipping
#      needed to save a .jpg had already removed every negative value before
#      ReLU saw it. Reading and writing .npy is what makes this step do
#      anything at all.
#
#      This file does NOT convolve, does NOT pool and does NOT chain itself to
#      anything.
#
#  CONTENTS
#      - input_path()  : LAYER -> which .npy to read
#      - output_path() : LAYER -> which .npy to write
#      - relu()        : array of any shape -> negatives replaced by 0
#      - main()        : read, activate, write
#
#  DEPENDS ON (what this file needs)
#      - numpy
#      - src/progress/conv{LAYER}.npy
#
#  USED BY (who needs this file)
#      - whatever runs the layers in order later on
#
#  RUN STANDALONE
#      From the repository root, after setting LAYER below:
#          python -m src.image_process.main.activate
# =============================================================================

import numpy as np

# Where intermediate arrays are kept, relative to the repository root.
PROGRESS_FOLDER = "src/progress"

# Which layer this run handles. 1 to 4 are the convolution blocks. There is no
# layer 5 here: the output head deliberately has no activation after it, so
# that its five numbers stay free to go negative.
LAYER = 1


def input_path(layer):
    """
    WHAT IT DOES
        Work out which .npy file this layer reads.

    PARAMETERS
        layer (int): 1 to 4.

    RETURNS
        str: the convolution output of the same layer.

    EXAMPLE
        input_path(2)  -> "src/progress/conv2.npy"
    """
    return f"{PROGRESS_FOLDER}/conv{layer}.npy"


def output_path(layer):
    """
    WHAT IT DOES
        Work out which .npy file this layer writes.

    PARAMETERS
        layer (int): 1 to 4.

    RETURNS
        str: the path this step saves to.

    EXAMPLE
        output_path(2)  -> "src/progress/relu2.npy"
    """
    return f"{PROGRESS_FOLDER}/relu{layer}.npy"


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
        matter. Note it is np.maximum and not np.max: the first compares two
        things, the second finds the largest value inside one array.
    """
    return np.maximum(0, x)


def main(layer=LAYER, input_file=None, output_file=None):
    """
    WHAT IT DOES
        Run this step: read the convolution output, drop its negatives, write
        the result.

    PARAMETERS
        layer (int)      : which layer to run. Defaults to the LAYER constant,
                           so a plain command line run needs no argument. It
                           only supplies the two defaults below.
        input_file (str) : array to read. Defaults to input_path(layer).
        output_file (str): array to write. Defaults to output_path(layer).

    RETURNS
        np.ndarray: the array that was written, so a caller can use it without
                    reading the file back.

    EXAMPLE
        main(1).min()
        -> 0.0
        main(input_file="a.npy", output_file="b.npy")

    NOTES
        Both defaults are a convention, never a requirement. This step has no
        weights, so a file name is the only thing it needs told.
    """
    if input_file is None:
        input_file = input_path(layer)

    if output_file is None:
        output_file = output_path(layer)

    x = np.load(input_file)
    y = relu(x)

    np.save(output_file, y)

    erased = int((x < 0).sum())

    print(f"relu layer {layer}")
    print(f"  read   {input_file}  {x.shape}")
    print(f"  wrote  {output_file}  {y.shape}")
    print(f"  erased {erased} of {x.size} values ({100 * erased / x.size:.1f}%)")
    print(f"  range  {y.min():+.4f} to {y.max():+.4f}")

    return y


if __name__ == "__main__":
    # Run from the repository root with:
    #     python -m src.image_process.main.activate
    main()
