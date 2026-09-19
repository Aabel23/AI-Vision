# =============================================================================
#  FILE     : src/image_process/main/head.py
#  MODULE   : image_process / main
#  STATUS   : unlocked
#  LOCKED ON: 2026-09-02
# -----------------------------------------------------------------------------
#  PURPOSE
#      Turn the last pile of feature maps into the grid of predictions.
#
#  INTRODUCTION
#      This file is one isolated step of the pipeline. It imports nothing from
#      this project; the weights arrive out of the archive on disk.
#
#          src/result/pool{LAST}.npy   the last block's output
#          models/weights.npz            head_kernel and head_bias
#                        |
#                        v
#          src/result/rundata/head.npy         (5, 8, 8), the prediction grid
#
#      It is a separate file from conv_filter.py for two reasons that are not
#      about naming. Its kernel is 1 x 1, so it mixes channels without looking
#      at neighbouring pixels at all. And nothing follows it: no activation,
#      no pooling. Those five numbers per cell have to stay free to go
#      negative, because a decoder reads them through a sigmoid and a very
#      negative value is what places a box near the left edge of its cell.
#
#      The 128 feature maps arriving here are DESCRIPTIONS - "an edge sits
#      here", "skin colour there". The five maps leaving are CONCLUSIONS - is
#      a person centred in this cell, where inside it, how big.
#
#      This file does NOT activate, does NOT pool, does NOT decode and does
#      NOT chain itself to anything.
#
#  CONTENTS
#      - last_block_number() : read the architecture to find the last block
#      - input_path()        : which .npy to read
#      - output_path()       : which .npy to write
#      - load_head_weights() : head_kernel and head_bias out of the .npz
#      - conv1x1()           : mix channels, one output position at a time
#      - main()              : read, mix, write
#
#  DEPENDS ON (what this file needs)
#      - numpy
#      - models/weights.npz
#      - src/result/pool{LAST}.npy
#
#  USED BY (who needs this file)
#      - whatever runs the layers in order later on
#
#  RUN STANDALONE
#      From the repository root:
#          python -m src.image_process.main.head
# =============================================================================

import numpy as np

# Where the weights live and where intermediate arrays are kept, both relative
# to the repository root.
WEIGHTS_FILE = "models/weights.npz"
RESULT_FOLDER = "src/result/rundata"

# Name of the architecture entry listing one filter count per conv block. Its
# length says how many blocks run before this step, so the number 4 is never
# typed into this file.
CONV_CHANNELS_KEY = "arch_CONV_CHANNELS"


def last_block_number(weights_file=WEIGHTS_FILE):
    """
    WHAT IT DOES
        Work out how many convolution blocks run before the head.

    PARAMETERS
        weights_file (str): the .npz to read. Default WEIGHTS_FILE.

    RETURNS
        int: the number of the last block, so 4 for a network built with
             four blocks.

    EXAMPLE
        last_block_number()
        -> 4

    NOTES
        Reading it from the archive means adding a fifth block to the network
        moves this step along with it, with no edit here.
    """
    with np.load(weights_file) as archive:
        return int(len(archive[CONV_CHANNELS_KEY]))


def input_path(weights_file=WEIGHTS_FILE):
    """
    WHAT IT DOES
        Work out which .npy file this step reads.

    PARAMETERS
        weights_file (str): the .npz holding the architecture.

    RETURNS
        str: the pooling output of the last block.

    EXAMPLE
        input_path()  -> "src/result/rundata/pool4.npy"
    """
    return f"{RESULT_FOLDER}/pool{last_block_number(weights_file)}.npy"


def output_path():
    """
    WHAT IT DOES
        Work out which .npy file this step writes.

    RETURNS
        str: the path this step saves to.

    EXAMPLE
        output_path()  -> "src/result/rundata/head.npy"
    """
    return f"{RESULT_FOLDER}/head.npy"


def load_head_weights(kernel_key="head_kernel", bias_key="head_bias",
                      weights_file=WEIGHTS_FILE):
    """
    WHAT IT DOES
        Pull the head kernel and bias out of the weight archive.

    PARAMETERS
        kernel_key (str)  : name of the kernel array inside the archive.
        bias_key (str)    : name of the bias array.
        weights_file (str): the .npz to read. Default WEIGHTS_FILE.

    RETURNS
        tuple: (kernel, bias). The kernel has shape (values_per_cell,
               channels_in, 1, 1) and the bias (values_per_cell,).

    RAISES
        FileNotFoundError: the archive does not exist.

    EXAMPLE
        load_head_weights()[0].shape
        -> (5, 128, 1, 1)
    """
    with np.load(weights_file) as archive:
        return archive[kernel_key], archive[bias_key]


def conv1x1(x, kernel, bias):
    """
    WHAT IT DOES
        Mix the channels at every position, without looking at neighbours.

    HOW IT WORKS (step by step)
        1. Flatten the 1 x 1 kernel down to one weight per input channel, so
           each output value is a plain dot product.
        2. At every grid position, multiply the stack of input channels by one
           filter's weights and add the results together.
        3. Add that filter's bias.

    PARAMETERS
        x (np.ndarray)     : input, shape (channels_in, height, width).
        kernel (np.ndarray): shape (channels_out, channels_in, 1, 1).
        bias (np.ndarray)  : shape (channels_out,).

    RETURNS
        np.ndarray: float32, shape (channels_out, height, width). Height and
                    width are untouched: a 1 x 1 window covers one position.

    RAISES
        ValueError: the input has a different number of channels than the
                    kernel expects.

    EXAMPLE
        conv1x1(np.zeros((128, 8, 8), dtype=np.float32),
                np.zeros((5, 128, 1, 1), dtype=np.float32),
                np.zeros(5, dtype=np.float32)).shape
        -> (5, 8, 8)

    NOTES
        This is conv2d with the padding and the sliding window removed. Both
        drop out because a 1 x 1 kernel never reaches past the pixel it sits
        on, which is exactly why the head cannot blur one cell into the next.
    """
    if x.shape[0] != kernel.shape[1]:
        raise ValueError(f"input has {x.shape[0]} channels, "
                         f"kernel expects {kernel.shape[1]}")

    channels_out = kernel.shape[0]
    height = x.shape[1]
    width = x.shape[2]

    # (channels_out, channels_in, 1, 1) -> (channels_out, channels_in)
    flat_kernel = kernel.reshape(channels_out, kernel.shape[1])
    output = np.zeros((channels_out, height, width), dtype=np.float32)

    for value_number in range(channels_out):
        for i in range(height):
            for j in range(width):

                # The whole stack of channels at this one position.
                column = x[:, i, j]
                dot_product = np.sum(column * flat_kernel[value_number])
                output[value_number, i, j] = dot_product + bias[value_number]

    return output


def main(input_file=None, output_file=None, kernel_key="head_kernel",
         bias_key="head_bias", weights_file=WEIGHTS_FILE):
    """
    WHAT IT DOES
        Run this step: read the last block's output, mix its channels into the
        prediction grid, write the result.

    PARAMETERS
        input_file (str)  : array to read. Defaults to input_path().
        output_file (str) : array to write. Defaults to output_path().
        kernel_key (str)  : kernel name in the archive.
        bias_key (str)    : bias name in the archive.
        weights_file (str): the .npz to read. Default WEIGHTS_FILE.

    RETURNS
        np.ndarray: the array that was written, shape (5, 8, 8), so a caller
                    can use it without reading the file back.

    EXAMPLE
        main().shape
        -> (5, 8, 8)
        main(input_file="a.npy", output_file="b.npy",
             kernel_key="head2_kernel", bias_key="head2_bias")

    NOTES
        Every default is a convention, never a requirement. A model with two
        heads wires the second one through the same file.
    """
    if input_file is None:
        input_file = input_path(weights_file)

    if output_file is None:
        output_file = output_path()

    x = np.load(input_file)
    kernel, bias = load_head_weights(kernel_key, bias_key, weights_file)
    y = conv1x1(x, kernel, bias)

    np.save(output_file, y)

    print("head")
    print(f"  read   {input_file}  {x.shape}")
    print(f"  kernel {kernel.shape}")
    print(f"  wrote  {output_file}  {y.shape}")
    print(f"  range  {y.min():+.4f} to {y.max():+.4f}")

    return y


if __name__ == "__main__":
    # Run from the repository root with:
    #     python -m src.image_process.main.head
    main()
