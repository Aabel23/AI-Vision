# =============================================================================
#  FILE     : src/backprob/pool_backward.py
#  MODULE   : backprob
#  STATUS   : IN DEVELOPMENT
#  LOCKED ON: (not locked)
# -----------------------------------------------------------------------------
#  PURPOSE
#      Push a gradient back through max pooling: give it all to the value that
#      won, and nothing to the three that lost.
#
#  INTRODUCTION
#      This file is one isolated step of the backward chain. It imports nothing
#      from this project and it holds no weights, because pooling has none.
#
#          src/result/grad_pool{LAYER}.npy  the gradient arriving, small
#          src/result/relu{LAYER}.npy       what pooling was handed, large
#                        |
#                        v
#          src/result/grad_relu{LAYER}.npy  the gradient continuing down
#
#      Going forward, each 2 x 2 square was replaced by its largest value. Only
#      that one value reached the rest of the network, so only it had any
#      influence on the loss, so only it is owed anything coming back. The
#      other three receive exactly 0.
#
#      The output is therefore SMALLER than what it produces: a gradient of
#      shape (128, 8, 8) becomes (128, 16, 16), three quarters of it zero. That
#      is the reverse of pooling shrinking the picture on the way forward.
#
#      This is why the forward pass keeps relu{LAYER}.npy. Which of the four
#      won cannot be recovered from the pooled output alone, and handing the
#      gradient to the wrong one of four is a mistake that never raises an
#      error - it just trains the wrong weights, quietly, forever.
#
#      When two values in a square tie, the first one found takes everything.
#      Any split would do; what matters is that the total handed down equals
#      the total that arrived.
#
#      This file does NOT know what a loss is and does NOT change any weight.
#
#  CONTENTS
#      - input_path()   : LAYER -> which gradient to read
#      - output_path()  : LAYER -> which gradient to write
#      - forward_path() : LAYER -> what the forward pass fed to pooling
#      - pool_backward(): gradient and forward input -> gradient below
#      - main()         : read, route, write
#
#  DEPENDS ON (what this file needs)
#      - numpy
#      - src/result/grad_pool{LAYER}.npy and src/result/relu{LAYER}.npy
#
#  USED BY (who needs this file)
#      - whatever runs the backward chain
#
#  RUN STANDALONE
#      From the repository root, after setting LAYER below:
#          python -m src.backprob.pool_backward
# =============================================================================

import numpy as np

RESULT_FOLDER = "src/result/rundata"

# Must match the window used going forward, in pooling.py.
POOL_SIZE = 2
POOL_STRIDE = 2

# Which layer this run handles. 1 to 4 are the convolution blocks.
LAYER = 4


def input_path(layer):
    """
    WHAT IT DOES
        Work out which gradient file this step reads.

    PARAMETERS
        layer (int): 1 to 4.

    RETURNS
        str: the gradient arriving from the layer above.

    EXAMPLE
        input_path(4)  -> "src/result/rundata/grad_pool4.npy"
    """
    return f"{RESULT_FOLDER}/grad_pool{layer}.npy"


def output_path(layer):
    """
    WHAT IT DOES
        Work out which gradient file this step writes.

    PARAMETERS
        layer (int): 1 to 4.

    RETURNS
        str: the gradient handed on to the activation of the same layer.

    EXAMPLE
        output_path(4)  -> "src/result/rundata/grad_relu4.npy"
    """
    return f"{RESULT_FOLDER}/grad_relu{layer}.npy"


def forward_path(layer):
    """
    WHAT IT DOES
        Work out which forward array says which value won each square.

    PARAMETERS
        layer (int): 1 to 4.

    RETURNS
        str: what the activation produced, which is what pooling was handed.

    EXAMPLE
        forward_path(4)  -> "src/result/rundata/relu4.npy"
    """
    return f"{RESULT_FOLDER}/relu{layer}.npy"


def pool_backward(grad_output, forward_input, pool_size=POOL_SIZE,
                  stride=POOL_STRIDE):
    """
    WHAT IT DOES
        Send each arriving gradient to the one position that won its square.

    HOW IT WORKS (step by step)
        1. Start with a gradient of zeros the size of the forward input.
        2. Walk the output positions, one channel at a time.
        3. For each, cut the square of the input it came from and find where
           the largest value sat.
        4. Add the arriving gradient at exactly that position.

    PARAMETERS
        grad_output (np.ndarray)  : shape (channels, out_h, out_w).
        forward_input (np.ndarray): shape (channels, height, width), what
                                    pooling was handed going forward.
        pool_size (int)           : side of the window. Default POOL_SIZE.
        stride (int)              : how far it moved. Default POOL_STRIDE.

    RETURNS
        np.ndarray: float32, shaped like forward_input, zero everywhere except
                    the winning positions.

    RAISES
        ValueError: the channel counts disagree.

    EXAMPLE
        pool_backward(np.ones((1, 1, 1)), np.array([[[1.0, 9.0], [3.0, 2.0]]]))
        -> array([[[0., 1.], [0., 0.]]], dtype=float32)

    NOTES
        np.argmax on the flattened square returns the first largest on a tie,
        so a tie hands everything to one winner rather than splitting. What
        must hold either way is that nothing is created or lost: the total
        going down equals the total that came in.
    """
    if grad_output.shape[0] != forward_input.shape[0]:
        raise ValueError(f"gradient has {grad_output.shape[0]} channels, "
                         f"forward input has {forward_input.shape[0]}")

    if stride != pool_size:
        raise ValueError("this pooling expects stride to equal pool_size")

    channels = grad_output.shape[0]
    out_height = grad_output.shape[1]
    out_width = grad_output.shape[2]

    grad_input = np.zeros_like(forward_input, dtype=np.float32)

    # Lay the squares out so the two axes inside one square sit side by side,
    # then flatten those two into a single axis of pool_size * pool_size. Every
    # square becomes one row, and finding the winner is a single argmax over
    # all of them instead of one call per square.
    covered = forward_input[:, :out_height * stride, :out_width * stride]
    squares = covered.reshape(channels, out_height, pool_size,
                              out_width, pool_size)
    squares = squares.transpose(0, 1, 3, 2, 4)
    squares = squares.reshape(channels, out_height, out_width,
                              pool_size * pool_size)

    winner = squares.argmax(axis=3)

    # Put the arriving gradient on the winner of each square, zero elsewhere.
    routed = np.zeros_like(squares, dtype=np.float32)
    np.put_along_axis(routed, winner[:, :, :, None],
                      grad_output[:, :, :, None].astype(np.float32), axis=3)

    # Fold the square axis back into rows and columns.
    routed = routed.reshape(channels, out_height, out_width,
                            pool_size, pool_size)
    routed = routed.transpose(0, 1, 3, 2, 4)
    routed = routed.reshape(channels, out_height * stride, out_width * stride)

    grad_input[:, :out_height * stride, :out_width * stride] = routed

    return grad_input


def main(layer=LAYER, grad_file=None, forward_file=None, output_file=None,
         pool_size=POOL_SIZE, stride=POOL_STRIDE):
    """
    WHAT IT DOES
        Run this step: read the arriving gradient and the forward input, route
        each gradient to its winner, write the result.

    PARAMETERS
        layer (int)       : which layer. Supplies the three defaults below.
        grad_file (str)   : gradient to read. Defaults to input_path(layer).
        forward_file (str): forward array. Defaults to forward_path(layer).
        output_file (str) : where to write. Defaults to output_path(layer).
        pool_size (int)   : side of the window used going forward.
        stride (int)      : how far it moved going forward.

    RETURNS
        np.ndarray: the gradient that was written.

    EXAMPLE
        main(4).shape
        -> (128, 16, 16)
    """
    if grad_file is None:
        grad_file = input_path(layer)

    if forward_file is None:
        forward_file = forward_path(layer)

    if output_file is None:
        output_file = output_path(layer)

    grad_output = np.load(grad_file)
    forward_input = np.load(forward_file)
    grad_input = pool_backward(grad_output, forward_input, pool_size, stride)

    np.save(output_file, grad_input)

    carrying = int((grad_input != 0).sum())

    print(f"pool backward layer {layer}")
    print(f"  read   {grad_file}  {grad_output.shape}")
    print(f"  read   {forward_file}  {forward_input.shape}")
    print(f"  wrote  {output_file}  {grad_input.shape}")
    print(f"  carrying {carrying} of {grad_input.size} positions"
          f"  (total in {grad_output.sum():+.6f},"
          f" total out {grad_input.sum():+.6f})")

    return grad_input


if __name__ == "__main__":
    # Run from the repository root with:
    #     python -m src.backprob.pool_backward
    main()
