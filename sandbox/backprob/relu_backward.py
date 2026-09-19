# =============================================================================
#  FILE     : src/backprob/relu_backward.py
#  MODULE   : backprob
#  STATUS   : IN DEVELOPMENT
#  LOCKED ON: (not locked)
# -----------------------------------------------------------------------------
#  PURPOSE
#      Push a gradient back through ReLU: let it through where the forward pass
#      let a value through, and block it everywhere else.
#
#  INTRODUCTION
#      This file is one isolated step of the backward chain. It imports nothing
#      from this project and it holds no weights, because ReLU has none.
#
#          src/result/grad_relu{LAYER}.npy  the gradient arriving from below
#          src/result/conv{LAYER}.npy       what ReLU was handed going forward
#                        |
#                        v
#          src/result/grad_conv{LAYER}.npy  the gradient continuing down
#
#      ReLU is max(0, x), so its slope is 1 wherever x was positive and 0
#      wherever it was not. Multiplying by that is the whole operation:
#
#          grad_in = grad_out * (x > 0)
#
#      A value that was cut to zero going forward had no influence on the loss,
#      so nothing is owed to it coming back. Roughly 54% of the values in this
#      network are in that state, which is measured and printed on every run.
#
#      This is why the forward pass keeps conv{LAYER}.npy: the mask cannot be
#      recovered from the ReLU output alone. An output of exactly 0 could have
#      come from an input of 0 or from any negative number, and those two want
#      different things on the way back.
#
#      This file does NOT know what a loss is and does NOT change any weight.
#
#  CONTENTS
#      - input_path()  : LAYER -> which gradient to read
#      - output_path() : LAYER -> which gradient to write
#      - forward_path(): LAYER -> what the forward pass fed to ReLU
#      - relu_backward(): gradient and forward input -> gradient below
#      - main()        : read, mask, write
#
#  DEPENDS ON (what this file needs)
#      - numpy
#      - src/result/grad_relu{LAYER}.npy and src/result/conv{LAYER}.npy
#
#  USED BY (who needs this file)
#      - whatever runs the backward chain
#
#  RUN STANDALONE
#      From the repository root, after setting LAYER below:
#          python -m src.backprob.relu_backward
# =============================================================================

import numpy as np

RESULT_FOLDER = "src/result/rundata"

# Which layer this run handles. 1 to 4 are the convolution blocks.
LAYER = 4


def input_path(layer):
    """
    WHAT IT DOES
        Work out which gradient file this step reads.

    PARAMETERS
        layer (int): 1 to 4.

    RETURNS
        str: the gradient the pooling step below handed up.

    EXAMPLE
        input_path(4)  -> "src/result/rundata/grad_relu4.npy"
    """
    return f"{RESULT_FOLDER}/grad_relu{layer}.npy"


def output_path(layer):
    """
    WHAT IT DOES
        Work out which gradient file this step writes.

    PARAMETERS
        layer (int): 1 to 4.

    RETURNS
        str: the gradient handed on to the convolution of the same layer.

    EXAMPLE
        output_path(4)  -> "src/result/rundata/grad_conv4.npy"
    """
    return f"{RESULT_FOLDER}/grad_conv{layer}.npy"


def forward_path(layer):
    """
    WHAT IT DOES
        Work out which forward array this step needs to rebuild the mask.

    PARAMETERS
        layer (int): 1 to 4.

    RETURNS
        str: what the convolution produced, which is what ReLU was handed.

    EXAMPLE
        forward_path(4)  -> "src/result/rundata/conv4.npy"
    """
    return f"{RESULT_FOLDER}/conv{layer}.npy"


def relu_backward(grad_output, forward_input):
    """
    WHAT IT DOES
        Block the gradient wherever the forward pass blocked the value.

    PARAMETERS
        grad_output (np.ndarray)  : gradient arriving, any shape.
        forward_input (np.ndarray): what ReLU was handed, the same shape.

    RETURNS
        np.ndarray: float32, the same shape, zero wherever forward_input was
                    not positive.

    RAISES
        ValueError: the two shapes disagree.

    EXAMPLE
        relu_backward(np.array([2.0, 3.0]), np.array([-1.0, 5.0]))
        -> array([0., 3.], dtype=float32)

    NOTES
        The comparison is strictly greater than zero, matching np.maximum(0, x)
        going forward: an input of exactly 0 passes nothing back. That single
        point is where the slope is undefined, and every implementation has to
        pick a side; picking 0 keeps a dead value dead.
    """
    if grad_output.shape != forward_input.shape:
        raise ValueError(f"gradient is {grad_output.shape}, "
                         f"forward input is {forward_input.shape}")

    mask = forward_input > 0

    return (grad_output * mask).astype(np.float32)


def main(layer=LAYER, grad_file=None, forward_file=None, output_file=None):
    """
    WHAT IT DOES
        Run this step: read the arriving gradient and the forward input, mask
        one with the other, write the result.

    PARAMETERS
        layer (int)        : which layer. Supplies the three defaults below.
        grad_file (str)    : gradient to read. Defaults to input_path(layer).
        forward_file (str) : forward array. Defaults to forward_path(layer).
        output_file (str)  : where to write. Defaults to output_path(layer).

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
    grad_input = relu_backward(grad_output, forward_input)

    np.save(output_file, grad_input)

    blocked = int((forward_input <= 0).sum())

    print(f"relu backward layer {layer}")
    print(f"  read   {grad_file}  {grad_output.shape}")
    print(f"  read   {forward_file}  {forward_input.shape}")
    print(f"  wrote  {output_file}  {grad_input.shape}")
    print(f"  blocked {blocked} of {forward_input.size} values"
          f" ({100 * blocked / forward_input.size:.1f}%)")

    return grad_input


if __name__ == "__main__":
    # Run from the repository root with:
    #     python -m src.backprob.relu_backward
    main()
