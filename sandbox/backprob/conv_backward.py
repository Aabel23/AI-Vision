# =============================================================================
#  FILE     : src/backprob/conv_backward.py
#  MODULE   : backprob
#  STATUS   : IN DEVELOPMENT
#  LOCKED ON: (not locked)
# -----------------------------------------------------------------------------
#  PURPOSE
#      Push a gradient back through a convolution layer: what its kernels and
#      biases should change by, and what the layer below should be told.
#
#  INTRODUCTION
#      This file is one isolated step of the backward chain. It imports nothing
#      from this project. It is the hardest of the four, for two reasons that
#      do not arise in the 1 x 1 head.
#
#      THE WINDOW SLIDES. One kernel weight was used at every output position,
#      so its gradient is a sum over all of them. Conversely one input pixel
#      was read by up to nine different window placements, so its gradient is a
#      sum over those too. Nothing here is a one-to-one hand-off.
#
#      THE PADDING WAS COPIED, NOT INVENTED. The forward pass padded with
#      mode="edge", which repeats the border pixel rather than inserting a
#      zero. A repeated pixel is the SAME pixel, so gradient landing on the pad
#      belongs to the real pixel it was copied from and has to be folded back
#      onto it. Dropping it instead would quietly starve every edge pixel of
#      part of its gradient.
#
#          src/result/grad_conv{LAYER}.npy    gradient arriving from ReLU
#          src/result/pool{LAYER-1}.npy       what this layer was fed
#          models/weights.npz                   conv{LAYER}_kernel
#                        |
#                        v
#          grad_conv{LAYER}_kernel.npy   how to change each weight
#          grad_conv{LAYER}_bias.npy     how to change each bias
#          grad_pool{LAYER-1}.npy        what the layer below is told
#
#      Layer 1 is fed the image rather than a pooling output, so its gradient
#      goes to grad_input.npy. Nothing consumes that file: an image is not a
#      weight and never gets updated. It is written because a chain that
#      stopped early would be harder to check than one that runs to the end.
#
#      This file does NOT know what a loss is and does NOT change any weight.
#
#  CONTENTS
#      - input_path()      : LAYER -> which gradient to read
#      - forward_path()    : LAYER -> what this layer was fed
#      - output_paths()    : LAYER -> the three files written
#      - load_layer_kernel(): the kernel out of the archive
#      - conv_backward()   : one gradient in, three gradients out
#      - main()            : read, differentiate, write three files
#
#  DEPENDS ON (what this file needs)
#      - numpy
#      - models/weights.npz, and the arrays the forward pass left behind
#
#  USED BY (who needs this file)
#      - whatever runs the backward chain
#
#  RUN STANDALONE
#      From the repository root, after setting LAYER below:
#          python -m src.backprob.conv_backward
# =============================================================================

import numpy as np

RESULT_FOLDER = "src/result/rundata"
WEIGHTS_FILE = "models/weights.npz"

# Which layer this run handles. 1 to 4 are the convolution blocks.
LAYER = 4


def input_path(layer):
    """
    WHAT IT DOES
        Work out which gradient file this step reads.

    PARAMETERS
        layer (int): 1 to 4.

    RETURNS
        str: the gradient the activation of the same layer handed down.

    EXAMPLE
        input_path(4)  -> "src/result/rundata/grad_conv4.npy"
    """
    return f"{RESULT_FOLDER}/grad_conv{layer}.npy"


def forward_path(layer):
    """
    WHAT IT DOES
        Work out which forward array this layer was fed.

    PARAMETERS
        layer (int): 1 to 4.

    RETURNS
        str: the image for layer 1, the pooling output below it otherwise.

    EXAMPLE
        forward_path(1)  -> "src/result/rundata/input.npy"
        forward_path(4)  -> "src/result/rundata/pool3.npy"
    """
    if layer == 1:
        return f"{RESULT_FOLDER}/input.npy"

    return f"{RESULT_FOLDER}/pool{layer - 1}.npy"


def output_paths(layer):
    """
    WHAT IT DOES
        Work out the three files this step writes.

    PARAMETERS
        layer (int): 1 to 4.

    RETURNS
        tuple: (kernel gradient, bias gradient, gradient for the layer below).

    EXAMPLE
        output_paths(4)
        -> ("src/result/rundata/grad_conv4_kernel.npy",
            "src/result/rundata/grad_conv4_bias.npy",
            "src/result/rundata/grad_pool3.npy")
    """
    kernel_file = f"{RESULT_FOLDER}/grad_conv{layer}_kernel.npy"
    bias_file = f"{RESULT_FOLDER}/grad_conv{layer}_bias.npy"

    if layer == 1:
        below_file = f"{RESULT_FOLDER}/grad_input.npy"
    else:
        below_file = f"{RESULT_FOLDER}/grad_pool{layer - 1}.npy"

    return kernel_file, bias_file, below_file


def load_layer_kernel(layer=None, kernel_key=None, weights_file=WEIGHTS_FILE):
    """
    WHAT IT DOES
        Pull one layer's kernel out of the weight archive.

    PARAMETERS
        layer (int)       : 1 to 4, used only to build the default key name.
        kernel_key (str)  : name of the kernel array. Defaults to
                            "conv{layer}_kernel".
        weights_file (str): the .npz to read. Default WEIGHTS_FILE.

    RETURNS
        np.ndarray: shape (channels_out, channels_in, size, size).

    EXAMPLE
        load_layer_kernel(4).shape
        -> (128, 64, 3, 3)
    """
    if kernel_key is None:
        kernel_key = f"conv{layer}_kernel"

    with np.load(weights_file) as archive:
        return archive[kernel_key]


def fold_padding(grad_padded, height, width, pad):
    """
    WHAT IT DOES
        Return gradient that landed on the padded border to the real pixels it
        was copied from.

    HOW IT WORKS (step by step)
        1. Work out, for every padded row, which real row it came from. The
           forward pass used mode="edge", so that is the padded index minus the
           pad, clamped to the real range.
        2. Do the same for columns.
        3. Add each padded entry onto its source. np.add.at is used rather than
           plain indexing because several padded entries share one source and
           all of their contributions must pile up.

    PARAMETERS
        grad_padded (np.ndarray): shape (channels, height + 2*pad,
                                  width + 2*pad).
        height (int)            : height before padding.
        width (int)             : width before padding.
        pad (int)               : how many rows and columns were added a side.

    RETURNS
        np.ndarray: float32, shape (channels, height, width).

    EXAMPLE
        fold_padding(np.ones((1, 3, 3)), 1, 1, 1)
        -> array([[[9.]]], dtype=float32)

    NOTES
        With zero padding this step would be a plain crop, since a zero has no
        source to give anything back to. Edge padding copies a real pixel, and
        a copy's gradient belongs to its original.
    """
    channels = grad_padded.shape[0]
    grad_input = np.zeros((channels, height, width), dtype=np.float32)

    row_source = np.clip(np.arange(height + 2 * pad) - pad, 0, height - 1)
    col_source = np.clip(np.arange(width + 2 * pad) - pad, 0, width - 1)

    np.add.at(grad_input,
              (slice(None), row_source[:, None], col_source[None, :]),
              grad_padded)

    return grad_input


def conv_backward(grad_output, forward_input, kernel):
    """
    WHAT IT DOES
        Turn the gradient at a convolution's output into three gradients: one
        for its kernel, one for its bias, and one for the layer below it.

    HOW IT WORKS (step by step)
        1. Rebuild the padded input exactly as the forward pass built it.
        2. Bias: add the arriving gradient up over every position, per filter.
        3. Kernel: for each filter and each of the 9 offsets in the window,
           multiply the arriving gradient by the slice of padded input that
           offset lined up with, and sum over positions.
        4. Below: for each filter and offset, scatter the arriving gradient
           back into the padded input, scaled by the weight it came through.
        5. Fold the padded border back onto the real pixels.

    PARAMETERS
        grad_output (np.ndarray)  : shape (channels_out, height, width).
        forward_input (np.ndarray): shape (channels_in, height, width).
        kernel (np.ndarray)       : shape (channels_out, channels_in, size,
                                    size).

    RETURNS
        tuple: (grad_kernel, grad_bias, grad_input) shaped like the kernel,
               like the bias, and like forward_input.

    RAISES
        ValueError: the shapes disagree about how many channels there are.

    EXAMPLE
        conv_backward(np.zeros((16, 8, 8), dtype=np.float32),
                      np.zeros((3, 8, 8), dtype=np.float32),
                      np.zeros((16, 3, 3, 3), dtype=np.float32))[0].shape
        -> (16, 3, 3, 3)

    NOTES
        The slice padded[:, ki:ki+height, kj:kj+width] is every place the
        window offset (ki, kj) ever landed, all at once. That one line is what
        keeps a sliding window from turning into four nested loops.
    """
    channels_out = kernel.shape[0]
    channels_in = kernel.shape[1]
    kernel_size = kernel.shape[2]
    pad = kernel_size // 2

    if grad_output.shape[0] != channels_out:
        raise ValueError(f"gradient has {grad_output.shape[0]} channels, "
                         f"kernel expects {channels_out}")

    if forward_input.shape[0] != channels_in:
        raise ValueError(f"input has {forward_input.shape[0]} channels, "
                         f"kernel expects {channels_in}")

    height = forward_input.shape[1]
    width = forward_input.shape[2]

    padded = np.pad(forward_input, ((0, 0), (pad, pad), (pad, pad)),
                    mode="edge")

    grad_kernel = np.zeros_like(kernel, dtype=np.float32)
    grad_bias = np.zeros(channels_out, dtype=np.float32)
    grad_padded = np.zeros_like(padded, dtype=np.float32)

    # The bias collects the arriving gradient at every position it was added to.
    grad_bias = grad_output.sum(axis=(1, 2)).astype(np.float32)

    # One pass per position inside the window, nine of them for a 3x3 kernel,
    # with every filter handled at once instead of one at a time.
    for ki in range(kernel_size):
        for kj in range(kernel_size):

            # Every place this offset of the window ever landed.
            window = padded[:, ki: ki + height, kj: kj + width]

            # A weight's blame is the input it multiplied, summed over the
            # positions it acted at. Contracting both spatial axes leaves one
            # number per (filter, input channel) pair.
            grad_kernel[:, :, ki, kj] = np.tensordot(
                grad_output, window, axes=([1, 2], [1, 2]))

            # An input's blame is the weight it went through, summed over the
            # filters it fed.
            grad_padded[:, ki: ki + height, kj: kj + width] += np.tensordot(
                kernel[:, :, ki, kj], grad_output, axes=([0], [0]))

    grad_input = fold_padding(grad_padded, height, width, pad)

    return grad_kernel, grad_bias, grad_input


def main(layer=LAYER, grad_file=None, forward_file=None, kernel_grad_file=None,
         bias_grad_file=None, input_grad_file=None, kernel_key=None,
         weights_file=WEIGHTS_FILE):
    """
    WHAT IT DOES
        Run this step: read the arriving gradient and what this layer was fed,
        push the gradient back through it, write the three results.

    PARAMETERS
        layer (int)           : which layer. Supplies every default below.
        grad_file (str)       : gradient to read.
        forward_file (str)    : what this layer was fed going forward.
        kernel_grad_file (str): where the kernel gradient goes.
        bias_grad_file (str)  : where the bias gradient goes.
        input_grad_file (str) : where the gradient for the layer below goes.
        kernel_key (str)      : kernel name in the archive.
        weights_file (str)    : the .npz to read.

    RETURNS
        tuple: (grad_kernel, grad_bias, grad_input).

    EXAMPLE
        main(4)[0].shape
        -> (128, 64, 3, 3)
    """
    default_kernel, default_bias, default_below = output_paths(layer)

    if grad_file is None:
        grad_file = input_path(layer)

    if forward_file is None:
        forward_file = forward_path(layer)

    if kernel_grad_file is None:
        kernel_grad_file = default_kernel

    if bias_grad_file is None:
        bias_grad_file = default_bias

    if input_grad_file is None:
        input_grad_file = default_below

    grad_output = np.load(grad_file)
    forward_input = np.load(forward_file)
    kernel = load_layer_kernel(layer, kernel_key, weights_file)

    grad_kernel, grad_bias, grad_input = conv_backward(grad_output,
                                                       forward_input, kernel)

    np.save(kernel_grad_file, grad_kernel)
    np.save(bias_grad_file, grad_bias)
    np.save(input_grad_file, grad_input)

    print(f"conv backward layer {layer}")
    print(f"  read   {grad_file}  {grad_output.shape}")
    print(f"  read   {forward_file}  {forward_input.shape}")
    print(f"  wrote  {kernel_grad_file}  {grad_kernel.shape}")
    print(f"  wrote  {bias_grad_file}  {grad_bias.shape}")
    print(f"  wrote  {input_grad_file}  {grad_input.shape}")
    print(f"  kernel gradient range  {grad_kernel.min():+.6f}"
          f" to {grad_kernel.max():+.6f}")

    return grad_kernel, grad_bias, grad_input


if __name__ == "__main__":
    # Run from the repository root with:
    #     python -m src.backprob.conv_backward
    main()
