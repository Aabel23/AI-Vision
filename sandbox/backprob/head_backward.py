# =============================================================================
#  FILE     : src/backprob/head_backward.py
#  MODULE   : backprob
#  STATUS   : IN DEVELOPMENT
#  LOCKED ON: (not locked)
# -----------------------------------------------------------------------------
#  PURPOSE
#      Push a gradient back through the output head: what the head's own
#      weights should change by, and what the layer below should be told.
#
#  INTRODUCTION
#      This file is one isolated step of the backward chain. It imports nothing
#      from this project and it knows nothing about the loss: a gradient
#      arrives, and the only question is how it travels through one 1 x 1
#      convolution.
#
#          src/result/rundata/grad_head.npy  how the loss reacts to each output
#          src/result/rundata/pool4.npy      what the head was fed going forward
#          models/weights.npz          head_kernel, to route the gradient down
#                        |
#                        v
#          grad_head_kernel.npy   how to change each of the 640 weights
#          grad_head_bias.npy     how to change each of the 5 biases
#          grad_pool4.npy         what the layer below is told
#
#      THREE ANSWERS FROM ONE INPUT. Going forward the head computed
#
#          out[v,i,j] = sum over c of  in[c,i,j] * kernel[v,c]  +  bias[v]
#
#      so each of the three is a different way of reading that same line.
#
#          d out / d kernel[v,c] = in[c,i,j]      a weight's blame is the input
#                                                 it was multiplied by, summed
#                                                 over every position it acted
#
#          d out / d bias[v]     = 1              a bias touches every position
#                                                 equally, so its gradient is
#                                                 just the sum
#
#          d out / d in[c,i,j]   = kernel[v,c]    the input's blame is the
#                                                 weight it was multiplied by,
#                                                 summed over the 5 outputs it
#                                                 fed
#
#      This is why the forward pass keeps every stage on disk. A weight's
#      gradient cannot be worked out from the gradient alone: it needs the
#      input that weight was multiplied by, which is pool4.npy.
#
#      A 1 x 1 kernel never reaches past the position it sits on, so no padding
#      and no shifting appear anywhere below. That is the whole difference
#      between this file and the backward pass of a 3 x 3 convolution.
#
#      This file does NOT know what a loss is and does NOT change any weight.
#      Applying a gradient is the update step's job.
#
#  CONTENTS
#      - load_head_kernel() : the head kernel out of the archive
#      - head_backward()    : one gradient in, three gradients out
#      - main()             : read, differentiate, write three files
#
#  DEPENDS ON (what this file needs)
#      - numpy
#      - models/weights.npz, src/result/rundata/grad_head.npy, src/result/rundata/pool4.npy
#
#  USED BY (who needs this file)
#      - whatever runs the backward chain
#
#  RUN STANDALONE
#      From the repository root:
#          python -m src.backprob.head_backward
# =============================================================================

import numpy as np

RESULT_FOLDER = "src/result/rundata"
WEIGHTS_FILE = "models/weights.npz"


def load_head_kernel(kernel_key="head_kernel", weights_file=WEIGHTS_FILE):
    """
    WHAT IT DOES
        Pull the head kernel out of the weight archive.

    PARAMETERS
        kernel_key (str)  : name of the kernel array inside the archive.
        weights_file (str): the .npz to read. Default WEIGHTS_FILE.

    RETURNS
        np.ndarray: shape (values_out, channels_in, 1, 1).

    RAISES
        FileNotFoundError: the archive does not exist.

    EXAMPLE
        load_head_kernel().shape
        -> (5, 128, 1, 1)

    NOTES
        Only the kernel is needed. A bias never affects where a gradient goes,
        it only collects one of its own.
    """
    with np.load(weights_file) as archive:
        return archive[kernel_key]


def head_backward(grad_output, layer_input, kernel):
    """
    WHAT IT DOES
        Turn the gradient at the head's output into three gradients: one for
        its kernel, one for its bias, and one for the layer below it.

    HOW IT WORKS (step by step)
        1. Flatten the 1 x 1 kernel to one weight per input channel, since a
           window of one pixel has no shape worth keeping.
        2. Kernel: for each output value and each input channel, multiply the
           incoming gradient by the input the weight acted on, and add that up
           over every grid position.
        3. Bias: add the incoming gradient up over every position. A bias was
           added once per position, so it collects all of them.
        4. Input: for each input channel, add up the incoming gradients of the
           five outputs it fed, each scaled by the weight it went through.

    PARAMETERS
        grad_output (np.ndarray): shape (values_out, height, width), how the
                                  loss reacts to each output number.
        layer_input (np.ndarray): shape (channels_in, height, width), what the
                                  head was handed going forward.
        kernel (np.ndarray)     : shape (values_out, channels_in, 1, 1).

    RETURNS
        tuple: (grad_kernel, grad_bias, grad_input) shaped like the kernel,
               like the bias, and like layer_input.

    RAISES
        ValueError: the shapes disagree about how many channels or values
                    there are.

    EXAMPLE
        head_backward(np.zeros((5, 8, 8), dtype=np.float32),
                      np.zeros((128, 8, 8), dtype=np.float32),
                      np.zeros((5, 128, 1, 1), dtype=np.float32))[0].shape
        -> (5, 128, 1, 1)

    NOTES
        Every sum here runs over the 64 grid positions, because one weight was
        used at all 64 of them. A weight used many times collects blame from
        every use.
    """
    values_out = kernel.shape[0]
    channels_in = kernel.shape[1]

    if grad_output.shape[0] != values_out:
        raise ValueError(f"gradient has {grad_output.shape[0]} values, "
                         f"kernel expects {values_out}")

    if layer_input.shape[0] != channels_in:
        raise ValueError(f"input has {layer_input.shape[0]} channels, "
                         f"kernel expects {channels_in}")

    flat_kernel = kernel.reshape(values_out, channels_in)

    grad_kernel = np.zeros_like(kernel, dtype=np.float32)
    grad_bias = np.zeros(values_out, dtype=np.float32)
    grad_input = np.zeros_like(layer_input, dtype=np.float32)

    for value_number in range(values_out):
        grad_bias[value_number] = np.sum(grad_output[value_number])

        for channel in range(channels_in):
            blame = grad_output[value_number] * layer_input[channel]
            grad_kernel[value_number, channel, 0, 0] = np.sum(blame)

    for channel in range(channels_in):
        running_total = np.zeros_like(grad_output[0], dtype=np.float32)

        for value_number in range(values_out):
            running_total += (grad_output[value_number]
                              * flat_kernel[value_number, channel])

        grad_input[channel] = running_total

    return grad_kernel, grad_bias, grad_input


def main(grad_file=None, input_file=None, kernel_grad_file=None,
         bias_grad_file=None, input_grad_file=None,
         kernel_key="head_kernel", weights_file=WEIGHTS_FILE):
    """
    WHAT IT DOES
        Run this step: read the incoming gradient and the input the head saw,
        push the gradient back through it, write the three results.

    PARAMETERS
        grad_file (str)       : incoming gradient. Defaults to grad_head.npy.
        input_file (str)      : what the head was fed. Defaults to pool4.npy.
        kernel_grad_file (str): where the kernel gradient goes.
        bias_grad_file (str)  : where the bias gradient goes.
        input_grad_file (str) : where the gradient for the layer below goes.
        kernel_key (str)      : kernel name in the archive.
        weights_file (str)    : the .npz to read.

    RETURNS
        tuple: (grad_kernel, grad_bias, grad_input).

    EXAMPLE
        main()[2].shape
        -> (128, 8, 8)
    """
    if grad_file is None:
        grad_file = f"{RESULT_FOLDER}/grad_head.npy"

    if input_file is None:
        input_file = f"{RESULT_FOLDER}/pool4.npy"

    if kernel_grad_file is None:
        kernel_grad_file = f"{RESULT_FOLDER}/grad_head_kernel.npy"

    if bias_grad_file is None:
        bias_grad_file = f"{RESULT_FOLDER}/grad_head_bias.npy"

    if input_grad_file is None:
        input_grad_file = f"{RESULT_FOLDER}/grad_pool4.npy"

    grad_output = np.load(grad_file)
    layer_input = np.load(input_file)
    kernel = load_head_kernel(kernel_key, weights_file)

    grad_kernel, grad_bias, grad_input = head_backward(grad_output,
                                                       layer_input, kernel)

    np.save(kernel_grad_file, grad_kernel)
    np.save(bias_grad_file, grad_bias)
    np.save(input_grad_file, grad_input)

    print("head backward")
    print(f"  read   {grad_file}  {grad_output.shape}")
    print(f"  read   {input_file}  {layer_input.shape}")
    print(f"  wrote  {kernel_grad_file}  {grad_kernel.shape}")
    print(f"  wrote  {bias_grad_file}  {grad_bias.shape}")
    print(f"  wrote  {input_grad_file}  {grad_input.shape}")
    print(f"  kernel gradient range  {grad_kernel.min():+.6f}"
          f" to {grad_kernel.max():+.6f}")

    return grad_kernel, grad_bias, grad_input


if __name__ == "__main__":
    # Run from the repository root with:
    #     python -m src.backprob.head_backward
    main()
