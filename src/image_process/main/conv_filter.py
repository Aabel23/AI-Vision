# =============================================================================
#  FILE     : src/image_process/main/conv_filter.py
#  MODULE   : image_process / main
#  STATUS   : IN DEVELOPMENT
#  LOCKED ON: (not locked)
# -----------------------------------------------------------------------------
#  PURPOSE
#      Run one convolution layer, reading its input from disk and writing its
#      output back to disk.
#
#  INTRODUCTION
#      This file is one isolated step of the pipeline. It imports nothing from
#      this project: not the other steps, not models/weights.py. Everything it
#      needs arrives through two files on disk.
#
#          src/progress/pool{LAYER-1}.npy   the previous step's output
#          models/weights.npz               conv{LAYER}_kernel and _bias
#                        |
#                        v
#          src/progress/conv{LAYER}.npy     what this step produces
#
#      LAYER at the top decides which layer this run handles. It picks both
#      the weights to pull out of the archive and the files to read and write,
#      so changing that one number moves the whole step to another layer.
#
#      Intermediate data is stored as .npy and never as .jpg. A .jpg holds
#      whole numbers 0-255 only, so saving through one would clip away every
#      negative value; measured on this network, that erased 141292 of the
#      262144 numbers a layer produces.
#
#      This file does NOT activate, does NOT pool, does NOT train and does NOT
#      chain itself to anything. Running the layers in order is the caller's
#      job.
#
#  CONTENTS
#      - input_path()         : LAYER -> which .npy to read
#      - output_path()        : LAYER -> which .npy to write
#      - load_layer_weights() : LAYER -> kernel and bias out of the .npz
#      - conv2d()             : the convolution itself
#      - main()               : read, convolve, write
#
#  DEPENDS ON (what this file needs)
#      - numpy
#      - models/weights.npz
#      - src/progress/input.npy for layer 1, pool{LAYER-1}.npy after that
#
#  USED BY (who needs this file)
#      - whatever runs the layers in order later on
#
#  RUN STANDALONE
#      From the repository root, after setting LAYER below:
#          python -m src.image_process.main.conv_filter
# =============================================================================

import numpy as np

# Where the weights live and where intermediate arrays are kept, both relative
# to the repository root.
WEIGHTS_FILE = "models/weights.npz"
PROGRESS_FOLDER = "src/progress"

# Which layer this run handles. 1 to 4 are the convolution blocks; the output
# head is a separate file because it has no activation or pooling after it.
LAYER = 1


def input_path(layer):
    """
    WHAT IT DOES
        Work out which .npy file this layer reads.

    PARAMETERS
        layer (int): 1 to 4.

    RETURNS
        str: layer 1 reads the prepared image; every later layer reads the
             pooling output of the layer before it.

    EXAMPLE
        input_path(1)  -> "src/progress/input.npy"
        input_path(3)  -> "src/progress/pool2.npy"
    """
    if layer == 1:
        return f"{PROGRESS_FOLDER}/input.npy"

    return f"{PROGRESS_FOLDER}/pool{layer - 1}.npy"


def output_path(layer):
    """
    WHAT IT DOES
        Work out which .npy file this layer writes.

    PARAMETERS
        layer (int): 1 to 4.

    RETURNS
        str: the path this step saves to.

    EXAMPLE
        output_path(2)  -> "src/progress/conv2.npy"
    """
    return f"{PROGRESS_FOLDER}/conv{layer}.npy"


def load_layer_weights(layer=None, kernel_key=None, bias_key=None,
                       weights_file=WEIGHTS_FILE):
    """
    WHAT IT DOES
        Pull one layer's kernel and bias out of the weight archive.

    PARAMETERS
        layer (int)       : 1 to 4. Only used to build the default key names,
                            so it may be left out when both keys are given.
        kernel_key (str)  : name of the kernel array inside the archive.
                            Defaults to "conv{layer}_kernel".
        bias_key (str)    : name of the bias array. Defaults to
                            "conv{layer}_bias".
        weights_file (str): the .npz to read. Default WEIGHTS_FILE.

    RETURNS
        tuple: (kernel, bias). The kernel has shape (out_channels,
               in_channels, height, width) and the bias (out_channels,).

    RAISES
        FileNotFoundError: the archive does not exist.
        KeyError         : no layer with that number is stored in it.

    EXAMPLE
        load_layer_weights(1)[0].shape
        -> (16, 3, 3, 3)

    NOTES
        Nothing else is read from the archive. The kernel shape carries every
        number conv2d needs, so no architecture constant is copied into this
        file. Naming the arrays explicitly is what lets a different model, with
        layers called something else entirely, reuse this step untouched.
    """
    if kernel_key is None:
        kernel_key = f"conv{layer}_kernel"

    if bias_key is None:
        bias_key = f"conv{layer}_bias"

    with np.load(weights_file) as archive:
        return archive[kernel_key], archive[bias_key]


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

    RAISES
        ValueError: the input has a different number of channels than the
                    kernel expects. Without this check numpy would broadcast
                    the mismatch and silently return wrong numbers.

    EXAMPLE
        conv2d(np.zeros((3, 128, 128), dtype=np.float32),
               np.zeros((16, 3, 3, 3), dtype=np.float32),
               np.zeros(16, dtype=np.float32)).shape
        -> (16, 128, 128)

    NOTES
        Written as nine passes over the whole image rather than one pass per
        output pixel. Both compute the same sum; the difference is how often
        Python hands control to numpy. The per-pixel version made 262144 calls
        for the first layer and took 1.64 s, of which almost all was the cost of
        calling a function that many times rather than the arithmetic itself.
        This version makes nine and takes 0.008 s, and the two agree to 1.4e-06,
        which is float32 rounding.
    """
    if x.shape[0] != kernel.shape[1]:
        raise ValueError(f"input has {x.shape[0]} channels, "
                         f"kernel expects {kernel.shape[1]}")

    channels_out = kernel.shape[0]
    kernel_size = kernel.shape[2]
    pad = kernel_size // 2

    # ((0,0), (pad,pad), (pad,pad)) reads as: pad 0 on the channel axis,
    # pad on both sides of height, pad on both sides of width.
    padded = np.pad(x, ((0, 0), (pad, pad), (pad, pad)), mode="edge")

    height = x.shape[1]
    width = x.shape[2]
    output = np.zeros((channels_out, height, width), dtype=np.float32)

    # One pass per position inside the window, nine of them for a 3x3 kernel.
    # padded[:, ki:ki+height, kj:kj+width] is every place that position of the
    # window ever landed, so the whole image is handled in one multiply.
    for ki in range(kernel_size):
        for kj in range(kernel_size):
            window = padded[:, ki: ki + height, kj: kj + width]
            output += np.tensordot(kernel[:, :, ki, kj], window,
                                   axes=([1], [0]))

    return output + bias[:, None, None]


def main(layer=LAYER, input_file=None, output_file=None,
         kernel_key=None, bias_key=None, weights_file=WEIGHTS_FILE):
    """
    WHAT IT DOES
        Run this step: read the input array, convolve it, write the result.

    PARAMETERS
        layer (int)       : which layer to run. Defaults to the LAYER
                            constant, so a plain command line run needs no
                            argument. It only supplies the defaults below.
        input_file (str)  : array to read. Defaults to input_path(layer).
        output_file (str) : array to write. Defaults to output_path(layer).
        kernel_key (str)  : kernel name in the archive. Defaults to
                            "conv{layer}_kernel".
        bias_key (str)    : bias name in the archive.
        weights_file (str): the .npz to read. Default WEIGHTS_FILE.

    RETURNS
        np.ndarray: the array that was written, so a caller can use it without
                    reading the file back.

    EXAMPLE
        main(1).shape
        -> (16, 128, 128)
        main(input_file="a.npy", output_file="b.npy",
             kernel_key="block7_kernel", bias_key="block7_bias")

    NOTES
        Every default is a convention, never a requirement. A caller that
        passes all five arguments can wire this step into any chain it likes,
        with no edit to this file.
    """
    if input_file is None:
        input_file = input_path(layer)

    if output_file is None:
        output_file = output_path(layer)

    x = np.load(input_file)
    kernel, bias = load_layer_weights(layer, kernel_key, bias_key, weights_file)
    y = conv2d(x, kernel, bias)

    np.save(output_file, y)

    print(f"conv layer {layer}")
    print(f"  read   {input_file}  {x.shape}")
    print(f"  kernel {kernel.shape}")
    print(f"  wrote  {output_file}  {y.shape}")
    print(f"  range  {y.min():+.4f} to {y.max():+.4f}")

    return y


if __name__ == "__main__":
    # Run from the repository root with:
    #     python -m src.image_process.main.conv_filter
    main()
