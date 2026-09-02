# =============================================================================
#  FILE     : models/weights.py
#  MODULE   : models
#  STATUS   : IN DEVELOPMENT
#  LOCKED ON: (not locked)
# -----------------------------------------------------------------------------
#  PURPOSE
#      Create the starting weight set of the person-detection network.
#
#  INTRODUCTION
#      A convolutional network learns by adjusting numbers. Before any learning
#      can happen, those numbers must exist. This file creates them.
#
#      Compare with src/image_process/main/conv_filter.py, where the kernel is
#      typed by hand and never changes:
#          kernel = np.array([[0, 0, 0, 0], [0, 1, 0, 0], ...])
#      The kernels created here start as random noise instead. Training will
#      reshape that noise until the network detects people.
#
#      The network shape is hard-coded on purpose: one look at the constants
#      below tells the whole architecture.
#
#          input                             128 x 128 x   3   (RGB, resized)
#            conv1   16 filters 3x3 + pool ->  64 x  64 x  16
#            conv2   32 filters 3x3 + pool ->  32 x  32 x  32
#            conv3   64 filters 3x3 + pool ->  16 x  16 x  64
#            conv4  128 filters 3x3 + pool ->   8 x   8 x 128
#            head     5 filters 1x1        ->   8 x   8 x   5
#
#      The output is an 8 x 8 grid. Each cell carries 5 numbers:
#          objectness - is the centre of a person inside this cell?
#          tx, ty     - where inside the cell is that centre?
#          tw, th     - how wide and how tall is the box?
#      There is no class number: the dataset holds exactly one class (0 =
#      person), checked over every line of data/labels/train/*.txt.
#
#      This file does NOT run the network, does NOT train, does NOT read
#      images, does NOT save to disk. It only produces the starting numbers.
#
#  CONTENTS
#      - create_weights() : build the full weight set as a dict of arrays
#
#  DEPENDS ON (what this file needs)
#      - numpy
#
#  USED BY (who needs this file)
#      - (nothing yet - the forward pass and the training loop come later)
#
#  RUN STANDALONE
#      python models/weights.py
# =============================================================================

import numpy as np


# -----------------------------------------------------------------------------
# ARCHITECTURE CONSTANTS
# Changing any value here changes the shape of the whole network.
# -----------------------------------------------------------------------------

INPUT_SIZE = 128        # every image is resized to 128 x 128 before entering
INPUT_CHANNELS = 3      # RGB; the dataset images are all PIL mode "RGB"
KERNEL_SIZE = 3         # every conv layer slides a 3 x 3 window
CONV_CHANNELS = [16, 32, 64, 128]   # number of filters per conv layer, in order
GRID_SIZE = 8           # 128 halved by four maxpool layers -> 8 x 8 output grid
VALUES_PER_CELL = 5     # objectness, tx, ty, tw, th - one box per grid cell
HEAD_KERNEL_SIZE = 1    # the output layer mixes channels only, not neighbours

DEFAULT_SEED = 0        # fixed seed so two runs produce identical weights

# He initialization scales the random numbers by sqrt(HE_GAIN / fan_in).
# fan_in = how many input numbers feed one output number.
# The gain is 2.0 because ReLU deletes the negative half of the signal, so the
# surviving half must be twice as strong to keep the overall spread constant.
# Source: He et al. 2015, "Delving Deep into Rectifiers", section 2.2.
HE_GAIN = 2.0


def create_weights(random_seed: int = DEFAULT_SEED) -> dict:
    """
    WHAT IT DOES
        Build the complete starting weight set of the network and return it as
        a dict mapping a readable name to a numpy array.

    HOW IT WORKS (step by step)
        1. Open a random number generator locked to random_seed, so the same
           seed always rebuilds exactly the same weights.
        2. Walk through CONV_CHANNELS one layer at a time. For each layer:
           a. Work out the kernel shape (out_channels, in_channels, 3, 3).
           b. Work out fan_in and turn it into the He scale factor.
           c. Draw random numbers, multiply them by that scale.
           d. Set every bias to zero - biases have no fan_in to balance.
           e. Remember this layer's output width as the next layer's input.
        3. Build the output head the same way, with a 1 x 1 kernel.

    PARAMETERS
        random_seed (int): seed for the random generator. The same seed gives
                           byte-identical weights on every run, which makes a
                           failed training run reproducible. Default 0.

    RETURNS
        dict: keys are strings such as 'conv1_kernel', 'conv1_bias',
              'head_kernel', 'head_bias'. Values are float32 numpy arrays.
              Kernels have shape (out_channels, in_channels, height, width);
              biases have shape (out_channels,).

    EXAMPLE
        weights = create_weights()
        weights["conv1_kernel"].shape   -> (16, 3, 3, 3)
        weights["head_bias"].shape      -> (5,)

    NOTES
        Biases start at zero rather than at random. A random bias would shift
        every output of the layer by the same amount for every image, which is
        pure noise the network has to undo before it can learn anything.
    """
    generator = np.random.default_rng(random_seed)
    weights = {}
    channels_in = INPUT_CHANNELS

    # One conv layer per entry of CONV_CHANNELS, numbered from 1.
    for layer_number, channels_out in enumerate(CONV_CHANNELS, start=1):
        kernel_shape = (channels_out, channels_in, KERNEL_SIZE, KERNEL_SIZE)
        fan_in = channels_in * KERNEL_SIZE * KERNEL_SIZE
        # np.float32(...) is required: a plain Python float would drag the
        # multiplication back up to float64 and double the memory used.
        scale = np.float32(np.sqrt(HE_GAIN / fan_in))

        raw_kernel = generator.standard_normal(kernel_shape, dtype=np.float32)
        weights[f"conv{layer_number}_kernel"] = raw_kernel * scale
        weights[f"conv{layer_number}_bias"] = np.zeros(channels_out, dtype=np.float32)

        # This layer's output width becomes the next layer's input width.
        channels_in = channels_out

    # Output head: a 1 x 1 kernel turning 128 channels into 5 prediction numbers.
    head_shape = (VALUES_PER_CELL, channels_in, HEAD_KERNEL_SIZE, HEAD_KERNEL_SIZE)
    head_fan_in = channels_in * HEAD_KERNEL_SIZE * HEAD_KERNEL_SIZE
    head_scale = np.float32(np.sqrt(HE_GAIN / head_fan_in))

    raw_head = generator.standard_normal(head_shape, dtype=np.float32)
    weights["head_kernel"] = raw_head * head_scale
    weights["head_bias"] = np.zeros(VALUES_PER_CELL, dtype=np.float32)

    return weights


if __name__ == "__main__":
    # Run with: python models/weights.py
    weight_set = create_weights()

    total_numbers = 0

    print(f"Weight set: {len(weight_set)} arrays")
    print("-" * 60)

    for name, array in weight_set.items():
        shape_text = str(array.shape)
        print(f"  {name:<14} shape={shape_text:<22} count={array.size:>6}")
        total_numbers += array.size

    print("-" * 60)
    print(f"  total learnable numbers : {total_numbers}")
    print(f"  dtype                   : {weight_set['conv1_kernel'].dtype}")
    print()

    # He init sanity check: the spread of conv1 should sit near
    # sqrt(2 / (3 * 3 * 3)) = 0.2722
    expected_std = np.sqrt(HE_GAIN / (INPUT_CHANNELS * KERNEL_SIZE * KERNEL_SIZE))
    actual_std = weight_set["conv1_kernel"].std()
    print(f"  conv1 expected spread   : {expected_std:.4f}")
    print(f"  conv1 actual spread     : {actual_std:.4f}")
