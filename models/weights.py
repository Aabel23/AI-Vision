# =============================================================================
#  FILE     : models/weights.py
#  MODULE   : models
#  STATUS   : ACTIVE — EXPANDED
#  EXPANDED ON: 2026-09-03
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
#          input                              128 x 128 x   3   (RGB, resized)
#            conv1   32 filters 3x3          -> 128 x 128 x  32
#            conv2   32 filters 3x3 + pool   ->  64 x  64 x  32
#            conv3   64 filters 3x3          ->  64 x  64 x  64
#            conv4   64 filters 3x3 + pool   ->  32 x  32 x  64
#            conv5  128 filters 3x3          ->  32 x  32 x 128
#            conv6  128 filters 3x3 + pool   ->  16 x  16 x 128
#            conv7  256 filters 3x3          ->  16 x  16 x 256
#            conv8  256 filters 3x3 + pool   ->   8 x   8 x 256
#            conv9  640 filters 3x3 + pool   ->   4 x   4 x 640
#            head     5 filters 1x1          ->   4 x   4 x   5
#
#      This is the same shape as before the expansion (a chain of conv+relu
#      stages, each ending in a 2x2 maxpool, then a single 1x1 detection
#      head) — just deeper and wider. Every stage now runs two 3x3 convs
#      before its pool instead of one, and the channel counts roughly double
#      per stage (32/64/128/256/640 instead of 16/32/64/128). Five pools
#      instead of four means five halvings of 128, so the output grid is now
#      4 x 4 instead of 8 x 8 — a total stride of 32, the same downsampling
#      factor YOLO's coarsest detection scale uses.
#
#      This puts the network at 2,650,661 learnable numbers, in the same
#      ballpark as YOLO26's smallest ("nano") variant, which sits around
#      2.6 million parameters. It is still a single-scale, single-class
#      detector — YOLO26 itself gets to that count very differently (three
#      detection heads at three scales, fused through an FPN/PAN neck, built
#      from C3k2 blocks rather than plain conv stacks); matching parameter
#      count is not the same as matching architecture. This file only grows
#      the existing single-branch design to a comparable size.
#
#      The output is a 4 x 4 grid. Each cell carries 5 numbers:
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
#      - save_weights()   : write that dict to one .npz file
#      - load_weights()   : read the learnable arrays back, unchanged
#      - load_architecture(): read the stored architecture numbers
#
#  DEPENDS ON (what this file needs)
#      - numpy
#
#  USED BY (who needs this file)
#      - nothing imports this module any more. Every step reads what it needs
#        straight out of models/weights.npz, which this file is what builds.
#
#  RUN STANDALONE
#      python models/weights.py
# =============================================================================

import os

import numpy as np


# -----------------------------------------------------------------------------
# ARCHITECTURE CONSTANTS
# Changing any value here changes the shape of the whole network.
# -----------------------------------------------------------------------------

INPUT_SIZE = 128        # every image is resized to 128 x 128 before entering
INPUT_CHANNELS = 3      # RGB; the dataset images are all PIL mode "RGB"
KERNEL_SIZE = 3         # every conv layer slides a 3 x 3 window

# Number of filters per conv layer, in order. Nine layers now instead of
# four: each of the five downsampling stages runs one conv before its pool,
# and four of the five stages run a second conv first to add depth without
# adding another halving. Layer index (1-based) -> what pipeline.json and
# backward.json call "layer" for that conv/relu pair.
CONV_CHANNELS = [32, 32, 64, 64, 128, 128, 256, 256, 640]

# Which of the CONV_CHANNELS layers (1-based) are followed by a 2x2 maxpool.
# Everything else in models/weights.py is agnostic to pooling — pooling is a
# pipeline.json step, not a weight array — but this constant is exported so
# GRID_SIZE below, and anything else that needs to know the downsampling
# schedule, has one place to read it from instead of re-deriving it.
POOL_AFTER_LAYERS = [2, 4, 6, 8, 9]

GRID_SIZE = INPUT_SIZE // (2 ** len(POOL_AFTER_LAYERS))  # 128 / 2^5 = 4
VALUES_PER_CELL = 5     # objectness, tx, ty, tw, th - one box per grid cell

# What each of those five values means, in the order the head stores them.
# The decoder reads this list out of the archive rather than numbering the
# rows itself, so a head predicting a different set of values only has to
# change this line.
VALUE_NAMES = ["objectness", "tx", "ty", "tw", "th"]
HEAD_KERNEL_SIZE = 1    # the output layer mixes channels only, not neighbours

DEFAULT_SEED = 0        # fixed seed so two runs produce identical weights

# He initialization scales the random numbers by sqrt(HE_GAIN / fan_in).
# fan_in = how many input numbers feed one output number.
# The gain is 2.0 because ReLU deletes the negative half of the signal, so the
# surviving half must be twice as strong to keep the overall spread constant.
# Source: He et al. 2015, "Delving Deep into Rectifiers", section 2.2.
HE_GAIN = 2.0

# Where the weight set is kept between runs, relative to the repository root.
# The extension is .npz and not .npy on purpose: a .npy file holds exactly one
# array, and a weight set is ten arrays of different shapes. A .npz is an
# archive of named arrays, so the dict keys survive the round trip untouched.
WEIGHTS_FILE = "models/weights.npz"

# Architecture numbers are stored inside the .npz alongside the weights, under
# this prefix. Without them the archive says how big each kernel is but not
# what size image the network was built for, and INPUT_SIZE cannot be worked
# out from any kernel: a convolution runs on an image of any size. The prefix
# keeps them apart from the learnable arrays, so a training loop that walks
# load_weights() never tries to nudge the number 128.
ARCH_PREFIX = "arch_"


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
        dict: keys are strings such as 'conv1_kernel', 'conv1_bias', ...,
              'conv9_kernel', 'conv9_bias', 'head_kernel', 'head_bias'.
              Values are float32 numpy arrays. Kernels have shape
              (out_channels, in_channels, height, width); biases have shape
              (out_channels,).

    EXAMPLE
        weights = create_weights()
        weights["conv1_kernel"].shape   -> (32, 3, 3, 3)
        weights["conv9_kernel"].shape   -> (640, 256, 3, 3)
        weights["head_kernel"].shape    -> (5, 640, 1, 1)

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

    # Output head: a 1 x 1 kernel turning 640 channels into 5 prediction numbers.
    head_shape = (VALUES_PER_CELL, channels_in, HEAD_KERNEL_SIZE, HEAD_KERNEL_SIZE)
    head_fan_in = channels_in * HEAD_KERNEL_SIZE * HEAD_KERNEL_SIZE
    head_scale = np.float32(np.sqrt(HE_GAIN / head_fan_in))

    raw_head = generator.standard_normal(head_shape, dtype=np.float32)
    weights["head_kernel"] = raw_head * head_scale
    weights["head_bias"] = np.zeros(VALUES_PER_CELL, dtype=np.float32)

    return weights


def save_weights(weights: dict, output_path: str = WEIGHTS_FILE) -> None:
    """
    WHAT IT DOES
        Write a whole weight set to one .npz archive on disk.

    PARAMETERS
        weights (dict)   : the dict returned by create_weights(), or the same
                           dict after training has changed the numbers in it.
        output_path (str): where to write. Default WEIGHTS_FILE.

    RETURNS
        None. The file is written as a side effect.

    EXAMPLE
        save_weights(create_weights(), "models/weights.npz")

    NOTES
        np.savez takes the dict apart into keyword arguments, so every key
        becomes the name of one array inside the archive. Nothing is rounded
        or rescaled: the float32 values come back bit for bit.
    """
    architecture = {
        ARCH_PREFIX + "INPUT_SIZE": INPUT_SIZE,
        ARCH_PREFIX + "INPUT_CHANNELS": INPUT_CHANNELS,
        ARCH_PREFIX + "KERNEL_SIZE": KERNEL_SIZE,
        ARCH_PREFIX + "GRID_SIZE": GRID_SIZE,
        ARCH_PREFIX + "VALUES_PER_CELL": VALUES_PER_CELL,
        ARCH_PREFIX + "HEAD_KERNEL_SIZE": HEAD_KERNEL_SIZE,
        ARCH_PREFIX + "CONV_CHANNELS": np.array(CONV_CHANNELS),
        ARCH_PREFIX + "POOL_AFTER_LAYERS": np.array(POOL_AFTER_LAYERS),
        ARCH_PREFIX + "VALUE_NAMES": np.array(VALUE_NAMES),
    }
    np.savez(output_path, **weights, **architecture)


def load_weights(input_path: str = WEIGHTS_FILE) -> dict:
    """
    WHAT IT DOES
        Read a weight set back from a .npz archive.

    PARAMETERS
        input_path (str): the archive to read. Default WEIGHTS_FILE.

    RETURNS
        dict: the same keys and the same arrays that were saved.

    RAISES
        FileNotFoundError: no weight file has been saved yet. Call
                           create_weights() and save_weights() first.

    EXAMPLE
        weights = load_weights()
        weights["conv1_kernel"].shape
        -> (32, 3, 3, 3)

    NOTES
        np.load hands back a lazy archive object that reads each array only
        when asked, and stops working once it is closed. The comprehension
        below pulls every array out while the archive is still open, so the
        caller gets a plain dict that outlives it.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f"{input_path} does not exist. Build it with: python -m models.weights")

    with np.load(input_path) as archive:
        return {name: archive[name] for name in archive.files
                if not name.startswith(ARCH_PREFIX)}


def load_architecture(input_path: str = WEIGHTS_FILE) -> dict:
    """
    WHAT IT DOES
        Read the architecture numbers stored beside the weights.

    PARAMETERS
        input_path (str): the archive to read. Default WEIGHTS_FILE.

    RETURNS
        dict: keys without the prefix, such as 'INPUT_SIZE' and 'GRID_SIZE'.
              Single numbers come back as int, list-valued entries
              (CONV_CHANNELS, POOL_AFTER_LAYERS) as a list of int.

    RAISES
        FileNotFoundError: no weight file has been saved yet.

    EXAMPLE
        load_architecture()["GRID_SIZE"]
        -> 4

    NOTES
        This is what lets a step read 4 out of the archive instead of having
        the number typed into it a second time.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f"{input_path} does not exist. Build it with: python -m models.weights")

    architecture = {}

    with np.load(input_path) as archive:
        for name in archive.files:
            if not name.startswith(ARCH_PREFIX):
                continue

            value = archive[name]
            short_name = name[len(ARCH_PREFIX):]

            if value.dtype.kind in "US":
                architecture[short_name] = [str(item) for item in value]
            elif value.ndim == 0:
                architecture[short_name] = int(value)
            else:
                architecture[short_name] = value.tolist()

    return architecture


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
    print()

    # Round trip: save the set, read it back, and prove nothing changed.
    save_weights(weight_set)
    reloaded = load_weights()

    same_keys = sorted(reloaded) == sorted(weight_set)
    same_values = all(np.array_equal(reloaded[name], weight_set[name])
                      for name in weight_set)

    print(f"  saved to                : {WEIGHTS_FILE}")
    print(f"  file size               : {os.path.getsize(WEIGHTS_FILE)} bytes")
    print(f"  same keys after reload  : {same_keys}")
    print(f"  identical values        : {same_values}")