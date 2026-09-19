# =============================================================================
#  FILE     : src/backprob/loss_backward.py
#  MODULE   : backprob
#  STATUS   : IN DEVELOPMENT
#  LOCKED ON: (not locked)
# -----------------------------------------------------------------------------
#  PURPOSE
#      Work out how much the loss changes when each of the 320 raw output
#      numbers changes.
#
#  INTRODUCTION
#      This is the first step of the backward pass and the only one that knows
#      what the loss formula is. Every step after it sees a gradient and does
#      not care where it came from.
#
#          src/result/rundata/head.npy    what the network predicted, raw
#          src/result/rundata/target.npy  what it should have predicted
#                        |
#                        v
#          src/result/rundata/grad_head.npy   one number per prediction, same shape
#
#      A gradient here answers: nudge this raw number up by a hair, does the
#      loss go up or down, and how fast. Positive means pushing that number
#      higher makes the answer worse.
#
#      OBJECTNESS. Binary cross entropy on top of a sigmoid has a shortcut: the
#      two derivatives cancel almost everything out and what survives is
#
#          d loss / d raw  =  sigmoid(raw) - target
#
#      No sigmoid derivative appears at all. That is why every library ships a
#      combined "BCE with logits" rather than letting anyone chain the two.
#
#      BOX. Squared error on top of a sigmoid does not collapse like that, so
#      the sigmoid derivative stays in:
#
#          d loss / d raw  =  2 (p - t) * p * (1 - p),  where p = sigmoid(raw)
#
#      Cells holding no box contribute nothing to the box part, so their four
#      box gradients are zero.
#
#      The two weights below must match src/detect/loss.py exactly. That file
#      is locked, so they are copied here rather than imported, which is what
#      the gradient check exists to catch: a mismatch shows up immediately as a
#      disagreement with the numerical answer.
#
#      This file does NOT touch a weight and does NOT know the network has
#      layers.
#
#  CONTENTS
#      - sigmoid()          : any real number -> a number between 0 and 1
#      - load_value_names() : read what each row of the grid means
#      - loss_gradient()    : prediction and target -> gradient, same shape
#      - main()             : read both inputs, differentiate, write
#
#  DEPENDS ON (what this file needs)
#      - numpy
#      - src/result/rundata/head.npy and src/result/rundata/target.npy
#
#  USED BY (who needs this file)
#      - whatever runs the backward chain
#
#  RUN STANDALONE
#      From the repository root:
#          python -m src.backprob.loss_backward
# =============================================================================

import numpy as np

RESULT_FOLDER = "src/result/rundata"
WEIGHTS_FILE = "models/weights.npz"
VALUE_NAMES_KEY = "arch_VALUE_NAMES"

# The five things this gradient needs to find in the grid, looked up by name.
OBJECTNESS_NAME = "objectness"
BOX_NAMES = ["tx", "ty", "tw", "th"]

# Must match SIZE_NAMES and BOX_SCALE in src/detect/loss.py. A size is read off
# a doubled sigmoid, so both the value and its slope carry that factor.
SIZE_NAMES = ["tw", "th"]
BOX_SCALE = 2.0

# These must equal LAMBDA_BOX and LAMBDA_NOOBJ in src/detect/loss.py. A
# gradient computed with different weights than the loss it claims to
# differentiate is wrong, and silently so.
LAMBDA_BOX = 5.0
LAMBDA_NOOBJ = 0.05


def sigmoid(x):
    """
    WHAT IT DOES
        Squash any real number into the open range 0 to 1.

    PARAMETERS
        x (float or np.ndarray): any real value, or an array of them.

    RETURNS
        Same shape as x, every value strictly between 0.0 and 1.0.

    EXAMPLE
        sigmoid(0.0)  -> 0.5
    """
    return 1.0 / (1.0 + np.exp(-x))


def load_value_names(weights_file=WEIGHTS_FILE):
    """
    WHAT IT DOES
        Read what each row of the prediction grid means.

    PARAMETERS
        weights_file (str): the .npz to read. Default WEIGHTS_FILE.

    RETURNS
        list[str]: one name per row, in the order the head stores them.

    EXAMPLE
        load_value_names()
        -> ['objectness', 'tx', 'ty', 'tw', 'th']
    """
    with np.load(weights_file) as archive:
        return [str(name) for name in archive[VALUE_NAMES_KEY]]


def loss_gradient(prediction, target, value_names):
    """
    WHAT IT DOES
        Differentiate the loss with respect to every raw output number.

    HOW IT WORKS (step by step)
        1. Recover which cells hold a box: those whose objectness target is 1.
        2. Squash the prediction, since the loss was measured after a sigmoid.
        3. Objectness: (squashed - target), scaled down on empty cells. The
           sigmoid derivative is absent on purpose, having cancelled against
           the logarithm in binary cross entropy.
        4. Box: 2 (p - t) times the sigmoid derivative p(1 - p), times the box
           weight, and zero wherever no box sits.

    PARAMETERS
        prediction (np.ndarray): raw grid from the head, before any sigmoid.
        target (np.ndarray)    : the grid it should have produced.
        value_names (list[str]): what each row means.

    RETURNS
        np.ndarray: float32, same shape as prediction. Each entry says how fast
                    the loss rises when that raw number rises.

    EXAMPLE
        loss_gradient(head, target, names).shape
        -> (5, 8, 8)

    NOTES
        Nothing is clipped here. The loss clips probabilities before taking a
        logarithm, but this expression has no logarithm left in it to protect.
    """
    objectness_index = value_names.index(OBJECTNESS_NAME)
    box_indices = [value_names.index(name) for name in BOX_NAMES]

    responsible = target[objectness_index] == 1.0
    squashed = sigmoid(prediction)

    gradient = np.zeros_like(prediction, dtype=np.float32)

    weight = np.where(responsible, 1.0, LAMBDA_NOOBJ)
    gradient[objectness_index] = weight * (squashed[objectness_index]
                                           - target[objectness_index])

    size_indices = [value_names.index(name) for name in SIZE_NAMES]

    for index in box_indices:
        scale = BOX_SCALE if index in size_indices else 1.0

        # value = scale * sigmoid(raw), so d value / d raw = scale * p(1 - p).
        value = scale * squashed[index]
        difference = value - target[index]
        slope = scale * squashed[index] * (1.0 - squashed[index])

        gradient[index] = LAMBDA_BOX * 2.0 * difference * slope * responsible

    return gradient


def main(input_file=None, target_file=None, output_file=None,
         weights_file=WEIGHTS_FILE):
    """
    WHAT IT DOES
        Run this step: read the prediction and its target, differentiate the
        loss, write the gradient.

    PARAMETERS
        input_file (str)  : prediction grid. Defaults to head.npy in progress.
        target_file (str) : target grid. Defaults to target.npy there.
        output_file (str) : where to write. Defaults to grad_head.npy there.
        weights_file (str): the .npz holding the row layout.

    RETURNS
        np.ndarray: the gradient that was written.

    EXAMPLE
        main().shape
        -> (5, 8, 8)
    """
    if input_file is None:
        input_file = f"{RESULT_FOLDER}/head.npy"

    if target_file is None:
        target_file = f"{RESULT_FOLDER}/target.npy"

    if output_file is None:
        output_file = f"{RESULT_FOLDER}/grad_head.npy"

    prediction = np.load(input_file)
    target = np.load(target_file)
    value_names = load_value_names(weights_file)

    gradient = loss_gradient(prediction, target, value_names)
    np.save(output_file, gradient)

    print("loss backward")
    print(f"  read   {input_file}  {prediction.shape}")
    print(f"  read   {target_file}  {target.shape}")
    print(f"  wrote  {output_file}  {gradient.shape}")
    print(f"  range  {gradient.min():+.6f} to {gradient.max():+.6f}")

    return gradient


if __name__ == "__main__":
    # Run from the repository root with:
    #     python -m src.backprob.loss_backward
    main()
