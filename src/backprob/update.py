# =============================================================================
#  FILE     : src/backprob/update.py
#  MODULE   : backprob
#  STATUS   : IN DEVELOPMENT
#  LOCKED ON: (not locked)
# -----------------------------------------------------------------------------
#  PURPOSE
#      Move every weight a small step downhill, and save the result.
#
#  INTRODUCTION
#      This is the only step in the whole project that changes a weight. Every
#      other file reads them.
#
#          models/weights.npz            the numbers as they stand
#          src/progress/grad_*.npy       which way each one should move
#                        |
#                        v
#          models/weights.npz            overwritten, one step downhill
#
#      The rule is one line:
#
#          weight = weight - learning_rate * gradient / GRID_CELLS
#
#      WHY THE DIVISION. src/detect/loss.py adds its errors up across all 64
#      grid cells rather than averaging them, so every gradient arrives 64
#      times larger than the per-cell error it describes. Measured on this
#      network, the largest head gradient was 102.2 against weights whose
#      typical size is 0.13: at a learning rate of 0.001 a single step would
#      move a weight by 79% of its own magnitude, and training would oscillate
#      rather than settle. Dividing here fixes that without touching loss.py,
#      which is locked.
#
#      WHICH ARRAYS. Whatever the archive holds and a matching gradient file
#      exists for. Nothing is listed by name, so a network with more layers
#      updates them all with no edit here.
#
#      This file does NOT compute a gradient and does NOT decide when to stop.
#
#  CONTENTS
#      - gradient_path()  : weight name -> where its gradient was written
#      - load_gradient()  : read one, retrying if it is caught mid-write
#      - apply_gradients(): weights and gradients -> weights, moved
#      - main()           : read, step, save
#
#  DEPENDS ON (what this file needs)
#      - numpy
#      - models/weights.npz and the gradients in src/progress
#
#  USED BY (who needs this file)
#      - src/main.py
#
#  RUN STANDALONE
#      From the repository root, after a backward pass has run:
#          python -m src.backprob.update
# =============================================================================

import os
import time

import numpy as np

PROGRESS_FOLDER = "src/progress"
WEIGHTS_FILE = "models/weights.npz"
ARCH_PREFIX = "arch_"
GRID_SIZE_KEY = "arch_GRID_SIZE"

# How far to move, per unit of gradient. Small because a gradient says which
# way is downhill, not how far the hill goes.
LEARNING_RATE = 0.001

# A gradient file is written and read back moments later, thousands of times a
# run. On Windows that occasionally catches a file mid-write and numpy raises
# EOFError, which killed a 120-epoch run at epoch 11. Waiting and asking again
# clears it; failing after this many tries means something real is wrong.
LOAD_ATTEMPTS = 4
LOAD_PAUSE = 0.05


def gradient_path(name, progress_folder=PROGRESS_FOLDER):
    """
    WHAT IT DOES
        Work out where a weight array's gradient was written.

    PARAMETERS
        name (str)            : the array's name in the archive.
        progress_folder (str) : where the backward pass writes.

    RETURNS
        str: the path the backward chain saved that gradient to.

    EXAMPLE
        gradient_path("conv2_kernel")
        -> "src/progress/grad_conv2_kernel.npy"
    """
    return f"{progress_folder}/grad_{name}.npy"


def load_gradient(path, attempts=LOAD_ATTEMPTS, pause=LOAD_PAUSE):
    """
    WHAT IT DOES
        Read one gradient file, waiting and retrying if it is caught mid-write.

    PARAMETERS
        path (str)    : the .npy to read.
        attempts (int): how many times to try before giving up.
        pause (float) : seconds to wait between tries.

    RETURNS
        np.ndarray: the gradient.

    RAISES
        EOFError: the file was still unreadable after every attempt, which
                  means it is truly damaged rather than merely being written.

    EXAMPLE
        load_gradient("src/progress/grad_head_bias.npy").shape
        -> (5,)

    NOTES
        Retrying is not a fix for a corrupt file. It is a fix for a race, and
        the difference shows in whether the second attempt succeeds.
    """
    last_error = None

    for attempt in range(attempts):
        try:
            return np.load(path)
        except (EOFError, ValueError, OSError) as error:
            last_error = error
            time.sleep(pause)

    raise EOFError(f"{path} unreadable after {attempts} tries: {last_error}")


def apply_gradients(weights, gradients, learning_rate, divide_by):
    """
    WHAT IT DOES
        Move each weight one step against its gradient.

    PARAMETERS
        weights (dict)      : name -> array, as the archive holds them.
        gradients (dict)    : name -> array of the same shape. A name missing
                              here is left untouched.
        learning_rate (float): how far to move per unit of gradient.
        divide_by (float)   : what to divide every gradient by first, to undo
                              the loss adding rather than averaging.

    RETURNS
        dict: new arrays, same names and shapes. The input dict is not changed.

    EXAMPLE
        apply_gradients({"w": np.array([1.0])}, {"w": np.array([2.0])},
                        0.1, 1.0)["w"]
        -> array([0.8])

    NOTES
        Minus, not plus. A gradient points the way the loss RISES, so going the
        other way is what makes the answer better.
    """
    moved = {}

    for name, value in weights.items():
        if name not in gradients:
            moved[name] = value
            continue

        step = learning_rate * gradients[name] / divide_by
        moved[name] = (value - step).astype(np.float32)

    return moved


def main(learning_rate=LEARNING_RATE, weights_file=WEIGHTS_FILE,
         progress_folder=PROGRESS_FOLDER, divide_by=None):
    """
    WHAT IT DOES
        Run this step: read the weights and their gradients, take one step
        downhill, write the weights back.

    PARAMETERS
        learning_rate (float) : how far to move. Default LEARNING_RATE.
        weights_file (str)    : the archive to read and overwrite.
        progress_folder (str) : where the gradients are.
        divide_by (float)     : what to divide gradients by. Read from the
                                archive's grid size squared when left out, so
                                it matches how many cells the loss added up.

    RETURNS
        dict: how far each array moved, as the largest absolute step taken in
              it. Useful for spotting a learning rate that is too big.

    RAISES
        FileNotFoundError: the archive does not exist.

    EXAMPLE
        main()["head_kernel"]
        -> 0.0016
    """
    with np.load(weights_file) as archive:
        stored = {name: archive[name] for name in archive.files}

    if divide_by is None:
        divide_by = float(stored[GRID_SIZE_KEY]) ** 2

    weights = {name: value for name, value in stored.items()
               if not name.startswith(ARCH_PREFIX)}
    architecture = {name: value for name, value in stored.items()
                    if name.startswith(ARCH_PREFIX)}

    gradients = {}
    for name in weights:
        path = gradient_path(name, progress_folder)
        if os.path.exists(path):
            gradients[name] = load_gradient(path)

    moved = apply_gradients(weights, gradients, learning_rate, divide_by)

    steps = {name: float(np.abs(moved[name] - weights[name]).max())
             for name in gradients}

    np.savez(weights_file, **moved, **architecture)

    print("update")
    print(f"  learning rate {learning_rate}, gradients divided by {divide_by:.0f}")
    print(f"  arrays updated {len(gradients)} of {len(weights)}")
    print(f"  largest single step  {max(steps.values()):.6f}")
    print(f"  wrote  {weights_file}")

    return steps


if __name__ == "__main__":
    # Run from the repository root with:
    #     python -m src.backprob.update
    main()
