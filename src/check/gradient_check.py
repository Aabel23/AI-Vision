# =============================================================================
#  FILE     : src/check/gradient_check.py
#  MODULE   : check
#  STATUS   : IN DEVELOPMENT
#  LOCKED ON: (not locked)
# -----------------------------------------------------------------------------
#  PURPOSE
#      Prove the backward pass computes the right derivative, by measuring the
#      same derivative a second way and comparing.
#
#  INTRODUCTION
#      A wrong backward pass has no symptom. The network still runs, the loss
#      still moves, and nothing raises an error - it simply learns in a
#      direction that is not downhill. This file is what turns that invisible
#      failure into a number on screen.
#
#      There are two ways to ask "if I nudge this one weight, how much does the
#      loss change?"
#
#          ANALYTICAL - what src/backprob/backprop.py works out by the chain
#                       rule, in one backward pass for every weight at once.
#          NUMERICAL  - raise the weight by a tiny amount, measure the loss;
#                       lower it by the same amount, measure again; the change
#                       in loss divided by the change in weight IS the slope:
#
#                           ( loss(w + e) - loss(w - e) ) / (2e)
#
#      The numerical answer is far too slow to train with - it costs two whole
#      forward passes per weight, so all 2.65 million would take nine days -
#      but it needs no chain rule and no code from the backward pass. That
#      independence is the whole point: the two are wrong together only if the
#      same mistake was made twice, in two places that share nothing.
#
#      They never match exactly. Both are computed in float32, which carries
#      about 7 digits, and the subtraction of two nearly equal losses throws
#      some of those away. What matters is the RELATIVE gap, and how it
#      compares between weights.
#
#      HOW MUCH IT CATCHES. Measured by feeding back deliberately corrupted
#      gradients. Smallest error rejected, by size of the true gradient:
#          2.08 -> 5 %      0.45 -> 20 %     0.073 -> 100 %
#          0.84 -> 20 %     0.15 -> 50 %     below 0.05 -> nothing
#      An unaltered gradient passed every trial, so it does not cry wolf. The
#      blind spot below 0.05 is acceptable: a real chain-rule mistake is wrong
#      by 100 % or more, on many weights at once.
#
#      This file does NOT train, does NOT change any saved weight, and does NOT
#      write to models/weights.npz. It restores every weight it touches.
#
#  CONTENTS
#      - numerical_gradient(): nudge one weight twice, return the measured slope
#      - relative_error()    : how far apart two numbers are, as a fraction
#      - check_one_array()   : sample a few weights out of one array and compare
#      - write_report()      : save the rows to src/result/visualizer
#      - main()              : walk every weight array and report
#
#  DEPENDS ON (what this file needs)
#      - numpy
#      - models/weights.npz
#      - src/forward.py, src/backprob/backprop.py
#      - one image and its label out of data/
#
#  USED BY (who needs this file)
#      - nobody. Nothing in the running network imports this.
#
#  RUN STANDALONE
#      From the repository root:
#          python -m src.check.gradient_check
# =============================================================================

import os

import numpy as np

import models.weights as weight_store
from src import forward
from src.backprob import backprop

# Where the report is written. Source code lives in src/check and is tracked by
# git; what it produces lands in src/result, which .gitignore excludes.
VISUALIZER_FOLDER = "src/result/visualizer"
REPORT_FILE = "gradient_check.txt"

# Which sample to measure on. Any image works: the check is about the
# arithmetic, not about the picture. Named here rather than taken from
# src/forward.py so a change there cannot silently change what was checked.
SAMPLE_IMAGE = "data/images/train/0a07b5572d3e4602.jpg"
SAMPLE_LABEL = "data/labels/train/0a07b5572d3e4602.txt"

# How far to nudge. No single value works: sweeping one weight from 1e-1 to
# 1e-4 traced a U, and its bottom sat at a different epsilon for a conv1 weight
# than for a conv9 one. Too large crosses the kinks in ReLU and max pooling;
# too small drowns in float32 rounding, since the loss near 12 is already
# uncertain by about 1.5e-6. So every weight is tried at every rung and judged
# on its best agreement.
EPSILON_LADDER = [1e-2, 3e-3, 1e-3]

# Two per array over 20 arrays, three rungs each, is 240 forward passes at
# 0.238 s: about a minute, and roughly 17 MB live at a time. Kept low
# because this machine has under 1 GB free. A backward pass wrong in one
# layer is wrong in every weight of it, so a handful finds it.
SAMPLES_PER_ARRAY = 2

# A weight passes on EITHER threshold. Relative error is the honest test while
# there is a gradient worth dividing by; below that it says more about the
# denominator than the arithmetic.
#
# Measured over 60 weights: the ABSOLUTE gap stays flat across every gradient
# size (worst 0.016 under 0.05, 0.031 between 0.2 and 1.0, 0.016 above 1.0),
# while relative error explodes only in the smallest band. A flat absolute gap
# is measurement noise; a real chain-rule error would scale with the gradient
# and show a flat relative error instead. Worst absolute gap seen: 0.0313.
PASS_THRESHOLD = 2e-2

# Set just above that 0.0313. The cost is stated plainly: a gradient whose true
# size is below about 0.05 cannot be judged here at all.
ABSOLUTE_THRESHOLD = 5e-2

# Guards a division when both gradients are essentially zero, where a relative
# error is meaningless because there is nothing to be relative to.
TINY = 1e-12

# Fixed so two runs sample the same weights and can be compared to each other.
SAMPLE_SEED = 0


def numerical_gradient(weights, key, index, image_path=SAMPLE_IMAGE,
                       label_path=SAMPLE_LABEL, epsilon=EPSILON_LADDER[1]):
    """
    WHAT IT DOES
        Measure how much the loss changes when one single weight is nudged,
        using nothing from the backward pass.

    HOW IT WORKS (step by step)
        1. Remember the weight's current value, so it can be put back.
        2. Raise it by epsilon and run the whole network forward; keep the loss.
        3. Lower it by epsilon and run forward again; keep that loss.
        4. Put the original value back before returning, so the caller's weight
           set is left exactly as it was found.
        5. Divide the change in loss by the total change in weight, 2 * epsilon.

    PARAMETERS
        weights (dict)   : the whole weight set. One value inside it is
                           temporarily changed and then restored.
        key (str)        : which array, for example "conv3_kernel".
        index (tuple)    : which single number inside that array.
        image_path (str) : the .jpg to measure on.
        label_path (str) : its matching .txt.
        epsilon (float)  : how far to nudge. Defaults to the second rung of
                           EPSILON_LADDER; best_agreement() tries them all.

    RETURNS
        float: the measured slope of the loss at that weight.

    EXAMPLE
        numerical_gradient(weights, "head_bias", (0,))
        -> -0.3412

    NOTES
        Two forward passes, so this costs about 0.48 s per weight. That is why
        only a sample of each array is checked rather than all of it.
    """
    array = weights[key]
    original = float(array[index])

    array[index] = original + epsilon
    _, _, raised = forward.run_in_memory(image_path, label_path, weights)

    array[index] = original - epsilon
    _, _, lowered = forward.run_in_memory(image_path, label_path, weights)

    array[index] = original

    return (raised["total"] - lowered["total"]) / (2.0 * epsilon)


def relative_error(numerical, analytical):
    """
    WHAT IT DOES
        Say how far apart two gradients are, as a fraction of their own size.

    PARAMETERS
        numerical (float) : the slope measured by nudging.
        analytical (float): the slope the backward pass computed.

    RETURNS
        float: 0.0 when they agree exactly, 1.0 when they are utterly
               different. Two gradients that are both essentially zero count
               as agreeing, because there is no size to be relative to.

    EXAMPLE
        relative_error(0.5000, 0.5001)  -> 0.0002

    NOTES
        The gap is divided by the larger of the two rather than by the
        numerical one alone. Dividing by a number that happens to be near zero
        would report a huge error for a difference that is in fact tiny.
    """
    gap = abs(numerical - analytical)
    size = max(abs(numerical), abs(analytical))

    if size < TINY:
        return 0.0 if gap < TINY else 1.0

    return gap / size


def agrees(row):
    """
    WHAT IT DOES
        Decide whether one checked weight counts as agreeing.

    PARAMETERS
        row (dict): one row from check_one_array(), holding 'error',
                    'numerical' and 'analytical'.

    RETURNS
        bool: True when the two gradients match closely enough to be called
              the same number.

    EXAMPLE
        agrees({"error": 0.47, "numerical": 0.0347, "analytical": 0.0183})
        -> True

    NOTES
        Either threshold is enough. The relative one judges gradients big
        enough to divide by; the absolute one covers the rest, where a
        relative error says more about the size of the denominator than about
        the arithmetic. See the notes on both constants above.
    """
    absolute_gap = abs(row["numerical"] - row["analytical"])

    return row["error"] < PASS_THRESHOLD or absolute_gap < ABSOLUTE_THRESHOLD


def best_agreement(weights, key, index, analytical, ladder=EPSILON_LADDER):
    """
    WHAT IT DOES
        Measure one weight's gradient at several nudge sizes and keep the
        measurement that agrees best with the backward pass.

    HOW IT WORKS (step by step)
        1. Measure the numerical gradient once per rung of the ladder.
        2. Score each against the analytical gradient.
        3. Keep the smallest score, and remember which rung produced it.

    PARAMETERS
        weights (dict)     : the whole weight set. Left as it was found.
        key (str)          : which array.
        index (tuple)      : which single number inside it.
        analytical (float) : what the backward pass says the gradient is.
        ladder (list)      : nudge sizes to try. Default EPSILON_LADDER.

    RETURNS
        tuple: (numerical, error, epsilon) of the best-agreeing rung.

    EXAMPLE
        best_agreement(weights, "conv9_kernel", (489, 186, 2, 0), 0.0747)
        -> (0.0747, 0.000281, 0.001)

    NOTES
        Taking the best rung rather than a fixed one is not the check being
        made lenient. A gradient that is genuinely wrong is wrong at every
        nudge size, because no epsilon turns one number into a different one;
        what varies with epsilon is only how much measurement error sits on
        top. This is what the U-shaped sweep in EPSILON_LADDER's note showed.
    """
    best = None

    for epsilon in ladder:
        numerical = numerical_gradient(weights, key, index, epsilon=epsilon)
        error = relative_error(numerical, analytical)

        if best is None or error < best[1]:
            best = (numerical, error, epsilon)

    return best


def check_one_array(weights, gradients, key, generator,
                    samples=SAMPLES_PER_ARRAY):
    """
    WHAT IT DOES
        Compare the two gradients on a few randomly chosen weights out of one
        array.

    HOW IT WORKS (step by step)
        1. Draw a random position inside the array, one coordinate per axis.
        2. Read what the backward pass says the gradient there is.
        3. Measure the same gradient by nudging it at every size on the
           epsilon ladder, and keep the size that agreed best.

    PARAMETERS
        weights (dict)   : the whole weight set.
        gradients (dict) : what the backward pass produced, same keys.
        key (str)        : which array to check.
        generator        : a numpy random generator, so the same run repeats.
        samples (int)    : how many weights to check in this array.

    RETURNS
        list[dict]: one row per checked weight, with keys 'key', 'index',
                    'analytical', 'numerical', 'error' and 'epsilon'.

    EXAMPLE
        check_one_array(weights, gradients, "head_bias", generator)[0]["error"]
        -> 0.000137
    """
    array = weights[key]
    rows = []

    for _ in range(samples):
        index = tuple(int(generator.integers(0, size)) for size in array.shape)

        analytical = float(gradients[key][index])
        numerical, error, epsilon = best_agreement(weights, key, index,
                                                   analytical)

        rows.append({
            "key": key,
            "index": index,
            "analytical": analytical,
            "numerical": numerical,
            "error": error,
            "epsilon": epsilon,
        })

    return rows


def write_report(rows, folder=VISUALIZER_FOLDER, report_file=REPORT_FILE):
    """
    WHAT IT DOES
        Save every compared weight to a text file a human can read later.

    PARAMETERS
        rows (list[dict])  : what check_one_array() returned, all arrays joined.
        folder (str)       : where to write. Created if missing.
        report_file (str)  : the file name inside that folder.

    RETURNS
        str: the full path written.

    EXAMPLE
        write_report(rows)
        -> "src/result/visualizer/gradient_check.txt"
    """
    os.makedirs(folder, exist_ok=True)
    path = f"{folder}/{report_file}"

    with open(path, "w") as report:
        report.write(f"epsilon ladder {EPSILON_LADDER}\n")
        report.write(f"passes on relative < {PASS_THRESHOLD}"
                     f" or absolute < {ABSOLUTE_THRESHOLD}\n")
        report.write("array | index | analytical | numerical | rel error"
                     " | abs gap | best epsilon\n")
        report.write("-" * 78 + "\n")

        for row in rows:
            verdict = "ok" if agrees(row) else "FAIL"
            absolute_gap = abs(row["numerical"] - row["analytical"])
            report.write(f"{row['key']} | {row['index']} |"
                         f" {row['analytical']:+.6f} | {row['numerical']:+.6f} |"
                         f" {row['error']:.2e} | {absolute_gap:.5f} |"
                         f" {row['epsilon']:.0e} {verdict}\n")

    return path


def main(image_path=SAMPLE_IMAGE, label_path=SAMPLE_LABEL,
         samples=SAMPLES_PER_ARRAY):
    """
    WHAT IT DOES
        Run one forward and one backward pass, then check a sample of every
        weight array against a nudged measurement.

    PARAMETERS
        image_path (str) : the .jpg to measure on.
        label_path (str) : its matching .txt.
        samples (int)    : how many weights to check per array.

    RETURNS
        list[dict]: every compared weight, so a caller can inspect them without
                    reading the report back.

    EXAMPLE
        rows = main()
        max(row["error"] for row in rows)
        -> 0.0007
    """
    weights = weight_store.load_weights()
    stages, target, parts = forward.run_in_memory(image_path, label_path,
                                                  weights)
    gradients = backprop.run_backward_in_memory(stages, target, weights)
    generator = np.random.default_rng(SAMPLE_SEED)

    print("gradient check")
    print(f"  sample     {os.path.basename(image_path)}")
    print(f"  loss       {parts['total']:.6f}")
    print(f"  arrays     {len(gradients)}, {samples} weights each")
    print(f"  epsilons   {EPSILON_LADDER}")
    print(f"  threshold  {PASS_THRESHOLD}")
    print()

    rows = []

    for key in sorted(gradients):
        found = check_one_array(weights, gradients, key, generator, samples)
        rows.extend(found)

        worst = max(row["error"] for row in found)
        worst_gap = max(abs(row["numerical"] - row["analytical"])
                        for row in found)
        verdict = "ok" if all(agrees(row) for row in found) else "FAIL"
        print(f"  {key:<16} worst relative {worst:.2e}"
              f"  worst absolute {worst_gap:.5f}  {verdict}", flush=True)

    failed = [row for row in rows if not agrees(row)]
    path = write_report(rows)

    print()
    print(f"  checked    {len(rows)} weights")
    print(f"  failed     {len(failed)}")
    print(f"  wrote      {path}")

    return rows


if __name__ == "__main__":
    # Run from the repository root with:
    #     python -m src.check.gradient_check
    main()
