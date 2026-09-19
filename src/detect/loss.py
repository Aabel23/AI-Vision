# =============================================================================
#  FILE     : src/detect/loss.py
#  MODULE   : detect
#  STATUS   : IN DEVELOPMENT
#  LOCKED ON: (not locked)
# -----------------------------------------------------------------------------
#  PURPOSE
#      Measure how wrong one prediction grid is, as a single number.
#
#  INTRODUCTION
#      This file is one isolated step of the pipeline. It imports nothing from
#      this project.
#
#          src/result/rundata/head.npy    what the network predicted, (5, 8, 8)
#          a label .txt             what was actually in the picture
#                        |
#                        v
#          src/result/rundata/target.npy   the grid the network SHOULD have produced
#
#      Scoring one sample writes no log row. A row in the training log covers
#      one epoch, and one sample cannot know the average over a whole pass nor
#      how long that pass took. The function that writes such a row lives here
#      because the log is this file's format, but the caller running the loop
#      is what fills it in.
#
#      Two jobs happen here, in this order.
#
#      BUILDING THE TARGET. A label says a person is centred at cx=0.2689 of
#      the way across the image. The grid has 8 columns, so 0.2689 x 8 = 2.15:
#      column 2, and 0.15 of the way into it. That cell becomes responsible for
#      the person, its objectness target becomes 1, and the other 63 cells get
#      0. A cell holding no person has no box to aim at, so its four box
#      numbers are ignored rather than pushed anywhere.
#
#      SCORING. Objectness is a yes-or-no question, so it uses binary cross
#      entropy. The box numbers are quantities, so they use squared error.
#      Both are measured AFTER the sigmoid, in the same 0..1 units the label
#      is already written in, which means no label ever has to be pushed
#      through a logit and no infinity can appear.
#
#      Empty cells outnumber occupied ones roughly 60 to 1, so their objectness
#      error is scaled down by LAMBDA_NOOBJ. Without that the network learns
#      the one trick that scores well on 63 cells out of 64: claim there is
#      never anybody.
#
#      This file does NOT run the network, does NOT compute gradients and does
#      NOT chain itself to anything.
#
#  CONTENTS
#      - read_boxes()    : label-format .txt -> list of box dicts
#      - sigmoid()       : any real number -> a number between 0 and 1
#      - build_target()  : boxes -> the grid the network should have produced
#      - compute_loss()  : prediction and target -> the score, split by part
#      - append_log_row(): add one line to the training log
#      - main()          : read both inputs, score, write both outputs
#
#  DEPENDS ON (what this file needs)
#      - numpy
#      - src/result/rundata/head.npy and a label-format .txt
#
#  USED BY (who needs this file)
#      - whatever runs the training chain
#
#  RUN STANDALONE
#      From the repository root:
#          python -m src.detect.loss data/labels/train/xxx.txt
# =============================================================================

import os
import sys

import numpy as np

# Where intermediate files are kept, relative to the repository root.
RESULT_FOLDER = "src/result/rundata"
WEIGHTS_FILE = "models/weights.npz"
VALUE_NAMES_KEY = "arch_VALUE_NAMES"

# The five things this loss needs to find in the grid, looked up by name.
OBJECTNESS_NAME = "objectness"
BOX_NAMES = ["tx", "ty", "tw", "th"]

# Which of those four are a size rather than a position inside the cell, and
# what a sigmoid of 1.0 means for them. A position must stay inside its cell so
# it keeps the plain 0..1 range; a size has no such limit, and holding it to
# 0..1 forces the sigmoid into the flat part of its curve for anyone filling
# the frame. Must match decode.py and loss_backward.py.
SIZE_NAMES = ["tw", "th"]
BOX_SCALE = 2.0

# How much each part counts. A cell holding a person is rare, so its box error
# is amplified and the flood of empty cells is damped. Source: the same idea as
# YOLOv1's lambda_coord = 5 and lambda_noobj = 0.5.
LAMBDA_BOX = 5.0

# 0.5 is what YOLOv1 used, over a 7x7 grid holding two or three objects. This
# grid has 64 cells and usually one person, and at 0.5 the arithmetic settles
# in the wrong place: measured after 120 epochs on a single image, the pull up
# on the one correct cell was 0.898 while the pull down from the 63 empty ones
# came to 0.989. The two cancelled, objectness stalled at 0.10, and the network
# never crossed the threshold to report a single box even though it had already
# learned where the box went - its box loss was down to 0.17. Dropping this to
# 0.05 weakens the downward pull tenfold and leaves the upward one untouched.
LAMBDA_NOOBJ = 0.05

# Probabilities are pushed this far away from 0 and 1 before any logarithm, so
# log(0) can never happen. float32 carries about 7 digits, so 1e-7 is the
# smallest gap that still survives the arithmetic.
PROBABILITY_FLOOR = 1e-7

VALUES_PER_LINE = 5


def read_boxes(text_path):
    """
    WHAT IT DOES
        Read a label-format .txt and return one dict per box.

    PARAMETERS
        text_path (str): the .txt to read.

    RETURNS
        list[dict]: each dict has keys 'class_id', 'cx', 'cy', 'w', 'h', the
                    last four being fractions of the image.

    RAISES
        ValueError: a line does not hold 5 numbers.

    EXAMPLE
        read_boxes("data/labels/train/00001bcc92282a38.txt")
        -> [{'class_id': 0, 'cx': 0.2689, 'cy': 0.5412, 'w': 0.5262, 'h': 0.9146}]

    NOTES
        A copy of the parser in data_loader.py rather than an import of it.
        Steps do not reach into each other.
    """
    with open(text_path, "r") as text_file:
        lines = text_file.read().splitlines()

    boxes = []

    for line in lines:
        parts = line.split()

        if len(parts) == 0:
            continue

        if len(parts) != VALUES_PER_LINE:
            raise ValueError(f"{text_path}: expected 5 numbers, got {len(parts)}")

        boxes.append({
            "class_id": int(parts[0]),
            "cx": float(parts[1]),
            "cy": float(parts[2]),
            "w": float(parts[3]),
            "h": float(parts[4]),
        })

    return boxes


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


def build_target(boxes, grid_size, value_names):
    """
    WHAT IT DOES
        Turn a list of labelled boxes into the grid the network should have
        produced.

    HOW IT WORKS (step by step)
        1. Start with every objectness target at 0 and no cell responsible.
        2. For each labelled box, multiply its centre by the grid size. The
           whole part says which cell holds the centre; the fractional part
           says where inside that cell it sits.
        3. Mark that cell responsible, set its objectness target to 1, and
           store the offset and the size as its box target.

    PARAMETERS
        boxes (list[dict])     : from read_boxes().
        grid_size (int)        : how many cells across, so 8 here.
        value_names (list[str]): what each row of the grid means.

    RETURNS
        tuple: (target, responsible).
               target is float32 (len(value_names), grid_size, grid_size).
               responsible is a bool array (grid_size, grid_size), True in the
               cells that hold a box centre.

    EXAMPLE
        target, responsible = build_target(boxes, 8, names)
        responsible.sum()
        -> 1

    NOTES
        Two people whose centres land in the same cell overwrite each other:
        one box per cell is all this grid can hold. Counting how often that
        happens is worth doing before trusting a training run.
    """
    objectness_index = value_names.index(OBJECTNESS_NAME)
    box_indices = [value_names.index(name) for name in BOX_NAMES]

    target = np.zeros((len(value_names), grid_size, grid_size), dtype=np.float32)
    responsible = np.zeros((grid_size, grid_size), dtype=bool)

    for box in boxes:
        column_position = box["cx"] * grid_size
        row_position = box["cy"] * grid_size

        col = min(int(column_position), grid_size - 1)
        row = min(int(row_position), grid_size - 1)

        responsible[row, col] = True
        target[objectness_index, row, col] = 1.0

        target[box_indices[0], row, col] = column_position - col
        target[box_indices[1], row, col] = row_position - row
        target[box_indices[2], row, col] = box["w"]
        target[box_indices[3], row, col] = box["h"]

    return target, responsible


def compute_loss(prediction, target, responsible, value_names):
    """
    WHAT IT DOES
        Score one prediction against its target, split into its two parts.

    HOW IT WORKS (step by step)
        1. Squash the whole prediction through a sigmoid, so it lands in the
           same 0..1 units the target is written in.
        2. Score objectness over every cell with binary cross entropy, then
           damp the empty cells by LAMBDA_NOOBJ.
        3. Score the four box numbers with squared error, but only in the cells
           holding a box. An empty cell has nothing to aim at.

    PARAMETERS
        prediction (np.ndarray) : raw grid from the head, before any sigmoid.
        target (np.ndarray)     : from build_target(), same shape.
        responsible (np.ndarray): bool grid of cells holding a box.
        value_names (list[str]) : what each row means.

    RETURNS
        dict: keys 'total', 'objectness', 'box', plus 'predicted' holding the
              squashed prediction so a caller need not redo it.

    EXAMPLE
        compute_loss(grid, target, responsible, names)["total"]
        -> 24.7031

    NOTES
        Binary cross entropy is used for objectness because it is a yes-or-no
        question, and because paired with a sigmoid its derivative collapses to
        (predicted - target). Swapping it for squared error means changing the
        objectness_error line below and the matching line in the backward pass.
    """
    objectness_index = value_names.index(OBJECTNESS_NAME)
    box_indices = [value_names.index(name) for name in BOX_NAMES]

    size_indices = [value_names.index(name) for name in SIZE_NAMES]

    predicted = sigmoid(prediction)
    safe = np.clip(predicted, PROBABILITY_FLOOR, 1.0 - PROBABILITY_FLOOR)

    # A size is read off a doubled sigmoid; a position and the objectness are
    # not. Scaling here rather than in the network keeps the raw grid one plain
    # set of numbers.
    predicted = predicted.copy()
    predicted[size_indices] *= BOX_SCALE

    objectness_target = target[objectness_index]
    objectness_predicted = safe[objectness_index]

    # Binary cross entropy, one number per cell.
    objectness_error = -(objectness_target * np.log(objectness_predicted)
                         + (1.0 - objectness_target)
                         * np.log(1.0 - objectness_predicted))

    # Empty cells outnumber occupied ones, so their say is scaled down.
    weight = np.where(responsible, 1.0, LAMBDA_NOOBJ)
    objectness_loss = float(np.sum(objectness_error * weight))

    # Squared error on the four box numbers, only where a box exists.
    box_error = (predicted[box_indices] - target[box_indices]) ** 2
    box_loss = float(LAMBDA_BOX * np.sum(box_error * responsible))

    return {
        "total": objectness_loss + box_loss,
        "objectness": objectness_loss,
        "box": box_loss,
        "predicted": predicted,
    }


def append_log_row(text_path, epoch, image_name, total_loss, precision,
                   run_time):
    """
    WHAT IT DOES
        Add one line to the log, creating the file with a header the first time.

    PARAMETERS
        text_path (str)   : the log to append to.
        epoch (int)       : which pass over the data this picture belonged to.
        image_name (str)  : which picture this row is about.
        total_loss (float): its score.
        precision (float) : how much of what the network claimed was right on
                            this picture. None when nothing measured it.
        run_time (float)  : seconds this picture took.

    RETURNS
        None. The file is appended to as a side effect.

    EXAMPLE
        append_log_row("src/result/log.txt", 1, "abc.jpg", 5.58, 0.25, 0.10)
        adds: 1 | abc.jpg | 5.5850 | 0.2500 | 0.10s

    NOTES
        One row per picture, not per epoch. A per-epoch average hides which
        pictures the network is failing on, and those are the interesting ones.
    """
    if not os.path.exists(text_path):
        with open(text_path, "w") as log:
            log.write("epoch | image | loss | precision | time\n")
            log.write("-" * 66 + "\n")

    precision_text = "-" if precision is None else f"{precision:.4f}"
    run_time_text = "-" if run_time is None else f"{run_time:.2f}s"

    with open(text_path, "a") as log:
        log.write(f"{epoch} | {image_name} | {total_loss:.4f}"
                  f" | {precision_text} | {run_time_text}\n")



def main(input_file=None, label_file=None, output_file=None, target_file=None,
         weights_file=WEIGHTS_FILE):
    """
    WHAT IT DOES
        Run this step: read the prediction and the label, score one against the
        other, write the score and the target grid.

    PARAMETERS
        input_file (str) : prediction grid. Defaults to head.npy in progress.
        label_file (str) : the ground truth .txt. Required, and deliberately
                           without a default: this step has no business
                           deciding which picture is being scored.
        output_file (str): unused, kept so a pipeline entry naming it does not
                           break. Scoring one sample writes no log row: a row
                           covers a whole epoch, and one sample cannot know the
                           average over one. append_log_row() does that, called
                           by whoever runs the loop.
        target_file (str): the target grid, saved for the backward pass.
                           Defaults to target.npy in progress.
        weights_file (str): the .npz holding the row layout.

    RETURNS
        dict: from compute_loss().

    RAISES
        ValueError: no label_file was given.

    EXAMPLE
        main(label_file="data/labels/train/00001bcc92282a38.txt")["total"]
        -> 24.7031
    """
    if label_file is None:
        raise ValueError("loss needs a label_file; it has no default on purpose")

    if input_file is None:
        input_file = f"{RESULT_FOLDER}/head.npy"

    if target_file is None:
        target_file = f"{RESULT_FOLDER}/target.npy"

    prediction = np.load(input_file)
    value_names = load_value_names(weights_file)
    boxes = read_boxes(label_file)

    target, responsible = build_target(boxes, prediction.shape[1], value_names)
    parts = compute_loss(prediction, target, responsible, value_names)

    np.save(target_file, target)

    print("loss")
    print(f"  read   {input_file}  {prediction.shape}")
    print(f"  read   {label_file}  {len(boxes)} boxes")
    print(f"  wrote  {target_file}  {target.shape}")
    print(f"  total  {parts['total']:.4f}"
          f"  (objectness {parts['objectness']:.4f}, box {parts['box']:.4f})")

    return parts


if __name__ == "__main__":
    # Run from the repository root with:
    #     python -m src.detect.loss data/labels/train/xxx.txt
    if len(sys.argv) < 2:
        print("usage: python -m src.detect.loss <label.txt>")
        print("       the label has no default on purpose")
    else:
        main(label_file=sys.argv[1])
