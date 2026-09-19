# =============================================================================
#  FILE     : src/detect/decode.py
#  MODULE   : detect
#  STATUS   : IN DEVELOPMENT
#  LOCKED ON: (not locked)
# -----------------------------------------------------------------------------
#  PURPOSE
#      Turn the prediction grid into a list of boxes written in label format.
#
#  INTRODUCTION
#      This file is one isolated step of the pipeline. It imports nothing from
#      this project; the grid arrives as a file on disk.
#
#          src/result/rundata/head.npy    (5, 8, 8), the prediction grid
#                        |
#                        v
#          src/result/boxes.txt   one line per box, same format as a label
#
#      Nothing can be drawn straight from the grid: the head is a dot product,
#      so its output runs from minus infinity to plus infinity, while a
#      coordinate has to sit inside 0..1. This file is the squashing step
#      between the two, plus the arithmetic turning "where inside my own cell"
#      into "where in the whole image":
#
#          cell [4,2] holds tx = -3.0262
#            sigmoid  -> 0.0463                    across its own cell
#            + column -> (2 + 0.0463)/8 = 0.2558   across the whole image
#
#      The output file matches data/labels/train/*.txt exactly - class id and
#      four fractions of the image - so the same reader works on a prediction
#      and on a ground truth label.
#
#      Every one of the 64 cells proposes a box, so a threshold on the score
#      decides which are worth writing. Nothing here removes duplicate boxes
#      covering the same person; that is NMS, and it belongs to inference.
#
#      This file does NOT run the network, does NOT draw and does NOT chain
#      itself to anything.
#
#  CONTENTS
#      - input_path()    : which .npy to read
#      - output_path()   : which .txt to write
#      - load_value_names(): read what each row of the grid means
#      - sigmoid()       : any real number -> a number between 0 and 1
#      - decode_grid()   : (5, 8, 8) -> list of box dicts
#      - write_boxes()   : list of box dicts -> label-format .txt
#      - main()          : read, decode, write
#
#  DEPENDS ON (what this file needs)
#      - numpy
#      - src/result/rundata/head.npy
#
#  USED BY (who needs this file)
#      - whatever runs the pipeline in order later on
#
#  RUN STANDALONE
#      From the repository root:
#          python -m src.detect.decode
# =============================================================================

import numpy as np

# Where intermediate files are kept, relative to the repository root. Two
# folders, not one: the raw arrays a run leaves behind live under rundata, while
# boxes.txt is a result a human reads and stays one level up beside result.jpg.
RESULT_FOLDER = "src/result"
RUNDATA_FOLDER = "src/result/rundata"

# Where the architecture is described, relative to the repository root. The
# order of the rows in the grid is read from there rather than numbered here,
# so a head that predicts a different set of values needs no edit in this file.
WEIGHTS_FILE = "models/weights.npz"
VALUE_NAMES_KEY = "arch_VALUE_NAMES"

# The five things a box decoder has to find in that list. These are not row
# numbers: they are looked up by name, wherever the head happens to store them.
OBJECTNESS_NAME = "objectness"
TX_NAME = "tx"
TY_NAME = "ty"
TW_NAME = "tw"
TH_NAME = "th"

# A cell is only reported as holding a person when its score beats this. 0.5 is
# where sigmoid crosses over, so it means "more likely than not".
SCORE_THRESHOLD = 0.5

# What a width or height of 1.0 means after the sigmoid. Plain sigmoid can only
# reach 1.0 by saturating, where its slope p(1-p) collapses: a person filling
# 0.91 of the frame needs the sigmoid at 0.91, where the slope is 0.082 against
# 0.248 in the middle. Doubling the range puts that same target at 0.457, in
# the part of the curve that still moves. Must match loss.py and
# loss_backward.py; they are what the network is trained against.
BOX_SCALE = 2.0

# The dataset holds exactly one class, and its id is 0 in every label file.
CLASS_ID = 0


def input_path():
    """
    WHAT IT DOES
        Work out which .npy file this step reads.

    RETURNS
        str: the grid the output head produced.

    EXAMPLE
        input_path()  -> "src/result/rundata/head.npy"
    """
    return f"{RUNDATA_FOLDER}/head.npy"


def output_path():
    """
    WHAT IT DOES
        Work out which .txt file this step writes.

    RETURNS
        str: the path the boxes are saved to.

    EXAMPLE
        output_path()  -> "src/result/boxes.txt"
    """
    return f"{RESULT_FOLDER}/boxes.txt"


def load_value_names(weights_file=WEIGHTS_FILE):
    """
    WHAT IT DOES
        Read what each row of the prediction grid means.

    PARAMETERS
        weights_file (str): the .npz to read. Default WEIGHTS_FILE.

    RETURNS
        list[str]: one name per row, in the order the head stores them.

    RAISES
        FileNotFoundError: the archive does not exist.
        KeyError         : the archive predates this entry.

    EXAMPLE
        load_value_names()
        -> ['objectness', 'tx', 'ty', 'tw', 'th']

    NOTES
        Reading the layout instead of assuming it is what lets this file
        survive a head that outputs 84 values instead of 5.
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
        Same shape as x, every value strictly between 0.0 and 1.0. A very
        negative input lands near 0, zero lands exactly on 0.5, and a very
        positive input lands near 1.

    EXAMPLE
        sigmoid(0.0)      -> 0.5
        sigmoid(-3.0262)  -> 0.0463

    NOTES
        This is the only reason a coordinate can be read out of the network at
        all: the head is a dot product and cannot bound its own output.
    """
    return 1.0 / (1.0 + np.exp(-x))


def decode_grid(grid, value_names, score_threshold=SCORE_THRESHOLD):
    """
    WHAT IT DOES
        Read every cell of the output grid and return the boxes worth keeping.

    HOW IT WORKS (step by step)
        1. Take the grid size from the array itself, so no number is copied.
        2. Walk the cells one at a time.
        3. Squash the cell's objectness into a score and skip the cell when it
           falls below the threshold.
        4. Squash tx and ty into offsets inside the cell, then add the cell's
           own row and column to place the centre in the whole image.
        5. Squash tw and th straight into a fraction of the image.

    PARAMETERS
        grid (np.ndarray)      : shape (values_per_cell, grid_size, grid_size).
        value_names (list[str]): what each row of the grid holds, from
                                 load_value_names().
        score_threshold (float): keep only cells scoring at least this.

    RETURNS
        list[dict]: keys 'cx', 'cy', 'w', 'h' as fractions of the image, plus
                    'score', 'row' and 'col' saying which cell produced it.

    EXAMPLE
        decode_grid(np.load("src/result/rundata/head.npy"))[0]
        -> {'cx': 0.2558, 'cy': 0.6028, 'w': 0.2506, 'h': 0.5645,
            'score': 0.8602, 'row': 4, 'col': 2}

    NOTES
        Width and height go through sigmoid, so a box can never be wider than
        the whole image. The other common choice is cell_size * exp(tw), which
        allows any size but can explode early in training. Swapping the
        formula means changing the two lines marked below and nothing else.
    """
    objectness_index = value_names.index(OBJECTNESS_NAME)
    tx_index = value_names.index(TX_NAME)
    ty_index = value_names.index(TY_NAME)
    tw_index = value_names.index(TW_NAME)
    th_index = value_names.index(TH_NAME)

    grid_size = grid.shape[1]
    boxes = []

    for row in range(grid_size):
        for col in range(grid_size):

            score = sigmoid(grid[objectness_index, row, col])

            if score < score_threshold:
                continue

            offset_x = sigmoid(grid[tx_index, row, col])
            offset_y = sigmoid(grid[ty_index, row, col])

            boxes.append({
                "cx": float((col + offset_x) / grid_size),
                "cy": float((row + offset_y) / grid_size),
                "w": float(BOX_SCALE * sigmoid(grid[tw_index, row, col])),
                "h": float(BOX_SCALE * sigmoid(grid[th_index, row, col])),
                "score": float(score),
                "row": row,
                "col": col,
            })

    return boxes


def write_boxes(boxes, text_path):
    """
    WHAT IT DOES
        Write the boxes out in the same format the dataset labels use.

    PARAMETERS
        boxes (list[dict]): from decode_grid().
        text_path (str)   : where to write the .txt file.

    RETURNS
        None. The file is written as a side effect.

    EXAMPLE
        write_boxes(boxes, "src/result/boxes.txt")
        file holds: 0 0.2558 0.6028 0.2506 0.5645

    NOTES
        Five columns, matching data/labels/train/*.txt, so a reader written
        for labels reads predictions too. The score is deliberately not
        written: it is not part of that format. NMS will need it later, and
        adding it as a sixth column is the change to make then.
    """
    with open(text_path, "w") as text_file:
        for box in boxes:
            text_file.write(f"{CLASS_ID} {box['cx']} {box['cy']} "
                            f"{box['w']} {box['h']}\n")


def main(input_file=None, output_file=None, score_threshold=SCORE_THRESHOLD):
    """
    WHAT IT DOES
        Run this step: read the prediction grid, decode it, write the boxes.

    PARAMETERS
        input_file (str)       : grid to read. Defaults to input_path().
        output_file (str)      : text file to write. Defaults to output_path().
        score_threshold (float): keep only cells scoring at least this.

    RETURNS
        list[dict]: the boxes that were written, so a caller can use them
                    without reading the file back.

    EXAMPLE
        len(main())
        -> 62
        main(input_file="a.npy", output_file="b.txt", score_threshold=0.9)

    NOTES
        Every default is a convention, never a requirement.
    """
    if input_file is None:
        input_file = input_path()

    if output_file is None:
        output_file = output_path()

    grid = np.load(input_file)
    boxes = decode_grid(grid, load_value_names(), score_threshold)

    write_boxes(boxes, output_file)

    cell_count = grid.shape[1] * grid.shape[2]

    print("decode")
    print(f"  read   {input_file}  {grid.shape}")
    print(f"  kept   {len(boxes)} of {cell_count} cells "
          f"above score {score_threshold}")
    print(f"  wrote  {output_file}")

    for box in sorted(boxes, key=lambda b: -b["score"])[:3]:
        print(f"    [{box['row']},{box['col']}] score={box['score']:.4f}"
              f"  cx={box['cx']:.4f} cy={box['cy']:.4f}"
              f"  w={box['w']:.4f} h={box['h']:.4f}")

    return boxes


if __name__ == "__main__":
    # Run from the repository root with:
    #     python -m src.detect.decode
    main()
