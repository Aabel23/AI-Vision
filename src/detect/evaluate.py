# =============================================================================
#  FILE     : src/detect/evaluate.py
#  MODULE   : detect
#  STATUS   : IN DEVELOPMENT
#  LOCKED ON: (not locked)
# -----------------------------------------------------------------------------
#  PURPOSE
#      Count how many of the predicted boxes were right.
#
#  INTRODUCTION
#      This file is one isolated step. It imports nothing from this project.
#
#          src/progress/boxes.txt   what the network claimed
#          a label .txt             what was actually there
#                        |
#                        v
#          precision, recall, and the counts behind them
#
#      Both files are in the same five-column format, which is what makes this
#      possible without either side knowing where the other came from.
#
#      WHAT COUNTS AS RIGHT. Two boxes rarely land on exactly the same pixels,
#      so a prediction is judged by how much it overlaps the truth:
#
#          IoU = area they share / area they cover between them
#
#      Read as Intersection over Union. It is 1 when two boxes coincide, 0 when
#      they do not touch, and 0.5 is the usual line between a hit and a miss.
#
#      HOW THEY ARE PAIRED. Each prediction takes the truth box it overlaps
#      most, provided no earlier prediction already claimed it. One real person
#      can therefore be found once and once only: a second box on the same
#      person is a false alarm, not a second success. Without that rule a model
#      could score perfectly by covering the picture in boxes.
#
#          precision = hits / boxes predicted     how much of what it said was true
#          recall    = hits / boxes in the label  how much of the truth it found
#
#      Precision is what falls apart first on an untrained network: it fires
#      everywhere, so almost everything it says is wrong.
#
#      This file does NOT run the network and does NOT draw.
#
#  CONTENTS
#      - read_boxes()      : label-format .txt -> list of box dicts
#      - box_corners()     : centre and size -> the four edges
#      - intersection_over_union() : two boxes -> how much they overlap
#      - evaluate()        : predictions and truth -> counts and scores
#      - main()            : read both files, score, report
#
#  DEPENDS ON (what this file needs)
#      - a predictions .txt and a label .txt
#
#  USED BY (who needs this file)
#      - src/main.py
#
#  RUN STANDALONE
#      From the repository root:
#          python -m src.detect.evaluate <label.txt>
# =============================================================================

import sys

PROGRESS_FOLDER = "src/progress"

# Overlap at or above which a prediction counts as finding the box it matched.
IOU_THRESHOLD = 0.5

VALUES_PER_LINE = 5


def read_boxes(text_path):
    """
    WHAT IT DOES
        Read a label-format .txt and return one dict per box.

    PARAMETERS
        text_path (str): the .txt to read, a label or a prediction.

    RETURNS
        list[dict]: keys 'cx', 'cy', 'w', 'h', each a fraction of the image.

    RAISES
        ValueError: a line does not hold 5 numbers.

    EXAMPLE
        read_boxes("src/progress/boxes.txt")[0]
        -> {'cx': 0.2558, 'cy': 0.6028, 'w': 0.2506, 'h': 0.5645}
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

        boxes.append({"cx": float(parts[1]), "cy": float(parts[2]),
                      "w": float(parts[3]), "h": float(parts[4])})

    return boxes


def box_corners(box):
    """
    WHAT IT DOES
        Turn a centre and a size into four edges.

    PARAMETERS
        box (dict): keys 'cx', 'cy', 'w', 'h'.

    RETURNS
        tuple: (left, top, right, bottom).

    EXAMPLE
        box_corners({'cx': 0.5, 'cy': 0.5, 'w': 0.2, 'h': 0.2})
        -> (0.4, 0.4, 0.6, 0.6)
    """
    return (box["cx"] - box["w"] / 2, box["cy"] - box["h"] / 2,
            box["cx"] + box["w"] / 2, box["cy"] + box["h"] / 2)


def intersection_over_union(first, second):
    """
    WHAT IT DOES
        Measure how much two boxes overlap, on a scale of 0 to 1.

    HOW IT WORKS (step by step)
        1. Turn both boxes into edges.
        2. The shared rectangle runs from the rightmost of the two left edges
           to the leftmost of the two right edges, and likewise vertically. If
           either side comes out negative the boxes miss each other entirely.
        3. Divide the shared area by the area they cover between them, which is
           both areas added minus the shared part counted twice.

    PARAMETERS
        first (dict) : a box, keys 'cx', 'cy', 'w', 'h'.
        second (dict): another box.

    RETURNS
        float: 0.0 when they do not touch, 1.0 when they coincide.

    EXAMPLE
        intersection_over_union({'cx':0.5,'cy':0.5,'w':0.2,'h':0.2},
                                {'cx':0.5,'cy':0.5,'w':0.2,'h':0.2})
        -> 1.0
    """
    left_a, top_a, right_a, bottom_a = box_corners(first)
    left_b, top_b, right_b, bottom_b = box_corners(second)

    shared_width = min(right_a, right_b) - max(left_a, left_b)
    shared_height = min(bottom_a, bottom_b) - max(top_a, top_b)

    if shared_width <= 0 or shared_height <= 0:
        return 0.0

    shared = shared_width * shared_height
    covered = (first["w"] * first["h"] + second["w"] * second["h"]) - shared

    if covered <= 0:
        return 0.0

    return shared / covered


def evaluate(predictions, truth, iou_threshold=IOU_THRESHOLD):
    """
    WHAT IT DOES
        Pair predictions with truth boxes and count what was right.

    HOW IT WORKS (step by step)
        1. Walk the predictions one at a time.
        2. For each, find the truth box it overlaps most that nobody has
           claimed yet.
        3. If that overlap reaches the threshold, mark both as matched and
           count a hit. Otherwise the prediction is a false alarm.

    PARAMETERS
        predictions (list[dict]) : boxes the network claimed.
        truth (list[dict])       : boxes the label holds.
        iou_threshold (float)    : overlap needed to call it a hit.

    RETURNS
        dict: keys 'hits', 'predicted', 'actual', 'precision', 'recall'.
              Precision is 0 when nothing was predicted, since claiming
              nothing cannot be right about anything.

    EXAMPLE
        evaluate([{'cx':0.5,'cy':0.5,'w':0.2,'h':0.2}],
                 [{'cx':0.5,'cy':0.5,'w':0.2,'h':0.2}])["precision"]
        -> 1.0

    NOTES
        A truth box can be found once only. Two predictions on one person
        score one hit and one false alarm, which is what stops a model from
        winning by covering the picture in boxes.
    """
    claimed = [False] * len(truth)
    hits = 0

    for prediction in predictions:
        best_overlap = 0.0
        best_index = -1

        for index, actual in enumerate(truth):
            if claimed[index]:
                continue

            overlap = intersection_over_union(prediction, actual)

            if overlap > best_overlap:
                best_overlap = overlap
                best_index = index

        if best_index >= 0 and best_overlap >= iou_threshold:
            claimed[best_index] = True
            hits += 1

    precision = hits / len(predictions) if predictions else 0.0
    recall = hits / len(truth) if truth else 0.0

    return {"hits": hits, "predicted": len(predictions), "actual": len(truth),
            "precision": precision, "recall": recall}


def main(predictions_file=None, label_file=None, iou_threshold=IOU_THRESHOLD):
    """
    WHAT IT DOES
        Run this step: read what was predicted and what was there, and report
        how much of the prediction was right.

    PARAMETERS
        predictions_file (str): boxes the network wrote. Defaults to boxes.txt
                                in the progress folder.
        label_file (str)      : the ground truth. Required, and deliberately
                                without a default.
        iou_threshold (float) : overlap needed to call a box found.

    RETURNS
        dict: from evaluate().

    RAISES
        ValueError: no label_file was given.

    EXAMPLE
        main(label_file="data/labels/train/xxx.txt")["precision"]
        -> 0.0161
    """
    if label_file is None:
        raise ValueError("evaluate needs a label_file; it has no default")

    if predictions_file is None:
        predictions_file = f"{PROGRESS_FOLDER}/boxes.txt"

    predictions = read_boxes(predictions_file)
    truth = read_boxes(label_file)
    counts = evaluate(predictions, truth, iou_threshold)

    print("evaluate")
    print(f"  read   {predictions_file}  {counts['predicted']} predicted")
    print(f"  read   {label_file}  {counts['actual']} actual")
    print(f"  hits at IoU {iou_threshold}  {counts['hits']}")
    print(f"  precision {counts['precision']:.4f}"
          f"   recall {counts['recall']:.4f}")

    return counts


if __name__ == "__main__":
    # Run from the repository root with:
    #     python -m src.detect.evaluate <label.txt>
    if len(sys.argv) < 2:
        print("usage: python -m src.detect.evaluate <label.txt>")
    else:
        main(label_file=sys.argv[1])
