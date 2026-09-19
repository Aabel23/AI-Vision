# =============================================================================
#  FILE     : src/visualizer/build_data.py
#  MODULE   : visualizer
#  STATUS   : IN DEVELOPMENT
#  LOCKED ON: (not locked)
# -----------------------------------------------------------------------------
#  PURPOSE
#      Turn the text logs this project writes into .js files the static page can
#      read.
#
#  INTRODUCTION
#      index.html is opened straight off disk, with no web server. A browser
#      refuses to fetch() a local file from a file:// page, so the data is
#      written as .js instead, each file assigning one global, which a plain
#      <script src> tag is allowed to load.
#
#          src/result/training.txt           -> data/training.js TRAINING_DATA
#          src/visualizer/gradient_check.txt -> data/gradient.js GRADIENT_DATA
#
#      training.txt is appended to and never cleared, so it holds several runs
#      end to end, each counting its epochs again from 1. Averaging by epoch
#      number across the whole file therefore mixes unrelated runs and draws a
#      curve nothing ever produced. This file cuts the log back into runs, and
#      measures each along the one axis every run shares: how many pictures it
#      has been trained on.
#
#      This file does NOT draw and does NOT train. Rerun it after a training run
#      or a gradient check to refresh the page.
#
#  CONTENTS
#      - split_runs()     : training.txt -> one list of rows per run
#      - condense()       : one run -> at most MAX_POINTS chart points
#      - read_training()  : training.txt -> one summary dict per run
#      - read_gradient()  : gradient_check.txt -> one dict per checked weight
#      - write_js()       : a list -> data/<name>.js
#      - main()           : read both logs, write both files
#
#  DEPENDS ON (what this file needs)
#      - src/result/training.txt, src/visualizer/gradient_check.txt
#
#  USED BY (who needs this file)
#      - nothing imports it. src/visualizer/index.html reads what it writes.
#
#  RUN STANDALONE
#      From the repository root:
#          python -m src.visualizer.build_data
# =============================================================================

import json
import os

TRAINING_LOG = "src/result/training.txt"
GRADIENT_LOG = "src/visualizer/gradient_check.txt"
DATA_FOLDER = "src/visualizer/data"

# A row of either log is fields separated by "|". A training row has 5 and a
# gradient row 7; anything else is a header or a rule and is skipped.
TRAINING_FIELDS = 5
GRADIENT_FIELDS = 7

# What the logs write where a number was never measured.
MISSING = "-"

# Cap on chart points per run. The longest run holds 4599 pictures, more than a
# 920-unit-wide plot can draw apart, so rows are averaged in groups to reach it.
MAX_POINTS = 600


def split_runs(path=TRAINING_LOG):
    """
    WHAT IT DOES
        Read the log and cut it into separate training runs.

    HOW IT WORKS (step by step)
        1. Keep only lines that split into 5 fields whose first is a number.
        2. Start a new run wherever the epoch number drops, since every run
           begins counting its epochs again from 1.

    PARAMETERS
        path (str): the log to read. Default TRAINING_LOG.

    RETURNS
        list[list[dict]]: one list per run, each row keyed 'epoch', 'loss',
                          'precision', 'seconds'.

    EXAMPLE
        len(split_runs())
        -> 5
    """
    runs, current, last_epoch = [], [], None

    with open(path, "r") as log:
        for line in log:
            parts = [field.strip() for field in line.split("|")]

            if len(parts) != TRAINING_FIELDS or not parts[0].isdigit():
                continue

            epoch = int(parts[0])

            if last_epoch is not None and epoch < last_epoch:
                runs.append(current)
                current = []

            current.append({
                "epoch": epoch,
                "loss": float(parts[2]),
                "precision": None if parts[3] == MISSING else float(parts[3]),
                "seconds": None if parts[4] == MISSING
                           else float(parts[4].rstrip("s")),
            })
            last_epoch = epoch

    runs.append(current)
    return [run for run in runs if run]


def average(values):
    """
    WHAT IT DOES
        Average the values that exist, ignoring the missing ones.

    PARAMETERS
        values (list): numbers, possibly containing None.

    RETURNS
        float or None: None when nothing was measured.

    EXAMPLE
        average([1.0, None, 3.0])  -> 2.0
    """
    present = [value for value in values if value is not None]
    return round(sum(present) / len(present), 4) if present else None


def condense(rows, max_points=MAX_POINTS):
    """
    WHAT IT DOES
        Turn one run's per-picture rows into at most max_points chart points.

    HOW IT WORKS (step by step)
        1. Work out how many rows share one point so the count fits the cap.
        2. Average the loss and precision inside each group.
        3. Label each point with how many pictures had been seen by its end.

    PARAMETERS
        rows (list[dict]): one run, from split_runs().
        max_points (int) : cap on how many points come out.

    RETURNS
        list[dict]: keys 'pictures', 'epoch', 'loss', 'lossMin', 'lossMax',
                    'precision'.

    EXAMPLE
        condense(split_runs()[1])[0]["pictures"]
        -> 1
    """
    group_size = max(1, -(-len(rows) // max_points))
    points = []

    for start in range(0, len(rows), group_size):
        group = rows[start:start + group_size]
        losses = [row["loss"] for row in group]

        points.append({
            "pictures": start + len(group),
            "epoch": group[-1]["epoch"],
            "loss": average(losses),
            "lossMin": round(min(losses), 4),
            "lossMax": round(max(losses), 4),
            "precision": average([row["precision"] for row in group]),
        })

    return points


def read_training(path=TRAINING_LOG):
    """
    WHAT IT DOES
        Read the log into one summary per training run, ready to chart.

    PARAMETERS
        path (str): the log to read. Default TRAINING_LOG.

    RETURNS
        list[dict]: keys 'run', 'epochs', 'pictures', 'lossFirst', 'lossLast',
                    'lossBest', 'points'.

    EXAMPLE
        read_training()[1]["epochs"]
        -> 477
    """
    summaries = []

    for number, rows in enumerate(split_runs(path), 1):
        losses = [row["loss"] for row in rows]

        summaries.append({
            "run": number,
            "epochs": rows[-1]["epoch"],
            "pictures": len(rows),
            "lossFirst": round(losses[0], 4),
            "lossLast": round(losses[-1], 4),
            "lossBest": round(min(losses), 4),
            "points": condense(rows),
        })

    return summaries


def read_gradient(path=GRADIENT_LOG):
    """
    WHAT IT DOES
        Read the gradient check report into one row per checked weight.

    PARAMETERS
        path (str): the report to read. Default GRADIENT_LOG.

    RETURNS
        list[dict]: keys 'array', 'analytical', 'numerical', 'relative',
                    'absolute', 'ok'. Empty when no report exists yet.

    EXAMPLE
        read_gradient()[0]["ok"]
        -> True
    """
    if not os.path.exists(path):
        return []

    rows = []

    with open(path, "r") as report:
        for line in report:
            parts = [field.strip() for field in line.split("|")]

            if len(parts) != GRADIENT_FIELDS or parts[0] == "array":
                continue

            rows.append({
                "array": parts[0],
                "analytical": float(parts[2]),
                "numerical": float(parts[3]),
                "relative": float(parts[4]),
                "absolute": float(parts[5]),
                "ok": parts[6].split()[-1] == "ok",
            })

    return rows


def write_js(rows, name, global_name, folder=DATA_FOLDER):
    """
    WHAT IT DOES
        Write one list as a .js file assigning a global.

    PARAMETERS
        rows (list)      : what to write.
        name (str)       : file name without the extension.
        global_name (str): the variable the page will read.
        folder (str)     : where to write. Created if missing.

    RETURNS
        str: the path written.

    EXAMPLE
        write_js(rows, "training", "TRAINING_DATA")
        -> "src/visualizer/data/training.js"
    """
    os.makedirs(folder, exist_ok=True)
    path = f"{folder}/{name}.js"

    with open(path, "w") as js_file:
        js_file.write(f"const {global_name} = ")
        json.dump(rows, js_file, separators=(",", ":"))
        js_file.write(";\n")

    return path


def main():
    """
    WHAT IT DOES
        Read both logs and write both data files the page needs.

    RETURNS
        tuple: (run summaries, gradient rows).

    EXAMPLE
        runs, gradients = main()
        len(runs)
        -> 5
    """
    runs = read_training()
    gradients = read_gradient()

    training_path = write_js(runs, "training", "TRAINING_DATA")
    gradient_path = write_js(gradients, "gradient", "GRADIENT_DATA")

    print("build_data")
    print(f"  {len(runs)} runs -> {training_path}"
          f"  ({os.path.getsize(training_path)} bytes)")
    print(f"  {len(gradients)} weights -> {gradient_path}"
          f"  ({os.path.getsize(gradient_path)} bytes)")
    print()
    print(f"  {'run':>4} {'epochs':>7} {'pictures':>9} {'loss first':>11}"
          f" {'last':>8} {'best':>8}")

    for run in runs:
        print(f"  {run['run']:>4} {run['epochs']:>7} {run['pictures']:>9}"
              f" {run['lossFirst']:>11.4f} {run['lossLast']:>8.4f}"
              f" {run['lossBest']:>8.4f}")

    return runs, gradients


if __name__ == "__main__":
    # Run from the repository root with:
    #     python -m src.visualizer.build_data
    main()
