# =============================================================================
#  FILE     : src/main.py
#  MODULE   : (top level)
#  STATUS   : IN DEVELOPMENT
#  LOCKED ON: (not locked)
# -----------------------------------------------------------------------------
#  PURPOSE
#      The way in, and the only place that controls the training loop.
#
#  INTRODUCTION
#      Two modes lead out of here.
#
#          detect   run the forward chain once on one image and draw the
#                   result
#          train    loop over samples and epochs: forward, score, and later
#                   backward and update
#
#      The forward chain is driven by src/forward.py. When the backward pass
#      exists it will be driven by a matching file beside it, and this file
#      will call one after the other inside the loop below. That is the whole
#      shape:
#
#          for each epoch
#              for each sample
#                  forward   src/forward.py
#                  score     the loss step
#                  backward  (not written yet)
#                  update    (not written yet)
#              average the scores, stop the clock, append one row to the log
#
#      An EPOCH is one pass over the samples, not one layer and not one image.
#      That is why the log carries one row per epoch: a single sample cannot
#      know the average over a pass nor how long the pass took.
#
#      No arithmetic happens in this file. It reads settings, calls modules and
#      counts, so a wrong number can never have come from here.
#
#  CONTENTS
#      - load_training() : read the training settings
#      - run_one_sample(): forward one image, then score it
#      - train()         : the epoch loop and the log row it writes
#      - MODES           : mode name -> the function that runs it
#
#  DEPENDS ON (what this file needs)
#      - models/training.json
#      - src/forward.py, src/detect/data_loader.py, src/detect/loss.py
#
#  USED BY (who needs this file)
#      - nothing; this is the entry point
#
#  RUN STANDALONE
#      From the repository root:
#          python -m src.main            same as: python -m src.main detect
#          python -m src.main train
# =============================================================================

import contextlib
import io
import json
import os
import random
import sys
import time

from PIL import Image

import models.weights as weight_store
from src import forward
from src.backprob import backprop
from src.backprob import update
from src.detect import data_loader
from src.detect import decode
from src.detect import draw_boxes
from src.detect import evaluate
from src.detect import loss

TRAINING_FILE = "models/training.json"


def load_training(training_file=TRAINING_FILE):

    with open(training_file, "r") as json_file:
        return json.load(json_file)


def run_one_sample(sample, config, weights, value_names, divide_by):
    stages, target, parts = forward.run_in_memory(
        sample["image_path"], sample["label_path"], weights)

    gradients = backprop.run_backward_in_memory(stages, target, weights)

    moved = update.apply_gradients(weights, gradients,
                                   config["learning_rate"], divide_by)
    weights.update(moved)

    predicted = decode.decode_grid(stages["head"], value_names,
                                   config["eval_threshold"])
    truth = evaluate.read_boxes(sample["label_path"])
    counts = evaluate.evaluate(predicted, truth)

    return parts["total"], counts


def save_preview(sample, config, weights, value_names):
    stages, _, _ = forward.run_in_memory(sample["image_path"],
                                         sample["label_path"], weights)
    boxes = decode.decode_grid(stages["head"], value_names,
                               config["eval_threshold"])

    picture = Image.open(sample["image_path"]).convert("RGB")
    draw_boxes.draw_boxes(picture, boxes).save(config["preview_file"])

    return len(boxes)


def train(sample_count=None, training_file=TRAINING_FILE):
    config = load_training(training_file)
    samples = data_loader.list_samples(config["split"])

    if sample_count is None:
        sample_count = config["samples_per_epoch"]

    if sample_count is not None:
        samples = samples[:sample_count]

    weights = weight_store.load_weights()
    value_names = loss.load_value_names()
    divide_by = float(weight_store.GRID_SIZE) ** 2
    shuffler = random.Random(0)
    limit = config["max_epochs"]

    print(f"training on {len(samples)} samples")
    print(f"  learning rate {config['learning_rate']}")
    print(f"  stopping at precision {config['target_precision']}"
          + (f" or {limit} epochs" if limit else ", no epoch limit"))
    print(f"  logging every picture to {config['log_file']}")
    print()

    epoch = 0

    while limit is None or epoch < limit:
        epoch += 1
        started = time.time()
        order = list(samples)

        if config["shuffle"]:
            shuffler.shuffle(order)

        totals = []
        hits = predicted_count = actual_count = 0

        for position, sample in enumerate(order, 1):
            picture_started = time.time()
            total, counts = run_one_sample(sample, config, weights,
                                           value_names, divide_by)
            picture_time = time.time() - picture_started

            totals.append(total)
            hits += counts["hits"]
            predicted_count += counts["predicted"]
            actual_count += counts["actual"]

            loss.append_log_row(config["log_file"], epoch,
                                os.path.basename(sample["image_path"]),
                                total, counts["precision"], picture_time)

            every = config.get("progress_every", 0)
            if every and position % every == 0:
                spent = time.time() - started
                left = spent / position * (len(order) - position)
                print(f"  epoch {epoch:3d}  {position:4d}/{len(order)}"
                      f"  loss {sum(totals) / len(totals):8.4f}"
                      f"  {spent:.0f}s spent, {left:.0f}s left", flush=True)

        elapsed = time.time() - started
        weight_store.save_weights(weights)
        # Always the same picture, so the drawing can be watched changing
        # from one epoch to the next rather than jumping between subjects.
        drawn = save_preview(samples[0], config, weights, value_names)

        average = sum(totals) / len(totals)
        precision = hits / predicted_count if predicted_count else 0.0
        recall = hits / actual_count if actual_count else 0.0

        print(f"epoch {epoch:3d}  loss {average:9.4f}"
              f"  precision {precision:.4f}  recall {recall:.4f}"
              f"  boxes {predicted_count:5d}"
              f"  {elapsed:.0f}s  ({elapsed / len(order) * 1000:.0f} ms/picture)"
              f"  -> {config['preview_file']} ({drawn} boxes)")

        if precision >= config["target_precision"]:
            print()
            print(f"reached target precision {config['target_precision']}"
                  f" at epoch {epoch}")
            break

    print()
    print(f"wrote {config['log_file']} and models/weights.npz")

    return weights



USAGE = """usage:
  python -m src.main                 detect on one image, ending in boxes.jpg
  python -m src.main --train         train on the whole split, until the target
  python -m src.main --train 20      train on the first 20 images
"""


if __name__ == "__main__":
    # Run from the repository root.
    arguments = sys.argv[1:]

    if not arguments:
        forward.run_pipeline()

    elif arguments[0] in ("--train", "train"):
        count = int(arguments[1]) if len(arguments) > 1 else None
        train(sample_count=count)

    elif arguments[0] in ("--detect", "detect"):
        forward.run_pipeline()

    else:
        print(USAGE)
