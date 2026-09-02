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

from src import forward
from src.backprob import backprop
from src.backprob import update
from src.detect import data_loader
from src.detect import evaluate
from src.detect import loss

TRAINING_FILE = "models/training.json"


def load_training(training_file=TRAINING_FILE):

    with open(training_file, "r") as json_file:
        return json.load(json_file)


def run_one_sample(sample, config):

    with contextlib.redirect_stdout(io.StringIO()):
        parts = forward.run_pipeline(image_path=sample["image_path"],
                                     label_path=sample["label_path"],
                                     pipeline_file=config["forward_pipeline"],
                                     stop_after=config["forward_until"],
                                     loss_step=config["loss_step"])

        backprop.run_backward(config["backward_chain"])
        update.main(learning_rate=config["learning_rate"])

    return parts["total"]


def measure_precision(samples, config):
    hits = 0
    predicted = 0
    actual = 0

    for sample in samples:
        with contextlib.redirect_stdout(io.StringIO()):
            forward.run_pipeline(image_path=sample["image_path"],
                                 label_path=sample["label_path"],
                                 pipeline_file=config["forward_pipeline"])
            counts = evaluate.main(label_file=sample["label_path"])

        hits += counts["hits"]
        predicted += counts["predicted"]
        actual += counts["actual"]

    precision = hits / predicted if predicted else 0.0
    recall = hits / actual if actual else 0.0

    return {"hits": hits, "predicted": predicted, "actual": actual,
            "precision": precision, "recall": recall}


def train_by_sample(samples, config):
    print(f"one picture at a time, moving on at precision"
          f" {config['target_precision']}"
          f" or after {config['max_attempts_per_sample']} tries")
    print()

    mastered = 0

    for index, sample in enumerate(samples, 1):
        started = time.time()
        name = os.path.basename(sample["image_path"])
        total = 0.0
        scores = {"precision": 0.0, "predicted": 0}
        tries = 0

        while tries < config["max_attempts_per_sample"]:
            tries += 1
            total = run_one_sample(sample, config)
            scores = measure_precision([sample], config)

            if scores["precision"] >= config["target_precision"]:
                break

        elapsed = time.time() - started
        reached = scores["precision"] >= config["target_precision"]
        mastered += 1 if reached else 0

        loss.append_log_row(config["log_file"], index, total,
                            scores["precision"], elapsed)

        print(f"{index:5d}/{len(samples)}  {name[:20]:22s}"
              f" tries {tries:3d}  loss {total:8.4f}"
              f"  precision {scores['precision']:.4f}"
              f"  boxes {scores['predicted']:3d}"
              f"  {'OK' if reached else '--'}"
              f"  {elapsed:.0f}s", flush=True)

    print()
    print(f"{mastered} of {len(samples)} pictures reached the target")

    return mastered


def train(sample_count=None, training_file=TRAINING_FILE):
    config = load_training(training_file)
    samples = data_loader.list_samples(config["split"])

    if sample_count is None:
        sample_count = config["samples_per_epoch"]

    if sample_count is not None:
        samples = samples[:sample_count]

    eval_samples = samples[:config["eval_samples"]]
    shuffler = random.Random(0)

    if config.get("advance_on_precision"):
        print(f"training on {len(samples)} samples")
        print(f"  learning rate {config['learning_rate']}")
        return train_by_sample(samples, config)

    limit = config["max_epochs"]

    print(f"training on {len(samples)} samples")
    print(f"  learning rate {config['learning_rate']}")
    print(f"  stopping at precision {config['target_precision']}"
          + (f" or {limit} epochs" if limit else ", no epoch limit"))
    print()

    history = []
    epoch = 0

    while limit is None or epoch < limit:
        epoch += 1
        started = time.time()
        order = list(samples)

        if config["shuffle"]:
            shuffler.shuffle(order)

        totals = []
        every = config.get("progress_every", 0)

        for position, sample in enumerate(order, 1):
            totals.append(run_one_sample(sample, config))

            if every and position % every == 0:
                spent = time.time() - started
                left = spent / position * (len(order) - position)
                print(f"  epoch {epoch:3d}  {position:4d}/{len(order)}"
                      f"  loss {sum(totals) / len(totals):8.4f}"
                      f"  {spent / 60:.0f}m spent, {left / 60:.0f}m left",
                      flush=True)

        elapsed = time.time() - started

        average = sum(totals) / len(totals)
        scores = measure_precision(eval_samples, config)
        history.append(scores["precision"])

        loss.append_log_row(config["log_file"], epoch, average,
                            scores["precision"], elapsed)

        print(f"epoch {epoch:3d}  loss {average:9.4f}"
              f"  precision {scores['precision']:.4f}"
              f"  recall {scores['recall']:.4f}"
              f"  boxes {scores['predicted']:4d}"
              f"  {elapsed:.0f}s")

        if scores["precision"] >= config["target_precision"]:
            print()
            print(f"reached target precision {config['target_precision']}"
                  f" at epoch {epoch}")
            break

    print()
    print(f"wrote {config['log_file']}")

    return history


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
