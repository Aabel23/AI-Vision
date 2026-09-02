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
import sys
import time

from src import forward
from src.backprob import backprop
from src.backprob import update
from src.detect import data_loader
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


def train(training_file=TRAINING_FILE):
    config = load_training(training_file)
    samples = data_loader.list_samples(config["split"])
    samples = samples[:config["samples_per_epoch"]]

    print(f"training on {len(samples)} samples, {config['epochs']} epochs")
    print(f"  learning rate {config['learning_rate']} ")
    print()

    epoch_losses = []

    for epoch in range(1, config["epochs"] + 1):
        started = time.time()
        totals = [run_one_sample(sample, config) for sample in samples]
        elapsed = time.time() - started

        average = sum(totals) / len(totals)
        epoch_losses.append(average)

        loss.append_log_row(config["log_file"], epoch, average, None, elapsed)

        print(f"epoch {epoch}  loss {average:.4f}"
              f"  {elapsed:.2f}s  ({elapsed / len(samples):.2f}s per sample)")

    print()
    print(f"wrote {config['log_file']}")

    return epoch_losses


# What each mode name leads to. Adding a mode is one line here plus whatever
# module carries it.
MODES = {
    "detect": forward.run_pipeline,
    "train": train,
}

DEFAULT_MODE = "detect"


if __name__ == "__main__":
    # Run from the repository root with:
    #     python -m src.main [detect|train]
    mode = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODE

    if mode not in MODES:
        print(f"unknown mode: {mode}")
        print(f"choose one of: {', '.join(sorted(MODES))}")
    else:
        MODES[mode]()
