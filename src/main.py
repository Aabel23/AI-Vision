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
#      The forward chain is driven by src/runner.py. When the backward pass
#      exists it will be driven by a matching file beside it, and this file
#      will call one after the other inside the loop below. That is the whole
#      shape:
#
#          for each epoch
#              for each sample
#                  forward   src/runner.py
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
#      - src/runner.py, src/detect/data_loader.py, src/detect/loss.py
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

from src import runner
from src.detect import data_loader
from src.detect import loss

TRAINING_FILE = "models/training.json"


def load_training(training_file=TRAINING_FILE):
    """
    WHAT IT DOES
        Read the settings for a training run.

    PARAMETERS
        training_file (str): the .json to read. Default TRAINING_FILE.

    RETURNS
        dict: keys 'epochs', 'samples_per_epoch', 'learning_rate',
              'forward_pipeline', 'forward_until', 'split', 'loss_step' and
              'log_file'.

    RAISES
        FileNotFoundError: the file does not exist.

    EXAMPLE
        load_training()["epochs"]
        -> 2

    NOTES
        Nothing about the network is described in that file. The layers stay in
        models/pipeline.json, which training reuses rather than copies.
    """
    with open(training_file, "r") as json_file:
        return json.load(json_file)


def run_one_sample(sample, config):
    """
    WHAT IT DOES
        Push one sample forward through the network and score it.

    HOW IT WORKS (step by step)
        1. Run the forward chain as far as the step named in 'forward_until'.
        2. Hand the loss step the label belonging to this sample.
        3. Swallow everything the steps print. Fourteen steps times hundreds of
           samples would bury the one line per epoch that matters.

    PARAMETERS
        sample (dict): from data_loader.list_samples(), holding 'image_path'
                       and 'label_path'.
        config (dict): from load_training().

    RETURNS
        float: the total loss for this sample.

    EXAMPLE
        run_one_sample(samples[0], config)
        -> 66.8957

    NOTES
        The backward pass and the weight update belong here, after the score,
        once they exist.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        runner.run_pipeline(image_path=sample["image_path"],
                            label_path=sample["label_path"],
                            pipeline_file=config["forward_pipeline"],
                            stop_after=config["forward_until"])

        parts = runner.call_step(config["loss_step"],
                                 {"label_file": sample["label_path"]})

    return parts["total"]


def train(training_file=TRAINING_FILE):
    """
    WHAT IT DOES
        Run every epoch, appending one row to the log after each one.

    PARAMETERS
        training_file (str): the settings to use. Default TRAINING_FILE.

    RETURNS
        list[float]: the average loss of each epoch, in order.

    EXAMPLE
        train()
        -> [69.1914, 69.1914]

    NOTES
        The averages repeat exactly until the backward pass exists, because
        nothing changes the weights between epochs. A second epoch that differs
        from the first before then would mean something is wrong.
    """
    config = load_training(training_file)
    samples = data_loader.list_samples(config["split"])
    samples = samples[:config["samples_per_epoch"]]

    print(f"training on {len(samples)} samples, {config['epochs']} epochs")
    print(f"  learning rate {config['learning_rate']} (nothing uses it yet)")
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
    "detect": runner.run_pipeline,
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
