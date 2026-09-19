# =============================================================================
#  FILE     : src/forward.py
#  MODULE   : (top level)
#  STATUS   : IN DEVELOPMENT
#  LOCKED ON: (not locked)
# -----------------------------------------------------------------------------
#  PURPOSE
#      Run the forward chain on one image: convolution through to the score.
#
#  INTRODUCTION
#      Every step of this pipeline is a file that knows nothing about the
#      others. Each reads an array from disk, does one thing, and writes an
#      array back, which is why any of them runs on its own:
#
#          python -m src.image_process.main.pooling
#
#      This file is the engine that walks such a list. It is the only place
#      that knows which module runs which kind of step, and it performs no
#      arithmetic of its own, so a wrong number can never come from it. What
#      order the steps go in is not written here either: that is read from a
#      pipeline file.
#
#      This file drives one direction only: data flowing from an image towards
#      a prediction, and on into the loss when a scoring step is handed to it.
#      Running gradients back the other way is src/backprop.py, built the same
#      way from a backward step list. src/main.py calls one then the other
#      inside its training loop and controls nothing else.
#
#      Adding a new kind of layer takes three things and none of them is an
#      edit to an existing step:
#          1. a new module with a main() that takes and returns arrays
#          2. one line in STEP_FUNCTIONS below
#          3. entries in models/pipeline.json
#
#      Every key on a step line in that file is the name of an argument the
#      step's main() accepts. This file passes the ones a given step takes and
#      drops the rest, so a step with arguments nothing else has needs no
#      change here either.
#
#      This file does NOT train and does NOT draw. It only sequences.
#
#  CONTENTS
#      - load_pipeline() : read the step list
#      - call_step()     : hand one entry to the module that runs it
#      - run_pipeline()  : one image through every step, in order
#      - run_in_memory() : the same chain with nothing written to disk
#      - load_training() : read the training settings
#      - train()         : score sample after sample, epoch after epoch
#
#  DEPENDS ON (what this file needs)
#      - numpy
#      - models/pipeline.json
#      - src/detect/data_loader.py, decode.py
#      - src/image_process/main/conv_filter.py, activate.py, pooling.py, head.py
#
#  USED BY (who needs this file)
#      - src/main.py
#
#  RUN STANDALONE
#      Not meant to be. Run src/main.py instead.
# =============================================================================

import inspect
import json

import numpy as np

from src.detect import data_loader
from src.detect import decode
from src.detect import loss
from src.detect import draw_boxes
from src.detect import loss
from src.image_process.main import activate
from src.image_process.main import conv_filter
from src.image_process.main import head
from src.image_process.main import pooling
from models import weights as weights_module

# Which module runs each kind of step named in the pipeline file. This is the
# one place a new kind of layer has to be registered.
STEP_FUNCTIONS = {
    "conv": conv_filter.main,
    "relu": activate.main,
    "pool": pooling.main,
    "head": head.main,
    "decode": decode.main,
    "draw": draw_boxes.main,
    "loss": loss.main,
}

# Where the step list lives, and which image to run when none is given. Both
# relative to the repository root.
PIPELINE_FILE = "models/pipeline.json"
TRAINING_FILE = "models/training.json"

# Which sample to run when none is given. The label is named separately rather
# than worked out from the image path: guessing one from the other is a rule
# that only holds until a dataset is laid out differently.
SAMPLE_IMAGE = "data/images/train/0a07b5572d3e4602.jpg"
SAMPLE_LABEL = "data/labels/train/0a07b5572d3e4602.txt"

INPUT_ARRAY = "src/result/rundata/input.npy"

# Which entry of the step list to begin at, counting from 1. Leaving it at 1
# runs everything. A larger number resumes from arrays an earlier run left in
# src/result/rundata, which saves repeating steps that have not changed.
START_STEP = 1


def load_pipeline(pipeline_file=PIPELINE_FILE):
    """
    WHAT IT DOES
        Read the ordered list of steps.

    PARAMETERS
        pipeline_file (str): the .json to read. Default PIPELINE_FILE.

    RETURNS
        list[dict]: one entry per step. Every entry has a 'step' naming which
                    module runs it; the remaining keys are arguments for that
                    module's main().

    RAISES
        FileNotFoundError: the file does not exist.

    EXAMPLE
        len(load_pipeline())
        -> 14
    """
    with open(pipeline_file, "r") as json_file:
        return json.load(json_file)["steps"]


def call_step(entry, runtime=None):
    """
    WHAT IT DOES
        Run one entry of the pipeline file.

    HOW IT WORKS (step by step)
        1. Look the step name up in STEP_FUNCTIONS to find which module runs it.
        2. Ask that function which arguments it accepts.
        3. Pass the entry's keys that match, and silently drop the rest. That
           is how 'step' and 'layer' get left out of a call that has no use for
           them.

    PARAMETERS
        entry (dict)  : one element of load_pipeline().
        runtime (dict): values only known while running, such as which photo is
                        being processed. A step gets the ones it accepts, and a
                        key written in the pipeline file wins over these.

    RETURNS
        Whatever the step returned, so an array for a layer and a list of
        boxes for the decoder.

    RAISES
        KeyError: the step name is not registered in STEP_FUNCTIONS.

    EXAMPLE
        call_step({"step": "relu", "layer": 1,
                   "input_file": "a.npy", "output_file": "b.npy"})
    """
    function = STEP_FUNCTIONS[entry["step"]]
    accepted = inspect.signature(function).parameters

    arguments = {}

    if runtime is not None:
        arguments.update({name: value for name, value in runtime.items()
                          if name in accepted})

    arguments.update({name: value for name, value in entry.items()
                      if name in accepted})

    return function(**arguments)


def run_pipeline(image_path=SAMPLE_IMAGE, label_path=SAMPLE_LABEL,
                 start_step=START_STEP, pipeline_file=PIPELINE_FILE,
                 stop_after=None, loss_step=None):
    """
    WHAT IT DOES
        Send one image through the steps listed in the pipeline file.

    HOW IT WORKS (step by step)
        1. When starting at the first step, read the image and write it as the
           first array of the chain. That file is the only one no step
           produces on its own. When resuming later, skip it.
        2. Read the step list.
        3. Hand each entry from start_step onwards to the module that runs it.

    PARAMETERS
        image_path (str)   : the .jpg to run. Default SAMPLE_IMAGE. Ignored
                             when start_step is above 1.
        label_path (str)   : the matching .txt. Only steps that score against
                             ground truth ask for it, so the inference chain
                             never touches it.
        start_step (int)   : which entry to begin at, counting from 1.
        pipeline_file (str): the step list. Default PIPELINE_FILE.
        stop_after (str)   : stop once a step of this name has run. Training
                             uses it to stop at the head, since scoring reads
                             the raw grid and never needs the drawn picture.
        loss_step (dict)   : a scoring step to run once the chain has finished,
                             described the same way a pipeline entry is. Given
                             one, this file runs from convolution all the way
                             to the score and hands that back.

    RETURNS
        The value the last step returned, so a list of box dicts when the
        pipeline ends with the decoder.

    RAISES
        FileNotFoundError: an earlier step never wrote the array this one
                           expects to read.

    EXAMPLE
        len(run_pipeline())
        -> 62
        run_pipeline(start_step=7)     # reuses pool2.npy, redoes the rest
        run_pipeline(stop_after="head")   # skips decode and draw
    """
    if start_step == 1:
        pixels = data_loader.load_image(image_path)
        np.save(INPUT_ARRAY, pixels)

        print(f"input  {image_path}")
        print(f"  wrote  {INPUT_ARRAY}  {pixels.shape}")
    else:
        print(f"input  skipped, resuming at step {start_step}")

    print()

    steps = load_pipeline(pipeline_file)
    runtime = {"image_file": image_path, "label_file": label_path}
    result = None

    for entry in steps[start_step - 1:]:
        result = call_step(entry, runtime)
        print()

        if stop_after is not None and entry["step"] == stop_after:
            break

    if loss_step is not None:
        result = call_step(loss_step, runtime)
        print()

    return result




def run_in_memory(image_path, label_path, weights,
                  conv_channels=None, pool_after_layers=None):
    """
    WHAT IT DOES
        Run the same forward chain without touching disk, and score it.

    HOW IT WORKS (step by step)
        1. Read the picture, which is the one file that has to be read.
        2. Call the pure function of each step in turn, keeping what it
           produced in a dict rather than writing it out.
        3. Build the target from the label and score the grid against it.

    PARAMETERS
        image_path (str)         : the .jpg to run.
        label_path (str)         : the matching .txt.
        weights (dict)           : the whole weight set, already in memory.
        conv_channels (list)     : how many convolution layers to run, and
                                   how many filters each one has. Default
                                   None reads models.weights.CONV_CHANNELS,
                                   so this stays in step with whatever
                                   architecture created_weights() built
                                   without an edit here.
        pool_after_layers (list) : which of those layers (1-based) are
                                   followed by a pool, same default source:
                                   models.weights.POOL_AFTER_LAYERS. Not
                                   every layer pools - conv_channels can be
                                   longer than pool_after_layers.

    RETURNS
        tuple: (stages, target, parts). stages holds every array the backward
               pass will need, keyed as 'input', 'conv1', 'relu1', ... 'convN',
               'reluN', and 'pool1' through 'poolP' (P = len(pool_after_layers),
               not N), up to 'head'. parts is what loss.compute_loss returned.

    EXAMPLE
        stages, target, parts = run_in_memory(image, label, weights)
        parts["total"]
        -> 7.5118

    NOTES
        This is the same arithmetic the step files perform, called through the
        same functions. What it skips is writing arrays out and reading them
        back, which is most of the time a picture used to take. The step files
        are still there and still run on their own; this path is for
        training, where nobody is watching the intermediate arrays.

        A layer only pools when its number is in pool_after_layers - the
        first version of this function pooled after every layer, which was
        true only for the four-layer architecture it was written against.
        Reading the schedule from models.weights instead of assuming it
        keeps this function correct if the architecture grows or shrinks
        again without needing a matching edit here.
    """
    if conv_channels is None:
        conv_channels = weights_module.CONV_CHANNELS
    if pool_after_layers is None:
        pool_after_layers = weights_module.POOL_AFTER_LAYERS

    pool_after = set(pool_after_layers)

    stages = {"input": data_loader.load_image(image_path)}
    signal = stages["input"]
    pool_index = 0

    for layer in range(1, len(conv_channels) + 1):
        convolved = conv_filter.conv2d(signal, weights[f"conv{layer}_kernel"],
                                       weights[f"conv{layer}_bias"])
        activated = activate.relu(convolved)

        stages[f"conv{layer}"] = convolved
        stages[f"relu{layer}"] = activated
        signal = activated

        if layer in pool_after:
            pool_index += 1
            pooled = pooling.max_pool2d(activated)
            stages[f"pool{pool_index}"] = pooled
            signal = pooled

    stages["head"] = head.conv1x1(signal, weights["head_kernel"],
                                  weights["head_bias"])

    names = loss.load_value_names()
    boxes = loss.read_boxes(label_path)
    target, responsible = loss.build_target(boxes, stages["head"].shape[1],
                                            names)
    parts = loss.compute_loss(stages["head"], target, responsible, names)

    return stages, target, parts