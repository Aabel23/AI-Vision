# =============================================================================
#  FILE     : src/backprob/backprop.py
#  MODULE   : backprob
#  STATUS   : IN DEVELOPMENT
#  LOCKED ON: (not locked)
# -----------------------------------------------------------------------------
#  PURPOSE
#      Run the backward chain: the steps models/backward.json lists, in order.
#
#  INTRODUCTION
#      The mirror of src/forward.py, built the same way and for the same
#      reason. It walks a step list, and for each entry looks the step name up
#      to find the module that runs it, then passes the arguments that module
#      accepts and drops the rest.
#
#      Gradients travel the opposite way to data:
#
#          loss -> head -> pool5 -> relu9 -> conv9 -> pool4 -> ... -> image
#
#      and every step leaves what it produced in src/result, exactly as the
#      forward steps do. After a run the gradient of all 2650661 weights sits
#      on disk, ready for whatever applies them.
#
#      This file performs no arithmetic, so a wrong number can never come from
#      it, and it changes no weight: applying gradients is the update step.
#
#  CONTENTS
#      - load_chain()  : read the step list
#      - call_step()   : hand one entry to the module that runs it
#      - run_backward(): every step, in order
#      - run_backward_in_memory(): the same chain with nothing written to disk
#
#  DEPENDS ON (what this file needs)
#      - models/backward.json
#      - the five backward step modules beside this file
#      - the arrays src/forward.py left in src/result
#
#  USED BY (who needs this file)
#      - src/main.py
#
#  RUN STANDALONE
#      From the repository root, after a forward pass has run:
#          python -m src.backprob.backprop
# =============================================================================

import inspect
import json

from src.backprob import conv_backward
from src.backprob import head_backward
from src.backprob import loss_backward
from src.backprob import pool_backward
from src.backprob import relu_backward
from models import weights as weights_module

# Which module runs each kind of backward step. Adding a new kind of layer means
# a new module, one line here, and entries in the step list.
STEP_FUNCTIONS = {
    "loss_backward": loss_backward.main,
    "head_backward": head_backward.main,
    "pool_backward": pool_backward.main,
    "relu_backward": relu_backward.main,
    "conv_backward": conv_backward.main,
}

BACKWARD_FILE = "models/backward.json"


def load_chain(backward_file=BACKWARD_FILE):
    """
    WHAT IT DOES
        Read the ordered list of backward steps.

    PARAMETERS
        backward_file (str): the .json to read. Default BACKWARD_FILE.

    RETURNS
        list[dict]: one entry per step. Every entry has a 'step' naming which
                    module runs it; the rest are arguments for that module.

    RAISES
        FileNotFoundError: the file does not exist.

    EXAMPLE
        len(load_chain())
        -> 25
    """
    with open(backward_file, "r") as json_file:
        return json.load(json_file)["steps"]


def call_step(entry):
    """
    WHAT IT DOES
        Run one entry of the backward list.

    HOW IT WORKS (step by step)
        1. Look the step name up in STEP_FUNCTIONS.
        2. Ask that function which arguments it accepts.
        3. Pass the entry's keys that match, and drop the rest. That is how
           'step' gets left out, and how 'layer' reaches the steps that take a
           layer number and not the two that do not.

    PARAMETERS
        entry (dict): one element of load_chain().

    RETURNS
        Whatever the step returned: an array, or a tuple of three for the two
        steps that hold weights.

    RAISES
        KeyError: the step name is not registered in STEP_FUNCTIONS.

    EXAMPLE
        call_step({"step": "relu_backward", "layer": 4})
    """
    function = STEP_FUNCTIONS[entry["step"]]
    accepted = inspect.signature(function).parameters

    arguments = {name: value for name, value in entry.items()
                 if name in accepted}

    return function(**arguments)


def run_backward(backward_file=BACKWARD_FILE):
    """
    WHAT IT DOES
        Run every backward step, in order.

    PARAMETERS
        backward_file (str): the step list. Default BACKWARD_FILE.

    RETURNS
        The value the last step returned, which is the gradient reaching the
        image.

    RAISES
        FileNotFoundError: a forward array this chain needs is missing, which
                           means no forward pass ran first.

    EXAMPLE
        run_backward()[2].shape
        -> (3, 128, 128)

    NOTES
        Nothing is returned that a caller needs. Every gradient is on disk by
        the time this finishes, which is where the update step reads them from.
    """
    result = None

    for entry in load_chain(backward_file):
        result = call_step(entry)
        print()

    return result


def run_backward_in_memory(stages, target, weights,
                           conv_channels=None, pool_after_layers=None):
    """
    WHAT IT DOES
        Run the same backward chain without touching disk.

    HOW IT WORKS (step by step)
        1. Differentiate the loss to get the gradient at the head's output.
        2. Push it back through the head, collecting that layer's gradients.
        3. Walk the layers from the last to the first. A layer only gets a
           pool_backward call if its forward pass had a pool after it - see
           NOTES. Every layer gets a relu_backward and a conv_backward.

    PARAMETERS
        stages (dict)            : what run_in_memory produced, holding every
                                   array the backward pass needs.
        target (np.ndarray)      : the grid the network should have produced.
        weights (dict)           : the whole weight set, already in memory.
        conv_channels (list)     : how many convolution layers to walk back
                                   through, and how many filters each had.
                                   Default None reads
                                   models.weights.CONV_CHANNELS, so this stays
                                   in step with whatever architecture
                                   create_weights() built without an edit here.
        pool_after_layers (list) : which of those layers (1-based) had a pool
                                   after them going forward. Default None
                                   reads models.weights.POOL_AFTER_LAYERS.

    RETURNS
        dict: one gradient per learnable array, keyed exactly as the archive
              keys them, so an update step can pair them up by name.

    EXAMPLE
        gradients = run_backward_in_memory(stages, target, weights)
        sorted(gradients)[:2]
        -> ['conv1_bias', 'conv1_kernel']

    NOTES
        The same functions the step files call, handed arrays instead of file
        names.

        A layer's forward step only pools when its number is in
        pool_after_layers, and the same is true going backward: layers not in
        that set skip pool_backward entirely and feed relu_backward straight
        from the gradient the layer after them produced. This function used
        to assume every layer pooled, which was only ever true for the
        four-layer architecture it was first written against. Reading the
        schedule from models.weights instead of assuming it keeps this
        function correct if the architecture grows or shrinks again without
        needing a matching edit here - the same reasoning src/forward.py's
        run_in_memory now uses.

        Working out which forward array feeds conv_backward as "the layer
        below" needs the same schedule: it is stages["input"] only for
        layer 1, the previous layer's pool output when the previous layer
        pooled, and that previous layer's relu output when it did not.
    """
    if conv_channels is None:
        conv_channels = weights_module.CONV_CHANNELS
    if pool_after_layers is None:
        pool_after_layers = weights_module.POOL_AFTER_LAYERS

    layer_count = len(conv_channels)
    pool_after = set(pool_after_layers)

    # Map each pooling layer to its pool number (1st pool, 2nd pool, ...) in
    # the order pool_after_layers lists them, since layer number and pool
    # number drift apart once not every layer pools.
    pool_index_of_layer = {layer: index + 1
                           for index, layer in enumerate(sorted(pool_after))}
    last_pool_index = len(pool_after_layers)

    names = loss_backward.load_value_names()
    gradient = loss_backward.loss_gradient(stages["head"], target, names)

    gradients = {}

    kernel_grad, bias_grad, gradient = head_backward.head_backward(
        gradient, stages[f"pool{last_pool_index}"], weights["head_kernel"])
    gradients["head_kernel"] = kernel_grad
    gradients["head_bias"] = bias_grad

    for layer in range(layer_count, 0, -1):
        if layer in pool_after:
            gradient = pool_backward.pool_backward(gradient, stages[f"relu{layer}"])

        gradient = relu_backward.relu_backward(gradient, stages[f"conv{layer}"])

        if layer == 1:
            below = stages["input"]
        elif (layer - 1) in pool_after:
            below = stages[f"pool{pool_index_of_layer[layer - 1]}"]
        else:
            below = stages[f"relu{layer - 1}"]

        kernel_grad, bias_grad, gradient = conv_backward.conv_backward(
            gradient, below, weights[f"conv{layer}_kernel"])

        gradients[f"conv{layer}_kernel"] = kernel_grad
        gradients[f"conv{layer}_bias"] = bias_grad

    return gradients


if __name__ == "__main__":
    # Run from the repository root with:
    #     python -m src.backprob.backprop
    run_backward()
