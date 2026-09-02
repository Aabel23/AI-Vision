# =============================================================================
#  FILE     : src/detect/data_loader.py
#  MODULE   : detect
#  STATUS   : 🔒 LEGACY — LOCKED
#  LOCKED ON: 2026-09-02
# -----------------------------------------------------------------------------
#  PURPOSE
#      Read one dataset sample from disk: the image and its box labels.
#
#  INTRODUCTION
#      The dataset on disk is a pile of .jpg files next to a pile of .txt
#      files. The network cannot read either one. It only accepts numbers in
#      an exact shape. This file is the translator between the two:
#
#          data/images/train/xxx.jpg  ->  float32 array (3, 128, 128)
#          data/labels/train/xxx.txt  ->  list of box dicts
#
#      Two details drive every choice made here:
#
#      1. SHAPE. models/weights.py builds kernels shaped
#         (out_channels, in_channels, height, width), so the colour channel
#         comes FIRST. A .jpg read by PIL gives (height, width, channels)
#         instead, so the axes must be reordered.
#
#      2. SCALE. Pixels arrive as whole numbers 0-255. He initialization in
#         models/weights.py assumes inputs near unit size AND centred on zero,
#         so each channel has the dataset mean subtracted and is divided by
#         the dataset spread. See the comment on DATASET_MEAN for what went
#         wrong without that, and docs/normalization_report.md for the numbers.
#
#      This file does NOT run the network, does NOT draw, does NOT train and
#      does NOT loop over the dataset. It reads exactly one sample.
#
#      The whole dataset is NEVER held in memory at once. 13754 images at
#      192 KB each would need 2.5 GB, more than this machine has free, so
#      iter_dataset() is a generator: it loads one image, hands it over, and
#      lets it be thrown away before loading the next.
#
#  CONTENTS
#      - load_image()   : one .jpg -> float32 array (3, 128, 128) in 0.0-1.0
#      - read_label()   : one .txt -> list of dicts, one per box
#      - list_samples() : scan a split -> list of image/label path pairs
#      - iter_dataset() : generator handing back one loaded sample at a time
#
#  DEPENDS ON (what this file needs)
#      - numpy, PIL
#      - models/weights.npz, for the size images are resized to
#
#  USED BY (who needs this file)
#      - src/forward.py, src/main.py
#
#  RUN STANDALONE
#      From the repository root:
#          python -m src.detect.data_loader
# =============================================================================

import os

import numpy as np
from PIL import Image

# Where the architecture is described, relative to the repository root. The
# size an image must be resized to is read from the archive rather than
# imported, so this file, like every other step, depends on no other .py here.
# That number cannot be worked out from any kernel: a convolution runs on an
# image of any size.
WEIGHTS_FILE = "models/weights.npz"
INPUT_SIZE_KEY = "arch_INPUT_SIZE"

# A .jpg pixel is a whole number 0-255. Dividing by this maximum rescales it
# to 0.0-1.0.
PIXEL_MAX = 255.0

# 0.0-1.0 is not good enough on its own: He initialization in models/weights.py
# assumes inputs centred on 0, and a measured run showed what happens when they
# are not. With pixels never negative, the sign of a filter's output is decided
# by the sum of its weights, so 5 of the 16 conv1 filters emitted a negative
# value at over 99% of positions and ReLU erased them completely.
#
# Subtracting the mean of the dataset and dividing by its spread centres every
# channel on 0 and gives it unit spread. The six numbers below were measured
# over 3000 train images; two disjoint halves of 1500 agreed to 0.0128 on the
# means and 0.0013 on the spreads. They are per channel because the photos lean
# red: the R mean sits 0.055 above the B mean, four times the sampling noise.
# See docs/normalization_report.md for the full measurement.
DATASET_MEAN = np.array([0.4400, 0.4115, 0.3852], dtype=np.float32)
DATASET_STD = np.array([0.2859, 0.2787, 0.2847], dtype=np.float32)

# One label line holds exactly these 5 numbers, in this order.
VALUES_PER_LABEL_LINE = 5

# Dataset layout, relative to the repository root.
IMAGES_FOLDER = "data/images"
LABELS_FOLDER = "data/labels"
IMAGE_EXTENSION = ".jpg"
LABEL_EXTENSION = ".txt"

# Fixed seed so a shuffled run can be repeated exactly.
DEFAULT_SEED = 0


def load_input_size(weights_file=WEIGHTS_FILE):
    """
    WHAT IT DOES
        Read the side length every image is resized to.

    PARAMETERS
        weights_file (str): the .npz to read. Default WEIGHTS_FILE.

    RETURNS
        int: 128 for the network as it currently stands.

    RAISES
        FileNotFoundError: the archive does not exist.

    EXAMPLE
        load_input_size()
        -> 128
    """
    with np.load(weights_file) as archive:
        return int(archive[INPUT_SIZE_KEY])


def load_image(image_path: str, input_size=None,
               weights_file=WEIGHTS_FILE) -> np.ndarray:
    """
    WHAT IT DOES
        Read one .jpg and turn it into the array the network expects.

    HOW IT WORKS (step by step)
        1. Open the file and force RGB, so a greyscale .jpg still gives 3
           channels instead of 1.
        2. Resize to INPUT_SIZE x INPUT_SIZE.
        3. Convert to a float32 array of shape (height, width, channels).
        4. Divide by PIXEL_MAX to move the values into 0.0-1.0, then subtract
           DATASET_MEAN and divide by DATASET_STD, one value per channel.
        5. Move the channel axis to the front, giving (channels, height, width).

    PARAMETERS
        image_path (str) : path to the .jpg file.
                           Example: "data/images/train/00001bcc92282a38.jpg"
        input_size (int) : side length to resize to. Read from the archive
                           when left out.
        weights_file (str): the .npz holding that number.

    RETURNS
        np.ndarray: float32, shape (3, input_size, input_size),
                    centred on 0 with a spread near 1. A black pixel lands
                    near -1.5 and a white one near +2.0, so the range is
                    wider than -1 to +1.

    EXAMPLE
        load_image("data/images/train/00001bcc92282a38.jpg").shape
        -> (3, 128, 128)

    NOTES
        The resize ignores the original aspect ratio, so a wide photo gets
        squashed horizontally. Real YOLO pads the image to a square first
        (letterboxing) to avoid this. Kept simple on purpose for now.
    """
    if input_size is None:
        input_size = load_input_size(weights_file)

    image = Image.open(image_path).convert("RGB")
    image = image.resize((input_size, input_size))

    pixels = np.asarray(image, dtype=np.float32)
    # pixels is (height, width, channels) here, so the 3-element mean and
    # spread line up with the last axis on their own, one value per channel.
    pixels = (pixels / PIXEL_MAX - DATASET_MEAN) / DATASET_STD

    # (height, width, channels) -> (channels, height, width)
    return np.transpose(pixels, (2, 0, 1))


def read_label(label_path: str) -> list[dict]:
    """
    WHAT IT DOES
        Read one YOLO-format .txt label file and return one dict per box.

    HOW IT WORKS (step by step)
        1. Read the whole file and split it into lines.
        2. Skip blank lines: an image with no person has an empty label file.
        3. Split each line on spaces; it must hold exactly 5 numbers.
        4. Cast the class to int and the 4 coordinates to float.

    PARAMETERS
        label_path (str): path to the .txt file.
                          Example: "data/labels/train/00001bcc92282a38.txt"

    RETURNS
        list[dict]: each dict has keys 'class_id', 'cx', 'cy', 'w', 'h'.
                    An image with no person returns an empty list.

    RAISES
        ValueError: a line does not hold 5 numbers -> corrupt label file.

    EXAMPLE
        read_label("data/labels/train/00001bcc92282a38.txt")
        -> [{'class_id': 0, 'cx': 0.2689, 'cy': 0.5412, 'w': 0.5263, 'h': 0.9146}]

    NOTES
        The 4 coordinates are fractions of the image, not pixels. 'cx' and 'cy'
        are the box centre, not its top-left corner. Multiply by the image
        width and height to get pixels.
    """
    with open(label_path, "r") as label_file:
        lines = label_file.read().splitlines()

    boxes = []

    for line in lines:
        parts = line.split()

        if len(parts) == 0:
            continue

        if len(parts) != VALUES_PER_LABEL_LINE:
            raise ValueError(f"{label_path}: expected 5 numbers, got {len(parts)}")

        boxes.append({
            "class_id": int(parts[0]),
            "cx": float(parts[1]),
            "cy": float(parts[2]),
            "w": float(parts[3]),
            "h": float(parts[4]),
        })

    return boxes



def list_samples(split: str) -> list[dict]:
    """
    WHAT IT DOES
        Scan one split of the dataset and pair every image with its label.

    HOW IT WORKS (step by step)
        1. Build the two folder paths from the split name.
        2. Collect every .jpg file name in the image folder.
        3. Sort the names, so two runs always see the same order.
        4. For each name, swap the extension to find its label file, and
           complain loudly if that label is missing.

    PARAMETERS
        split (str): "train" or "val". It is the sub-folder name inside both
                     IMAGES_FOLDER and LABELS_FOLDER.

    RETURNS
        list[dict]: each dict has keys 'image_path' and 'label_path'. Nothing
                    is read from disk yet; these are only paths.

    RAISES
        FileNotFoundError: the split folder is missing, or an image has no
                           matching label file.

    EXAMPLE
        len(list_samples("val"))
        -> 4000

    NOTES
        Sorting matters. os.scandir returns names in whatever order the file
        system feels like, which would make a run impossible to reproduce.
    """
    images_folder = os.path.join(IMAGES_FOLDER, split)
    labels_folder = os.path.join(LABELS_FOLDER, split)

    image_names = []

    with os.scandir(images_folder) as entries:
        for entry in entries:
            if entry.name.endswith(IMAGE_EXTENSION):
                image_names.append(entry.name)

    image_names.sort()

    samples = []

    for image_name in image_names:
        stem = image_name[:-len(IMAGE_EXTENSION)]
        label_path = os.path.join(labels_folder, stem + LABEL_EXTENSION)

        if not os.path.exists(label_path):
            raise FileNotFoundError(f"{image_name} has no label at {label_path}")

        samples.append({
            "image_path": os.path.join(images_folder, image_name),
            "label_path": label_path,
        })

    return samples


def iter_dataset(split: str, limit: int = None, shuffle: bool = False,
                 seed: int = DEFAULT_SEED):
    """
    WHAT IT DOES
        Hand back the samples of one split, one at a time, already loaded.

    HOW IT WORKS (step by step)
        1. Get every image/label path pair of the split.
        2. Shuffle that list of paths if asked. Only paths move around here;
           no image has been read yet, so shuffling costs almost nothing.
        3. Cut the list down to limit entries if asked.
        4. Load one sample and hand it over. Execution pauses there until the
           caller asks for the next one, so only one image sits in memory.

    PARAMETERS
        split (str)    : "train" or "val".
        limit (int)    : stop after this many samples. None means the whole
                         split. Use a small number while testing: a full pass
                         over 13754 images takes hours.
        shuffle (bool) : True reorders the samples. Training needs this,
                         otherwise the network sees the images in file-name
                         order and learns that order along with the pictures.
        seed (int)     : which shuffle to use. The same seed reshuffles the
                         same way every run. Default DEFAULT_SEED.

    RETURNS
        generator: hands back one dict per sample, with keys 'pixels'
                   (float32 array (3, 128, 128)), 'boxes' (list of box dicts)
                   and 'image_path' (str, useful when reporting a bad file).

    EXAMPLE
        for sample in iter_dataset("val", limit=2):
            print(sample["pixels"].shape, len(sample["boxes"]))
        -> (3, 128, 128) 1
        -> (3, 128, 128) 3

    NOTES
        A generator is not a list: nothing happens until it is looped over,
        and the samples cannot be indexed or counted in advance. Use
        list_samples() when the count is what is wanted.
    """
    samples = list_samples(split)

    if shuffle:
        shuffler = np.random.default_rng(seed)
        shuffler.shuffle(samples)

    if limit is not None:
        samples = samples[:limit]

    for sample in samples:
        yield {
            "pixels": load_image(sample["image_path"]),
            "boxes": read_label(sample["label_path"]),
            "image_path": sample["image_path"],
        }


if __name__ == "__main__":
    # Run from the repository root with:
    #     python -m src.detect.data_loader
    SAMPLES_TO_SHOW = 3

    for split_name in ["train", "val"]:
        print(f"{split_name:<6}: {len(list_samples(split_name))} samples")

    print()
    print(f"First {SAMPLES_TO_SHOW} samples of val, shuffled:")

    for sample in iter_dataset("val", limit=SAMPLES_TO_SHOW, shuffle=True):
        name = os.path.basename(sample["image_path"])
        pixels_shape = sample["pixels"].shape
        box_count = len(sample["boxes"])
        print(f"  {name}  pixels={pixels_shape}  boxes={box_count}")
