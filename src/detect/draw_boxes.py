# =============================================================================
#  FILE     : src/detect/draw_boxes.py
#  MODULE   : detect
#  STATUS   : 🔒 LEGACY — LOCKED
#  LOCKED ON: 2026-09-02
# -----------------------------------------------------------------------------
#  PURPOSE
#      Draw a list of boxes onto a photo so a human can see where they landed.
#
#  INTRODUCTION
#      This file is one isolated step of the pipeline. It imports nothing from
#      this project. It is the first step needing two inputs:
#
#          the original .jpg        the picture to draw on
#          src/progress/boxes.txt   what to draw
#                        |
#                        v
#          src/progress/boxes.jpg   the two put together
#
#      It does not care where the boxes came from. The file it reads has the
#      same five columns as data/labels/train/*.txt, so the same step draws a
#      ground truth label and a prediction the network produced. That is the
#      whole reason decode.py writes that format.
#
#      A box is stored as fractions of the image rather than pixels, so it
#      draws correctly on the 1024 x 683 original and on any other size.
#
#      This file does NOT run the network, does NOT decode and does NOT chain
#      itself to anything.
#
#  CONTENTS
#      - read_boxes()      : label-format .txt -> list of box dicts
#      - boxes_to_pixels() : fractions -> pixel corners
#      - draw_boxes()      : paint those corners onto a copy of an image
#      - main()            : read both inputs, draw, write
#
#  DEPENDS ON (what this file needs)
#      - PIL
#      - a .jpg and a label-format .txt
#
#  USED BY (who needs this file)
#      - whatever runs the pipeline in order
#
#  RUN STANDALONE
#      From the repository root:
#          python -m src.detect.draw_boxes data/images/train/xxx.jpg
# =============================================================================

import sys

from PIL import Image, ImageDraw

# Where intermediate files are kept, relative to the repository root. This is
# the only folder this step knows about. It never reaches into data/: the photo
# to draw on is handed in by whoever is running the pipeline, because only they
# know which image is being processed.
PROGRESS_FOLDER = "src/progress"

BOX_COLOUR = "red"
BOX_WIDTH = 3               # 3 px reads clearly on a photo about 1000 px wide

# A label line holds exactly these 5 numbers, in this order.
VALUES_PER_LINE = 5


def read_boxes(text_path):
    """
    WHAT IT DOES
        Read a label-format .txt and return one dict per box.

    HOW IT WORKS (step by step)
        1. Read the whole file and split it into lines.
        2. Skip blank lines: a picture with nothing in it has an empty file.
        3. Split each line on spaces; it must hold exactly 5 numbers.
        4. Cast the class to int and the 4 coordinates to float.

    PARAMETERS
        text_path (str): the .txt to read, either a dataset label or something
                         decode.py wrote.

    RETURNS
        list[dict]: each dict has keys 'class_id', 'cx', 'cy', 'w', 'h'.

    RAISES
        ValueError: a line does not hold 5 numbers.

    EXAMPLE
        read_boxes("src/progress/boxes.txt")[0]
        -> {'class_id': 0, 'cx': 0.2558, 'cy': 0.6028, 'w': 0.2506, 'h': 0.5645}

    NOTES
        This parser is deliberately a copy of the one in data_loader.py rather
        than an import of it. Steps do not reach into each other, and eight
        lines repeated is cheaper than a thread between two files.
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

        boxes.append({
            "class_id": int(parts[0]),
            "cx": float(parts[1]),
            "cy": float(parts[2]),
            "w": float(parts[3]),
            "h": float(parts[4]),
        })

    return boxes


def boxes_to_pixels(boxes, width, height):
    """
    WHAT IT DOES
        Turn boxes stored as fractions into pixel corners.

    HOW IT WORKS (step by step)
        1. Multiply the centre and the size by the width and the height.
        2. Step half the width left and half the height up to reach the top
           left corner, and the same amounts the other way for the bottom
           right one.

    PARAMETERS
        boxes (list[dict]): from read_boxes(). Keys 'cx', 'cy', 'w', 'h', each
                            a fraction of the image between 0 and 1.
        width (int)       : width in pixels of the image being drawn on.
        height (int)      : height in pixels of that image.

    RETURNS
        list[tuple]: one (left, top, right, bottom) tuple per box, in pixels.

    EXAMPLE
        boxes_to_pixels([{'cx': 0.5, 'cy': 0.5, 'w': 0.5, 'h': 0.5}], 100, 100)
        -> [(25.0, 25.0, 75.0, 75.0)]

    NOTES
        A box gives the CENTRE and the SIZE. Drawing needs two CORNERS.
        Forgetting that conversion is the classic way to end up with boxes
        offset by half their own width.
    """
    corners = []

    for box in boxes:
        centre_x = box["cx"] * width
        centre_y = box["cy"] * height
        half_width = box["w"] * width / 2
        half_height = box["h"] * height / 2

        corners.append((centre_x - half_width, centre_y - half_height,
                        centre_x + half_width, centre_y + half_height))

    return corners


def draw_boxes(image, boxes, line_width=BOX_WIDTH, colour=BOX_COLOUR):
    """
    WHAT IT DOES
        Paint one rectangle per box onto a copy of an image.

    PARAMETERS
        image (Image.Image): the picture to draw on. It is not modified.
        boxes (list[dict]) : from read_boxes().
        line_width (int)   : thickness of the outline in pixels.
        colour (str)       : outline colour. Default BOX_COLOUR.

    RETURNS
        Image.Image: a new image with the rectangles drawn on it.

    EXAMPLE
        drawn = draw_boxes(Image.open("photo.jpg"), boxes)
        drawn.save("photo_with_boxes.jpg")
    """
    drawn = image.copy()
    painter = ImageDraw.Draw(drawn)

    for corners in boxes_to_pixels(boxes, drawn.width, drawn.height):
        painter.rectangle(corners, outline=colour, width=line_width)

    return drawn


def main(image_file, boxes_file=None, output_file=None,
         line_width=BOX_WIDTH):
    """
    WHAT IT DOES
        Run this step: read a photo and a box file, draw one on the other,
        write the result.

    PARAMETERS
        image_file (str) : the .jpg to draw on. Required, and deliberately
                           without a default: this step has no business
                           deciding which photo is being worked on.
        boxes_file (str) : the .txt to read. Defaults to boxes.txt in the
                           progress folder.
        output_file (str): the .jpg to write. Defaults to boxes.jpg there.
        line_width (int) : outline thickness in pixels.

    RETURNS
        Image.Image: the image that was written, so a caller can use it
                     without reading the file back.

    EXAMPLE
        main("photo.jpg").size
        -> (1024, 683)
        main("photo.jpg", boxes_file="labels.txt", output_file="check.jpg")

    NOTES
        This is the one step whose output is meant for a person rather than
        for the next step. Nothing reads boxes.jpg back.
    """
    if boxes_file is None:
        boxes_file = f"{PROGRESS_FOLDER}/boxes.txt"

    if output_file is None:
        output_file = f"{PROGRESS_FOLDER}/boxes.jpg"

    image = Image.open(image_file).convert("RGB")
    boxes = read_boxes(boxes_file)
    drawn = draw_boxes(image, boxes, line_width)

    drawn.save(output_file)

    print("draw")
    print(f"  read   {image_file}  {image.size}")
    print(f"  read   {boxes_file}  {len(boxes)} boxes")
    print(f"  wrote  {output_file}")

    return drawn


if __name__ == "__main__":
    # Run from the repository root with:
    #     python -m src.detect.draw_boxes <image.jpg>
    if len(sys.argv) < 2:
        print("usage: python -m src.detect.draw_boxes <image.jpg>")
        print("       the photo to draw on has no default on purpose")
    else:
        main(sys.argv[1])
