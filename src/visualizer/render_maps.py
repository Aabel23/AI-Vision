# =============================================================================
#  FILE     : src/visualizer/render_maps.py
#  MODULE   : visualizer
#  STATUS   : IN DEVELOPMENT
#  LOCKED ON: (not locked)
# -----------------------------------------------------------------------------
#  PURPOSE
#      Turn the numeric arrays a layer produces into pictures a person can look
#      at.
#
#  INTRODUCTION
#      A feature map is a plain 2-D grid of numbers, one per position, and its
#      values run wherever the arithmetic put them - often -3 to +5, never 0 to
#      255. Saving one directly would clip almost all of it to black. Every
#      plane is therefore stretched to fill 0..255 on its own before it becomes
#      a pixel.
#
#      Stretching each plane SEPARATELY is deliberate. It shows the shape each
#      filter responded to, which is the question being asked, at the price of
#      hiding how strong one filter was against another. A plane that is flat
#      because its filter never fired would otherwise be pure black and say
#      nothing at all; here it comes out as noise, and the caption reports its
#      real range so the difference is still readable.
#
#      This file does NOT run the network and does NOT read weights. It is given
#      arrays and gives back images.
#
#  CONTENTS
#      - stretch()      : one 2-D array -> 0..255 bytes
#      - plane_image()  : one 2-D array -> a square PIL image
#      - grid_image()   : many 2-D arrays -> one tiled sheet
#      - kernel_image() : a 3-channel kernel -> its own colours, magnified
#
#  DEPENDS ON (what this file needs)
#      - numpy, PIL
#
#  USED BY (who needs this file)
#      - src/visualizer/feature_maps.py
#
#  RUN STANDALONE
#      From the repository root:
#          python -m src.visualizer.render_maps
# =============================================================================

import numpy as np
from PIL import Image

# Side of one tile in the sheet, in pixels. Small maps are magnified to it and
# large ones reduced, so every layer's sheet reads at the same size however
# many positions the layer actually has.
CELL = 96

# Blank pixels between tiles, so neighbouring maps never appear to touch.
GAP = 4

# Background behind the tiles. Mid grey rather than black or white, because a
# stretched map uses both ends of the range and would otherwise blend into one.
BACKING = 128

# A plane flatter than this is treated as having no range to stretch, which
# would otherwise divide by nearly zero and amplify pure rounding noise.
FLAT = 1e-9


def stretch(plane):
    """
    WHAT IT DOES
        Rescale one 2-D array so its lowest value is black and its highest is
        white.

    PARAMETERS
        plane (np.ndarray): 2-D, any range.

    RETURNS
        np.ndarray: uint8, same shape, spanning 0..255. A flat plane comes back
                    mid grey rather than as a division by zero.

    EXAMPLE
        stretch(np.array([[0.0, 1.0]]))
        -> array([[  0, 255]], dtype=uint8)
    """
    low = float(plane.min())
    high = float(plane.max())

    if high - low < FLAT:
        return np.full(plane.shape, BACKING, dtype=np.uint8)

    return (((plane - low) / (high - low)) * 255.0).astype(np.uint8)


def plane_image(plane, cell=CELL):
    """
    WHAT IT DOES
        Turn one feature map into a square greyscale image.

    PARAMETERS
        plane (np.ndarray): 2-D feature map.
        cell (int)        : side of the returned image in pixels.

    RETURNS
        PIL.Image: greyscale, cell x cell.

    EXAMPLE
        plane_image(np.zeros((8, 8))).size
        -> (96, 96)

    NOTES
        Resized with NEAREST, never a smooth filter. An 8 x 8 map magnified
        twelvefold must still show eight honest squares; smoothing would invent
        detail the network never computed.
    """
    picture = Image.fromarray(stretch(plane), mode="L")
    return picture.resize((cell, cell), Image.NEAREST)


def grid_image(planes, columns=8, cell=CELL, gap=GAP):
    """
    WHAT IT DOES
        Tile many feature maps into one sheet.

    PARAMETERS
        planes (list)  : 2-D arrays, one per channel.
        columns (int)  : tiles per row.
        cell (int)     : side of one tile.
        gap (int)      : blank pixels between tiles.

    RETURNS
        PIL.Image: RGB sheet holding every plane.

    EXAMPLE
        grid_image([np.zeros((8, 8))] * 4, columns=2).size
        -> (196, 196)
    """
    rows = -(-len(planes) // columns)
    width = columns * cell + (columns + 1) * gap
    height = rows * cell + (rows + 1) * gap

    sheet = Image.new("RGB", (width, height), (BACKING, BACKING, BACKING))

    for position, plane in enumerate(planes):
        x = gap + (position % columns) * (cell + gap)
        y = gap + (position // columns) * (cell + gap)
        sheet.paste(plane_image(plane, cell), (x, y))

    return sheet


def kernel_image(kernel, columns=8, cell=48, gap=GAP):
    """
    WHAT IT DOES
        Draw the first convolution layer's filters as the colours they are.

    HOW IT WORKS (step by step)
        1. Take each filter's (3, height, width) block of weights.
        2. Move the colour axis last, so the three input channels become RGB.
        3. Stretch the whole filter as one, not per colour: stretching each
           colour on its own would erase the very colour preference being
           looked for.

    PARAMETERS
        kernel (np.ndarray): shape (filters, 3, height, width). Only a
                             three-channel kernel can be drawn this way, which
                             in this network means conv1 alone.
        columns (int)      : tiles per row.
        cell (int)         : side of one tile.
        gap (int)          : blank pixels between tiles.

    RETURNS
        PIL.Image: RGB sheet, one tile per filter.

    RAISES
        ValueError: the kernel does not have exactly 3 input channels.

    EXAMPLE
        kernel_image(np.zeros((32, 3, 3, 3))).size
        -> (420, 212)

    NOTES
        This is the picture that shows what a layer LOOKS FOR, as opposed to a
        feature map, which shows what it FOUND in one photograph.
    """
    if kernel.shape[1] != 3:
        raise ValueError(f"kernel has {kernel.shape[1]} input channels, needs 3")

    rows = -(-kernel.shape[0] // columns)
    width = columns * cell + (columns + 1) * gap
    height = rows * cell + (rows + 1) * gap

    sheet = Image.new("RGB", (width, height), (BACKING, BACKING, BACKING))

    for position in range(kernel.shape[0]):
        block = np.transpose(kernel[position], (1, 2, 0))
        tile = Image.fromarray(stretch(block), mode="RGB")

        x = gap + (position % columns) * (cell + gap)
        y = gap + (position // columns) * (cell + gap)
        sheet.paste(tile.resize((cell, cell), Image.NEAREST), (x, y))

    return sheet


if __name__ == "__main__":
    # Run from the repository root with:
    #     python -m src.visualizer.render_maps
    # Draws a ramp, a flat plane and a random kernel, to prove each path works.
    ramp = np.linspace(-3.0, 5.0, 64).reshape(8, 8)

    print("render_maps self test")
    print(f"  stretch(ramp)      min {stretch(ramp).min()}, max {stretch(ramp).max()}")
    print(f"  stretch(flat)      unique {np.unique(stretch(np.zeros((4, 4))))}")
    print(f"  plane_image(ramp)  {plane_image(ramp).size}")
    print(f"  grid_image(x4)     {grid_image([ramp] * 4, columns=2).size}")

    generator = np.random.default_rng(0)
    print(f"  kernel_image(x32)  "
          f"{kernel_image(generator.standard_normal((32, 3, 3, 3))).size}")
