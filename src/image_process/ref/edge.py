from PIL import Image


# ============================================================
# 1. ĐỌC ẢNH
# ============================================================

def load_image(path):
    image = Image.open(path).convert("RGB")
    width, height = image.size
    pixels = image.load()

    return image, width, height, pixels


# ============================================================
# 2. RGB -> GRAYSCALE
# ============================================================

def to_grayscale(width, height, pixels):
    gray = []

    for y in range(height):
        row = []

        for x in range(width):
            r, g, b = pixels[x, y]

            value = (
                299 * r +
                587 * g +
                114 * b
            ) // 1000

            row.append(value)

        gray.append(row)

    return gray


# ============================================================
# 3. SOBEL X
# ============================================================

def sobel_x(gray, width, height):
    gx = []

    for y in range(height):
        row = []

        for x in range(width):

            if x == 0 or x == width - 1:
                row.append(0)
                continue

            if y == 0 or y == height - 1:
                row.append(0)
                continue

            value = (
                -gray[y-1][x-1] + gray[y-1][x+1]
                -2 * gray[y][x-1] + 2 * gray[y][x+1]
                -gray[y+1][x-1] + gray[y+1][x+1]
            )

            row.append(value)

        gx.append(row)

    return gx


# ============================================================
# 4. SOBEL Y
# ============================================================

def sobel_y(gray, width, height):
    gy = []

    for y in range(height):
        row = []

        for x in range(width):

            if x == 0 or x == width - 1:
                row.append(0)
                continue

            if y == 0 or y == height - 1:
                row.append(0)
                continue

            value = (
                -gray[y-1][x-1]
                -2 * gray[y-1][x]
                -gray[y-1][x+1]

                +gray[y+1][x-1]
                +2 * gray[y+1][x]
                +gray[y+1][x+1]
            )

            row.append(value)

        gy.append(row)

    return gy


# ============================================================
# 5. TÍNH ĐỘ MẠNH EDGE
# ============================================================

def gradient_magnitude(gx, gy, width, height):
    edge = []

    for y in range(height):
        row = []

        for x in range(width):

            value = abs(gx[y][x]) + abs(gy[y][x])

            if value > 255:
                value = 255

            row.append(value)

        edge.append(row)

    return edge


# ============================================================
# 6. THRESHOLD
# ============================================================

def threshold(edge, width, height, threshold_value):
    result = []

    for y in range(height):
        row = []

        for x in range(width):

            if edge[y][x] >= threshold_value:
                row.append(255)
            else:
                row.append(0)

        result.append(row)

    return result


# ============================================================
# 7. TẠO ẢNH KẾT QUẢ
# ============================================================

def create_image(edge, width, height):
    output = Image.new("L", (width, height))
    pixels = output.load()

    for y in range(height):
        for x in range(width):
            pixels[x, y] = edge[y][x]

    return output


# ============================================================
# 8. PIPELINE
# ============================================================

def edge_detection(input_path, output_path, threshold_value):

    image, width, height, pixels = load_image(input_path)

    gray = to_grayscale(
        width,
        height,
        pixels
    )

    gx = sobel_x(
        gray,
        width,
        height
    )

    gy = sobel_y(
        gray,
        width,
        height
    )

    magnitude = gradient_magnitude(
        gx,
        gy,
        width,
        height
    )

    edge = threshold(
        magnitude,
        width,
        height,
        threshold_value
    )

    output = create_image(
        edge,
        width,
        height
    )

    output.save(output_path)


# ============================================================
# MAIN
# ============================================================

edge_detection(
    "input.jpg",
    "edge.jpg",
    100
)