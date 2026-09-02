from PIL import Image


def load_edge(path):
    image = Image.open(path).convert("L")
    return image


def thin_edge(image):
    width, height = image.size
    src = image.load()

    result = Image.new("L", (width, height), 0)
    dst = result.load()

    for y in range(1, height - 1):
        for x in range(1, width - 1):

            p = src[x, y]

            # Không phải edge
            if p == 0:
                continue

            # 8 pixel xung quanh
            neighbors = [
                src[x - 1, y - 1],
                src[x,     y - 1],
                src[x + 1, y - 1],
                src[x - 1, y],
                src[x + 1, y],
                src[x - 1, y + 1],
                src[x,     y + 1],
                src[x + 1, y + 1]
            ]

            count = 0

            for n in neighbors:
                if n > 0:
                    count += 1

            # Giữ pixel edge
            # nếu không nằm trong vùng quá dày
            if count <= 4:
                dst[x, y] = 255

    return result


def save_edge(image, path):
    image.save(path)


def main():
    edge = load_edge("edge.jpg")

    processed = thin_edge(edge)

    save_edge(
        processed,
        "processed_edge.jpg"
    )


if __name__ == "__main__":
    main()