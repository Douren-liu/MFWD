"""Create the redistributable synthetic RGB fixture used by quickstart.py."""
from pathlib import Path
from PIL import Image, ImageDraw


def generate(path):
    image = Image.new('RGB', (160, 120), (68, 51, 35))
    draw = ImageDraw.Draw(image)
    draw.line([(80, 110), (80, 28)], fill=(74, 132, 45), width=5)
    for box in [(30, 20, 80, 48), (80, 30, 135, 60), (25, 55, 80, 85), (80, 68, 132, 96)]:
        draw.ellipse(box, fill=(61, 145, 52))
    image.save(path)


if __name__ == '__main__':
    generate(Path(__file__).with_name('synthetic_plant.png'))
