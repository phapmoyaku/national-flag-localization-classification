import numpy as np
from PIL import Image
from skimage.feature import hog


def describe(patch, config):
    patch = patch.resize(tuple(config["patch_size"]), Image.Resampling.BILINEAR)
    gray = np.asarray(patch.convert("L"))
    edges = hog(gray, orientations=config["orientations"], pixels_per_cell=(8, 8),
                cells_per_block=(2, 2), block_norm="L2-Hys")
    hsv = np.asarray(patch.convert("HSV"))
    colors = []
    # Retain coarse layout: top/bottom and left/right stripe orders matter.
    for band in np.array_split(hsv, 2, axis=0):
        for tile in np.array_split(band, 2, axis=1):
            hist = np.histogramdd(tile.reshape(-1, 3), bins=config["hsv_bins"],
                                  range=((0, 256), (0, 256), (0, 256)))[0]
            colors.extend((hist / hist.sum()).ravel())
    return np.concatenate((edges, colors)).astype(np.float32)


def positions(length, window, stride):
    end = length - window
    points = list(range(0, end + 1, max(1, round(window * stride))))
    if points[-1] != end:
        points.append(end)
    return points


def windows(size, config):
    width, height = size
    yield (0, 0, width, height)
    shapes = {(width, height)}
    for fraction in config["width_fractions"]:
        w = max(1, min(width, round(width * fraction)))
        for ratio in config["ratios"]:
            h = max(1, round(w / ratio))
            if h > height or (w, h) in shapes:
                continue
            shapes.add((w, h))
            for y in positions(height, h, config["stride"]):
                for x in positions(width, w, config["stride"]):
                    yield (x, y, x + w, y + h)
