import numpy as np

def pixel_correlation(image, direction='horizontal'):
    flat = image.flatten()
    if direction == 'horizontal':
        x = flat[:-1].astype(float)
        y = flat[1:].astype(float)
    elif direction == 'vertical':
        w = image.shape[1]
        x = flat[:-w].astype(float)
        y = flat[w:].astype(float)
    else:
        w = image.shape[1]
        x = flat[:-w-1].astype(float)
        y = flat[w+1:].astype(float)
    mean_x = np.mean(x)
    mean_y = np.mean(y)
    numerator = np.sum((x - mean_x) * (y - mean_y))
    denominator = np.sqrt(np.sum((x - mean_x)**2) * np.sum((y - mean_y)**2))
    return numerator / denominator if denominator > 0 else 0

def shannon_entropy(image):
    hist, _ = np.histogram(image.flatten(), bins=256, range=(0, 256))
    hist = hist[hist > 0]
    probabilities = hist / hist.sum()
    return -np.sum(probabilities * np.log2(probabilities))

def chi_square(image):
    hist, _ = np.histogram(image.flatten(), bins=256, range=(0, 256))
    expected = np.full(256, image.size / 256)
    return np.sum((hist - expected)**2 / (expected + 1e-10))

def npcr(img1, img2):
    diff = (img1 != img2).sum()
    return 100 * diff / img1.size

def uaci(img1, img2):
    diff = np.abs(img1.astype(float) - img2.astype(float))
    return 100 * np.sum(diff) / (255 * img1.size)
