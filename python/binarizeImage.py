
import cv2
import numpy as np

def dist2(a, b):
    d = [a[0] - b[0], a[1] - b[1]]
    return d[0] * d[0] + d[1] * d[1]


def getNeighbors(pixel, hw, center, radius):
    """

    :param pixel: (x, y) in opencv coordinates, x left to right, y top to bottom
    :param hw: h top to bottom, w left to right
    :param center:
    :param radius:
    :return:
    """
    neighbors = []
    neighbors.append((0 if pixel[0] - 1 < 0 else pixel[0] - 1, pixel[1]))
    neighbors.append((hw[1] - 1 if pixel[0] + 1 >= hw[1] else pixel[0] + 1, pixel[1]))
    neighbors.append((pixel[0], 0 if pixel[1] - 1 < 0 else pixel[1] - 1))
    neighbors.append((pixel[0], hw[0] - 1 if pixel[1] + 1 >= hw[0] else pixel[1] + 1))

    radius2 = radius * radius
    trueNeighbors = []
    for n in neighbors:
        if dist2(n, center) <= radius2:
            trueNeighbors.append(n)
    return trueNeighbors


def pixelsInBlob(image, center, radius):
    icenter = (int(round(center[0])), int(round(center[1])))
    visited = []
    queue = []
    visited.append(icenter)
    queue.append(icenter)

    while queue:
        s = queue.pop(0)
        neighbors = getNeighbors(s, image.shape[:2], center, radius)
        for n in neighbors:
            if n not in visited:
                visited.append(n)
                queue.append(n)
    return visited


def allZeros(image, pixelList, maxBrightPixels):
    numBrightPixels = 0
    for pixel in pixelList:
        if image[pixel[1], pixel[0]] != 0:
            numBrightPixels += 1
    if numBrightPixels <= maxBrightPixels:
        return True
    else:
        return False


def drawDisk(image, center, radius, color):
    visited = pixelsInBlob(image, center, radius)
    for p in visited:
        image[p[1], p[0], :] = color
    print('number of visited pixels {}.'.format(len(visited)))


def binarizeUntilAllBlack(image, blobs, minBlackBlobs, threshold0):
    """
    :deprecated
    :param image: 8UC1 image
    :param blobs:
    :param minBlackBlobs:
    :return:
    """
    pixelsInBlobs = []
    for blob in blobs:
        pixelsInBlobs.append(pixelsInBlob(image, blob.pt, blob.size / 1.5))

    _, binary = cv2.threshold(image, threshold0, 255, cv2.THRESH_BINARY)
    numBlackBlobs = 0
    maxBrightPixels = 2
    for pixelList in pixelsInBlobs:
        status = allZeros(binary, pixelList, maxBrightPixels=maxBrightPixels)
        if status:
            numBlackBlobs += 1

    print('start black blobs {}.'.format(numBlackBlobs))
    threshold = threshold0
    while numBlackBlobs < minBlackBlobs and threshold < 253:
        threshold += 2
        _, binary = cv2.threshold(image, threshold, 255, cv2.THRESH_BINARY)
        numBlackBlobs = 0
        for pixelList in pixelsInBlobs:
            status = allZeros(binary, pixelList, maxBrightPixels=maxBrightPixels)
            if status:
                numBlackBlobs += 1
    print('start threshold {}, final threshold {}.'.format(threshold0, threshold))

    return threshold, binary


def removeSmallWhiteDots(binaryImage, minArea):
    # do connected components processing
    nlabels, labels, stats, centroids = cv2.connectedComponentsWithStats(binaryImage, None, None, None, 8, cv2.CV_32S)

    # get CC_STAT_AREA component as stats[label, COLUMN]
    areas = stats[1:, cv2.CC_STAT_AREA]

    result = np.zeros((labels.shape), np.uint8)

    for i in range(0, nlabels - 1):
        if areas[i] >= minArea:  # keep
            result[labels == i + 1] = 255
    return result


def computeThresholdByHistogram(img, debug=False, waitMillisec=1000):
    """
    compute the threshold for a LED panel image by finding the first valley from right of the histogram.
    https://www.geeksforgeeks.org/opencv-python-program-analyze-image-using-histogram/
    :param img: single channel image 8UC1
    :return:
    """
    # find frequency of pixels in range 0-255
    # bin centers 0, 1, 2, ..., 255
    # hist 256 x 1
    counts = cv2.calcHist([img], [0], None, [256], [0, 256])

    # print('hist shape')
    # print(counts.shape)
    # print('hist values')
    # for i, v in enumerate(counts):
    #     print('{} {}\n'.format(i, v))

    reverseCounts = np.flip(counts, axis=0)
    df = np.diff(reverseCounts, axis=0)
    sn = np.sign(df)
    sums = np.cumsum(sn)
    excludeBegin = 100
    idx = np.argmin(sums[0:(256 - excludeBegin)])
    thresh = 255 - idx

    if debug:
        from matplotlib import pyplot as plt
        fig, ax1 = plt.subplots()
        color = 'tab:red'
        h1 = ax1.plot(range(0, 256), counts, 'r')
        ax1.set_ylabel('Histogram', color=color)
        ax1.tick_params(axis='y', labelcolor=color)

        ax2 = ax1.twinx()
        color = 'tab:green'
        h2 = ax2.plot(range(255, 0, -1), sums, 'g')
        ax2.set_ylabel('#Increase steps from back', color=color)
        ax2.tick_params(axis='y', labelcolor=color)
        # h3 = ax2.plot(thresh, sums[idx], 'kx', markersize=16)
        h3 = ax2.plot((thresh, thresh), ax2.get_ylim(), 'k--')
        plt.title('Threshold to binarize image at the right most valley of the histogram')
        plt.legend((h1[0], h2[0], h3[0]), ('Histogram', '#Increase steps from back', 'Threshold'), loc='best')
        plt.show(block=False)
        plt.pause(waitMillisec / 1000.0)
        plt.close('all')

    return thresh
