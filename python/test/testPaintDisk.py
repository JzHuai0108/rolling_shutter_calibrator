import binarizeImage

import time
import numpy as np
import cv2


def testPaintDisk():
    image = np.zeros((300, 400, 3), dtype=np.uint8)

    imagec = image.copy()  # Note: copy the image before calling cv2.line unless you want to draw on image.
    center = (100, 100)
    radius = 18
    start = time.time()
    cv2.circle(imagec, center, radius, (0, 0, 255), -1)
    end1 = time.time()
    center2 = (center[0] + 50, center[1] + 50)
    binarizeImage.drawDisk(imagec, center2, radius, (0, 255, 0))
    end2 = time.time()
    print("cv2 circle takes {:.3f} millisecs, drawDisk takes {:.3f} millisecs.".format((end1 - start) * 1000, (end2 - end1) * 1000))

    cv2.imshow('random image with circle', imagec)
    cv2.waitKey(1000)


def testBinarize():
    image = np.zeros((480, 640, 1), dtype=np.uint8)
    blobs = [cv2.KeyPoint(472, 604, 14), cv2.KeyPoint(473, 561, 14)]
    threshold, binary = binarizeImage.binarizeUntilAllBlack(image[:, :, -1], blobs, 2)

    cv2.imshow('binary image', binary)
    cv2.waitKey(1000)
