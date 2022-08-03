#!/usr/bin/env python3
import math
import os

import cv2
import numpy as np

def android_image_to_opencv_image(img):
    if img.dtype == 'uint8':
        return img
    img *= 255
    img = img.astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img


def in_circle(center_x, center_y, radius, x, y):
    square_dist = (center_x - x) ** 2 + (center_y - y) ** 2
    return square_dist < radius ** 2


def coherency(x, gray_img):
    intensities = list()
    h = gray_img.shape[0]
    w = gray_img.shape[1]
    # in opencv Point(x, y) is for (column, row)
    # see https://stackoverflow.com/questions/25642532/opencv-pointx-y-represent-column-row-or-row-column
    radius = int(x.size / 2) + 1
    top = max(0, int(x.pt[1]) - radius)
    bottom = min(h, int(x.pt[1]) + radius + 1)
    left = max(0, int(x.pt[0]) - radius) # inclusive
    right = min(w, int(x.pt[0]) + radius + 1) # not inclusive
    for i in range(top, bottom):
        for j in range(left, right):
            intensities.append(gray_img[i, j])
    return np.std(intensities)


def suppress(fs, x):
    """
    check if to suppress x based on circles in fs.
    :param x:
    :return:
    """
    for f in fs:
        distx = f.pt[0] - x.pt[0]
        disty = f.pt[1] - x.pt[1]
        dist = math.sqrt(distx * distx + disty * disty)
        if (f.size > x.size) and (dist < f.size / 2):
            return True


def draw_circles(img, keypoints, winname, roi, outputdir=""):
    blank = np.zeros((1, 1))
    circle_img = cv2.drawKeypoints(img, keypoints, blank, (0, 0, 255),
                                   cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    filename = os.path.join(outputdir, '{}.jpg'.format(winname))
    if roi is not None:
        cv2.imwrite(filename, circle_img[roi[0]:roi[2], roi[1]:roi[3]])
        cv2.imshow(winname, circle_img[roi[0]:roi[2], roi[1]:roi[3]])
    else:
        cv2.imwrite(filename, circle_img)
        cv2.imshow(winname, circle_img)
    cv2.waitKey(1000)


def find_circles(img, roi=None, method=0, cull_by_size=True, intensity_thresh=127, draw_result=True, outputdir=""):
    """
    find circles in the red channel of an image with the MSER or SimpleBlobDetector.
    MSER of default parameters does not work well with binary images.
    :param img: image should have 3 dimens
    :param method: 0 for MSER 1 for simpleBlobDetector
    :param cull_by_size: remove circles too small or too large
    :param intensity_thresh: only used by SimpleBlobDetector
    :return: a list of detected circles
    See https://stackoverflow.com/questions/9860667/writing-robust-color-and-size-invariant-circle-detection-with-opencv-based-on
    When the detected circle has a imprecise radius, circle center may be accurate if the circle is well distributed.
    """

    if len(img.shape) < 3:
        red_img = img
    elif img.shape[2] == 1:
        red_img = img[:, :, 0]
    else:
        red_img = img[:, :, 2]

    # red_img = cv2.normalize(red_img, None, 0, 255, norm_type=cv2.NORM_MINMAX) # Normalization does not improve.
    # red_img = cv2.equalizeHist(red_img) # equalize leads to worse circle detections,
    # sometimes more false positives, sometimes more false negatives.
    if method == 0:
        is_v2 = cv2.__version__.startswith("2.")
        if is_v2:
            detector = cv2.MSER()
        else:
            detector = cv2.MSER_create()
    else:
        # See https://www.geeksforgeeks.org/find-circles-and-ellipses-in-an-image-using-opencv-python/
        # and https://www.learnopencv.com/blob-detection-using-opencv-python-c/.
        # With preliminary tuning, this method does not work well with LED panel images.
        _, red_img = cv2.threshold(red_img, intensity_thresh, 255, cv2.THRESH_BINARY_INV)
        params = cv2.SimpleBlobDetector_Params()

        # Change thresholds
        params.minThreshold = 30
        params.maxThreshold = 255

        # Filter by Area.
        params.filterByArea = True
        params.minArea = 22

        # Filter by Circularity
        params.filterByCircularity = True
        params.minCircularity = 0.1

        # Filter by Convexity
        params.filterByConvexity = True
        params.minConvexity = 0.2

        # Filter by Inertia
        params.filterByInertia = True
        params.minInertiaRatio = 0.01

        # Create a detector with the parameters
        ver = (cv2.__version__).split('.')
        if int(ver[0]) < 3:
            detector = cv2.SimpleBlobDetector(params)
        else:
            detector = cv2.SimpleBlobDetector_create(params)

    fs = detector.detect(red_img) # use 3 channel original image causes worse results.
    fs = sorted(fs, key=lambda x: -x.size)
    # for i, x in enumerate(fs):
    #     print('Circle {}: {}, {}, {}'.format(i, x.pt[0], x.pt[1], x.size))

    sfs = [x for x in fs if not suppress(fs, x)]

    if roi:
        leftRegions = []
        for x in sfs:
            if roi[1] < x.pt[0] < roi[3] and roi[0] < x.pt[1] < roi[2]:
                leftRegions.append(x)
        sfs = leftRegions

    if draw_result:
        blank = np.zeros((1, 1))
        blobs = cv2.drawKeypoints(red_img, sfs, blank, (0, 0, 255),
                                  cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

        text = "Number of Circular Blobs: " + str(len(sfs))
        cv2.putText(blobs, text, (50, red_img.shape[0] - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 100, 255), 2)

        # Show blobs
        winname = "Circular blobs in ROI"
        filename = os.path.join(outputdir, '{}.jpg'.format(winname))
        cv2.imwrite(filename, blobs)

        cv2.imshow(winname, blobs)
        cv2.waitKey(1000)

    if cull_by_size:
        fraction = 0.64
        medianDiameter = np.median([x.size for x in sfs])
        print('diameter median {:.2f}'.format(medianDiameter))
        sfs = [x for x in sfs if medianDiameter * fraction < x.size < medianDiameter / fraction]

    if draw_result:
        draw_circles(img, sfs, "Detected circles after removal by size", roi, outputdir)

    return sfs
