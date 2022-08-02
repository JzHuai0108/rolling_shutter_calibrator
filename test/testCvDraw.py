
import numpy as np
import cv2


def testDraw():
    image = np.random.randint(0, 255, (400, 300, 3), dtype=np.uint8)

    imagel = image.copy()  # Note: copy the image before calling cv2.line unless you want to draw on image.
    cv2.line(imagel, (10, 20), (210, 220), (0, 255, 0), 1, 4)

    imagec = image.copy()  # Note: copy the image before calling cv2.line unless you want to draw on image.
    cv2.circle(imagec, (210, 220), 18, (0, 255, 0), 1)

    x = 50
    y = 60
    w = 100
    h = 70
    points = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.int32)
    imagep = image.copy()  # Note: copy the image before calling cv2.polylines unless you want to draw on image.
    cv2.polylines(imagep, [points], True, (255, 0, 0), thickness=2)

    blank = np.zeros((1, 1))
    kps = [cv2.KeyPoint(100.0, 200.4, 18.6, 45.6), cv2.KeyPoint(150.3, 150.5, 36.4, 270.8)]

    # Note: No need to copy the image before calling cv2.drawKeypoints as they will be drawn on a new image.
    imagek = cv2.drawKeypoints(image, kps, blank, (255, 0, 0), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    cv2.imshow('random image', image)
    cv2.imshow('random image with line', imagel)
    cv2.imshow('random image with circle', imagec)
    cv2.imshow('random image with rectangle', imagep)
    cv2.imshow('random image with keypoints', imagek)
    cv2.waitKey(2000)
