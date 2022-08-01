import cv2
import numpy as np


def testFitLine():
    supportpoints = np.array([10, 20], [110, 120])
    [vx1], [vy1], [x01], [y01] = cv2.fitLine(supportpoints, cv2.DIST_L2, 0, 0.01, 0.01)

    supportpoints = np.array([[110, 120], [10, 20]])
    [vx], [vy], [x0], [y0] = cv2.fitLine(supportpoints, cv2.DIST_L2, 0, 0.01, 0.01)

    assert vx * vy > 0
    assert abs(vx - vx1) < 1e-7
    assert abs(vy - vy1) < 1e-7
    assert abs(x0 - x01) < 1e-7
    assert abs(y0 - y01) < 1e-7

    supportpoints = np.array([[110, 20], [10, 120]])
    [vx], [vy], [x0], [y0] = cv2.fitLine(supportpoints, cv2.DIST_L2, 0, 0.01, 0.01)
    assert vx * vy < 0
