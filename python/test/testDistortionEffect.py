
"""
Compare the distance between projected points without lens distortion and
the distance between projected points with distortion.
"""
import math

import numpy as np
import cv2


def inimage(xy, wh):
    return 0 <= xy[0] < wh[0] and 0 <= xy[1] < wh[1]


def checkProjections(projections, wh):
    count = 0
    for n in range(projections.shape[0]):
        if inimage(projections[n, :], wh):
            count += 1
        else:
            print("Out of image projection {} for point {}.".format(projections[n, :], n))
    # print("Successfully projected {} points.".format(count))
    return count


def getNeighborIds(c, r, panelSize):
    pattern = [[c, r-1], [c, r+1], [c-1, r], [c+1, r]]
    neighborIds = []
    for neighbor in pattern:
        if inimage(neighbor, panelSize):
            neighborIds.append(neighbor[1] * panelSize[0] + neighbor[0])
    return neighborIds


def compareNeighborDistances(projections, projectionsCmp):
    neighbordistances = []
    for i in range(10):
        for j in range(10):
            pid = i * 10 + j
            neighborids = getNeighborIds(j, i, [10, 10])

            for neighbor in neighborids:
                dist = abs(projections[pid, :] - projections[neighbor, :])
                distcmp = abs(projectionsCmp[pid, :] - projectionsCmp[neighbor, :])
                # print("{} {} delta {}".format(dist, distcmp, dist - distcmp))
                neighbordistances.append(dist - distcmp)

    return np.mean(neighbordistances)


def compareNeighborDistances2(projections, projectionsCmp):
    neighbordistances = []
    neighbordistancesCmp = []
    for i in range(10):
        for j in range(10):
            pid = i * 10 + j
            neighborids = getNeighborIds(j, i, [10, 10])

            for neighbor in neighborids:
                dist = abs(projections[pid, :] - projections[neighbor, :])
                distcmp = abs(projectionsCmp[pid, :] - projectionsCmp[neighbor, :])
                neighbordistances.append(dist)
                neighbordistancesCmp.append(distcmp)
    return np.mean(neighbordistances) - np.mean(neighbordistancesCmp)


def ledpanel_points():
    # world frame x from left to right, y from top to bottom
    ledpanel_point_w = np.zeros((1, 10 * 10, 3), dtype=np.float32)

    led_gap = 0.008
    for i in range(10):
        for j in range(10):
            pid = i * 10 + j
            ledpanel_point_w[0, pid, 0] = j * led_gap
            ledpanel_point_w[0, pid, 1] = i * led_gap
            ledpanel_point_w[0, pid, 2] = 0
    return ledpanel_point_w


def checkDistortionOnPointDistance(rvec, tvec):
    ledpanel_point_w = ledpanel_points()

    # ueye with 126 deg FOV lens, equidistant model
    fx = fy = 740.0
    cx = 640.0
    cy = 512.0
    wh = [1280, 1024]
    K = np.array([[fx,0,cx],[0,fy,cy],[0,0,1]])
    D = np.array([0.018053100334742538,  0.00010369252490981173, 0.00451066721511832, -0.0015018622465750454])
    zeroD = np.array([0.0, 0.0, 0.0, 0.0])

    undistorted_fisheye = cv2.fisheye.projectPoints(ledpanel_point_w, rvec, tvec, K, zeroD)
    distorted_fisheye = cv2.fisheye.projectPoints(ledpanel_point_w, rvec, tvec, K, D)

    count = checkProjections(undistorted_fisheye[0][0, :, :], wh)
    assert count == 100
    count = checkProjections(distorted_fisheye[0][0, :, :], wh)
    assert count == 100

    meanDelta = compareNeighborDistances(undistorted_fisheye[0][0, :, :], distorted_fisheye[0][0, :, :])
    meanDelta2 = compareNeighborDistances2(undistorted_fisheye[0][0, :, :], distorted_fisheye[0][0, :, :])
    print("For ueye fisheye camera, mean difference between the distance of undistorted neighboring point "
          "coordinates and the distance of distorted neighboring point coordinates {}.".format(meanDelta))

    print("For ueye fisheye camera, the difference between the mean distance of undistorted neighboring point "
          "coordinates and the mean distance of distorted neighboring point coordinates {}.".format(meanDelta2))

    # euroc wideangle lens, radtan model
    fx = fy = 460.0
    cx = 376.0
    cy = 240.0
    wh = [752, 480]
    K = np.array([[fx,0,cx],[0,fy,cy],[0,0,1]])
    D = np.array([-0.28866464012350984, 0.07891736143713808, 0.00027242720202221655, 6.377770631305395e-06])
    zeroD = np.array([0.0, 0.0, 0.0, 0.0])

    undistorted = cv2.projectPoints(ledpanel_point_w, rvec, tvec, K, zeroD)

    distorted = cv2.projectPoints(ledpanel_point_w, rvec, tvec, K, D)

    count = checkProjections(undistorted[0][:, 0, :], wh)
    assert count == 100
    count = checkProjections(distorted[0][:, 0, :], wh)
    assert count == 100

    meanDelta = compareNeighborDistances(undistorted[0][:, 0, :], distorted[0][:, 0, :])
    meanDelta2 = compareNeighborDistances2(undistorted[0][:, 0, :], distorted[0][:, 0, :])

    print("For euroc radtan camera, mean difference between the distance of undistorted neighboring point "
          "coordinates and the distance of distorted neighboring point coordinates {}.".format(meanDelta))
    print("For euroc radtan camera, the difference between the mean distance of undistorted neighboring point "
          "coordinates and the mean distance of distorted neighboring point coordinates {}.".format(meanDelta2))


def checkRowGapAtDifferentLocations(pt):
    """
    check the line delay at different locations of an image
    :return:
    """
    c = 98.95 # px
    theta = 19 * math.pi / 180

    D = np.array([[-0.2928656430229429, 0.0, 0.0, 0.0, 0.0]])
    # D = np.array([[0.0, 0.0, 0.0, 0.0, 0.0]])
    K = np.array([[637.9504436400819, 0.0, 639.5], [0.0, 637.9504436400819, 479.5], [0.0, 0.0, 1.0]])
    numpoints = 3

    trianglePoints = np.zeros((1, numpoints, 3), dtype=np.float32)
    trianglePoints[0, 0, :] = pt
    trianglePoints[0, 1, :] = [pt[0] - c, pt[1], 1]
    trianglePoints[0, 2, :] = [pt[0] - c, pt[1] - c * math.tan(theta), 1]

    trianglePointsz1 = np.zeros((1, numpoints, 3), dtype=np.float32)
    trianglePointsz1[0, :, :] = np.matmul(trianglePoints[0, :, :], np.linalg.inv(K).T)

    rvec = np.array([0, 0, 0], np.float32)
    tvec = np.array([0, 0, 0], np.float32)
    distorted = cv2.projectPoints(trianglePointsz1, rvec, tvec, K, D)
    distortedpts = distorted[0][:, 0, :]
    rowgap = distortedpts[2, 1] - distortedpts[1, 1]
    print('distorted {}'.format(distortedpts[0, :]))
    # print('row gap {}'.format(rowgap))



def main():
    # pt = [200, 200, 1]
    # checkRowGapAtDifferentLocations(pt)
    pt = [620, 480, 1]
    checkRowGapAtDifferentLocations(pt)
    pt = [660, 480, 1]
    checkRowGapAtDifferentLocations(pt)


    led_gap = 0.008
    rvec = np.array([0, 0, 0], np.float32)  # rotation vector of R_CW

    print("When the optical axis is close to the LED panel center")
    # If the camera optical axis is close to the LED panel center, the distortion is very small, about 0.2 pixel.
    tvec = np.array([-5 * led_gap, -5 * led_gap, 0.15], np.float32)  # t_CW, the camera points to the panel center.
    checkDistortionOnPointDistance(rvec, tvec)

    print("When the optical axis is far from the LED panel center")
    # If the camera optical axis is far from the LED panel center, the distortion may increase to more than 1 pixel.
    tvec = np.array([-15 * led_gap, -8 * led_gap, 0.15], np.float32)  # t_CW, the camera points to the right of the panel
    checkDistortionOnPointDistance(rvec, tvec)


    rvec = np.random.rand(3, 1)
    rvec[0] *= 0.1
    rvec[1] *= 0.1
    rvec[2] *= 0.6
    theta = np.random.rand(1)[0] * 0.8
    rvec = rvec * theta / np.linalg.norm(rvec)
    print("When the optical axis is tilted relative to the LED panel with rotation vector {} of theta {} deg.".format(
        rvec.transpose(), theta * 180 / np.pi))
    tvec = np.array([-5 * led_gap, -5 * led_gap, 0.15], np.float32)
    checkDistortionOnPointDistance(rvec, tvec)


if __name__ == '__main__':
    main()
