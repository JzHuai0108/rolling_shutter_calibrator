#!/usr/bin/env python3

"""
compute line delay with an image of a LED panel captured by a rolling shutter camera
"""

import argparse
import math
import os
import time

import cv2
import numpy as np
from scipy.optimize import minimize

import binarizeImage
import calibrateCamera
import BlobDetector
import BoundingBoxWidget
import ioUtilities
import kNearestNeighbor
import uniqueSegmentToBlock
import RosbagManager
import VideoManager


class ArgumentParser(object):
    """Parses command line arguments for the rolling shutter test."""

    def __init__(self):
        self.__parser = argparse.ArgumentParser(
            description='Run rolling shutter test. \n'
                        'Example 1: --video /2020_11_15_12_36_08/GTVE7805.MP4 -l 3 '
                        '--frame_all_led_on 5 --frame_rolling_led 10 -d\n')
        self.__parser.add_argument(
            '-d',
            '--debug',
            action='store_true',
            help='print and write data useful for debugging')
        self.__parser.add_argument(
            '-f',
            '--flip',
            action='store_true',
            help='vertical flip the images?')
        self.__parser.add_argument(
            '-v',
            '--video',
            help='Path to the LED panel video or rosbag.')
        self.__parser.add_argument(
            '-von',
            '--video_allon',
            help='Path to the LED panel video or rosbag where some frames have all LEDs on.')
        self.__parser.add_argument(
            '--image_topic', default="/cam0/image_raw",
            help='Image topic in the rosbag (default: %(default)s).')
        self.__parser.add_argument(
            '-l',
            '--led_time',
            type=float,
            required=True,
            help=('how many milliseconds each column of the LED array is '
                  'lit for'))
        self.__parser.add_argument(
            '--method',
            type=str,
            default='hull',
            help="method to compute line delay 'rect' for minAreaRect 'hull' for convexHull (default: %(default)s)")
        self.__parser.add_argument(
            '--blob_detector',
            type=int,
            default=0,
            help="which blob detector to detect blobs 0 for mser 1 for simpleBlobDetector (default: %(default)s)")
        self.__parser.add_argument(
            '--angle_tol_deg',
            type=float,
            default=1.0,
            help="In the convex hull method, if two consecutive line segments on the hull have slopes close "
                 "within angle_tol, then they will be considered in the same group. (default: %(default)s)")
        self.__parser.add_argument(
            '--manual_thresh',
            type=int,
            default=None,
            help="The user provided threshold (0, 255) to threshold an image to a binary image. "
                 "If not provided, the triangle algorithm will be used.")

        self.__parser.add_argument(
            '--unlock_principal_point',
            action='store_true',
            help='Estimate the principal point in estimating camera intrinsic parameters?')

        self.__parser.add_argument(
            '-x',
            '--maxframes',
            type=int,
            default=100,
            help=('How many images of rolling LEDs will be processed at maximum? '
                  '(default: %(default)s)'))
        self.__parser.add_argument(
            '-k',
            '--waitkey',
            type=int,
            default=1000,
            help=('how many milliseconds to show a display during debug. '
                  'If <=0, will wait until a key is pressed (default: %(default)s)'))
        self.__parser.add_argument(
            '-o',
            '--debug_dir',
            default='',
            help=('write debugging information in a folder in the '
                  'specified directory.  Otherwise, the system\'s default '
                  'location for temporary folders is used.  --debug must '
                  'be specified along with this argument.'))

        self.__parser.add_argument(
            '--roi',
            nargs=4,
            type=int,
            help=('region of interest: top, left, bottom, right. '
                  'Note for opencv image coordinates x axis is from left to right, y top to bottom.\n'
                  'If not provided, user will be prompted to drag a bounding box on the raw image.'))

        self.__parser.add_argument('--roi_txt', default="",
                                   help="text file containing roi as the first line. "
                                        "(default: %(default)s)")

        self.__parser.add_argument(
            '--frame_all_led_on',
            type=float,
            default=1.0,
            help='Time of a frame with all LEDs on in the video. (default: %(default)s)')
        self.__parser.add_argument(
            '--frame_rolling_led',
            type=float,
            default=25.0,
            help='Time of a frame with columns of LEDs rolling in the video. (default: %(default)s)')
        self.__parser.add_argument(
            '--frame_all_led_on_id',
            type=int,
            default=None,
            help='Id of a frame with all LEDs on in the video. (default: %(default)s)')
        self.__parser.add_argument(
            '--frame_rolling_led_id',
            type=int,
            default=None,
            help='Id of the first frame with columns of LEDs rolling in the video. '
                 'Frames since this frame will also be processed for estimating line delay. (default: %(default)s)')

        self.__parser.add_argument('--frame_pair', type=str, nargs=2, help=(
            'path of the image with all leds on, and path of the image with rolling LEDs columnwise'))

    def parse_args(self):
        """Returns object containing parsed values from the command line."""
        return self.__parser.parse_args()


def drawline_cv(coef, img, yrange):
    """
    draw a line x = a * y + b with opencv, x is from left to right, y is from top to bottom.
    :param coef: [a, b]
    :param img: shape == [rows, cols, channels]
    :param yrange: (ymin, ymax)
    :return:
    """
    image = img.copy()
    width = image.shape[1]

    y = np.arange(yrange[0], yrange[1], 0.5)
    x_fit = np.polyval(coef, y)
    for index, yi in enumerate(y):
        if index == 0:
            y_pre = yi
            x_pre = x_fit[index]
        else:
            if x_pre < float(width) and x_fit[index] < float(width):
                start_point = (int(round(x_pre)), int(round(y_pre)))
                end_point = (int(round(x_fit[index])), int(round(yi)))
                cv2.line(image, start_point, end_point, (0, 255, 0), 1, 4)
            y_pre = yi
            x_pre = x_fit[index]
    return image


def drawPoints(pts, img, radius=2, color=(0, 255, 0)):
    """
    :param pts: NX2 numpy array, each x, y, x from left to right, y top to bottom.
    :param radius blob radius
    :param color BGR
    :param img:
    :return: vis: img with blobs on
    """
    keypoints = []
    for pt in pts:
        keypoints.append(cv2.KeyPoint(pt[0], pt[1], radius * 2))
    blank = np.zeros((1, 1))
    vis = cv2.drawKeypoints(img, keypoints, blank, color, cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    return vis


def drawThickPoints(pts, img, radius=2, color=(0, 255, 0), thickness=1):
    """

    :param pts: NX2 numpy array, each x, y, x from left to right, y top to bottom.
    :param radius blob radius
    :param color BGR
    :param thickness blob thickness in pixels
    :param img:
    :return: vis: img with blobs on
    """

    vis = img.copy()
    for pt in pts:
        vis = cv2.circle(vis, (int(round(pt[0])), int(round(pt[1]))), radius, color, thickness)
    return vis


def int32Points(pts):
    pts_int32 = np.zeros(pts.shape, dtype=np.int32)
    for i, pt in enumerate(pts):
        pts_int32[i, 0] = int(round(pt[0]))
        pts_int32[i, 1] = int(round(pt[1]))
    return pts_int32


def cost_at_boundary(coef, grey_img, halfbandlen, minbandlen, leftcontour):
    """
    To find the boundary between the bright and dark bands, we need to maximize this function
    a,b = argmax mean(I(S_b(a, b)) - mean(I(S_d(a, b))) = argmax f(a, b)
    where a,b are the coefficients for the line we are trying to fit to the boundary of
    the bright side S_b(a,b) and the dark side S_d(a, b), I(x) is the intensity at pixel x.

    :param coef: [a, b] coefficient of the line x = a * y + b, x for columns, y for rows.
    :param grey_img: the grey image
    :param halfbandlen: half of the rough length of a bright band, e.g., 50
    :param minbandlen: the minimum length of a dark or bright band to be accounted for in the cost function, e.g., 20
    :param leftcontour: are we working on the left or right contour of the bright band?
     If left contour, the cost function should be negated.
    :return: average band brightness difference.
    """

    height = grey_img.shape[0]
    width = grey_img.shape[1]
    total_diff = 0
    rows = 0

    for r in range(0, height, 1):
        c = np.polyval(coef, r)
        ci = int(c)
        u = c - int(c)

        cmin = max(ci - halfbandlen, 0)
        cmax = min(ci + halfbandlen, width)

        count_left = c - cmin
        count_right = cmax - c
        m_left = 0
        m_right = 0

        if cmax - cmin > halfbandlen and c - cmin > minbandlen and cmax - c > minbandlen:
            for i in range(cmin, ci, 1):
                m_left += grey_img[r, i]
            m_left += grey_img[r, ci] * u

            m_right += grey_img[r, ci] * (1 - u)
            for i in range(ci + 1, cmax, 1):
                m_right += grey_img[r, i]

            d = m_left / count_left - m_right / count_right
            total_diff += d
            rows += 1
    if rows <= 0:
        return 1000.0
    if leftcontour:
        avg_diff = total_diff / rows
    else:
        avg_diff = - total_diff / rows
    return avg_diff


def getContour(pointList):
    """
    :param pointList: each point (row id, col id)
    :return:
    """
    cnt = np.zeros((len(pointList), 2), dtype=np.float32)
    for i, pt in enumerate(pointList):
        cnt[i, 0] = pt[1]
        cnt[i, 1] = pt[0]
    return cnt


def getHeight(pointList):
    """
    :param pointList: each point (row id, col id) in row ascending order
    :return:
    """
    return pointList[-1][0] - pointList[0][0]


def find_last_le(pointlist, dim, val):
    """
    find the last row of pointlist with the value at dim <= val
    :param pointlist: each point (a, b)
    :param dim: 0 for a, 1 for b
    :param val:
    :return: the largest row index with val at dim <= val, or -1 if such a row does not exist.
    """
    r = -1
    for i, p in enumerate(pointlist):
        if p[dim] <= val:
            r = i
    return r


def find_first_ge(pointlist, dim, val):
    """
    find the first row of pointlist with the value at dim >= val
    :param pointlist: each point (a, b) or [a, b]
    :param dim: 0 for a, 1 for b
    :param val:
    :return: the largest row index with val at dim >= val, or len(pointlist) if such a row does not exist.
    """
    r = len(pointlist)
    for i, p in enumerate(pointlist):
        if p[dim] >= val:
            r = i
            break
    return r


class TiltedBlock(object):
    """
    The block represents the left and right contours of bright blocks tilted to the right.
    """

    def __init__(self, frontierRow, frontier):
        self.frontierRow = frontierRow  # row of the frontier
        self.frontier = frontier  # the segment belonging to this block on the frontier row
        self.leftPointList = [[frontierRow, frontier[0]]]
        self.rightPointList = [[frontierRow, frontier[1]]]
        floatcolor = np.random.choice(range(255), size=3)
        self.color = [int(x) for x in floatcolor]

    def __str__(self):
        return "frontier row {}, frontier colrange {}".format(self.frontierRow, self.frontier)

    def getContourHeight(self, side):
        if side == 0:
            return getHeight(self.leftPointList)
        else:
            return getHeight(self.rightPointList)

    def getContour(self, side):
        """
        get contour point list {[col, row]{ following opencv coordinate frame convention.
        :param side: 0 for left, 1 for right
        :return:
        """
        if side == 0:
            return getContour(self.leftPointList)
        else:
            return getContour(self.rightPointList)

    def getTrimmedContour(self, side, imagewidth, imageheight, pad):
        """Trim the parts of the contour that adjoins the image boundaries"""
        if side == 0:
            last_bad_x_id = find_last_le(self.leftPointList, 1, pad)
            first_bad_y_id = find_first_ge(self.leftPointList, 0, imageheight - 1 - pad)
            return getContour(self.leftPointList[last_bad_x_id + 1 : first_bad_y_id])
        else:
            last_bad_y_id = find_last_le(self.rightPointList, 0, pad)
            first_bad_x_id = find_first_ge(self.rightPointList, 1, imagewidth - 1 - pad)
            return getContour(self.rightPointList[last_bad_y_id + 1 : first_bad_x_id])

    def distanceToSegment(self, rowId, newSegment):
        """
        The Mahantan distance between the frontier and newSegment center.
        :param rowId:
        :param newSegment:
        :return:
        """
        return abs((newSegment[0] + newSegment[1]) - (self.frontier[0] + self.frontier[1])) * 0.5 + \
               rowId - self.frontierRow

    def updateFrontier(self, rowId, newSegment):
        """
        update the block's frontier with a new segment
        :param rowId:
        :param newSegment:
        :return:
        """
        assert rowId >= self.frontierRow + 1, ("Inconsistent frontier row {} and new row {}. "
                                               "Are you updating a block's frontier with two segments "
                                               "at the same row?".format(self.frontierRow, rowId))

        self.frontierRow = rowId
        self.frontier = newSegment
        self.leftPointList.append([rowId, newSegment[0]])
        self.rightPointList.append([rowId, newSegment[1]])


def findSegmentsInRow(grayimage, row, mingap, minlen):
    """
    Find the bright segments in a row of grayimage, two segments should have minimum gap, otherwise, they are merged.
    The segment list may be empty for a row if all its pixels are dark.
    :param grayimage: maybe binary image?
    :param row: row of the gray image
    :param mingap: minimum gap between consecutive segments
    :param minlen: the minimum length of a segment. A small segment should be dismissed, like a single bright pixel.
    :return: segmentlist = [segment0, segment1]; segment0 = [l0, r0], segment1 = [l1, r1]
    """
    Segments = []
    width = grayimage.shape[1]
    beg = -1  # the beginning point of a bright segment.
    for c in range(width):
        if grayimage[row, c] == 0:
            if beg != -1:
                if c - beg > minlen:
                    Segments.append([beg, c - 1])
                beg = -1
        else:
            if beg == -1:
                beg = c
    if beg != -1:  # consider the last white segment
        if width - beg > minlen:
            Segments.append([beg, width - 1])

    result = []
    for i in range(len(Segments)):
        if i == 0:
            result.append(Segments[i])
            continue
        if Segments[i][0] - result[-1][1] < mingap:
            result[-1][1] = Segments[i][1]
        else:
            result.append(Segments[i])
    return result


def is_in_image(point, w, h, pad = 0):
    """

    :param point: (x, y), x along width, y along height
    :param w:
    :param h:
    :return:
    """
    return -pad <= point[0] <= w + pad - 1 and -pad <= point[1] <= h + pad - 1


def checkMinAreaRect(pointList, crop_w, crop_h, blob_diameter, side, bi):
    rect = cv2.minAreaRect(pointList)
    print('Crop image w {} h {}, rect x {:.2f} px, y {:.2f} px, h {:.2f} px, w {:.2f} px, '
          'theta {:.2f} deg.'.format(crop_w, crop_h, rect[0][0], rect[0][1],
                                     rect[1][0], rect[1][1], rect[2]))

    # if the center the min area rect is too close to the border, then discard it.
    padding = blob_diameter * 1.2
    if rect[0][0] < padding or rect[0][1] < padding or \
            rect[0][0] > crop_w - padding or rect[0][1] > crop_h - padding:
        if DEBUG:
            print("Boundary at side {} of band {} discarded for "
                  "its minAreaRect has x {:.2f} or y {:.2f} to border < {:.2f}.".format(
                side, bi, rect[0][0], rect[0][1], padding))
        return None
    minwidth = blob_diameter * 1.2
    minheight = crop_h
    if rect[1][1] < minwidth or rect[1][0] < minheight:
        if DEBUG:
            print("Boundary at side {} of band {} discarded for "
                  "its minAreaRect has h {:.2f} < {:.2f} or w {:.2f} < {:.2f}.".format(
                side, bi, rect[1][0], minheight, rect[1][1], minwidth))
        return None
    if rect[2] < 5 or rect[2] > 85:
        if DEBUG:
            print("Boundary at side {} of band {} discarded for "
                  "almost vertical minAreaRect of slope {:.2f} deg.".format(
                side, bi, rect[2]))
        return None
    box = cv2.boxPoints(rect)
    inimage = []
    for point in box:
        inimage.append(is_in_image(point, crop_w, crop_h, blob_diameter * 1.2))

    side2boxpoints = [(3, 0), (1, 2)]
    edgestatus = inimage[side2boxpoints[side][0]] and inimage[side2boxpoints[side][1]]
    if not edgestatus:
        if DEBUG:
            print("Boundary at side {} of band {} discarded for "
                  "its minAreaRect has border points at side {}, {}, {},"
                  " out of the image more than {:.2f}.".format(
                side, bi, side, box[side2boxpoints[side][0]], box[side2boxpoints[side][1]], blob_diameter * 1.2))
        return None
    return rect


def removeBlobsPerDistance(blobs):
    numBlobs = len(blobs)
    # 2.identify coordinates of blobs
    centers = np.zeros((numBlobs, 2), dtype=np.float32)
    for index, c in enumerate(blobs):
        centers[index, 0] = c.pt[0]
        centers[index, 1] = c.pt[1]

    # compute distance to 4 nearest neighbors, if the distance is less than median or the distance is too large,
    # then discard the blob
    neighbor_list, distance_list = kNearestNeighbor.nearestNeighbors(centers, 4, 0.7)
    assert len(distance_list) == numBlobs
    alldistances = []
    for distances in distance_list:
        alldistances.extend(distances)
    expected_blob_dist = np.median(alldistances)
    print("Non-maximum suppression: Median blob center distance in pixels {:.2f}".format(expected_blob_dist))
    keep_blobs = []
    for i, distances in enumerate(distance_list):
        if np.median(distances) >= expected_blob_dist * 0.7 and \
                distances[0] <= expected_blob_dist * 2:
            keep_blobs.append(blobs[i])
    return keep_blobs


def hullToKeypoints(hull, radius):
    """

    :param hull: NX1X2
    :param radius: radius of the output keypoint
    :return: keypoints on the hull
    """
    keypoints = []
    for i in range(hull.shape[0]):
        keypoints.append(cv2.KeyPoint(hull[i, 0, 0], hull[i, 0, 1], radius * 2))
    return keypoints


def hullToIntegerContour(hull):
    """

    :param hull: NX1X2
    :return:
    """
    contourPoints = np.zeros(hull.shape, dtype=np.int32)
    for i in range(hull.shape[0]):
        contourPoints[i, 0, 0] = int(round(hull[i, 0, 0]))
        contourPoints[i, 0, 1] = int(round(hull[i, 0, 1]))
    return contourPoints


def onSideOfHull(hull, leftpointid, rightpointid, side):
    """
    check if the line segment on the hull is on the side of the hull, and in the first quadrant.
    :param hull:
    :param pl:
    :param pr:
    :param side: 0 for left 1 for right
    :return:
    """
    assert leftpointid + 1 == rightpointid
    linesegment = np.vstack((hull[leftpointid, 0, :], hull[rightpointid, 0, :]))
    [vx], [vy], [x0], [y0] = cv2.fitLine(linesegment, cv2.DIST_L2, 0, 0.01, 0.01)
    if vx * vy < 0:
        # print('The RS skew fitted line should be in the first quadrant and has a positive slope.')
        return False
    # if DEBUG:
    #     pt1 = tuple(int(round(x0 - vx * 1000)), int(round(y0 - vy * 1000)))
    #     pt2 = tuple(int(round(x0 + vx * 1000)), int(round(y0 + vy * 1000)))
    #     cv2.line(drawing, pt1, pt2, (255, 0, 255), 1, 4)
    #     cv2.imshow("Line of supporting points", drawing)
    #     cv2.waitKey(WAITKEY)

    otherpointids = list(range(hull.shape[0]))
    if leftpointid == -1:
        otherpointids.remove(hull.shape[2] - 1)
    else:
        otherpointids.remove(leftpointid)
    otherpointids.remove(rightpointid)

    numpositives = 0
    for i in otherpointids:
        pt = hull[i, 0, :]
        f = vy / vx * (pt[0] - x0) - (pt[1] - y0)
        if f > 0:
            numpositives += 1
    numnegatives = len(otherpointids) - numpositives

    if side == 0 and numpositives < numnegatives:
        # print('Supporting points on the right side of the left contour?: '
        #       'num positive points {} < num negative points {}.'.format(
        #     numpositives, numnegatives))
        return False
    if side == 1 and numpositives > numnegatives:
        # print('Supporting points on the left side of the right contour?:'
        #       'num positive points {} > num negative points {}.'.format(
        #     numpositives, numnegatives))
        return False
    return True


class LineDelayEstimator(object):
    def __init__(self, led_time, roi, method, blob_detector, angle_tol_deg,
                 manual_thresh=None, fix_principal_point=True, debug_dir=''):
        """
        :param led_time: the duration a LED light is bright in milliseconds.
        :param roi: region of interest, used to limit the area to search for the LED panel in image_all_leds_on.
        :param method rect minAreaRect fitting, hull convexHull fitting
        :param blob_detector 0 mser 1 simpleBlobDetector
        :param angle_tol_deg angle tolerance of slopes to affirm that two consecutive segments in a hull can be merged.
        :param debug_dir: directory to save the debug info
        """

        self.led_time = led_time
        self.roi = roi
        self.method = method
        self.blob_detector = blob_detector
        self.angle_tol_deg = angle_tol_deg
        self.manual_thresh = manual_thresh
        self.fix_principal_point = fix_principal_point
        self.blobs = []
        self.debug_dir = debug_dir
        self.height = 0
        self.width = 0
        self.K = None
        self.D = None
        self.R_CW = None
        self.t_CW = None
        self.roi_rectified_int = None # [top left bottom right]
        # distance between blob horizontally in the central area of the raw image where the distortion is small.
        # It is used to compute the line delay with the legacy minAreaRect method.
        self.blob_xdist = 0
        # blob distance in pixels in the rectified image.
        self.blob_distance = 0
        self.blob_diameter = 0  # blob diameter in pixels in the rectified image.
        self.raw_image = None  # original image for visualization only

    def estimate_projection_params(self, image_all_leds_on, imageid):
        """
        estimate the projection parameters for an image of a LED panel

        algorithm:
        1. detect blobs of the LED panel on image_all_leds_on, and assign coordinates
        2. estimate the camera intrinsics and extrinsics with these cicle centers,

        :param image_all_leds_on: image where all LEDs are on, h x w x 3, used for rectifying the image.
        :param imageid for image_all_leds_on
        :return: projection parameters
        """
        self.height = image_all_leds_on.shape[0]
        self.width = image_all_leds_on.shape[1]

        # 1.detect blobs on the LED panel
        intensity_thresh = 127
        blobs = BlobDetector.find_blobs(image_all_leds_on, self.roi, self.blob_detector,
                                           intensity_thresh=intensity_thresh,
                                           draw_result=DEBUG, outputdir=self.debug_dir)
        blobs = removeBlobsPerDistance(blobs)
        if DEBUG:
            winname = "Blobs after non-maximum suppression"
            BlobDetector.draw_blobs(image_all_leds_on, blobs,
                                     winname, self.roi, WAITKEY, self.debug_dir)
        cv2.destroyAllWindows()

        self.blobs = blobs
        numBlobs = len(blobs)
        # 2.identify coordinates of blobs
        centers = np.zeros((numBlobs, 2), dtype=np.float32)
        for index, c in enumerate(blobs):
            centers[index, 0] = c.pt[0]
            centers[index, 1] = c.pt[1]
        coordinates, self.blob_xdist = kNearestNeighbor.assignCoordinatesToPoints(centers, -1)
        kNearestNeighbor.drawCoordinates(blobs, coordinates, image_all_leds_on, WAITKEY, DEBUG, self.roi, self.debug_dir)

        valid_coordinates, valid_centers = kNearestNeighbor.keepValidCoordinates(coordinates, centers)
        numValidPoints = valid_centers.shape[0]
        objp = np.zeros((1, numValidPoints, 3), np.float32)
        corners = np.zeros((1, numValidPoints, 2), np.float32)
        for i in range(numValidPoints):
            objp[0, i, :2] = valid_coordinates[i, :]
            corners[0, i, :] = valid_centers[i, :]

        self.K, self.D, self.R_CW, self.t_CW = calibrateCamera.calibrate_camera(objp, corners,
                                                                                (self.width, self.height),
                                                                                self.fix_principal_point)

        undistorted_leds = calibrateCamera.undistort(self.K, self.D, self.R_CW, image_all_leds_on)

        rectified_centers = self.undistortedCoordinateArray(valid_centers)
        neighbor_list, distance_list = kNearestNeighbor.nearestNeighbors(rectified_centers, 2, 0.8)
        all_distances = []
        for distances in distance_list:
            all_distances.extend(distances)
        self.blob_distance = np.median(all_distances)
        # on the LED panel v4, blob distance is 8 mm, blob diamater is 5 mm.
        self.blob_diameter = self.blob_distance * 5 / 8
        print("Blob distance in the rectified image {:.3f}.".format(self.blob_distance))

        roi_rectified_coords = kNearestNeighbor.boundingRect(rectified_centers)
        pad = 0.4 * self.blob_distance
        lefttop = [roi_rectified_coords[1] - pad, roi_rectified_coords[0] - pad]
        rightbottom = [roi_rectified_coords[3] + pad, roi_rectified_coords[2] + pad]

        if lefttop[0] < 0:
            lefttop = 0
        if lefttop[1] < 0:
            lefttop[1] = 0
        if rightbottom[0] >= self.width - 1:
            rightbottom[0] = self.width - 1
        if rightbottom[1] >= self.height - 1:
            rightbottom[1] = self.height - 1
        if lefttop[1] > rightbottom[1]:
            raise ValueError(
                "Empty rectified ROI of top {} and bottom {}. Try to add or remove --unlock_principal_point".format(
                    lefttop[1], rightbottom[1]))
        if lefttop[0] > rightbottom[0]:
            raise ValueError(
                "Empty rectified ROI of left {} and right {}. Try to add or remove --unlock_principal_point".format(
                    lefttop[0], rightbottom[0]))
        self.roi_rectified_int = [int(round(lefttop[1])), int(round(lefttop[0])),
                                  int(round(rightbottom[1])), int(round(rightbottom[0]))]
        print("Rectified ROI: top left bottom right {} in pixels".format(self.roi_rectified_int))

        # Visualize blobs in the rectified image.
        diagonalextremes = np.array([lefttop, rightbottom])
        centers_and_extremes = np.vstack((rectified_centers, diagonalextremes))
        drawing = drawPoints(centers_and_extremes, undistorted_leds)
        if DEBUG:
            cv2.imshow("Blobs on rectified image", drawing)
            cv2.waitKey(WAITKEY)
            # filename = os.path.join(self.debug_dir, 'undistorted_image_all_leds_on_{}.jpg'.format(imageid))
            # cv2.imwrite(filename, drawing)
            # save the cropped undistorted image all leds on.
            outputimagename = os.path.join(self.debug_dir, "cropped undistorted all led on.jpg")
            cropped_undistorted_all_leds = undistorted_leds[self.roi_rectified_int[0]:self.roi_rectified_int[2],
                                                            self.roi_rectified_int[1]:self.roi_rectified_int[3]]
            cv2.imwrite(outputimagename, cropped_undistorted_all_leds)
            cv2.imshow("Cropped undistorted image of all leds on", cropped_undistorted_all_leds)
            cv2.waitKey(WAITKEY)

        self.visualizeBlobCentersInRawImage(image_all_leds_on, valid_coordinates, imageid)
        self.checkDistortedCoordinatesInRawImage(image_all_leds_on)

    def distortedCoordinatesInRawImage(self, pt_cropped):
        """
        get distorted coordinates in the raw image of a point in the cropped rectified image.
        :param pt_cropped: point coordinates in the cropped rectified image, [x, y] left to right, y top to bottom
        :return: distorted point coordinates in the original image
        """
        pt_rectified = np.zeros((3, 1), dtype=np.float32)
        pt_rectified[0] = pt_cropped[0] + self.roi_rectified_int[1]
        pt_rectified[1] = pt_cropped[1] + self.roi_rectified_int[0]
        pt_rectified[2] = 1

        cv_pt_normal = np.zeros((1, 1, 3), dtype=np.float32)
        cv_pt_normal[0, :, :] = np.matmul(np.linalg.inv(self.K), pt_rectified).T
        rvec, _ = cv2.Rodrigues(self.R_CW)
        t_CW = np.zeros((3, 1), dtype=np.float32)
        distorted = cv2.projectPoints(cv_pt_normal, rvec, t_CW, self.K, self.D)
        pt_distorted = distorted[0][:, 0, :]
        return pt_distorted

    def distortedCoordinateArrayInRawImage(self, pt_array):
        """

        :param pt_array: NX2
        :return:
        """
        pt_raw = np.zeros((pt_array.shape[0], 2), dtype=np.float32)
        for i, pt in enumerate(pt_array):
            pt_raw[i, :] = self.distortedCoordinatesInRawImage(pt)
        return pt_raw

    def undistortedCoordinateArray(self, pt_array):
        """
        compute the coordinates of pt in the undistorted image, pt is in the original image
        :param pt_array: N x 2 numpy array
        :return: pt_undistorted
        """
        pt_undistorted = cv2.undistortPoints(np.expand_dims(pt_array, axis=1), self.K, self.D,
                                             R = self.R_CW.transpose(), P = self.K)
        pt_undistorted = pt_undistorted.ravel().reshape(pt_undistorted.shape[0], 2)
        return pt_undistorted


    def visualizeBlobCentersInRawImage(self, originalImage, worldPoints, imageid):
        coordinates3d = np.zeros((1, worldPoints.shape[0], 3), dtype=np.float32)
        for i in range(worldPoints.shape[0]):
            coordinates3d[0, i, :2] = worldPoints[i, :]
        rvec, _ = cv2.Rodrigues(self.R_CW)
        distorted = cv2.projectPoints(coordinates3d, rvec, self.t_CW, self.K, self.D)
        drawing = drawPoints(distorted[0][:, 0, :], originalImage)
        # if DEBUG:
        #     cv2.imshow("LED centers on the original image", drawing)
        #     cv2.waitKey(WAITKEY)
        #     filename = os.path.join(self.debug_dir, 'led_centers_on_original_image_{}.jpg'.format(imageid))
        #     cv2.imwrite(filename, drawing)


    def checkDistortedCoordinatesInRawImage(self, image_all_leds_on):
        """
        check if distortedCoordinatesInRawImage works properly
        :param image_all_leds_on: for visualization
        :return:
        """
        # roi_rectified_int [top left bottom right]
        pt_cropped = [
            [0, 0],
            [self.roi_rectified_int[3] - self.roi_rectified_int[1], 0],
            [0, self.roi_rectified_int[2] - self.roi_rectified_int[0]],
            [self.roi_rectified_int[3] - self.roi_rectified_int[1],
             self.roi_rectified_int[2] - self.roi_rectified_int[0]]]

        pt_raw = self.distortedCoordinateArrayInRawImage(np.array(pt_cropped))
        drawPoints(pt_raw, image_all_leds_on)

        pt_undistorted = self.undistortedCoordinateArray(pt_raw)
        for i in range(4):
            distx = pt_undistorted[i, 0] - self.roi_rectified_int[1] - pt_cropped[i][0]
            disty = pt_undistorted[i, 1] - self.roi_rectified_int[0] - pt_cropped[i][1]
            # assert (abs(distx) < 1 and abs(disty) < 1), 'Differences of undistorted point coordinates ' \
            #                                             'by two approaches: x {:.3f} y {:.3f}'.format(distx, disty)


    def findSupportContourSegment(self, pointList, binary_red, blob_distance, angle_tol, side, bi, imageid, outputdir):
        """
        find the segments on the convex hull that support the slanted line hypothesis
        :param pointList:
        :param binary_red:
        :param blob_distance:
        :param angle_tol: max difference between orientations of line segments in one group, in radians.
        :param side: 0 for left, 1 for right
        :param bi:block inddex
        :return: (p2.x - p1.x) / (p2'.y - p1'.y) where p1 p2 are in the rectified image, p1' and p2' in the raw image.
        """
        crop_h, crop_w = binary_red.shape
        minlenratio = 0.5
        minlenratio2 = 0.7
        print('\nWorking on contour of block {} at side {}.'.format(bi, side))
        print('Height of the cropped rectified image {}. Min required length {} for a segment group '
              'of multiple votes, min required length for a segment of one vote: {}.'.format(
            crop_h, crop_h * minlenratio, crop_h * minlenratio2))

        hull = cv2.convexHull(pointList, clockwise=False)
        if hull.shape[0] < 4:
            print('No valid hull found for the contour.')
            return None, None

        thetalist = []  # turning angles for line segments from point pairs (0, -1), (1, 0), ..., (n-1, n-2)
        onValidSide = []  # if the line segment is on the valid side of the convex hull as indicated by argument side.
        dxy = hull[0, 0, :] - hull[-1, 0, :]
        thetalist.append([math.atan2(dxy[1], dxy[0]), np.linalg.norm(dxy)])
        onValidSide.append(onSideOfHull(hull, -1, 0, side))
        for i in range(1, hull.shape[0]):
            dxy = hull[i, 0, :] - hull[i - 1, 0, :]
            thetalist.append([math.atan2(dxy[1], dxy[0]), np.linalg.norm(dxy)])
            onValidSide.append(onSideOfHull(hull, i-1, i, side))

        # find the theta of most supporting edges and the longest combined length of these edges.
        LAST_THETA_INDEX = 0
        LAST_THETA = 1
        NUM_THETA = 2
        ACCUMULATED_THETA = 3
        ACCUMULATED_SEGMENT_LENGTH = 4
        # [last theta's index, last theta, weight on theta, accum theta, accum length]
        weight = 1 if onValidSide[0] else -1
        thetavotes = [[0, thetalist[0][0], weight, thetalist[0][0], thetalist[0][1]]]

        for i in range(1, len(thetalist)):
            if abs(thetalist[i][0] - thetavotes[-1][1]) > angle_tol:
                weight = 1 if onValidSide[i] else -1
                thetavotes.append([i, thetalist[i][0], weight, thetalist[i][0], thetalist[i][1]])
            else:
                thetavotes[-1][LAST_THETA] = thetalist[i][0]
                weight = 0
                if not onValidSide[i]:
                    weight = -1
                elif thetalist[i][1] > blob_distance:  # only count long edges
                    weight = 1

                thetavotes[-1][NUM_THETA] += weight
                thetavotes[-1][ACCUMULATED_THETA] += thetalist[i][0]
                thetavotes[-1][ACCUMULATED_SEGMENT_LENGTH] += thetalist[i][1]

        maxlenid = 0
        maxlen = 0

        maxVoteId = 0
        maxVoteLen = 0
        maxVotes = 0

        for i, val in enumerate(thetavotes):
            if val[NUM_THETA] > maxVotes or (val[NUM_THETA] == maxVotes and val[ACCUMULATED_SEGMENT_LENGTH] > maxVoteLen):
                maxVotes = val[NUM_THETA]
                maxVoteLen = val[ACCUMULATED_SEGMENT_LENGTH]
                maxVoteId = i
            if val[ACCUMULATED_SEGMENT_LENGTH] > maxlen:
                maxlen = val[ACCUMULATED_SEGMENT_LENGTH]
                maxlenid = i

        drawing = cv2.cvtColor(binary_red, cv2.COLOR_GRAY2BGR)
        color_contours = (0, 255, 0)  # green - color for contours
        color_hull = (0, 0, 255)  # color for convex hull
        ctr = np.array(pointList).reshape((-1, 1, 2)).astype(np.int32)
        cv2.drawContours(drawing, [ctr], 0, color_contours, thickness=2, lineType=8)

        keypoints = hullToKeypoints(hull, 2)
        hullContour = hullToIntegerContour(hull)
        blank = np.zeros((1, 1))
        drawing = cv2.drawKeypoints(drawing, keypoints, blank, (0, 0, 255), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

        cv2.drawContours(drawing, [hullContour], 0, color_hull, thickness=2, lineType=8)
        # if DEBUG:
        #     winname = "Convex hull of the LED group {} at {} side".format(bi, 'left' if side == 0 else 'right')
        #     cv2.imshow(winname, drawing)
        #     cv2.waitKey(WAITKEY)

        if (maxVotes >= 2 and thetavotes[maxVoteId][ACCUMULATED_SEGMENT_LENGTH] > minlenratio * crop_h):
            # or (maxVotes >= 1 and thetavotes[maxVoteId][ACCUMULATED_SEGMENT_LENGTH] > minlenratio2 * crop_h):
            maxid = maxVoteId
        # elif maxlen > minlenratio2 * crop_h and thetavotes[maxlenid][NUM_THETA] >= 1:
        #     maxid = maxlenid
        else:
            print('No valid theta found have more than 1 votes and enough length.')
            print('max len of a segment group {:.2f}, votes on the segment group {}; '
                  'max votes on a segment group {}, combined length of the segment group {:.2f}.'.
                  format(maxlen, thetavotes[maxlenid][NUM_THETA], maxVotes,
                         thetavotes[maxVoteId][ACCUMULATED_SEGMENT_LENGTH]))
            return None, None

        # check that the supporting segments are not too close to border
        padding = blob_distance * 0.625
        startpointid = thetavotes[maxid][LAST_THETA_INDEX] - 1
        if startpointid == -1:
            supportpoints = hull[0:thetavotes[maxid][NUM_THETA], 0, :]
            supportpoints = np.vstack((hull[-1, 0, :], supportpoints))
        else:
            supportpoints = hull[startpointid:(thetavotes[maxid][LAST_THETA_INDEX] + thetavotes[maxid][NUM_THETA]), 0, :]

        supportcenter = np.mean(supportpoints, 0)
        if supportcenter[0] < padding or supportcenter[1] < padding or \
                supportcenter[0] > crop_w - padding or supportcenter[1] > crop_h - padding:
            if DEBUG:
                print("Contour discarded for its contour supporting center x {:.2f} or y {:.2f} to border < {:.2f}.".format(
                      supportcenter[0], supportcenter[1], padding))
            return None, None

        theta = thetavotes[maxid][ACCUMULATED_THETA] / thetavotes[maxid][NUM_THETA]
        if theta < 0:
            theta += math.pi
        thetadeg = theta * 180 / math.pi
        if thetadeg < 5 or thetadeg > 85:
            if DEBUG:
                print("Contour discarded for almost vertical minAreaRect of slope {:.2f} deg.".format(thetadeg))
            return None, None

        orig_pts = self.distortedCoordinateArrayInRawImage(supportpoints)
        dx = supportpoints[-1, 0] - supportpoints[0, 0]
        dy = orig_pts[-1, 1] - orig_pts[0, 1]
        color_point = (255, 110, 50)
        drawing = drawThickPoints(supportpoints, drawing, 4, color_point, 2)
        filename = os.path.join(outputdir, '{}_{}_{}_hull.jpg'.format(imageid, bi, side))
        cv2.imwrite(filename, drawing)
        if DEBUG:
            origdrawing = drawThickPoints(orig_pts, self.raw_image, 4, color_point, 2)
            orig_pts_int32 = int32Points(orig_pts)
            cv2.polylines(origdrawing, [orig_pts_int32], True, color_hull, thickness=2)

            filename = os.path.join(outputdir, '{}_{}_{}_original_points.jpg'.format(imageid, bi, side))
            cv2.imwrite(filename, origdrawing[self.roi[0]:self.roi[2], self.roi[1]:self.roi[3]])

            winname = "Convex hull of the LED group {} at {} side".format(bi, 'left' if side == 0 else 'right')
            cv2.imshow(winname, drawing)
            cv2.waitKey(WAITKEY)

        print('Contour analysis found theta {:.2f} deg, line segment rectified start {} end {}, '
              'original start {} end {}.'.format(thetadeg, supportpoints[0, :], supportpoints[-1, :],
                                                 orig_pts[0, :], orig_pts[-1, :]))

        # Note computing dx dy for all supporting points is unnecessary, note dx / dy == np.median(dx_dy_list)
        return dx / dy, thetavotes[maxid][ACCUMULATED_SEGMENT_LENGTH]

    def compute_line_delay(self, image_rolling_leds, imageid):
        """
        calculate line delay given an image of a LED panel

        algorithm:
        3. rectifiy image_rolling_leds.
        4. find the tilted side of the LED light clusters, and fit a line to it, denote the line by L.
        5. the line delay can be computed by d = t_led * tan(theta) / (blob distance along x)
         where theta is the angle between the line and the y axis.

        :param image_rolling_leds: image where LED columns are rolling, h x w x 3, used for fitting the slanted line.
        :param imageid for image_rolling_leds
        :param angle_tol_deg
        :return: line_delay: in the same unit as led_time.
        """
        assert self.height == image_rolling_leds.shape[0] and self.width == image_rolling_leds.shape[1], \
            "The image with all LEDs on and the image of rolling columns of LEDs should have the same shape"

        # Normalization does not seem very helpful.
        image_rolling_leds_norm = cv2.normalize(image_rolling_leds, None, 0, 255, norm_type=cv2.NORM_MINMAX)

        undistorted_rolling_leds = calibrateCamera.undistort(self.K, self.D, self.R_CW, image_rolling_leds_norm)

        # Crop the image with roi_rectified_px, and work on the cropped image from now on,
        # because cropping does not affect the line delay estimate.
        image = undistorted_rolling_leds[self.roi_rectified_int[0]:self.roi_rectified_int[2],
                                         self.roi_rectified_int[1]:self.roi_rectified_int[3]]
        if DEBUG:
            outputimagename = os.path.join(self.debug_dir, "cropped undistorted image rolling led.jpg")
            cv2.imwrite(outputimagename, image)
        self.raw_image = image_rolling_leds_norm

        # Select the red channel, and threshold to get the bright blobs.
        if len(image.shape) < 3:
            crop_red = image
        elif image.shape[2] == 1:
            crop_red = image[:, :, 0]
        else:
            crop_red = image[:, :, 2]

        if self.manual_thresh:
            threshold, binary_red = cv2.threshold(crop_red, self.manual_thresh, 255, cv2.THRESH_BINARY)
            print("Manual threshold {} to binarize image of id {}.".format(threshold, imageid))
        else:
            threshold = binarizeImage.computeThresholdByHistogram(crop_red, DEBUG)
            print("Threshold {} to binarize image of id {}.".format(threshold, imageid))
            _, binary_red = cv2.threshold(crop_red, threshold, 255, cv2.THRESH_BINARY)
            # the actual threshold should be (pi/4 - 0.5) * self.blob_diameter * self.blob_diameter / 4,
            # here we use self.blob_diameter * 0.5 to be conservative.
            binary_red = binarizeImage.removeSmallWhiteDots(binary_red, self.blob_diameter * 0.5)

            # THRESH_TRIANGLE gives better results than THRESH_BINARY and THRESH_OTSU in this case.
            # And adaptiveThreshold does not work well.
            # binary_red = cv2.adaptiveThreshold(crop_red, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            #                                    cv2.THRESH_BINARY, 11, 2)

        if DEBUG:
            filename = os.path.join(self.debug_dir, 'image_rolling_leds_{}.jpg'.format(imageid))
            image_rolling_leds_copy = image_rolling_leds.copy()
            cv2.rectangle(image_rolling_leds_copy, (self.roi[1], self.roi[0]), (self.roi[3], self.roi[2]), (36, 255, 12), 2)
            cv2.imwrite(filename, image_rolling_leds_copy)

            filename = os.path.join(self.debug_dir, 'undistorted_image_rolling_leds_{:d}.jpg'.format(imageid))
            cv2.imwrite(filename, undistorted_rolling_leds)

            h, w = binary_red.shape
            vis = np.zeros((h, w * 2 + 5), np.uint8)
            vis[:h, :w] = crop_red
            vis[:h, w + 5:w * 2 + 5] = binary_red
            winname = "Red channel and its binary of image {}".format(imageid)

            filename = os.path.join(self.debug_dir, 'Red channel of image {:d}.jpg'.format(imageid))
            cv2.imwrite(filename, crop_red)

            filename = os.path.join(self.debug_dir, 'Binary red channel of image {:d}.jpg'.format(imageid))
            cv2.imwrite(filename, binary_red)

            cv2.imshow(winname, vis)
            cv2.waitKey(WAITKEY)

        rectangle_red = cv2.cvtColor(binary_red, cv2.COLOR_GRAY2BGR)
        crop_h = binary_red.shape[0]
        blocklists = []
        # 5 = 2^2 + 1^2 which represent the distance between two consecutive segments in the worst case.
        distance_multiplier = 2.3  # math.sqrt(5) + tolerance,
        # for each row of the rectified ROI
        for r in range(crop_h):
            # find the bright segments assuming that the segments are separated by at least two blob distances,
            segmentlist = findSegmentsInRow(binary_red, r, self.blob_distance * distance_multiplier, 3)
            if segmentlist:
                # merge the segmentlist to blocklists, i.e., update frontiers of blocks or initialize blocks.
                # Here we use a simplistic approach to solve the Hungarian problem,
                # assuming that two segments will not be assigned to the same block.
                segmentToBlock = []
                for seg in segmentlist:
                    distanceToBlock = []
                    for block in blocklists:
                        distanceToBlock.append(block.distanceToSegment(r, seg))
                    minblock = -1
                    mindistance = 1e9
                    for di, dist in enumerate(distanceToBlock):
                        if dist < mindistance:
                            minblock = di
                            mindistance = dist

                    if mindistance < self.blob_distance * distance_multiplier:
                        segmentToBlock.append(minblock)
                    else:
                        segmentToBlock.append(-1)

                segmentlist, segmentToBlock, _ = uniqueSegmentToBlock.uniqueSegmentToBlock(segmentlist, segmentToBlock)
                for si, bi in enumerate(segmentToBlock):
                    if bi >= 0:
                        # print('Update frontier with segment {} for block {} at row {}'.format(segmentlist[si], bi, r))
                        blocklists[bi].updateFrontier(r, segmentlist[si])
                    else:
                        # print('New block with segment {} at row {}'.format(segmentlist[si], r))
                        blocklists.append(TiltedBlock(r, segmentlist[si]))
                        segmentToBlock[si] = len(blocklists) - 1

                if DEBUG:
                    for si, bi in enumerate(segmentToBlock):
                        color = blocklists[bi].color
                        cv2.rectangle(rectangle_red, (segmentlist[si][0], r), (segmentlist[si][1], r), color)
                    cv2.imshow("LED groups", rectangle_red)
                    cv2.waitKey(10)
        print("Found {} bright bands in the rolling LED image.".format(len(blocklists)))
        if DEBUG:
            filename = os.path.join(self.debug_dir, 'LED_groups_{}.jpg'.format(imageid))
            cv2.imwrite(filename, rectangle_red)
            cv2.waitKey(WAITKEY)
        cv2.destroyAllWindows()

        linedelaylist = []
        refinedlinedelaylist = []
        metadatalist = []  # each entry (band id, side id, size param)
        crop_h, crop_w = binary_red.shape
        for bi, block in enumerate(blocklists):
            for side in range(2):
                contourHeight = block.getContourHeight(side)
                if contourHeight < self.blob_distance * 2.3:
                    continue
                pointList = block.getContour(side)
                if self.method == 'hull':
                    tol = self.angle_tol_deg * math.pi / 180
                    slope, supportlength = self.findSupportContourSegment(pointList, binary_red,
                                                                        self.blob_distance, tol, side, bi,
                                                                        imageid, self.debug_dir)
                    if slope is None:
                        continue
                    linedelay = self.led_time * slope / self.blob_distance
                    linedelaylist.append(linedelay)
                    metadatalist.append([bi, side, supportlength])
                    refinedlinedelaylist.append(linedelay)
                elif self.method == 'rect':
                    rect = checkMinAreaRect(pointList, crop_w, crop_h, self.blob_diameter, side, bi)
                    if rect is None:
                       continue
                    # For python2, rect[2] is the angle in degrees between x axis and the bottom right side of the rectangle.
                    # Because y is from top to bottom, rect[2] is in [-90, 0) degrees.
                    # Also see illustrations in https://theailearner.com/tag/cv2-minarearect/
                    # For python3, rect[2] is the angle between x axis and the bottom left side of the rectangle, in [0, 90].
                    alpha = (90 - rect[2]) * np.pi / 180
                    a = np.tan(alpha)
                    linedelay = self.led_time * a / self.blob_xdist
                    print("Line delay from minAreaRect at side {} of band {}: {:.6f} ms.".format(side, bi, linedelay))

                    box = cv2.boxPoints(rect)
                    boxint = np.int0(box.round())
                    rectangle_red = cv2.cvtColor(binary_red, cv2.COLOR_GRAY2BGR)
                    cv2.drawContours(rectangle_red, [boxint], 0, (0, 255, 0), 2)
                    filename = os.path.join(self.debug_dir, '{}_{}_{}_rect.jpg'.format(imageid, bi, side))
                    cv2.imwrite(filename, rectangle_red)

                    if DEBUG:
                        cv2.imshow("Rectangle side {} band {} image {} line delay {:.2f} us.".format(
                            side, bi, imageid, linedelay * 1000), rectangle_red)
                        cv2.waitKey(WAITKEY)

                    linedelaylist.append(linedelay)
                    metadatalist.append([bi, side, rect[1][0]])

                    refinelinedelay = False
                    if refinelinedelay:
                        if side == 0:
                            corner = 3
                        else:
                            corner = 2
                        box = cv2.boxPoints(rect)
                        b = box[corner][0] - a * box[corner][1]
                        coef_c = np.array([a, b])
                        # res = minimize(cost_at_boundary, coef_c, (crop_red, int(blob_distance), 20, side == 0),
                        #                method='L-BFGS-B', bounds=[(0, np.tan(75 * np.pi / 180)), (coef_c[1] - 10, coef_c[1] + 10)],
                        #                options={'ftol': 1e-6, 'disp': True})
                        res = minimize(cost_at_boundary, coef_c, (crop_red, int(self.blob_distance), 7, side == 0),
                                       method='Powell', bounds=None,
                                       options={'xtol': 1e-4, 'disp': DEBUG})
                        linedelay = self.led_time * res.x[0] / self.blob_xdist
                        print("Refined line delay at side {} of band {}: {:.6f} ms.".format(side, bi, linedelay))
                        if DEBUG:
                            view = drawline_cv(res.x, image, (0, self.height - 1))
                            cv2.imshow("Refined boundary", view)
                            cv2.waitKey(WAITKEY)
                            cv2.destroyAllWindows()
                    refinedlinedelaylist.append(linedelay)

        return linedelaylist, refinedlinedelaylist, metadatalist


class ValueAccumulator(object):
    def __init__(self):
        self.valueList = []

    def append(self, val):
        self.valueList.append(val)

    def median(self):
        return np.median(self.valueList)

    def count(self):
        return len(self.valueList)


def createDataManager(filename, fpsMultiplier, verticalFlip, imageTopic):
    if filename.endswith('.bag'):
        return RosbagManager.RosbagManager(filename, fpsMultiplier, verticalFlip, imageTopic)
    else:
        return VideoManager.VideoManager(filename, fpsMultiplier, verticalFlip)


def main():
    global DEBUG
    global WAITKEY
    parser = ArgumentParser()
    args = parser.parse_args()
    DEBUG = args.debug
    WAITKEY = args.waitkey
    frame_all_led_on_id = 30
    frame_rolling_led_id = 750
    delayAccum = ValueAccumulator()
    if args.video:
        if not args.video_allon:
            args.video_allon = args.video
        video_manager = createDataManager(args.video_allon, 1.0, args.flip, args.image_topic)
        if not video_manager.isOpened():
            video_manager.close()
            print("Failed to open image sequence {}".format(args.video_allon))
            return
        if args.frame_all_led_on_id:
            frame_all_led_on_id = args.frame_all_led_on_id
        else:
            frame_all_led_on_id = int(round(video_manager.rate * args.frame_all_led_on))
        found, image_all_led = video_manager.frameAt(frame_all_led_on_id)
        video_manager.close()

        video_manager = createDataManager(args.video, 1.0, args.flip, args.image_topic)
        if not video_manager.isOpened():
            video_manager.close()
            print("Failed to open image sequence {}".format(args.video))
            return
        if args.frame_rolling_led_id:
            frame_rolling_led_id = args.frame_rolling_led_id
        else:
            frame_rolling_led_id = round(video_manager.rate * args.frame_rolling_led)
        found, image_rolling_led = video_manager.frameAt(frame_rolling_led_id)
        if not found:
            raise IOError("Rolling LED frame not found.")
        video_manager.close()
    elif args.frame_pair:
        image_all_led = cv2.imread(args.frame_pair[0])
        image_rolling_led = cv2.imread(args.frame_pair[1])
        frame_all_led_on_id = 0
        frame_rolling_led_id = 1

    image_roi = None
    if args.roi_txt:
        image_roi = ioUtilities.parseRoiTxt(args.roi_txt)
    elif args.roi and len(args.roi) == 4:
        image_roi = args.roi
    else:
        winname = "Please drag the bounding box, then press q to quit."
        boundingbox_widget = BoundingBoxWidget.BoundingBoxWidget(image_all_led, winname)
        while True:
            cv2.imshow(winname, boundingbox_widget.show_image())
            key = cv2.waitKey(1)

            # Close program with keyboard 'q' or 'Esc'
            if key == ord('q') or key ==  ord('Q') or key == 27:
                cv2.destroyAllWindows()
                break

        left = boundingbox_widget.image_coordinates[-2][0]
        top = boundingbox_widget.image_coordinates[-2][1]
        right = boundingbox_widget.image_coordinates[-1][0]
        bottom = boundingbox_widget.image_coordinates[-1][1]
        image_roi = [top, left, bottom, right]
        cv2.destroyAllWindows()

    if DEBUG:
        winname = "Original image with all LEDs on"
        drawing = image_all_led.copy()
        cv2.rectangle(drawing, (image_roi[1], image_roi[0]), (image_roi[3], image_roi[2]), (36, 255, 12), 2)
        cv2.imshow(winname, drawing)
        cv2.waitKey(WAITKEY)
        outputimgname = os.path.join(args.debug_dir, '{}_{:d}.jpg'.format(winname, frame_all_led_on_id))
        cv2.imwrite(outputimgname, drawing)


    outputfile = os.path.join(args.debug_dir, "line_delay_led.log")
    print('rolling shutter line delay output file: {}'.format(outputfile))
    stream = open(outputfile, 'a')
    stream.write(', '.join('{}={}'.format(k, v) for k, v in vars(args).items()))
    stream.write('\n')

    width = image_all_led.shape[1]
    height = image_all_led.shape[0]

    estimator = LineDelayEstimator(args.led_time, image_roi, args.method,
                                   args.blob_detector, args.angle_tol_deg, args.manual_thresh,
                                   not args.unlock_principal_point, args.debug_dir)

    estimator.estimate_projection_params(image_all_led, frame_all_led_on_id)
    if args.video:
        stream.write('#video: {}, image width {}, height {}\n'.format(args.video, width, height))
        stream.write('#id of the image with all LEDs on {:d}\n'.format(frame_all_led_on_id))
        stream.write("#minAreaRect 0 or convexHull 1? {} detector MSER 0 or "
                     "SimpleBlobDetector? {}\n".format(args.method, args.blob_detector))
        stream.write('#image id,band,side,line delay(us),refined line delay(us),height(px),elapsed time(sec)\n')
        video_manager = createDataManager(args.video, 1.0, args.flip, args.image_topic)

        found, image_rolling_led = video_manager.frameAt(frame_rolling_led_id)
        image_count = 0
        while found and image_count < args.maxframes:
            start = time.time()
            delays, refineddelays, metadata = estimator.compute_line_delay(
                image_rolling_led, int(video_manager.current_id) - 1)
            end = time.time()
            if len(delays):
                image_count += 1
                sizes = [x[2] for x in metadata]
                bestid = np.argmax(sizes)
                for i, l in enumerate(delays):
                    stream.write('{:d},{:d},{:d},{:.3f},{:.3f},{:.1f},{:.3f}\n'.format(
                        int(video_manager.current_id - 1), metadata[i][0], metadata[i][1], l * 1000, refineddelays[i] * 1000,
                        metadata[i][2], end - start))

                print("Image {}, best line delay {:.3f} us, after refinement {:.3f} us, "
                      "refined readout time {:.2f} ms. Elapsed time {} sec.".format(int(video_manager.current_id - 1),
                                                               delays[bestid] * 1000,
                                                               refineddelays[bestid] * 1000,
                                                               refineddelays[bestid] * height, end - start))
                delayAccum.append(delays[bestid])
            else:
                print("Failed to estimate line delay for image {}!".format(int(video_manager.current_id - 1)))
            cv2.destroyAllWindows()
            found, image_rolling_led = video_manager.nextFrame()
            stream.flush()
        video_manager.close()
        stream.write('Median line delay (us) median readout time (ms) #samples\n{}, {}, {}\n'.
                     format(delayAccum.median() * 1000, delayAccum.median() * height, delayAccum.count()))
        stream.close()
    elif args.frame_pair:
        stream.write('#image with all LEDs on: {}, image width {}, height {}\n'.format(args.frame_pair[0], width, height))
        stream.write('#image with rolling LEDs: {}\n'.format(args.frame_pair[1]))
        stream.write("#minAreaRect 0 or convexHull 1? {} detector MSER 0 or "
                     "SimpleBlobDetector? {}\n".format(args.method, args.blob_detector))
        stream.write('#image id,band,side,line delay(us),refined line delay(us),height(px),elapsed time(sec)\n')
        start = time.time()
        delays, refineddelays, metadata = estimator.compute_line_delay(
            image_rolling_led, 1)
        end = time.time()
        if len(delays):
            sizes = [x[2] for x in metadata]
            bestid = np.argmax(sizes)
            for i, l in enumerate(delays):
                stream.write('{},{:d},{:d},{:.3f},{:.3f},{:.1f},{:.3f}\n'.format(
                    1, metadata[i][0], metadata[i][1], l * 1000, refineddelays[i] * 1000, metadata[i][2], end-start))

            print("Image {}, best line delay by minAreaRect {:.3f} us, after refinement {:.3f} us, "
                  "refined readout time {:.2f} ms.".format(args.frame_pair[1],
                                                           delays[bestid] * 1000,
                                                           refineddelays[bestid] * 1000,
                                                           refineddelays[bestid] * height))
        else:
            print("Failed to estimate line delay for image {}!".format(args.frame_pair[1]))
        stream.flush()
        stream.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
