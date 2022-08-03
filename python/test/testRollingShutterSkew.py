#!/usr/bin/env python
import glob

import cv2
import numpy as np
import BlobDetector
import kNearestNeighbor

# def testVideoManager():
#     video = '../data/movie.mp4'
#     video_manager = VideoManager.VideoManager(video)
#     video_manager.play()
#     video_manager.close()


def testRollingShutterSkew():
    dir_name = '../data/'
    frame_files = glob.glob('%s/*.png' % dir_name)
    expectedBlobDist = [60, 55, 55, 55, 55, 55, 55, 55, 55, 55, 55]
    for image_index, image_name in enumerate(frame_files):
        if image_index != 2:
            continue
        img = cv2.imread(image_name)
        img = BlobDetector.android_image_to_opencv_image(img)

        blobs = BlobDetector.find_blobs(img)
        centers = np.zeros((len(blobs), 2), dtype=np.float32)
        for index, c in enumerate(blobs):
            centers[index, 0] = c.pt[0]
            centers[index, 1] = c.pt[1]
        blobDist = expectedBlobDist[image_index]
        coordinates, _ = kNearestNeighbor.assignCoordinatesToPoints(centers, blobDist)
        kNearestNeighbor.drawCoordinates(blobs, coordinates, img, -1)
