import os

import cv2

import RosbagManager

def testRosbagManager():
    # Supply a local recording; keep private datasets outside the repository.
    bagname = os.environ['ROLLING_SHUTTER_TEST_BAG']
    bagManager = RosbagManager.RosbagManager(bagname, 1.0, False, '/rgb/image_rect_color')

    bagManager.play()

    status, frame = bagManager.frameAt(0)
    assert bagManager.isOpened()
    while status:
        cv2.imshow('frame', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        status, frame = bagManager.nextFrame()

    bagManager.close()
