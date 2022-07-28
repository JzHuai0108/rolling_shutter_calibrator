import cv2

import RosbagManager

def testRosbagManager():
    bagname = '/data/homebrew/line_delay_calib/azure-kinect/led.bag'
    bagManager = RosbagManager.RosbagManager(bagname, 1.0, False, '/rgb/image_raw/compressed')

    bagManager.play()

    status, frame = bagManager.frameAt(0)
    while status:
        cv2.imshow(frame)
        status, frame = bagManager.nextFrame()

    print(bagManager.isOpened())
    bagManager.close()
