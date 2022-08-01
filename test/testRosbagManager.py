import cv2

import RosbagManager

def testRosbagManager():
    bagname = '/Seagate2TB/jhuai/data/homebrew/line_delay_calib/azure-kinect/led.bag'
    bagManager = RosbagManager.RosbagManager(bagname, 1.0, False, '/rgb/image_raw/compressed')

    bagname = '/docker/AzureKinect_ws/desktop_720p.bag'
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
