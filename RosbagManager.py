from DataManager import DataManager

import rosbag
import math

import cv2
from cv_bridge import CvBridge
import numpy as np


class RosbagManager(DataManager):
    def __init__(self, filename, rate_multiplier=1.0, vflip=False, topic="/cam0/image_raw"):
        """

        :param bag_filename:
        :param rate_multiplier:
        :param vflip: vertical flip the frames
        """
        self.bag = rosbag.Bag(filename, "r")
        self.flip = vflip
        self.bagname = filename

        # TODO(binliang): implement the below functions referring to
        # https://idorobotics.com/2021/03/08/extracting-ros-bag-files-to-python/
        rate = 1000 
        rate *= rate_multiplier
        self.rate = rate
        self.interval_ms = int(math.floor(1000 / rate))

        self.bridge = CvBridge()
        self.topicname  = topic
        self.image_topic = self.bag.read_messages(topic)
        self.current_id = 0


    def play(self):
        while self.isOpened():
            status, frame = self.nextFrame()
            if not status:
                break

            if len(frame.shape)==3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame

            cv2.imshow('frame', gray)
            if cv2.waitKey(self.interval_ms) & 0xFF == ord('q'):
                break

    def frameAt(self, frameId):
        """
        :param frameId: zero based frame index in the bag
        :return: status, frame
        """
        self.image_topic = self.bag.read_messages(self.topicname)
        for k, b in enumerate(self.image_topic):
            if k==frameId:
                frame  = self.bridge.imgmsg_to_cv2(b.message, b.message.encoding)
                break

        if frameId > k:
            print('Cannot read frame at {} in the bag of frames {}.'.format(frameId, k+1))
            return False, None

        h, w = frame.shape[:2]
        if h > w:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if self.flip:
            frame = cv2.flip(frame, 0)
        self.current_id = frameId + 1
        return True, frame


    def isOpened(self):
        return self.bag is not None


    def nextFrame(self):
        while True:
            try:
                msg = self.image_topic.__next__()  #  msg: topic, message, timestamp
                # print(1)
                if not msg:
                    return False, None 
                # print(2)
                frame = self.bridge.imgmsg_to_cv2(msg.message, msg.message.encoding)
                # print(3)
                h, w = frame.shape[:2]
                if h > w:
                    frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

                if frame is None:
                    print('Empty frame, break the bag stream')
                    return False, None

                self.current_id += 1

                if self.flip:
                    frame = cv2.flip(frame, 0)
                return True, frame

            except StopIteration:
                return False, None 

    def close(self):
        self.bag.close()
