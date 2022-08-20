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
        rate = 25
        rate *= rate_multiplier
        self.rate = rate
        self.interval_ms = int(math.floor(1000 / rate))
        self.current_id = 0

        self.bridge = CvBridge()
        self.topicname  = topic
        self.image_topic = self.bag.read_messages(topic)

        # bundle = next(self.image_topic)
        # startFrame = bundle.message
        # numFrames = 1
        # while True:
        #     try:
        #         bundle = next(self.image_topic)
        #         if not bundle:
        #                 break
        #         else:
        #             lastFrame = bundle.message
        #             numFrames += 1
        #     except StopIteration:
        #         break
        
        # startTime = startFrame.header.stamp
        # endTime = lastFrame.header.stamp
        # duration = endTime - startTime
        # print('frames {}'.format(numFrames))
        # self.rate = numFrames / duration.to_sec()
        # print('rate {}'.format(self.rate))


    def play(self):
        while self.isOpened():
            status, frame = self.nextFrame()
            if not status:
                break

            cv2.imshow('frame', frame)
            if cv2.waitKey(self.interval_ms) & 0xFF == ord('q'):
                break

    def frameAt(self, frameId):
        """
        :param frameId: zero based frame index in the bag
        :return: status, frame
        """
        self.image_topic = self.bag.read_messages(self.topicname)
        frame = None
        for k, b in enumerate(self.image_topic):
            if k==frameId:
                frame = self.convertMessageToMat(b.topic, b.message)
                break

        if frame is None:
            print('Cannot read frame at {} in the bag {} topic {}.'.format(frameId, self.bagname, self.topicname))
            return False, None

        h, w = frame.shape[:2]
        if h > w:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if self.flip:
            frame = cv2.flip(frame, 0)
        self.current_id = int(frameId + 1)
        return True, frame


    def isOpened(self):
        return self.bag is not None


    def convertMessageToMat(self, topic, msg):
        bridge = CvBridge()
        try:
            if msg.format.find("jpeg") != -1:
                if msg.format.find("8") != -1 and (
                        msg.format.find("rgb") != -1 or msg.format.find("bgr") != -1 or msg.format.find("bgra") != -1):
                    np_arr = np.fromstring(msg.data, np.uint8)
                    cv_image = cv2.imdecode(np_arr, cv2.IMREAD_ANYCOLOR)
                    return cv_image
                elif msg.format.find("mono8") != -1:
                    np_arr = np.fromstring(msg.data, np.uint8)
                    cv_image = cv2.imdecode(np_arr, cv2.IMREAD_GRAYSCALE)
                    return cv_image
                elif msg.format.find("16UC1") != -1:
                    np_arr = np.fromstring(msg.data, np.uint16)
                    cv_image = cv2.imdecode(np_arr, cv2.IMREAD_ANYDEPTH)
                    return cv_image
                else:
                    print('unsupported jpeg format:', msg.format, '.', topic)
                    return None
            else:
                print('unsupported format:', msg.format, '.', topic)
                return None

        # has no attribute 'format'
        except AttributeError:
            try:
                pix_fmt = None
                if msg.encoding.find("mono8") != -1 or msg.encoding.find("8UC1") != -1:
                    pix_fmt = "gray"
                    cv_image = bridge.imgmsg_to_cv2(msg, "bgr8")
                elif msg.encoding.find("bgra") != -1:
                    pix_fmt = "bgra"
                    cv_image = bridge.imgmsg_to_cv2(msg, "bgr8")
                elif msg.encoding.find("bgr8") != -1:
                    pix_fmt = "bgr24"
                    cv_image = bridge.imgmsg_to_cv2(msg, "bgr8")
                elif msg.encoding.find("bggr8") != -1:
                    pix_fmt = "bayer_bggr8"
                    cv_image = bridge.imgmsg_to_cv2(msg, "bayer_bggr8")
                elif msg.encoding.find("rggb8") != -1:
                    pix_fmt = "bayer_rggb8"
                    cv_image = bridge.imgmsg_to_cv2(msg, "bayer_rggb8")
                elif msg.encoding.find("rgb8") != -1:
                    pix_fmt = "rgb24"
                    cv_image = bridge.imgmsg_to_cv2(msg, "bgr8")
                elif msg.encoding.find("16UC1") != -1:
                    pix_fmt = "gray16le"
                    msg.encoding = 'mono16'
                    cv_image = bridge.imgmsg_to_cv2(msg, "mono16")
                else:
                    print('unsupported encoding:', msg.encoding, topic)
                if pix_fmt:
                    return cv_image

            except AttributeError:
                # maybe theora packet
                # theora not supported
                print("Could not handle this format. Maybe thoera packet? theora is not supported.")
                return None


    def nextFrame(self):
        while True:
            try:
                bundle = next(self.image_topic)
                if not bundle:
                    return False, None
                frame = self.convertMessageToMat(bundle.topic, bundle.message)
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
