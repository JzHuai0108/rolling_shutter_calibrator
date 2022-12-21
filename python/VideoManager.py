#!/usr/bin/env python3
from DataManager import DataManager

import math
import cv2


class VideoManager(DataManager):
    def __init__(self, video_filename, rate_multiplier=1.0, vflip=False):
        """

        :param video_filename:
        :param rate_multiplier:
        :param vflip: vertical flip the frames
        """
        self.cap = cv2.VideoCapture(video_filename)
        self.flip = vflip
        rate = self.cap.get(cv2.CAP_PROP_FPS)
        width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print("video frame rate {} w {} h {} in {}".format(rate, width, height, video_filename))
        if rate < 5:
            rate = 25
        rate *= rate_multiplier
        self.rate = rate
        self.interval_ms = int(math.floor(1000 / rate))

        start_id = 0
        finish_id = 1e6
        self.cap.set(cv2.CAP_PROP_POS_FRAMES,
                start_id)  # start from start_id, 0 based index
        if finish_id == -1:
            finish_id = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) - 1)
        else:
            finish_id = min(finish_id, int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) - 1))
        print('video frame start index {} finish index {}.'.format(start_id, finish_id))
        self.finish_id = int(finish_id)
        self.current_id = int(start_id)
        self.downscale = False
        if width > 1920:
            self.downscale = True

    def play(self):
        while self.cap.isOpened():
            status, frame = self.nextFrame()
            if not status:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape[:2]
            if self.downscale:
                gray = cv2.pyrDown(gray, dstsize=(w // 2, h // 2))
            cv2.imshow('frame', gray)
            if cv2.waitKey(self.interval_ms) & 0xFF == ord('q'):
                break

    def frameAt(self, frameId):
        """

        :param frameId: zero based frame index in the video
        :return: status, frame
        """
        if frameId > self.finish_id:
            print('Cannot read frame at {} in the video of frames {}.'.format(frameId, self.finish_id + 1))
            return False, None
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frameId)
        ret, frame = self.cap.read()
        h, w = frame.shape[:2]
        if h > w:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if self.flip:
            frame = cv2.flip(frame, 0)
        h, w = frame.shape[:2]
        if self.downscale:
            frame = cv2.pyrDown(frame, dstsize=(w // 2, h // 2))
        self.current_id = frameId + 1
        return True, frame


    def isOpened(self):
        return self.cap.isOpened()


    def nextFrame(self):
        video_frame_id = self.cap.get(cv2.CAP_PROP_POS_FRAMES)
        if video_frame_id != self.current_id:
            print("Expected frame id {} and actual one in video {} differ.".
                  format(self.current_id, video_frame_id))
            print("Likely reached end of video file. Note finish_id {}".format(
                self.finish_id))
            return False, None

        # time_frame= cap.get(cv2.CAP_PROP_POS_MSEC)/1000.0
        # print('currentFrameId {} and timestamp in video {:.9f}'.
        # format(current_id, time_frame))
        _, frame = self.cap.read()
        h, w = frame.shape[:2]
        if h > w:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

        if frame is None:
            print('Empty frame, break the video stream')
            return False, None

        self.current_id += 1
        if self.current_id > self.finish_id:
            print('Exceeding finish_id %d' % self.finish_id +
                  ', break the video stream')
            return False, None
        if self.flip:
            frame = cv2.flip(frame, 0)
        h, w = frame.shape[:2]
        if self.downscale:
            frame = cv2.pyrDown(frame, dstsize=(w // 2, h // 2))
        return True, frame

    def close(self):
        self.cap.release()
        cv2.destroyAllWindows()
