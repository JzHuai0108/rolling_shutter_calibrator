from DataManager import DataManager

import rosbag


class RosbagManager(DataManager):
    def __init__(self, filename, rate_multiplier=1.0, vflip=False, topic="/cam0/image_raw"):
        """

        :param video_filename:
        :param rate_multiplier:
        :param vflip: vertical flip the frames
        """
        self.bag = rosbag.Bag(filename, "r")
        self.flip = vflip
        self.bagname = filename

        # TODO(binliang): implement the below functions referring to
        # https://idorobotics.com/2021/03/08/extracting-ros-bag-files-to-python/

    def play(self):
        while self.cap.isOpened():
            status, frame = self.nextFrame()
            if not status:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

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
        self.current_id = frameId + 1
        return True, frame


    def isOpened(self):
        return self.bag is not None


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
        return True, frame

    def close(self):
        self.bag.close()
