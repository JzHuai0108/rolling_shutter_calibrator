import BoundingBoxWidget

import RosbagManager
import VideoManager

import sys
import argparse
import os

import cv2

def parse_args():
    parser = argparse.ArgumentParser(
        description='Draw roi of LED panel when all leds on.')

    parser.add_argument('-v',
                        '--video',
                        help='Path to the LED panel video or rosbag.')
    parser.add_argument('-f',
                        '--flip',
                        action='store_true',
                        help='vertical flip the images?')
            
    parser.add_argument(
                        '--image_topic', default="/cam0/image_raw",
                        help='Image topic in the rosbag (default: %(default)s).')

    parser.add_argument(
                        '--frame_all_led_on',
                        type=float,
                        default=1.0,
                        help='Time of a frame with all LEDs on in the video. (default: %(default)s)')

    parser.add_argument('--output_roi',
                        default="ROI.txt",
                        help='ROI output file %(default)s')

    if len(sys.argv) < 2:
        msg = 'Example usage: {} --video /dataset/' \
               'IMG_2805.avi' \
                '--image_topic /cam0/image_raw'\
               '--outpath /dataset/ROI.txt\n'. \
            format(sys.argv[0])

        print(msg)
        parser.print_help()
        sys.exit(1)

    parsed = parser.parse_args()
    return parsed

def createDataManager(filename, fpsMultiplier, verticalFlip, imageTopic):
    if filename.endswith('.bag'):
        return RosbagManager.RosbagManager(filename, fpsMultiplier, verticalFlip, imageTopic)
    else:
        return VideoManager.VideoManager(filename, fpsMultiplier, verticalFlip)

def parseRoiTxt(roi_txt):
    roi = None
    with open(roi_txt, 'r') as s:
        for l in s:
            elems = l.split(' ')
            assert len(elems) == 4
            return [int(elems[0]), int(elems[1]), int(elems[2]), int(elems[3])]


def main():
    # parseArgs: refer to interpret line delay.py
    # args include: 1, video or bag filename,
    # 2, time of the frame within the video or bagfile,
    # 3, and output file, ie, roi.txt

    # read the video or bag at frame time
    # show the frame with BoundingBoxWidget
    # interactively draw the roi
    # save the four numbers of ROI to the output file
    args = parse_args()

    if args.video:
        video_manager = createDataManager(args.video, 1.0, args.flip, args.image_topic)
        if not video_manager.isOpened():
            video_manager.close()
            print("Failed to open image sequence {}".format(args.video))
            return

        frame_all_led_on_id = round(video_manager.rate * args.frame_all_led_on)
   
        found, image_all_led = video_manager.frameAt(frame_all_led_on_id)
        print(found)
        video_manager.close()
    else:
        print("No input Video or Rosbag!!")
        return

    winname = "Please drag the bounding box, then press q to quit."
    if os.path.isfile(args.output_roi):
        roi = parseRoiTxt(args.output_roi)
        cv2.rectangle(image_all_led, (roi[1],roi[0]), (roi[3],roi[2]), (36, 255, 12), 2)
        cv2.imshow(winname, image_all_led)
        cv2.waitKey(3000)
    else:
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
        roi = [top, left, bottom, right]

        with open(args.output_roi, 'w') as stream:
            stream.write("{} {} {} {}\n".format(top, left, bottom, right))

    cv2.destroyAllWindows()

    pass


if __name__ == '__main__':
    main()
