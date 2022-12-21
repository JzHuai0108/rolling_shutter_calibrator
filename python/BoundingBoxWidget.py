import cv2


class BoundingBoxWidget(object):
    def __init__(self, image, winname):
        self.original_image = image
        self.downscale = 1
        h, w = image.shape[:2]
        while w > 1920:
            self.original_image = cv2.pyrDown(self.original_image, dstsize=(w // 2, h // 2))
            h, w = self.original_image.shape[:2]
            self.downscale = self.downscale * 2

        self.clone = self.original_image.copy()
        self.winname = winname
        cv2.namedWindow(winname)
        cv2.setMouseCallback(winname, self.extract_coordinates)

        # Bounding box reference points
        self.image_coordinates = []

    def extract_coordinates(self, event, x, y, flags, parameters):
        # Record starting (x,y) coordinates on left mouse button click
        if event == cv2.EVENT_LBUTTONDOWN:
            self.image_coordinates = [(x, y)]

        # Record ending (x,y) coordintes on left mouse button release
        elif event == cv2.EVENT_LBUTTONUP:
            if x == self.image_coordinates[-1][0] and y == self.image_coordinates[-1][1]:
                self.image_coordinates = []
                return
            self.image_coordinates.append((x, y))
            print(
                'roi(top left bottom right): {} {} {} {}'.format(self.image_coordinates[0][1] * self.downscale,
                                                                 self.image_coordinates[0][0] * self.downscale,
                                                                 self.image_coordinates[1][1] * self.downscale,
                                                                 self.image_coordinates[1][0] * self.downscale))
            # print('x,y,w,h : ({}, {}, {}, {})'.format(self.image_coordinates[0][0], self.image_coordinates[0][1],
            #                                           self.image_coordinates[1][0] - self.image_coordinates[0][0],
            #                                           self.image_coordinates[1][1] - self.image_coordinates[0][1]))

            # Draw rectangle
            self.clone =  self.original_image.copy()
            cv2.rectangle(self.clone, self.image_coordinates[0], self.image_coordinates[1], (36, 255, 12), 2)
            cv2.imshow(self.winname, self.clone)

        # Clear drawing boxes on right mouse button click
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.clone = self.original_image.copy()

    def get_image_roi(self):
        left = self.image_coordinates[-2][0] * self.downscale
        top = self.image_coordinates[-2][1] * self.downscale
        right = self.image_coordinates[-1][0] * self.downscale
        bottom = self.image_coordinates[-1][1] * self.downscale
        return [top, left, bottom, right]

    def show_image(self):
        return self.clone
