import cv2


class BoundingBoxWidget(object):
    def __init__(self, image, winname):
        self.original_image = image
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
                'roi(top left bottom right): {} {} {} {}'.format(self.image_coordinates[0][1], self.image_coordinates[0][0],
                                                            self.image_coordinates[1][1], self.image_coordinates[1][0]))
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

    def show_image(self):
        return self.clone
