# https://www.geeksforgeeks.org/find-co-ordinates-of-contours-using-opencv-python/
# Python code to find the co-ordinates of
# the contours detected in an image.
# Python2 and python3 have different notations for the ordering of the box points of the min area rect.

import numpy as np
import cv2


def angle_from_right(deg):
    return min(deg % 90, 90 - (deg % 90))


# Reading image
font = cv2.FONT_HERSHEY_COMPLEX
img2 = cv2.imread('../data/shapes.jpg', cv2.IMREAD_COLOR)

# Reading same image in another 
# variable and converting to gray scale.
img = cv2.imread('../data/shapes.jpg', cv2.IMREAD_GRAYSCALE)

# Converting image to a binary image
# ( black and white only image).
_, threshold = cv2.threshold(img, 110, 255, cv2.THRESH_BINARY)

# Detecting contours in image.
contours, hierarchy = cv2.findContours(threshold, cv2.RETR_TREE,
                                       cv2.CHAIN_APPROX_SIMPLE)[-2:]

# Going through every contours found in the image.
for ci, cnt in enumerate(contours):
    r = cv2.minAreaRect(cnt)
    boxorig = cv2.boxPoints(r)
    box = np.int0(boxorig.round())
    cv2.drawContours(img2, [box], 0, 255, -1)
    cv2.drawContours(img2, [box], 0, 0, 4)

    cv2.putText(img2, 'box ' + str(ci), (int(r[0][0]), int(r[0][1])),
                font, 0.5, (255, 255, 255))
    print('rect {}: {}'.format(ci, r))
    for i, j in enumerate(box):
        x = j[0]
        y = j[1]

        # String containing the co-ordinates.
        string = str(i) + ':' + str(x) + "," + str(y)

        cv2.putText(img2, string, (x, y),
                    font, 0.5, (0, 255, 0))

# Showing the final image.
cv2.imshow('Indexed minarearect corners', img2)

# Exiting the window if 'q' is pressed on the keyboard.
if cv2.waitKey(0) & 0xFF == ord('q'):
    cv2.destroyAllWindows()
