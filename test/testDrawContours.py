# https://www.geeksforgeeks.org/find-co-ordinates-of-contours-using-opencv-python/
# Python code to find the co-ordinates of
# the contours detected in an image.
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
for cnt in contours:
    r = cv2.minAreaRect(cnt)
    boxorig = cv2.boxPoints(r)
    box = np.int0(boxorig.round())
    cv2.drawContours(img2, [box], 0, 255, -1)
    cv2.drawContours(img2, [box], 0, 0, 4)

    for i, j in enumerate(box):
        x = j[0]
        y = j[1]

        # String containing the co-ordinates.
        string = str(x) + " " + str(y)

        if i == 0:
            # text on topmost co-ordinate.
            cv2.putText(img2, "Arrow tip", (x, y),
                        font, 0.5, (255, 0, 0))
        else:
            # text on remaining co-ordinates.
            cv2.putText(img2, string, (x, y),
                        font, 0.5, (0, 255, 0))

# Showing the final image.
cv2.imshow('image2', img2)

# Exiting the window if 'q' is pressed on the keyboard.
if cv2.waitKey(0) & 0xFF == ord('q'):
    cv2.destroyAllWindows()
