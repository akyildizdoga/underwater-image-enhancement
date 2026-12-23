"""
test_setup.py - Checks that Python and the required libraries
(OpenCV, NumPy, Matplotlib, scikit-image) are installed correctly.
"""

import cv2
import numpy as np
import matplotlib
import skimage

print("Underwater Image Enhancement Project")
print("Python environment is working!")
print("OpenCV:", cv2.__version__)
print("NumPy:", np.__version__)
print("Matplotlib:", matplotlib.__version__)
print("scikit-image:", skimage.__version__)
