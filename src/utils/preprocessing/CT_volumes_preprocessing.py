import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
import pandas as pd
import pydicom
import numpy as np
from pydicom.multival import MultiValue
import torch
import torch.nn.functional as F
import cv2
from parse_config import ConfigParser
from typing import Tuple
from scipy.ndimage import binary_erosion, binary_dilation, label, binary_opening
def apply_window(image, WL, WW):
    """
    Apply windowing to a CT image tensor based on Window Level (WL) and Window Width (WW).
    Assumes image is in Hounsfield Units (HU).
    Returns values normalized to [0, 1].
    """
    lower = WL - WW/2
    upper = WL + WW/2
    clipped = np.clip(image, lower, upper)
    return (clipped - lower) / (upper - lower)

def apply_lung_mask(hu_image):
    """Simple threshold-based lung mask"""
    lung_mask = (hu_image > -1000) & (hu_image < -300)

    # Optional: remove small specks using morphological operations
    lung_mask = binary_opening(lung_mask, iterations=1)
    lung_mask = binary_dilation(binary_erosion(lung_mask, iterations=2), iterations=2)

    '''
    # Keep only largest connected component in each slice (optional)
    for i in range(lung_mask.shape[0]):
        labeled, num = label(lung_mask[i])
        if num > 0:
            counts = np.bincount(labeled.flat)[1:]
            top2_idx = np.argsort(counts)[-2:] + 1  # add 1 to skip background
            largest = np.isin(labeled, top2_idx)
            lung_mask[i] = largest
    '''
    return lung_mask

# NOT IN USE
def find_lung_bounding_box(slice_image: np.ndarray) -> Tuple[int, int, int, int]:

    image = np.array(slice_image, dtype=np.float64)  # Ensure it's in the correct format
    image = cv2.convertScaleAbs(image, alpha=255.0 / np.max(image))
    # Convert image to grayscale
    #gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(image, (5, 5), 0)

    # Apply Otsu thresholding to get a binary image
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Invert the thresholded image so that the lungs are white
    thresh = cv2.bitwise_not(thresh)

    # Find contours in the thresholded image
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        raise ValueError("No contours found")

    # Get the largest contour, assuming it's the lung area
    largest_contour = max(contours, key=cv2.contourArea)

    # Get the bounding box around the largest contour
    x, y, w, h = cv2.boundingRect(largest_contour)

    return x, y, w, h

def crop_cancer_area(slice_image: np.ndarray, bounding_box) -> np.ndarray:
    # Find the bounding box around the lungs
    x1, y1, x2, y2 = int(bounding_box[0]), int(bounding_box[1]), int(bounding_box[2]), int(bounding_box[3])
    # Crop the image based on the bounding box
    cropped_image = slice_image[y1:y2, x1:x2]

    return cropped_image

def crop_lung_area(slice_image: np.ndarray) -> np.ndarray:
    # Find the bounding box around the lungs
    x, y, w, h = find_lung_bounding_box(slice_image)

    # Crop the image based on the bounding box
    cropped_image = slice_image[y:y + h, x:x + w]

    return cropped_image

# NOT IN USE
def center_crop(image, target_size):
    """
    Center crops an image to the target size.

    Parameters:
        image (numpy array): The input image (H, W, C).
        target_size (int, int): Desired (width, height) after cropping.

    Returns:
        Cropped image (numpy array)
    """
    h, w = image.shape
    new_w, new_h = target_size

    # Compute the center coordinates
    start_x = (w - new_w) // 2
    start_y = (h - new_h) // 2

    # Crop the image
    cropped_image = image[start_y:start_y + new_h, start_x:start_x + new_w]

    return cropped_image

# Define a function for processing Window values
def process_window_value(dicom_data, attribute, default):
    value = getattr(dicom_data, attribute, default)
    if isinstance(value, (list, tuple, MultiValue)):  # Handle case where value is an array
        return float(value[-1])  # Return the last element
    return float(value)  # Return the single value


def load_dicom_volume(slices_paths, bounding_boxes, config: ConfigParser):
    """
    Loads a 3D volume from a series of DICOM images.

    Args:
    slices_paths (str): The column of the dataframe with the path of the slices with a corresponding xml files

    Returns:
    np.ndarray: A 3D numpy array containing the DICOM images as slices.
    """


    slices = []
    for dicom_file_idx in range(len(dicom_files)):
        dicom_data = pydicom.dcmread(dicom_files[dicom_file_idx])


    return volume


