"""Lane detector: YOLOP preprocessing, inference helpers, and post-processing."""

import cv2
import numpy as np


def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    """Resize image with unchanged aspect ratio using padding.

    Args:
        img: Input image (H, W, C) in BGR/grayscale.
        new_shape: Target size (width, height).
        color: Padding fill color (BGR).

    Returns:
        Tuple (padded_img, ratio, (dw, dh)) where ratio = new_h / old_h
        and (dw, dh) are the padding amounts.
    """
    shape = img.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    img = cv2.copyMakeBorder(
        img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return img, r, (dw, dh)


def preprocess_for_yolop(img_rgb):
    """Convert RGB image to YOLOP input tensor (NCHW, normalized).

    Args:
        img_rgb: RGB image (H, W, 3), uint8, already letterboxed to (640, 640).

    Returns:
        numpy array of shape (1, 3, 640, 640), dtype float32.
    """
    img_norm = img_rgb.astype(np.float32) / 255.0
    img_norm = (img_norm - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    img_norm = img_norm.astype(np.float32)
    img_tensor = img_norm.transpose(2, 0, 1)
    img_tensor = np.expand_dims(img_tensor, axis=0)
    return img_tensor


def create_roi_mask(width, height, top_ratio=0.63, top_left=0.40,
                     top_right=0.60, bottom_left=0.16, bottom_right=0.90):
    """Create trapezoid ROI mask for near-range lane clipping (p63 region).

    Args:
        width: Frame width in pixels.
        height: Frame height in pixels.
        top_ratio: Height ratio where trapezoid narrows (default 0.63).
        top_left: Width ratio at top-left narrow point.
        top_right: Width ratio at top-right narrow point.
        bottom_left: Width ratio at bottom-left.
        bottom_right: Width ratio at bottom-right.

    Returns:
        Binary mask (height, width) of type uint8, 255 inside ROI.
    """
    roi_pts = np.array(
        [[
            (int(width * bottom_left), height),
            (int(width * top_left), int(height * top_ratio)),
            (int(width * top_right), int(height * top_ratio)),
            (int(width * bottom_right), height),
        ]],
        dtype=np.int32,
    )
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, roi_pts, 255)
    return mask


def extract_lane_mask(output):
    """Extract binary lane mask from YOLOP model output.

    Handles both 2-channel (softmax) and 1-channel (sigmoid) outputs.

    Args:
        output: numpy array from YOLOP, typically shape (1, C, H, W).

    Returns:
        Boolean mask of shape (H, W), True where lane is detected.
    """
    lane_seg_out = output[0]
    if lane_seg_out.shape[0] == 2:
        mask = lane_seg_out[1, :, :] > lane_seg_out[0, :, :]
    else:
        mask = lane_seg_out[0, :, :] > 0.5
    return mask


def remove_padding_and_resize(mask, dw, dh, original_width, original_height):
    """Crop letterbox padding and resize mask to original frame size.

    Args:
        mask: Binary mask (H, W) from YOLOP output, typically (640, 640).
        dw: Horizontal padding amount.
        dh: Vertical padding amount.
        original_width: Original frame width.
        original_height: Original frame height.

    Returns:
        Resized mask of shape (original_height, original_width), dtype uint8.
    """
    mask_h, mask_w = mask.shape[:2]
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    cropped = mask[top : mask_h - bottom, left : mask_w - right]
    resized = cv2.resize(
        cropped.astype(np.uint8),
        (original_width, original_height),
        interpolation=cv2.INTER_NEAREST,
    )
    return resized
