"""Approximate yaw, pitch and roll from Face Landmarker landmarks."""
import cv2
import numpy as np

LANDMARK_IDS = (1, 152, 33, 263, 61, 291)
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0), (0.0, -63.6, -12.5), (-43.3, 32.7, -26.0),
    (43.3, 32.7, -26.0), (-28.9, -28.9, -24.1), (28.9, -28.9, -24.1),
], dtype=np.float64)

def extract_head_pose(landmarks, width, height):
    image_points = np.asarray([(landmarks[i, 0] * width, landmarks[i, 1] * height)
                               for i in LANDMARK_IDS], dtype=np.float64)
    focal = float(width)
    camera = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype=np.float64)
    ok, rotation, _ = cv2.solvePnP(MODEL_POINTS, image_points, camera,
                                   np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return {}
    matrix, _ = cv2.Rodrigues(rotation)
    x_deg, y_deg, z_deg = (float(v) for v in cv2.RQDecomp3x3(matrix)[0])
    return {"pitch_deg": x_deg, "yaw_deg": y_deg, "roll_deg": z_deg}
