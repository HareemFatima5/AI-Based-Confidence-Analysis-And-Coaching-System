"""Eye-gaze features from MediaPipe Face Landmarker normalized landmarks."""
import numpy as np

def extract_eye_gaze(landmarks, horizontal_threshold=0.25, vertical_threshold=0.35):
    specs = ((33, 133, (159, 145), (468, 469, 470, 471, 472)),
             (362, 263, (386, 374), (473, 474, 475, 476, 477)))
    offsets = []
    for a_idx, b_idx, lids, iris_ids in specs:
        a, b = landmarks[a_idx, :2], landmarks[b_idx, :2]
        top, bottom = landmarks[lids[0], :2], landmarks[lids[1], :2]
        iris = np.mean(landmarks[list(iris_ids), :2], axis=0)
        width = max(float(np.linalg.norm(b - a)), 1e-6)
        height = max(float(np.linalg.norm(bottom - top)), width * 0.08)
        offsets.append(((iris[0] - (a[0] + b[0]) / 2) / width,
                        (iris[1] - (top[1] + bottom[1]) / 2) / height))
    # Absolute mean is invariant to mirrored camera footage.
    gx = float(np.mean(np.abs([p[0] for p in offsets])))
    gy = float(np.mean(np.abs([p[1] for p in offsets])))
    return {"gaze_offset_x": gx, "gaze_offset_y": gy,
            "eye_contact_proxy": float(gx <= horizontal_threshold and gy <= vertical_threshold)}
