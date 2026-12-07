"""Facial movement action features from MediaPipe blendshape scores."""

ACTION_NAMES = (
    "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
    "jawOpen", "browInnerUp", "browDownLeft", "browDownRight",
    "browOuterUpLeft", "browOuterUpRight", "eyeBlinkLeft", "eyeBlinkRight",
    "eyeSquintLeft", "eyeSquintRight",
)

def extract_facial_expressions(blendshapes):
    """Return observable action coefficients; these are not emotion labels."""
    return {name: float(blendshapes.get(name, 0.0)) for name in ACTION_NAMES}
