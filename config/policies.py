# config/policies.py
DEFAULT_POLICY = {
    "target_classes": [0, 1, 2, 3],  # 0: screen, 1: document, 2: credential, 3: face
    "conf_threshold": 0.34,
    "class_thresholds": {
        0: 0.33,  # screen (S-01): baja levemente para captar pantallas de celular
        1: 0.25,  # document (S-02)
        2: 0.20,  # credential (S-03): rescata tarjetas inclinadas
        3: 0.34,  # face (S-04)
    },
    "class_hold_frames": {
        0: 5,     # ~165 ms para pantallas
        1: 7,     # ~230 ms para hojas en movimiento
        2: 8,     # ~265 ms para tarjetas pequeñas en mano
        3: 5,     # ~165 ms para rostros
    },
    "hysteresis_ratio": 0.70,
    "filter_type": "pixelate",
    "blur_kernel": 31,
    "pixelate_scale": 0.06,
    "dilate_px": 11,
}