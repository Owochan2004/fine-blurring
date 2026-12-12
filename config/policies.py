# config/policies.py
DEFAULT_POLICY = {
    "target_classes": [0, 1, 2, 3],  # 0: screen, 1: document, 2: credential, 3: face
    "conf_threshold": 0.34,
    "class_thresholds": {
        0: 0.33,  # S-01: Pantallas y monitores
        1: 0.25,  # S-02: Documentos físicos y carpetas
        2: 0.20,  # S-03: Tarjetas y credenciales
        3: 0.34,  # S-04: Rostros humanos
    },
    "class_hold_frames": {
        0: 5,
        1: 7,
        2: 8,
        3: 5,
    },
    "hysteresis_ratio": 0.70,
    "filter_type": "solid",          # Operador predeterminado Eq. 19: relleno sólido opaco (C0 = 0)
    "mask_geometry": "polygon",      # "polygon" (Propuesta P1) | "bbox" (Baseline B3)
    "blur_sigma": 15.0,              # Eq. 19: desenfoque gaussiano isotrópico (sigma = 15)
    "pixelate_block": 16,            # Eq. 19: pixelado adaptativo por bloques (N = 16 px)
    "dilate_px": 11,
}