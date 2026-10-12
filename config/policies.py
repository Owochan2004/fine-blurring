# config/policies.py

DEFAULT_POLICY = {
    # 0: person, 62: tv/monitor, 63: laptop, 67: cell phone, 73: book/document
    "target_classes": [0, 62, 63, 67, 73],
    "filter_type": "blur",              # 'blur' o 'pixelate'
    "blur_kernel": 31,                  # Impar
    "pixelate_scale": 0.06,             # Factor de submuestreo
    "conf_threshold": 0.45              # Umbral theta_conf de la Tabla 20
}