import argparse
import copy
from pathlib import Path
import cv2
import numpy as np

from config.policies import DEFAULT_POLICY
from core.detector import InstanceSegmenter
from core.masker import apply_selective_mask
from core.pipeline import resolve_model_path

NOMBRES_CLASE = {
    0: "Pantalla(S-01)",
    1: "Documento(S-02)",
    2: "Credencial(S-03)",
    3: "Rostro(S-04)",
}


def buscar_mejores_frames(
    images_dir: Path,
    segmenter: InstanceSegmenter,
    conf: float,
    excluir_rostros: bool = False,
) -> list[tuple[int, Path, list[int]]]:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    imagenes = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in exts])
    if not imagenes:
        raise FileNotFoundError(f"No hay imágenes en {images_dir}")

    candidatos = []
    for img_path in imagenes:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        segmenter._tracks.clear()
        segmenter.infer(frame, target_classes=[0, 1, 2, 3], conf_thresh=conf)
        clases_det = sorted({tr.cls_id for tr in segmenter._tracks})

        if not clases_det:
            continue
        if excluir_rostros and 3 in clases_det:
            continue

        # Priorizar imágenes donde detecte múltiples clases distintas y aparezcan docs (1) o credenciales (2)
        tiene_doc_o_cred = bool(set(clases_det) & {1, 2})
        tiene_pantalla_o_rostro = bool(set(clases_det) & {0, 3})
        score = (
            len(clases_det) * 20
            + len(segmenter._tracks) * 2
            + (25 if tiene_doc_o_cred else 0)
            + (15 if (tiene_doc_o_cred and tiene_pantalla_o_rostro) else 0)
        )
        candidatos.append((score, img_path, clases_det))

    candidatos.sort(key=lambda x: x[0], reverse=True)
    return candidatos


def etiquetar(img: np.ndarray, titulo: str, subtitulo: str) -> np.ndarray:
    out = img.copy()
    w = out.shape[1]
    cv2.rectangle(out, (0, 0), (w, 54), (18, 18, 18), -1)
    cv2.putText(out, titulo, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 200), 2)
    cv2.putText(out, subtitulo, (14, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1)
    return out


def aplicar_barra_editorial_ojos(frame: np.ndarray, tracks) -> np.ndarray:
    """Coloca una barra negra solo sobre la franja ocular en B1_Raw para proteger identidad en publicación."""
    out = frame.copy()
    for tr in tracks:
        if tr.cls_id == 3:
            x1, y1, x2, y2 = tr.box
            h_box = y2 - y1
            eye_y1 = y1 + int(h_box * 0.25)
            eye_y2 = y1 + int(h_box * 0.48)
            cv2.rectangle(out, (x1, eye_y1), (x2, eye_y2), (0, 0, 0), -1)
    return out


def main():
    parser = argparse.ArgumentParser(description="Genera cuadrícula 2x2 para la Sección 4.3.2")
    parser.add_argument("--image", default="", help="Ruta a una imagen específica de test")
    parser.add_argument("--model", default="weights/best.engine", help="Ruta al modelo (.engine/.onnx/.pt)")
    parser.add_argument("--out", default="figuras/evidencia_visual_p1.png", help="Ruta de salida")
    parser.add_argument("--no-faces", action="store_true", help="Elegir toma sin rostros (solo pantallas/docs/credenciales)")
    parser.add_argument("--censor-raw-face", action="store_true", help="Poner barra editorial en ojos en B1_Raw")
    args = parser.parse_args()

    segmenter = InstanceSegmenter(model_path=resolve_model_path(args.model))
    conf = float(DEFAULT_POLICY.get("conf_threshold", 0.34))
    test_imgs = Path("datasets/privacy_seg/images/test")

    if args.image:
        img_path = Path(args.image)
    else:
        candidatos = buscar_mejores_frames(test_imgs, segmenter, conf, excluir_rostros=args.no_faces)
        if not candidatos:
            raise RuntimeError("No se encontraron frames con detecciones válidas.")
        print("\n[*] Top 5 imágenes de test con mayor variedad de clases detectadas:")
        for idx, (sc, p, cls_list) in enumerate(candidatos[:5], 1):
            nombres = ", ".join(NOMBRES_CLASE[c] for c in cls_list)
            print(f"    {idx}. {p.name} -> [{nombres}] (score={sc})")
        img_path = candidatos[0][1]

    print(f"\n[*] Generando evidencia con: {img_path}")
    frame = cv2.imread(str(img_path))
    if frame is None:
        raise RuntimeError(f"No se pudo leer la imagen: {img_path}")

    # Inferencia limpia para P1_Solid y referencia de tracks
    segmenter._tracks.clear()
    pol_solid = copy.deepcopy(DEFAULT_POLICY)
    pol_solid["target_classes"] = [0, 1, 2, 3]
    pol_solid["filter_type"] = "solid"
    boxes_all, masks_all = segmenter.infer(frame, target_classes=[0, 1, 2, 3], conf_thresh=conf)
    tracks_all = list(segmenter._tracks)

    # 1. B1_Raw
    raw_base = aplicar_barra_editorial_ojos(frame, tracks_all) if args.censor_raw_face else frame
    b1 = etiquetar(raw_base, "B1_Raw", "Flujo original sin sanitizacion (fuga visual total)")

    # 2. B2_GlobalBlur
    blur_global = cv2.GaussianBlur(frame, (0, 0), sigmaX=21.0)
    b2 = etiquetar(blur_global, "B2_GlobalBlur", "Desenfoque global (destruye utilidad operativa)")

    # 3. B4_FacesOnly
    segmenter._tracks.clear()
    pol_faces = copy.deepcopy(DEFAULT_POLICY)
    pol_faces["target_classes"] = [3]
    pol_faces["filter_type"] = "blur"
    boxes_f, masks_f = segmenter.infer(frame, target_classes=[3], conf_thresh=conf)
    faces_only = apply_selective_mask(frame.copy(), boxes_f, masks_f, pol_faces)
    b4 = etiquetar(faces_only, "B4_FacesOnly", "Solo rostros (deja expuestos S-01, S-02 y S-03)")

    # 4. P1_Solid
    p1_img = apply_selective_mask(frame.copy(), boxes_all, masks_all, pol_solid)
    p1 = etiquetar(p1_img, "P1_Solid (Propuesto)", "Segmentacion selectiva multi-clase + contexto intacto")

    # Ensamblar cuadrícula 2x2
    sep_v = np.full((frame.shape[0], 6, 3), 255, dtype=np.uint8)
    fila_sup = np.hstack([b1, sep_v, b2])
    fila_inf = np.hstack([b4, sep_v, p1])
    sep_h = np.full((6, fila_sup.shape[1], 3), 255, dtype=np.uint8)
    grid = np.vstack([fila_sup, sep_h, fila_inf])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)
    print(f"[+] Guardado en: {out_path}")


if __name__ == "__main__":
    main()