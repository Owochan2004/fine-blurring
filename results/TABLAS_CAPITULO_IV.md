# Resultados Experimentales Consolidados (Capítulo IV)

## Tabla A: Comparativa de Privacidad y Utilidad Analítica (B1–B4 vs. Propuesta P1)

| Condicion                                   | ID            |   TOE_area_pct |   ELF_pct |   FLR_pct |   TLR_OCR_pct |   CER_OCR |   mAP_downstream |   Delta_mAP_pct |   mIoU_downstream |   TOE_S01_Pantallas |   TOE_S02_Documentos |   TOE_S03_Credenciales |   TOE_S04_Rostros |
|:--------------------------------------------|:--------------|---------------:|----------:|----------:|--------------:|----------:|-----------------:|----------------:|------------------:|--------------------:|---------------------:|-----------------------:|------------------:|
| B1: Video Crudo (Raw)                       | B1_Raw        |           0    |    100    |    100    |        100    |    0      |           1      |            0    |            1      |                0    |                 0    |                   0    |              0    |
| B2: Desenfoque Global (sigma=15)            | B2_GlobalBlur |         100    |      0    |      0    |          0.12 |    0.9988 |           0.584  |           41.6  |            0.5488 |              100    |               100    |                 100    |            100    |
| B3: Censura Rígida BBox                     | B3_BBoxBlur   |          66.17 |     43.37 |     51.37 |          1.24 |    0.9198 |           0.7284 |           27.16 |            0.8328 |               72.78 |                58.7  |                  64.99 |             65.69 |
| B4: Solo Rostros (tipo LA3D)                | B4_FacesOnly  |          18.45 |     89.83 |     88.52 |        100    |    0      |           0.9393 |            6.07 |            0.9877 |                0    |                 0    |                   0    |             63.53 |
| P1: Propuesta (Sólido C0=0)                 | P1_Solid      |          62.48 |     58.1  |     58.47 |          1.35 |    0.9011 |           0.8025 |           19.75 |            0.8315 |               71.96 |                50.39 |                  59.78 |             63.53 |
| P1-Ablación: Propuesta (Pixelado N=16)      | P1_Pixelate   |          62.48 |     58.1  |     58.47 |          1.27 |    0.9005 |           0.8557 |           14.43 |            0.8334 |               71.96 |                50.39 |                  59.78 |             63.53 |
| P1-Ablación: Propuesta (Gaussiano sigma=15) | P1_Blur       |          62.48 |     58.1  |     58.47 |          1.18 |    0.922  |           0.7083 |           29.17 |            0.8407 |               71.96 |                50.39 |                  59.78 |             63.53 |

## Tabla B: Estratificación de Cobertura (TOE) por Escala Espacial COCO

| Condicion                                   | Escala_COCO         |   Instancias |   TOE_area_pct |
|:--------------------------------------------|:--------------------|-------------:|---------------:|
| B1: Video Crudo (Raw)                       | small (<32^2)       |            0 |           0    |
| B1: Video Crudo (Raw)                       | medium (32^2..96^2) |           50 |           0    |
| B1: Video Crudo (Raw)                       | large (>96^2)       |          697 |           0    |
| B2: Desenfoque Global (sigma=15)            | small (<32^2)       |            0 |           0    |
| B2: Desenfoque Global (sigma=15)            | medium (32^2..96^2) |           50 |         100    |
| B2: Desenfoque Global (sigma=15)            | large (>96^2)       |          697 |         100    |
| B3: Censura Rígida BBox                     | small (<32^2)       |            0 |           0    |
| B3: Censura Rígida BBox                     | medium (32^2..96^2) |           50 |          75.07 |
| B3: Censura Rígida BBox                     | large (>96^2)       |          697 |          65.53 |
| B4: Solo Rostros (tipo LA3D)                | small (<32^2)       |            0 |           0    |
| B4: Solo Rostros (tipo LA3D)                | medium (32^2..96^2) |           50 |           4    |
| B4: Solo Rostros (tipo LA3D)                | large (>96^2)       |          697 |          19.49 |
| P1: Propuesta (Sólido C0=0)                 | small (<32^2)       |            0 |           0    |
| P1: Propuesta (Sólido C0=0)                 | medium (32^2..96^2) |           50 |          59.32 |
| P1: Propuesta (Sólido C0=0)                 | large (>96^2)       |          697 |          62.7  |
| P1-Ablación: Propuesta (Pixelado N=16)      | small (<32^2)       |            0 |           0    |
| P1-Ablación: Propuesta (Pixelado N=16)      | medium (32^2..96^2) |           50 |          59.32 |
| P1-Ablación: Propuesta (Pixelado N=16)      | large (>96^2)       |          697 |          62.7  |
| P1-Ablación: Propuesta (Gaussiano sigma=15) | small (<32^2)       |            0 |           0    |
| P1-Ablación: Propuesta (Gaussiano sigma=15) | medium (32^2..96^2) |           50 |          59.32 |
| P1-Ablación: Propuesta (Gaussiano sigma=15) | large (>96^2)       |          697 |          62.7  |

## Tabla C: Auditoría de Riesgo de Reidentificación Facial ArcFace (RIR)

| Condicion     |   Sondas_M |   Identidades_Nid |   Rostros_Detectables_ArcFace |   Similitud_Coseno_Media |   TAR_at_FAR_1e4_pct |   Rank1_pct |   Umbral_Azar_1_Nid_pct |
|:--------------|-----------:|------------------:|------------------------------:|-------------------------:|---------------------:|------------:|------------------------:|
| B1_Raw        |        120 |                30 |                           120 |                   0.6413 |                98.33 |      100    |                    3.33 |
| B2_GlobalBlur |        120 |                30 |                             1 |                   0.0008 |                 0    |        0    |                    3.33 |
| B3_BBoxBlur   |        120 |                30 |                             1 |                   0.005  |                 0.83 |        0.83 |                    3.33 |
| P1_Solid      |        120 |                30 |                             1 |                   0.005  |                 0.83 |        0.83 |                    3.33 |
| P1_Pixelate   |        120 |                30 |                             1 |                   0.005  |                 0.83 |        0.83 |                    3.33 |
| P1_Blur       |        120 |                30 |                             1 |                   0.005  |                 0.83 |        0.83 |                    3.33 |

## Tabla D: Rendimiento Computacional en Full HD 1080p (N = 10 000 cuadros)

| Condicion     |   N_Cuadros |   Lat_Media_ms |   IC95_Inf_ms |   IC95_Sup_ms |   P50_ms |   P95_ms |   P99_ms |    FPS_Medio |   VRAM_Pico_MB |   RAM_Pico_MB |   CPU_Media_pct |   Shapiro_W |   Shapiro_p | Normal_alpha05   |
|:--------------|------------:|---------------:|--------------:|--------------:|---------:|---------:|---------:|-------------:|---------------:|--------------:|----------------:|------------:|------------:|:-----------------|
| B1_Raw        |       10000 |           0    |          0    |          0    |     0    |     0    |     0    |  6.76346e+06 |            103 |        1244.9 |             0.5 |      0.3594 |           0 | False            |
| B2_GlobalBlur |       10000 |          67.28 |         67.22 |         67.35 |    66.86 |    70.94 |    80.51 | 14.9         |            103 |        1251.2 |             8.1 |      0.6108 |           0 | False            |
| B3_BBoxBlur   |       10000 |          84.29 |         83.5  |         85.07 |    81.11 |   166.34 |   196.09 | 11.9         |            489 |        1801.1 |             8.1 |      0.9481 |           0 | False            |
| B4_FacesOnly  |       10000 |          12.92 |         12.86 |         12.98 |    12.32 |    18.4  |    21.2  | 77.5         |            489 |        1055.2 |             8   |      0.9166 |           0 | False            |
| P1_Solid      |       10000 |          29.68 |         29.49 |         29.88 |    27.11 |    49.51 |    60.19 | 33.9         |            489 |        1060.4 |             8.1 |      0.9089 |           0 | False            |
| P1_Pixelate   |       10000 |          45.31 |         44.94 |         45.67 |    40.22 |    84.91 |   103.97 | 22.1         |            489 |        1063.3 |             8   |      0.8947 |           0 | False            |
| P1_Blur       |       10000 |         124.92 |        123.63 |        126.21 |   116.67 |   252.36 |   331.2  |  8.1         |            489 |        1060.3 |             8.1 |      0.9432 |           0 | False            |

## Tabla E: Contrastes Estadísticos Pareados Wilcoxon + Bonferroni

| Comparacion               |   Wilcoxon_W |   p_valor_raw |   p_valor_Bonferroni | Significativo_alpha05   |   Cohen_d |
|:--------------------------|-------------:|--------------:|---------------------:|:------------------------|----------:|
| P1_Solid vs B1_Raw        |            0 |             0 |                    0 | True                    |    2.9983 |
| P1_Solid vs B2_GlobalBlur |         7119 |             0 |                    0 | True                    |   -3.5684 |
| P1_Solid vs B3_BBoxBlur   |          341 |             0 |                    0 | True                    |   -1.7443 |
| P1_Solid vs B4_FacesOnly  |        14126 |             0 |                    0 | True                    |    1.6943 |
| P1_Solid vs P1_Pixelate   |       101050 |             0 |                    0 | True                    |   -1.4502 |
| P1_Solid vs P1_Blur       |            1 |             0 |                    0 | True                    |   -1.6527 |
