# Privacy-Preserving Vision Middleware (Fog / On-Premises Node)

Sistema de software desacoplado para mitigar la fuga de privacidad visual en flujos de video analítica organizacional mediante segmentación de instancias y procesamiento local en memoria intermedia.

---

## 📌 Descripción del Proyecto

Este proyecto forma parte de la tesis de pregrado en la **Escuela Profesional de Ingeniería de Software de la Facultad de Ingeniería de Sistemas e Informática (FISI) - Universidad Nacional Mayor de San Marcos (UNMSM)**.

El sistema opera bajo una arquitectura de **Proxy Inverso / Gateway Interceptor de Video** desplegado en un nodo local (*On-Premises / Fog Computing Node*). Intercepta flujos de video RTSP continuos, aísla fotogramas en memoria volátil efímera (cero persistencia en disco), aplica segmentación de instancias con **YOLOv8-seg** para identificar entidades semánticas sensibles (pantallas, documentos, credenciales y personas/rostros) y ejecuta enmascaramiento dinámico selectivo antes de retransmitir el flujo sanitizado hacia motores de analítica comercial (ej. IncoreSoft VEZHA) y clientes VMS de terceros (ej. Nx Witness).

---

## 🚀 Características Principales

- **Principio de Cero Persistencia (`RNF-04`):** Procesamiento restringido a memoria RAM/VRAM efímera; los fotogramas crudos nunca se escriben en almacenamiento secundario (HDD/SSD).
- **Segmentación de Instancias Consciente del Contenido (`RF-03`):** Detección y generación de máscaras binarias a nivel de píxel sobre regiones de interés (ROI) sensibles.
- **Enmascaramiento Selectivo Destructivo (`RF-04`):** Fusión matricial selectiva que destruye la información confidencial mediante difuminado o pixelado adaptativo, preservando la geometría y nitidez del fondo neutral.
- **Baja Latencia y Alta Fluidez (`RNF-01`, `RNF-02`):** Diseñado para operar con un presupuesto temporal extremo a extremo $T_{e2e} \le 50\text{ ms}$ y tasas sostenidas $\ge 25\text{ FPS}$.
- **Interoperabilidad Desacoplada (`RNF-06`):** Reemisión en flujo estándar RTSP (H.264) mediante **MediaMTX** sin modificar cámaras IP ni plataformas VMS existentes.

---

## 🛠️ Stack Tecnológico

- **Lenguaje:** Python 3.10+
- **Motor de Visión Computacional:** YOLOv8-seg (Ultralytics) acelerado con CUDA / NVIDIA TensorRT (FP16)
- **Procesamiento Matricial:** OpenCV, NumPy
- **Buffer Volátil & IPC:** Redis (`volatile-lru`) / Memoria Compartida en RAM
- **Servidor de Streaming RTSP:** MediaMTX + FFmpeg (`h264_nvenc` / `libx264`)
- **Backend de Control:** FastAPI
- **Frontend Dashboard:** React.js + Vite + Tailwind CSS

---

## 📁 Estructura del Repositorio

```text
fine-blurring/
├── config/
│   └── policies.py        # Definición de políticas de censura y clases sensibles
├── core/
│   ├── detector.py        # Motor de segmentación de instancias (YOLOv8-seg)
│   ├── masker.py          # Algoritmo de enmascaramiento y fusión matricial in-memory
│   └── pipeline.py        # Orquestador del pipeline RTSP y telemetría en tiempo real
├── streaming/
│   ├── capture.py         # Ingesta RTSP asíncrona en RAM (IF-01 -> IF-02)
│   ├── buffer.py          # Cola circular volátil FIFO en Redis (en integración)
│   └── publisher.py       # Publicador RTSP/H.264 hacia MediaMTX (IF-06)
├── api/                   # Endpoints REST para gestión de políticas y telemetría
├── web/                   # Dashboard web administrativo (React.js)
├── bin/                   # Binarios portables locales (mediamtx.exe, ffmpeg.exe)
├── mediamtx.yml           # Configuración del broker RTSP de baja latencia
├── .gitignore
├── requirements.txt
└── README.md

⚙️ Instalación y Ejecución Local (Windows + GPU NVIDIA)
1. Configurar entorno Python y PyTorch CUDA
PowerShell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu124](https://download.pytorch.org/whl/cu124)
pip install -r requirements.txt
2. Binarios externos requeridos en bin/
Colocar en la carpeta bin/ (ignorada por Git):

mediamtx.exe (MediaMTX v1.21+)

ffmpeg.exe (FFmpeg essentials con soporte h264_nvenc)

3. Ejecutar el Pipeline RTSP End-to-End (3 terminales)
Terminal 1 — Iniciar Broker RTSP (MediaMTX):

PowerShell
.\bin\mediamtx.exe
Terminal 2 — Simular cámara IP hacia el canal de ingesta (raw_cam01):

PowerShell
.\bin\ffmpeg.exe -f dshow -rtbufsize 100M -video_size 1280x720 -framerate 30 -i video="ACER HD User Facing" -c:v h264_nvenc -preset p1 -tune ull -bf 0 -g 15 -pix_fmt yuv420p -f rtsp -rtsp_transport tcp rtsp://localhost:8554/raw_cam01
Terminal 3 — Iniciar Middleware de Sanitización (anon_cam01):

PowerShell
# Modo servicio (baja latencia, sin ventana GUI):
python -m core.pipeline --ffmpeg .\bin\ffmpeg.exe --no-preview

# Modo demostración interactiva (con HUD y hot-reload por teclado):
python -m core.pipeline --ffmpeg .\bin\ffmpeg.exe