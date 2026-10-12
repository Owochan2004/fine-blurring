# Privacy-Preserving Vision Middleware (Fog/On-Premises Node)

Sistema de software desacoplado para mitigar la fuga de privacidad visual en flujos de video analítica organizacional mediante segmentación de instancias y procesamiento local en memoria intermedia.

---

## 📌 Descripción del Proyecto

Este proyecto forma parte de la tesis de pregrado en la **Escuela Profesional de Ingeniería de Software de la Facultad de Ingeniería de Sistemas e Informática (FISI) - Universidad Nacional Mayor de San Marcos (UNMSM)**.

El sistema opera bajo una arquitectura de **Proxy Inverso / Gateway Interceptor de Video** desplegado en un nodo local (*On-Premises / Fog Computing Node*)[cite: 499]. Intercepta flujos de video RTSP continuos, aísla fotogramas en memoria volátil efímera (cero persistencia en disco), aplica segmentación de instancias con **YOLOv8** para identificar entidades semánticas sensibles (pantallas, documentos, credenciales y personas) y ejecuta enmascaramiento dinámico selectivo antes de retransmitir el flujo sanitizado hacia motores de analítica comercial y clientes VMS de terceros[cite: 492, 494, 510].

---

## 🚀 Características Principales

- **Principio de Cero Persistencia (In-Memory Processing):** Procesamiento restringido a memoria RAM/VRAM efímera; los fotogramas crudos nunca se escriben en almacenamiento secundario (HDD/SSD)[cite: 494].
- **Segmentación de Instancias Consciente del Contenido:** Detección y generación de máscaras de segmentación precisa sobre regiones de interés (ROI) sensibles[cite: 492, 499].
- **Enmascaramiento Selectivo Destructivo:** Fusión matricial selectiva que destruye la información confidencial mediante difuminado gaussiano o pixelado adaptativo, preservando la geometría y nitidez del fondo neutral[cite: 492, 512].
- **Baja Latencia y Alta Fluidez:** Diseñado para operar con un presupuesto temporal $T_{e2e} \le 50\text{ ms}$ y tasas sostenidas $\ge 25\text{ FPS}$ en resolución Full HD[cite: 494, 507].
- **Desacoplamiento Estándar:** Salida en flujo universal RTSP (H.264) compatible con plataformas VMS (ej. Nx Witness) y herramientas de video analítica de terceros[cite: 494, 495].

---

## 🛠️ Stack Tecnológico

- **Lenguaje:** Python 3.10+
- **Motor de Visión Computacional:** YOLOv8-seg (Ultralytics) acelerado con CUDA / TensorRT[cite: 509, 510]
- **Procesamiento Matricial:** OpenCV, NumPy[cite: 494, 509]
- **Buffer Volátil & IPC:** Redis / Memoria Compartida en RAM[cite: 492, 506]
- **Servidor de Streaming RTSP:** MediaMTX (RTSP/WebRTC Gateway)[cite: 502, 503]
- **Backend de Control:** FastAPI[cite: 494, 503]
- **Frontend Dashboard:** React.js + Vite + Tailwind CSS[cite: 492, 503]

---

## 📁 Estructura del Repositorio

```text
privacy-engine/
├── config/
│   └── policies.py      # Definición de políticas de censura y clases sensibles
├── core/
│   ├── detector.py      # Motor de segmentación de instancias (YOLOv8)
│   ├── masker.py        # Algoritmo de enmascaramiento y fusión matricial
│   └── pipeline.py      # Orquestador del pipeline en memoria intermedia
├── streaming/
│   ├── capture.py       # Ingesta RTSP y desacoplamiento asíncrono
│   └── publisher.py     # Reemisión del flujo sanitizado a MediaMTX
├── api/                 # Endpoints REST para gestión de políticas y telemetría
├── web/                 # Dashboard web administrativo (React.js)
├── .gitignore
├── requirements.txt
└── README.md