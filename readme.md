# Privacy-Preserving Vision Middleware (Fog / On-Premises Node)

# Middleware local para protección de privacidad visual en video. El sistema recibe un flujo RTSP, detecta y enmascara regiones sensibles y publica el resultado en otro flujo RTSP.

## Funcionalidades

- Segmentación de pantallas, documentos, credenciales y rostros mediante un modelo YOLO.
- Enmascaramiento configurable: sólido, pixelado o desenfoque.
- Ingesta y publicación RTSP con MediaMTX y FFmpeg.
- Buffer temporal basado en memoria compartida y Redis (hasta 5 fotogramas, TTL de 200 ms).
- API REST para consultar telemetría y actualizar políticas durante la ejecución.

## Flujo del sistema

```text
Cámara o FFmpeg -> MediaMTX (raw_cam01) -> pipeline de visión
                -> MediaMTX (anon_cam01) -> cliente RTSP / VMS
```

El pipeline captura el flujo de entrada, procesa los fotogramas y publica la salida anonimizada. Redis se utiliza para el buffer temporal y la comunicación de políticas; la API expone el estado de salud, las políticas activas y la telemetría.

## Tecnologías

- Python 3.10 o superior
- PyTorch y Ultralytics YOLO
- OpenCV y NumPy
- Redis
- FastAPI y Uvicorn
- MediaMTX y FFmpeg
- CUDA / TensorRT para aceleración NVIDIA (opcional según el modelo y el hardware)

## Estructura del repositorio

```text
fine-blurring/
├── api/             # API REST de políticas y telemetría
├── config/          # Política de enmascaramiento predeterminada
├── core/            # Pipeline, detección, segmentación, máscara y entrenamiento
├── evaluation/      # Evaluación de privacidad, rendimiento y métricas
├── results/         # Resultados y tablas de evaluación
├── scripts/         # Utilidades de datasets, laboratorio y preparación de datos
├── streaming/       # Captura RTSP, buffer volátil y publicación
├── mediamtx.yml     # Configuración del servidor RTSP
├── redis.conf       # Configuración de Redis
└── requirements.txt # Dependencias de Python
```

Los ejecutables de `bin/`, los pesos de `weights/` y los datasets son recursos locales y no están incluidos en el repositorio.

## Requisitos previos

- Windows con PowerShell para los comandos de ejecución indicados abajo.
- Python 3.10 o superior.
- Una GPU NVIDIA y una instalación compatible de CUDA si se utilizará aceleración GPU.
- Un modelo disponible en `weights\best.engine` (o su respaldo ONNX).
- MediaMTX, FFmpeg y Redis instalados localmente en las rutas indicadas en la sección de terminales.
- Una cámara DirectShow con el nombre configurado en el comando de FFmpeg, o adaptar ese dispositivo a la cámara local.

## Instalación

Desde la raíz del repositorio, crea y activa el entorno virtual. Para una instalación CUDA como la del comando, instala PyTorch antes de las dependencias del proyecto:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Coloca los ejecutables externos en `bin/`:

```text
bin/
├── ffmpeg.exe
├── mediamtx.exe
└── redis/
    └── redis-server.exe
```

Usa una compilación de FFmpeg con soporte `h264_nvenc` para el comando de captura de ejemplo. Asegúrate también de que el modelo exista en `weights\best.engine`.

## Ejecución del pipeline (4 terminales)

Abre cuatro terminales PowerShell en la raíz del repositorio y ejecuta los comandos en este orden. Mantén las primeras tres terminales abiertas mientras corre la cuarta.

### Terminal 1 — Redis (buffer temporal)

```powershell
.\bin\redis\redis-server.exe .\redis.conf
```

### Terminal 2 — MediaMTX (broker RTSP)

```powershell
.\bin\mediamtx.exe
```

### Terminal 3 — Cámara hacia el flujo de entrada `raw_cam01`

```powershell
.\bin\ffmpeg.exe -f dshow -rtbufsize 100M -video_size 1280x720 -framerate 30 -i video="ACER HD User Facing" -c:v h264_nvenc -preset p1 -tune ull -bf 0 -g 15 -pix_fmt yuv420p -f rtsp -rtsp_transport tcp rtsp://localhost:8554/raw_cam01
```

### Terminal 4 — Middleware de sanitización

Modo servicio sin ventana de vista previa:

```powershell
python -m core.pipeline --model weights\best.engine --ffmpeg .\bin\ffmpeg.exe --no-preview
```

Modo interactivo con vista previa:

```powershell
python -m core.pipeline --model weights\best.engine --ffmpeg .\bin\ffmpeg.exe
```

El modo interactivo permite cambiar las clases y el filtro desde el teclado. La salida anonimizada queda disponible en `rtsp://localhost:8554/anon_cam01`.

## API y opciones

Con el API habilitado (por defecto), el pipeline escucha en `http://localhost:8000`:

| Método | Ruta | Uso |
|---|---|---|
| `GET` | `/api/health` | Estado del servicio |
| `GET` | `/api/policy` | Consultar la política activa |
| `POST` | `/api/policy` | Actualizar clases y filtro |
| `GET` | `/api/telemetry` | Consultar métricas del pipeline |

Opciones disponibles del pipeline:

- `--in-rtsp` y `--out-rtsp`: cambiar las URLs de entrada y salida.
- `--redis-host` y `--redis-port`: configurar la conexión a Redis.
- `--api-port` o `--no-api`: configurar o desactivar la API.
- `--no-preview`: ejecutar sin ventana de vista previa.
- `--max-frames N`: detenerse tras procesar `N` fotogramas.
- `--save-telemetry-json RUTA`: guardar telemetría en un archivo JSON.

## Entrenamiento y evaluación

El entrenamiento definido por el proyecto se ejecuta con:

```powershell
python -m core.train
```

Requiere que el dataset de segmentación esté preparado en `datasets/privacy_seg/`, incluido `dataset.yaml`. Los módulos de `evaluation/` permiten evaluar privacidad, OCR, rendimiento y resultados biométricos; los archivos generados y tablas disponibles se encuentran en `results/`.

## Consideraciones de privacidad

El buffer está diseñado para mantener los fotogramas en memoria temporal y la configuración del proyecto busca evitar la persistencia de datos de video. Revisa la configuración local de Redis, FFmpeg y cualquier telemetría habilitada antes de desplegar el sistema en un entorno real.


```
