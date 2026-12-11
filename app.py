import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import hashlib
import io
import json
import platform
import threading
import time
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps


# ============================================================
# CONFIGURACIÓN
# ============================================================

st.set_page_config(
    page_title="FaceLab | Actividad 08",
    page_icon="🔬",
    layout="wide",
)

MODELO = "Facenet512"
METRICA = "cosine"
NORMALIZACION = "base"
TIPOS = ["jpg", "jpeg", "png"]

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            max-width: 1250px;
        }
        .presentacion {
            padding: 24px;
            border-radius: 18px;
            background: linear-gradient(120deg, #10243a, #176b87);
            color: white;
            margin-bottom: 20px;
        }
        .presentacion h1 {
            color: white;
            margin: 0;
        }
        .presentacion p {
            color: #dcecf3;
            margin-bottom: 0;
        }
        div[data-testid="stMetric"] {
            border: 1px solid #8899aa44;
            border-radius: 12px;
            padding: 14px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# FUNCIONES GENERALES
# ============================================================

@st.cache_resource
def motor():
    """
    Importación diferida.
    DeepFace mantiene su propia caché de modelos.
    El bloqueo evita inferencias concurrentes en esta aplicación.
    """
    from deepface import DeepFace
    return DeepFace, threading.RLock()


def firma(*elementos):
    """Identifica entradas para no mostrar resultados obsoletos."""
    h = hashlib.sha256()
    for elemento in elementos:
        if isinstance(elemento, bytes):
            contenido = elemento
        else:
            contenido = str(elemento).encode("utf-8")
        h.update(len(contenido).to_bytes(8, "big"))
        h.update(contenido)
    return h.hexdigest()


def abrir_imagen(contenido):
    """Carga una imagen, corrige EXIF y limita su tamaño."""
    with Image.open(io.BytesIO(contenido)) as original:
        imagen = ImageOps.exif_transpose(original).convert("RGB")
        imagen.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        return np.array(imagen)


def bgr(imagen_rgb):
    return cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2BGR)


def entrada_imagen(etiqueta, clave):
    origen = st.radio(
        etiqueta,
        ["Archivo", "Cámara"],
        horizontal=True,
        key=f"{clave}_origen",
    )

    if origen == "Archivo":
        archivo = st.file_uploader(
            "Selecciona una fotografía",
            type=TIPOS,
            key=f"{clave}_archivo",
        )
    else:
        archivo = st.camera_input(
            "Captura una fotografía",
            key=f"{clave}_camara",
        )

    if archivo is None:
        return None, None

    contenido = archivo.getvalue()

    try:
        imagen = abrir_imagen(contenido)
    except Exception as error:
        st.error(f"No se pudo abrir la imagen: {error}")
        return None, None

    if origen == "Archivo":
        st.image(imagen, caption=archivo.name, width=300)

    return contenido, imagen


def versiones():
    paquetes = [
        "deepface",
        "tensorflow",
        "streamlit",
        "numpy",
        "opencv-python",
        "mediapipe",
        "mtcnn",
        "retina-face",
    ]
    datos = {
        "python": platform.python_version(),
        "sistema": platform.platform(),
        "modelo": MODELO,
        "metrica": METRICA,
        "normalizacion": NORMALIZACION,
    }

    for paquete in paquetes:
        try:
            datos[paquete] = version(paquete)
        except PackageNotFoundError:
            datos[paquete] = "No instalado"

    return datos


def exportar(tabla, nombre, clave):
    st.download_button(
        "Descargar resultados CSV",
        data=tabla.to_csv(index=False).encode("utf-8-sig"),
        file_name=nombre,
        mime="text/csv",
        key=clave,
    )


def mostrar_error(error):
    st.error(str(error))
    st.caption(
        "Comprueba que la imagen sea legible y que tenga exactamente "
        "un rostro para verificación e identificación. "
        "La primera ejecución necesita Internet para descargar los pesos."
    )


# ============================================================
# RECONOCIMIENTO
# ============================================================

def preparar_detector(detector):
    if detector != "opencv":
        return

    from deepface.modules import modeling

    cliente = modeling.build_model(task="face_detector", model_name=detector)
    archivos = {
        "face_detector": "haarcascade_frontalface_default.xml",
        "eye_detector": "haarcascade_eye.xml",
    }
    for clave, archivo in archivos.items():
        clasificador = cliente.model[clave]
        if not clasificador.empty():
            continue

        # OpenCV en Windows puede fallar al abrir rutas con tildes.
        ruta = Path(cv2.data.haarcascades) / archivo
        datos = cv2.FileStorage(
            ruta.read_text(encoding="utf-8"),
            cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY,
        )
        try:
            if not clasificador.read(datos.getFirstTopLevelNode()):
                raise RuntimeError(f"No se pudo cargar el detector de OpenCV ({archivo}).")
        finally:
            datos.release()


def representar(imagen_rgb, detector):
    DeepFace, bloqueo = motor()

    with bloqueo:
        preparar_detector(detector)
        resultados = DeepFace.represent(
            img_path=bgr(imagen_rgb),
            model_name=MODELO,
            detector_backend=detector,
            enforce_detection=True,
            align=True,
            normalization=NORMALIZACION,
        )

    if len(resultados) != 1:
        raise ValueError(
            f"Se detectaron {len(resultados)} rostros. "
            "Esta operación requiere exactamente uno."
        )

    vector = np.asarray(
        resultados[0]["embedding"],
        dtype=np.float64,
    )

    norma = np.linalg.norm(vector)

    if not np.isfinite(vector).all() or norma <= 0:
        raise ValueError("El modelo produjo un embedding inválido.")

    return vector / norma, resultados[0]["facial_area"]


def umbral_biblioteca(vector):
    """
    Consulta el umbral mediante la API de verificación.
    Se pasan embeddings, por lo que no se detectan rostros aquí.
    """
    DeepFace, bloqueo = motor()

    with bloqueo:
        resultado = DeepFace.verify(
            img1_path=vector.tolist(),
            img2_path=vector.tolist(),
            model_name=MODELO,
            distance_metric=METRICA,
            silent=True,
        )

    return float(resultado["threshold"])


def extraccion_medida(imagen, detector, repeticiones):
    # Calentamiento: excluye primera carga y primera inferencia.
    representar(imagen, detector)

    tiempos = []
    vector = None
    area = None

    for _ in range(repeticiones):
        inicio = time.perf_counter()
        vector, area = representar(imagen, detector)
        tiempos.append((time.perf_counter() - inicio) * 1000)

    return vector, area, float(np.median(tiempos))


def distancia_coseno(a, b):
    return float(np.clip(1.0 - np.dot(a, b), 0.0, 2.0))


def distancias_galeria(matriz, consulta):
    return np.clip(1.0 - matriz @ consulta, 0.0, 2.0)


def medir_operacion(funcion, repeticiones=101):
    """
    Microbenchmark de una operación sobre embeddings ya calculados.
    La mediana incluye la sobrecarga de Python y del cronómetro.
    """
    for _ in range(5):
        funcion()

    tiempos = []
    for _ in range(repeticiones):
        inicio = time.perf_counter_ns()
        funcion()
        tiempos.append(time.perf_counter_ns() - inicio)

    return float(np.median(tiempos) / 1000.0)


def dibujar_rostros(imagen_rgb, areas):
    resultado = imagen_rgb.copy()

    for indice, area in enumerate(areas, start=1):
        x = max(0, int(area.get("x", 0)))
        y = max(0, int(area.get("y", 0)))
        w = int(area.get("w", 0))
        h = int(area.get("h", 0))

        x2 = min(resultado.shape[1] - 1, x + w)
        y2 = min(resultado.shape[0] - 1, y + h)

        if x2 <= x or y2 <= y:
            continue

        cv2.rectangle(
            resultado, (x, y), (x2, y2), (40, 220, 130), 2
        )
        cv2.putText(
            resultado,
            f"Rostro {indice}",
            (x, max(18, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (40, 220, 130),
            2,
            cv2.LINE_AA,
        )

        for nombre in ["left_eye", "right_eye"]:
            punto = area.get(nombre)
            if punto is not None:
                px, py = map(int, punto)
                cv2.circle(
                    resultado, (px, py), 4, (255, 180, 30), -1
                )

    return resultado


# ============================================================
# DETECCIÓN
# ============================================================

def detectar(imagen, detector):
    DeepFace, bloqueo = motor()

    with bloqueo:
        preparar_detector(detector)
        return DeepFace.extract_faces(
            img_path=bgr(imagen),
            detector_backend=detector,
            enforce_detection=True,
            align=False,
        )


def comparar_detectores(imagen, repeticiones):
    filas = []
    vistas = {}

    for detector in ["mtcnn", "retinaface", "mediapipe"]:
        try:
            # Carga del modelo y calentamiento fuera de la medición.
            detectar(imagen, detector)

            tiempos = []
            conteos = []
            caras = []

            for _ in range(repeticiones):
                inicio = time.perf_counter()
                caras = detectar(imagen, detector)
                tiempos.append(
                    (time.perf_counter() - inicio) * 1000
                )
                conteos.append(len(caras))

            filas.append({
                "detector": detector,
                "estado": "OK",
                "rostros_ultima_ejecucion": len(caras),
                "conteo_estable": len(set(conteos)) == 1,
                "mediana_ms": float(np.median(tiempos)),
                "minimo_ms": float(np.min(tiempos)),
                "maximo_ms": float(np.max(tiempos)),
                "repeticiones": repeticiones,
                "detalle": "",
            })

            areas = [cara["facial_area"] for cara in caras]
            vistas[detector] = dibujar_rostros(imagen, areas)

        except Exception as error:
            # No se transforma un fallo en una detección válida.
            filas.append({
                "detector": detector,
                "estado": "Sin resultado",
                "rostros_ultima_ejecucion": None,
                "conteo_estable": None,
                "mediana_ms": None,
                "minimo_ms": None,
                "maximo_ms": None,
                "repeticiones": 0,
                "detalle": str(error),
            })

    return pd.DataFrame(filas), vistas


# ============================================================
# INTERFAZ
# ============================================================

st.markdown(
    """
    <div class="presentacion">
        <h1>FaceLab</h1>
        <p>Actividad 08 · Verificación, identificación y detección facial</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Configuración")
    st.write(f"**Modelo:** {MODELO}")
    st.write("**Distancia:** coseno")
    st.write("**Alineación:** activada para reconocimiento")

    detector_reconocimiento = st.selectbox(
        "Detector para verificación e identificación",
        ["mtcnn", "opencv", "retinaface", "mediapipe"],
    )

    repeticiones = st.slider(
        "Repeticiones de extracción y detección",
        min_value=3,
        max_value=9,
        value=3,
        step=2,
    )

    st.caption(
        "Mantén el mismo detector al comparar 1:1 y 1:N."
    )

    st.download_button(
        "Descargar configuración del entorno",
        json.dumps(versiones(), ensure_ascii=False, indent=2),
        file_name="entorno_facelab.json",
        mime="application/json",
    )

    st.divider()
    st.caption(
        "Usa fotografías propias o autorizadas. "
        "La galería permanece en la sesión de la aplicación."
    )

    if st.button("Borrar galería y resultados"):
        for clave in list(st.session_state):
            if clave.startswith("resultado_") or clave == "galeria":
                del st.session_state[clave]
        st.rerun()

st.caption(
    "Demostración académica. La distancia no es un porcentaje "
    "de confianza. El umbral de la biblioteca es una referencia "
    "y no está calibrado para tus fotografías."
)

tab1, tab2, tab3 = st.tabs([
    "1 · Verificación 1:1",
    "2 · Identificación 1:N",
    "3 · Comparación de detectores",
])


# ============================================================
# PESTAÑA 1
# ============================================================

with tab1:
    st.subheader("¿Las dos fotografías corresponden a la misma persona?")
    st.write(
        "Carga dos imágenes distintas. El programa extrae sus "
        "embeddings y compara la distancia con el umbral."
    )

    col1, col2 = st.columns(2)

    with col1:
        contenido_a, imagen_a = entrada_imagen(
            "Fotografía de referencia", "verificacion_a"
        )
    with col2:
        contenido_b, imagen_b = entrada_imagen(
            "Fotografía a comprobar", "verificacion_b"
        )

    firma_verificacion = firma(
        contenido_a,
        contenido_b,
        detector_reconocimiento,
        repeticiones,
        MODELO,
    )

    if contenido_a and contenido_b and contenido_a == contenido_b:
        st.warning(
            "Seleccionaste el mismo archivo. Para una demostración "
            "más útil, utiliza dos fotografías diferentes."
        )

    if st.button("Comparar rostros", key="comparar_1"):
        if imagen_a is None or imagen_b is None:
            st.warning("Selecciona las dos fotografías.")
        else:
            try:
                with st.spinner("Extrayendo y comparando rostros..."):
                    va, area_a, tiempo_a = extraccion_medida(
                        imagen_a, detector_reconocimiento, repeticiones
                    )
                    vb, area_b, tiempo_b = extraccion_medida(
                        imagen_b, detector_reconocimiento, repeticiones
                    )

                    distancia = distancia_coseno(va, vb)
                    umbral = umbral_biblioteca(va)
                    tiempo_comparacion = medir_operacion(
                        lambda: distancia_coseno(va, vb)
                    )

                st.session_state["resultado_verificacion"] = {
                    "firma": firma_verificacion,
                    "distancia": distancia,
                    "umbral": umbral,
                    "coincide": distancia <= umbral,
                    "tiempo_a": tiempo_a,
                    "tiempo_b": tiempo_b,
                    "comparacion_us": tiempo_comparacion,
                    "area_a": area_a,
                    "area_b": area_b,
                }
            except Exception as error:
                mostrar_error(error)

    resultado = st.session_state.get("resultado_verificacion")

    if resultado and resultado["firma"] == firma_verificacion:
        if resultado["coincide"]:
            st.success("Coincidencia según el modelo y el umbral.")
        else:
            st.warning("No hay coincidencia según el umbral.")

        a, b, c = st.columns(3)
        a.metric("Distancia coseno", f"{resultado['distancia']:.4f}")
        b.metric("Umbral", f"{resultado['umbral']:.4f}")
        c.metric(
            "Margen: umbral − distancia",
            f"{resultado['umbral'] - resultado['distancia']:.4f}",
        )

        st.caption(
            "Una distancia menor indica mayor semejanza. "
            "Margen positivo: acepta; margen negativo: rechaza."
        )

        c1, c2 = st.columns(2)
        c1.image(
            dibujar_rostros(imagen_a, [resultado["area_a"]]),
            caption="Referencia",
            use_container_width=True,
        )
        c2.image(
            dibujar_rostros(imagen_b, [resultado["area_b"]]),
            caption="Fotografía comparada",
            use_container_width=True,
        )

        tabla = pd.DataFrame([{
            "modelo": MODELO,
            "detector": detector_reconocimiento,
            "metrica": METRICA,
            "normalizacion": NORMALIZACION,
            "distancia": resultado["distancia"],
            "umbral": resultado["umbral"],
            "coincide": resultado["coincide"],
            "extraccion_referencia_mediana_ms": resultado["tiempo_a"],
            "extraccion_consulta_mediana_ms": resultado["tiempo_b"],
            "comparacion_mediana_us": resultado["comparacion_us"],
            "repeticiones_extraccion": repeticiones,
        }])

        st.dataframe(tabla, use_container_width=True)
        exportar(
            tabla,
            "verificacion_facelab.csv",
            "exportar_verificacion",
        )


# ============================================================
# PESTAÑA 2
# ============================================================

with tab2:
    st.subheader("¿Quién es la persona dentro de la galería?")
    st.write(
        "Registra una fotografía por persona. Usa nombres como "
        "Roy.jpg, Ana.jpg y Luis.jpg. El nombre del archivo será "
        "la etiqueta de la identidad."
    )

    archivos = st.file_uploader(
        "Fotografías de referencia",
        type=TIPOS,
        accept_multiple_files=True,
        key="archivos_galeria",
    )

    archivos = archivos or []
    identidad_config = firma(
        detector_reconocimiento, MODELO, NORMALIZACION
    )

    firma_archivos = firma(
        identidad_config,
        *[
            firma(archivo.name, archivo.getvalue())
            for archivo in archivos
        ],
    )

    if st.button("Construir galería", key="construir_galeria"):
        if not 2 <= len(archivos) <= 30:
            st.warning("Selecciona entre 2 y 30 fotografías.")
        else:
            nombres = [Path(archivo.name).stem for archivo in archivos]

            if len({nombre.casefold() for nombre in nombres}) != len(nombres):
                st.error(
                    "Los nombres deben ser únicos. "
                    "Usa una sola fotografía por identidad."
                )
            else:
                try:
                    vectores = []
                    imagenes = []
                    hashes = []

                    with st.spinner("Construyendo galería..."):
                        inicio = time.perf_counter()

                        for archivo in archivos:
                            contenido = archivo.getvalue()
                            imagen = abrir_imagen(contenido)
                            vector, _ = representar(
                                imagen, detector_reconocimiento
                            )
                            vectores.append(vector)
                            imagenes.append(imagen)
                            hashes.append(firma(contenido))

                        tiempo = time.perf_counter() - inicio
                        umbral = umbral_biblioteca(vectores[0])

                    # Se guarda únicamente si todas las referencias
                    # se procesaron correctamente.
                    st.session_state["galeria"] = {
                        "firma": firma_archivos,
                        "config": identidad_config,
                        "nombres": nombres,
                        "matriz": np.vstack(vectores),
                        "imagenes": imagenes,
                        "hashes": hashes,
                        "umbral": umbral,
                        "registro_s": tiempo,
                    }
                    st.session_state.pop("resultado_identificacion", None)
                    st.success("Galería construida correctamente.")

                except Exception as error:
                    mostrar_error(error)

    galeria = st.session_state.get("galeria")

    galeria_valida = (
        galeria is not None
        and galeria["firma"] == firma_archivos
        and galeria["config"] == identidad_config
    )

    if galeria and not galeria_valida:
        st.warning(
            "Cambiaste las referencias o la configuración. "
            "Construye de nuevo la galería."
        )

    if galeria_valida:
        st.success(
            f"{len(galeria['nombres'])} identidades registradas: "
            + ", ".join(galeria["nombres"])
        )
        st.caption(
            f"Registro: {galeria['registro_s']:.2f} s. "
            "Este tiempo puede incluir cargas iniciales y no "
            "forma parte del tiempo de búsqueda."
        )

        contenido_q, imagen_q = entrada_imagen(
            "Fotografía de consulta", "identificacion_q"
        )

        identidad_declarada = st.selectbox(
            "Referencia para comparar también el caso 1:1",
            galeria["nombres"],
        )

        firma_consulta = firma(
            firma_archivos,
            contenido_q,
            identidad_declarada,
            repeticiones,
        )

        if contenido_q and firma(contenido_q) in galeria["hashes"]:
            st.warning(
                "La consulta es idéntica a una referencia. "
                "Prueba otra fotografía para evaluar generalización."
            )

        if st.button("Identificar persona", key="identificar"):
            if imagen_q is None:
                st.warning("Selecciona una fotografía de consulta.")
            else:
                try:
                    with st.spinner("Procesando consulta..."):
                        vector, area, extraccion_ms = extraccion_medida(
                            imagen_q,
                            detector_reconocimiento,
                            repeticiones,
                        )

                        matriz = galeria["matriz"]
                        distancias = distancias_galeria(matriz, vector)
                        orden = np.argsort(distancias)
                        mejor = int(orden[0])
                        umbral = galeria["umbral"]

                        indice_declarado = galeria["nombres"].index(
                            identidad_declarada
                        )
                        referencia = matriz[indice_declarado]

                        tiempo_1 = medir_operacion(
                            lambda: distancia_coseno(referencia, vector)
                        )
                        tiempo_n = medir_operacion(
                            lambda: distancias_galeria(matriz, vector)
                        )

                        tabla = pd.DataFrame([
                            {
                                "puesto": posicion,
                                "identidad": galeria["nombres"][int(i)],
                                "distancia_coseno": float(distancias[i]),
                                "umbral": umbral,
                                "pasa_umbral": bool(distancias[i] <= umbral),
                            }
                            for posicion, i in enumerate(orden, start=1)
                        ])

                    st.session_state["resultado_identificacion"] = {
                        "firma": firma_consulta,
                        "mejor": mejor,
                        "aceptado": bool(distancias[mejor] <= umbral),
                        "tabla": tabla,
                        "area": area,
                        "extraccion_ms": extraccion_ms,
                        "tiempo_1_us": tiempo_1,
                        "tiempo_n_us": tiempo_n,
                        "distancia_declarada": float(
                            distancias[indice_declarado]
                        ),
                    }

                except Exception as error:
                    mostrar_error(error)

        resultado = st.session_state.get("resultado_identificacion")

        if resultado and resultado["firma"] == firma_consulta:
            if resultado["aceptado"]:
                nombre = galeria["nombres"][resultado["mejor"]]
                st.success(f"Identidad candidata: {nombre}")
            else:
                st.warning(
                    "Persona desconocida: ninguna referencia "
                    "alcanza el umbral."
                )

            aceptadas = int(resultado["tabla"]["pasa_umbral"].sum())
            if aceptadas > 1:
                st.warning(
                    f"{aceptadas} referencias pasan el umbral. "
                    "El resultado es ambiguo; se muestra la más cercana."
                )

            c1, c2 = st.columns(2)
            c1.image(
                dibujar_rostros(imagen_q, [resultado["area"]]),
                caption="Consulta",
                use_container_width=True,
            )
            c2.image(
                galeria["imagenes"][resultado["mejor"]],
                caption=(
                    "Referencia más cercana: "
                    + galeria["nombres"][resultado["mejor"]]
                    + " — no implica aceptación"
                ),
                use_container_width=True,
            )

            st.dataframe(
                resultado["tabla"],
                use_container_width=True,
                hide_index=True,
            )

            st.bar_chart(
                resultado["tabla"].set_index("identidad")[
                    ["distancia_coseno"]
                ]
            )

            st.subheader("Comparación controlada: 1:1 frente a 1:N")

            a, b, c = st.columns(3)
            a.metric(
                "Extracción de consulta",
                f"{resultado['extraccion_ms']:.2f} ms",
            )
            b.metric(
                "Comparación 1:1",
                f"{resultado['tiempo_1_us']:.2f} µs",
            )
            c.metric(
                f"Búsqueda 1:{len(galeria['nombres'])}",
                f"{resultado['tiempo_n_us']:.2f} µs",
            )

            coincide_declarada = (
                resultado["distancia_declarada"] <= galeria["umbral"]
            )

            st.write(
                f"**Verificación contra {identidad_declarada}:** "
                f"{'coincide' if coincide_declarada else 'no coincide'}."
            )

            st.caption(
                "Se utiliza el mismo embedding de consulta. "
                "Los tiempos de comparación son medianas de 101 "
                "ejecuciones y excluyen extracción, registro y dibujo. "
                "Con galerías pequeñas, la vectorización y la sobrecarga "
                "pueden hacer que 1:N mida parecido o incluso menos que "
                "1:1. Esto no contradice su mayor número de comparaciones."
            )

            exportacion = resultado["tabla"].assign(
                modelo=MODELO,
                detector=detector_reconocimiento,
                consulta_extraccion_mediana_ms=resultado["extraccion_ms"],
                comparacion_1a1_mediana_us=resultado["tiempo_1_us"],
                busqueda_1aN_mediana_us=resultado["tiempo_n_us"],
                repeticiones_extraccion=repeticiones,
            )
            exportar(
                exportacion,
                "identificacion_facelab.csv",
                "exportar_identificacion",
            )

    else:
        st.info("Construye una galería para habilitar la identificación.")


# ============================================================
# PESTAÑA 3
# ============================================================

with tab3:
    st.subheader("MTCNN · RetinaFace · MediaPipe")
    st.write(
        "Los tres detectores reciben la misma imagen RGB "
        "redimensionada como máximo a 1280 × 1280. "
        "Aquí sí puedes usar una fotografía con varios rostros."
    )

    contenido_d, imagen_d = entrada_imagen(
        "Imagen para comparar detectores", "detectores"
    )

    firma_detectores = firma(contenido_d, repeticiones)

    if st.button("Comparar detectores", key="comparar_detectores"):
        if imagen_d is None:
            st.warning("Selecciona una fotografía.")
        else:
            with st.spinner(
                "Cargando, calentando y evaluando detectores..."
            ):
                tabla, vistas = comparar_detectores(
                    imagen_d, repeticiones
                )

            st.session_state["resultado_detectores"] = {
                "firma": firma_detectores,
                "tabla": tabla,
                "vistas": vistas,
            }

    resultado = st.session_state.get("resultado_detectores")

    if resultado and resultado["firma"] == firma_detectores:
        columnas = st.columns(3)

        for columna, detector in zip(
            columnas, ["mtcnn", "retinaface", "mediapipe"]
        ):
            with columna:
                st.markdown(f"**{detector.upper()}**")
                if detector in resultado["vistas"]:
                    st.image(
                        resultado["vistas"][detector],
                        use_container_width=True,
                    )
                else:
                    st.warning("Sin resultado válido.")

        tabla = resultado["tabla"]
        st.dataframe(tabla, use_container_width=True, hide_index=True)

        validos = tabla[tabla["estado"] == "OK"]

        if not validos.empty:
            st.bar_chart(
                validos.set_index("detector")[["mediana_ms"]]
            )

        st.caption(
            "Se mide DeepFace.extract_faces sin alineación: incluye "
            "preprocesamiento, detección y extracción de recortes. "
            "No es una medición exclusiva de la red neuronal. "
            "Las descargas y la primera ejecución quedan fuera."
        )

        st.info(
            "Detectar más rostros no demuestra mayor precisión: "
            "puede haber falsos positivos. Para medir precisión y "
            "exhaustividad hacen falta anotaciones de referencia."
        )

        exportar(
            tabla,
            "detectores_facelab.csv",
            "exportar_detectores",
        )

st.divider()
st.caption(
    "FaceLab demuestra detección y comparación de identidades. "
    "No realiza pruebas de vida ni detección de deepfakes."
)
