import cv2
import numpy as np
import os
import time
from .models import AforoConfig, AforoLog 
from datetime import timedelta
from django.utils import timezone 

# --- 1. CONFIGURACIÓN DEL MODELO DE DETECCIÓN DE CUERPO COMPLETO ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Rutas para MobileNet-SSD (detección de cuerpo completo)
# ¡Asegúrate de que estos archivos estén en tu carpeta modelos_ia!
RUTA_MODELO_PESOS = os.path.join(BASE_DIR, '..', 'modelos_ia', 'MobileNetSSD_deploy.caffemodel')
RUTA_MODELO_CONFIG = os.path.join(BASE_DIR, '..', 'modelos_ia', 'MobileNetSSD_deploy.prototxt')

MIN_CONFIDENCE = 0.5 
# Clase 15 es 'person' en el dataset COCO/MobileNet-SSD
PERSON_CLASS_INDEX = 15 

net = None
try:
    net = cv2.dnn.readNetFromCaffe(RUTA_MODELO_CONFIG, RUTA_MODELO_PESOS)
except Exception as e:
    print(f"ERROR CV: No se pudo cargar el modelo MobileNet-SSD. Error: {e}")
    
# --- 2. VARIABLES GLOBALES DE RASTREO Y CONTEO ---
next_object_id = 0
objects = {} 
max_age = 50 

# ---------------------------------------------------------------------
# --- FUNCIONES AUXILIARES PARA ANÁLISIS DE ATRIBUTOS Y FRECUENCIA ---
# ---------------------------------------------------------------------

def get_color_name_real(B, G, R):
    """Clasificación del color BGR basada en umbrales HSV mejorados."""
    b, g, r = int(B), int(G), int(R)

    hsv = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0][0]
    H, S, V = hsv[0], hsv[1], hsv[2]

    if V < 50: return "Negro Oscuro"
    if S < 25 and V > 200: return "Blanco Brillante"
    if S < 50: return "Gris"
    
    if H < 10 or H > 165: return "Rojo"
    if H < 25: return "Naranja"
    if H < 40: return "Amarillo"
    if H < 75: return "Verde"
    if H < 130: return "Azul"
    if H < 155: return "Púrpura/Magenta"
    
    return "Marrón/Indefinido"


def generar_descripcion_usuario(frame, x_min, y_min, x_max, y_max):
    """
    Genera un diccionario de atributos usando el Bounding Box de cuerpo completo.
    Lógica optimizada para robustez (Vestimenta Inferior reemplaza Tono de Piel).
    """
    (h, w) = frame.shape[:2]
    box_width = x_max - x_min
    box_height = y_max - y_min

    # --- 1. Análisis de Contextura (Heurística de tamaño y relación W/H) ---
    aspect_ratio = box_width / box_height if box_height > 0 else 0
    
    if box_height > h * 0.75:
        contextura = "Gran Contextura (Cerca)" # Si ocupa mucho del frame
    elif aspect_ratio > 0.6:
        contextura = "Ancha/Robusta"
    elif aspect_ratio < 0.35:
        contextura = "Delgada/Estrecha"
    else:
        contextura = "Media/Estándar"

    # --- 2. Análisis del Color de Vestimenta Superior (Torso: 25% al 50% de la altura) ---
    roi_ropa_top = int(y_min + box_height * 0.25) 
    roi_ropa_bottom = int(y_min + box_height * 0.50)
    
    color_vestimenta_str = "No Visible" # Vestimenta Superior
    if roi_ropa_top < roi_ropa_bottom and box_width > 0:
        area_ropa = frame[max(0, roi_ropa_top):min(h, roi_ropa_bottom), max(0, x_min):min(w, x_max)]
        if area_ropa.size > 0:
            color_promedio = np.mean(area_ropa, axis=(0, 1))
            color_vestimenta_str = get_color_name_real(*color_promedio)

    # --- 3. Análisis de Vestimenta Inferior (Pantalón/Falda: 60% al 90% de la altura) ---
    # Usamos este atributo más estable en lugar del Tono de Piel.
    roi_pantalon_top = int(y_min + box_height * 0.60)
    roi_pantalon_bottom = int(y_min + box_height * 0.90)

    color_pantalon_str = "No Visible" # Vestimenta Inferior (usará el campo 'tono_piel' del modelo)
    if roi_pantalon_top < roi_pantalon_bottom and box_width > 0:
        area_pantalon = frame[max(0, roi_pantalon_top):min(h, roi_pantalon_bottom), max(0, x_min):min(w, x_max)]
        if area_pantalon.size > 0:
            color_promedio_pantalon = np.mean(area_pantalon, axis=(0, 1))
            color_pantalon_str = get_color_name_real(*color_promedio_pantalon)

    descripcion_legible = (
        f"Contextura: {contextura}. Superior: {color_vestimenta_str}. Inferior: {color_pantalon_str}."
    )
    
    # El campo 'tono_piel' ahora almacena el 'color_pantalon_str'
    return {
        'contextura': contextura,
        'color_vestimenta': color_vestimenta_str, 
        'tono_piel': color_pantalon_str,         
        'descripcion_legible': descripcion_legible
    }


def check_frequent_customer(atributos):
    """
    Busca coincidencias en la BD usando los campos estructurados.
    Ahora utiliza Contextura, Color Superior y Color Inferior para la coincidencia.
    """
    time_limit = timezone.now() - timedelta(days=30)
    
    is_frequent = AforoLog.objects.filter(
        contextura=atributos['contextura'],
        color_vestimenta=atributos['color_vestimenta'],
        tono_piel=atributos['tono_piel'],
        timestamp__gt=time_limit
    ).exists()
    
    return is_frequent


# ---------------------------------------------------------------------
# --- BUCLE PRINCIPAL DE STREAMING (SIN CAMBIOS FUNDAMENTALES) ---
# ---------------------------------------------------------------------

def get_frame_generator():
    global next_object_id, objects
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: No se pudo abrir la cámara.")
        return

    next_object_id = 0
    objects = {}
    AforoConfig.objects.update(personas_actuales=0)
    
    while True:
        ret, frame = cap.read()
        if not ret: break

        (h, w) = frame.shape[:2]
        
        try:
            config = AforoConfig.objects.first()
            if not config: break 
        except Exception:
             break

        # --- Detección y Rastreo ---
        detections = []
        if net:
            # El blob debe ser ajustado a 300x300 para MobileNet-SSD
            blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5)
            net.setInput(blob)
            detections = net.forward()
        
        deleted_ids = []
        
        for i in range(0, detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            idx = int(detections[0, 0, i, 1])

            # Solo procesamos detecciones de cuerpo completo ('person')
            if confidence > MIN_CONFIDENCE and idx == PERSON_CLASS_INDEX:
                
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (x_min, y_min, x_max, y_max) = box.astype("int")

                x_min = max(0, x_min)
                y_min = max(0, y_min)
                x_max = min(w, x_max)
                y_max = min(h, y_max)

                center_x = (x_min + x_max) // 2
                center_y = (y_min + y_max) // 2
                
                # --- Lógica de Rastreo y Conteo ---
                assigned_id = -1
                min_dist = float('inf')
                
                # Busca el objeto más cercano (rastreo simple)
                for obj_id, (old_center_x, old_center_y, _, _) in objects.items():
                    dist = np.sqrt((center_x - old_center_x)**2 + (center_y - old_center_y)**2)
                    if dist < 100 and dist < min_dist: 
                        min_dist = dist
                        assigned_id = obj_id

                if assigned_id != -1:
                    old_count = objects[assigned_id][3] if len(objects[assigned_id]) == 4 else 0
                    objects[assigned_id] = (center_x, center_y, 0, old_count) 
                else:
                    objects[next_object_id] = (center_x, center_y, 0, 0)
                    assigned_id = next_object_id
                    next_object_id += 1

                
                current_obj = objects[assigned_id]
                current_detected_count = current_obj[3]
                
                tipo_evento = "DETECTADO" 
                status_text_display = "RASTREADA" 

                if current_detected_count == 0:
                    # Es la primera vez que se detecta a esta ID en el frame actual (ENTRADA)
                    
                    # Generar atributos ESTUCTURADOS (usando la lógica de cuerpo/vestimenta)
                    atributos = generar_descripcion_usuario(frame, x_min, y_min, x_max, y_max) 
                    
                    # Lógica de Clasificación de Clientes (FRECUENTE/NUEVO)
                    is_frequent = check_frequent_customer(atributos)
                    tipo_evento = "FRECUENTE" if is_frequent else "NUEVO"
                    
                    config.personas_actuales += 1
                    config.save()

                    # Guardar en la BD usando los NUEVOS campos estructurados
                    AforoLog.objects.create(
                        tipo_evento=tipo_evento,
                        conteo_actual=config.personas_actuales,
                        contextura=atributos['contextura'],
                        color_vestimenta=atributos['color_vestimenta'],
                        tono_piel=atributos['tono_piel'], 
                        descripcion_usuario=atributos['descripcion_legible'] 
                    )
                    
                    objects[assigned_id] = (center_x, center_y, 0, 1) 
                    
                    print(f"**PERSONA DETECTADA (ID {assigned_id})**. Tipo: {tipo_evento}. Aforo: {config.personas_actuales}.")
                    
                
                # --- DISEÑO PROFESIONAL: Dibujar Bounding Box ---
                
                if current_detected_count == 0:
                    box_color = (255, 255, 0) # Cyan/Amarillo: NUEVO ID en el frame
                    status_text_display = "NUEVO ID"
                else:
                    box_color = (0, 255, 0) # Verde: RASTREADA
                    status_text_display = "RASTREADA"
                
                if tipo_evento == "FRECUENTE":
                    box_color = (255, 165, 0) # Naranja: Cliente Frecuente
                    status_text_display = "FRECUENTE"

                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), box_color, 2)
                cv2.putText(frame, f"ID:{assigned_id} ({status_text_display})", (x_min, y_min - 10), cv2.FONT_HERSHEY_DUPLEX, 0.6, box_color, 2)
        
        # Lógica de salida y limpieza de IDs (sin cambios)
        for obj_id, (center_x, center_y, age, detected_count) in list(objects.items()):
            
            objects[obj_id] = (center_x, center_y, age + 1, detected_count)
            
            if objects[obj_id][2] > max_age:
                
                if detected_count > 0:
                    config.personas_actuales -= 1
                    config.save()
                    print(f"**PERSONA ABANDONA FRAME (ID {obj_id})**. Aforo: {config.personas_actuales}.")

                deleted_ids.append(obj_id)

        for obj_id in deleted_ids:
            if obj_id in objects:
                del objects[obj_id]

        # --- DISEÑO PROFESIONAL: Panel de Indicador de Aforo (sin cambios) ---
        personas_actuales = config.personas_actuales
        
        if personas_actuales > 0:
            status_text = "DETECTANDO 👀"
            box_color_panel = (0, 255, 0)
        else:
            status_text = "INACTIVO 😴"
            box_color_panel = (255, 0, 0)

        texto_conteo = f"{personas_actuales}"
        
        panel_width = 320
        panel_height = 80
        cv2.rectangle(frame, (w - panel_width, 0), (w, panel_height), (50, 50, 50), cv2.FILLED) 
        cv2.rectangle(frame, (w - panel_width, 0), (w - panel_width + 10, panel_height), box_color_panel, cv2.FILLED) 

        cv2.putText(frame, "PERSONAS DETECTADAS", (w - 300, 25), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1)
        cv2.putText(frame, texto_conteo, (w - 280, 65), cv2.FONT_HERSHEY_DUPLEX, 1.2, box_color_panel, 2)


        # --- Devolver el frame como JPEG para streaming ---
        ret, jpeg = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n\r\n')

    cap.release()