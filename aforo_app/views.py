from django.shortcuts import render
from django.shortcuts import render
from django.http import StreamingHttpResponse
from .models import AforoConfig
from .cv_tracker import get_frame_generator
# Create your views here.
from django.http import JsonResponse
from .models import AforoLog 
from django.core.exceptions import ObjectDoesNotExist

def aforo_dashboard(request):
    """
    Vista principal que muestra el dashboard y los datos de configuración.
    """
    # Intentar obtener la única instancia de configuración
    try:
        config = AforoConfig.objects.first()
    except AforoConfig.DoesNotExist:
        # Si no existe, crear una instancia inicial con valores por defecto
        config = AforoConfig.objects.create() 

    context = {
        'aforo_config': config,
    }
    return render(request, 'aforo_app/aforo_dashboard.html', context)

def video_feed(request):
    """
    Vista de streaming que usa StreamingHttpResponse para enviar
    frames JPEG desde el generador de OpenCV.
    """
    return StreamingHttpResponse(
        get_frame_generator(), 
        content_type='multipart/x-mixed-replace; boundary=frame'
    )

def latest_detection_data(request):
    """
    Devuelve los datos del último registro de detección de persona (NUEVO o FRECUENTE).
    """
    try:
        # Busca el último log que sea una persona detectada (no un log genérico)
        latest_log = AforoLog.objects.filter(
            tipo_evento__in=['NUEVO', 'FRECUENTE']
        ).latest('timestamp') 

        data = {
            'success': True,
            'timestamp': latest_log.timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            'tipo_evento': latest_log.tipo_evento,
            'contextura': latest_log.contextura,
            # color_vestimenta ahora es Superior
            'color_vestimenta_superior': latest_log.color_vestimenta, 
            # tono_piel ahora es Inferior
            'color_vestimenta_inferior': latest_log.tono_piel,         
            'descripcion_legible': latest_log.descripcion_usuario
        }
    except AforoLog.DoesNotExist:
        # Si no hay logs aún
        data = {
            'success': False,
            'message': 'No hay detecciones de personas en el historial.'
        }
    except ObjectDoesNotExist:
        # Manejo de error si no hay ningún log en la tabla
        data = {
            'success': False,
            'message': 'La tabla de logs está vacía.'
        }
    
    return JsonResponse(data)