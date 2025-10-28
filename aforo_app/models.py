from django.db import models

class AforoConfig(models.Model):
    nombre_local = models.CharField(max_length=100, default="Mi Establecimiento")
    aforo_maximo = models.IntegerField(default=50)
    personas_actuales = models.IntegerField(default=0)
    
    def __str__(self):
        return self.nombre_local

class AforoLog(models.Model):
    timestamp = models.DateTimeField(auto_now_add=True)
    # El tipo de evento (NUEVO, FRECUENTE)
    tipo_evento = models.CharField(max_length=10, default="DETECTADO") 
    conteo_actual = models.IntegerField(default=0)
    
    # --- CAMPOS ESTRUCTURADOS PARA CLASIFICACIÓN ---
    contextura = models.CharField(max_length=20, blank=True, null=True)
    color_vestimenta = models.CharField(max_length=20, blank=True, null=True) # Usado para color superior
    tono_piel = models.CharField(max_length=20, blank=True, null=True)         # Usado para color inferior/pantalón
    
    descripcion_usuario = models.TextField(blank=True, null=True) 

    def __str__(self):
        return f"{self.timestamp.strftime('%Y-%m-%d %H:%M:%S')} - {self.tipo_evento} ({self.conteo_actual})"