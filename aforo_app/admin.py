from django.contrib import admin
from django.contrib import admin
from .models import AforoConfig, AforoLog
# Register your models here.

@admin.register(AforoConfig)
class AforoConfigAdmin(admin.ModelAdmin):
    list_display = ('nombre_local', 'aforo_maximo', 'personas_actuales')
    # Previene modificar el conteo actual directamente en el Admin, solo la IA lo hace
    readonly_fields = ('personas_actuales',) 

# Registrar el modelo de Logs
@admin.register(AforoLog)
class AforoLogAdmin(admin.ModelAdmin):
    list_display = ('timestamp', 'tipo_evento', 'conteo_actual')
    list_filter = ('tipo_evento',)
    search_fields = ('tipo_evento',)
    readonly_fields = ('timestamp', 'tipo_evento', 'conteo_actual')