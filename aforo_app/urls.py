from django.urls import path
from . import views

urlpatterns = [
    # Ruta principal para el dashboard (http://127.0.0.1:8000/aforo/)
    path('', views.aforo_dashboard, name='aforo_dashboard'),
    
    # Ruta para el stream de video (usado internamente por el HTML)
    path('video_feed/', views.video_feed, name='video_feed'),


]