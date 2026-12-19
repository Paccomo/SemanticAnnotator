from django.contrib.staticfiles import views as static
from django.urls import path

from . import views

urlpatterns = [
    path("", views.index, name="index"),
    path("anotacijos/", views.annotate, name="annotate"),
    path("static/<path:path>", static.serve, {"insecure": True}),
]
