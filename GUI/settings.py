import os
import secrets
from pathlib import Path

BASE = Path(__file__).resolve().parent
SECRET_KEY = secrets.token_urlsafe(48)
ALLOWED_HOSTS = ["localhost", "127.0.0.1", "[::1]"]
LANGUAGE_CODE = "lt"
ROOT_URLCONF = "GUI.urls"
INSTALLED_APPS = ["django.contrib.staticfiles"]
MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]
TEMPLATES = [{
    "BACKEND": "django.template.backends.django.DjangoTemplates",
    "DIRS": [BASE / "templates"],
}]
STATIC_URL = "/static/"
STATICFILES_DIRS = [BASE / "static"]
CHECKPOINT = BASE / "model" / "best.pt"
DEVICE = os.getenv("ANNOTATOR_DEVICE", "auto")
MAX_WORDS = 4000
MAX_BYTES = 256 * 1024
DATA_UPLOAD_MAX_MEMORY_SIZE = 4 * 1024 * 1024
