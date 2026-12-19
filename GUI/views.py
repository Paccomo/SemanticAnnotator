import logging

from django.conf import settings
from django.shortcuts import render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_GET, require_POST

from . import services

logger = logging.getLogger(__name__)


@require_GET
def index(request):
    return render(request, "input.html")


@never_cache
@require_POST
def annotate(request):
    text = request.POST.get("text", "")
    upload = request.FILES.get("file")
    try:
        if len(request.FILES.getlist("file")) > 1:
            raise ValueError("Pasirinkite tik vieną failą.")
        source = services.read_text(text, upload, settings.MAX_BYTES, settings.MAX_WORDS)
    except ValueError as exc:
        error, status = str(exc), 400
    else:
        try:
            result = services.annotate(source, settings.CHECKPOINT, settings.DEVICE)
        except Exception:
            logger.exception("Annotation failed")
            error, status = "Anotuoti nepavyko. Patikrinkite modelio failą ir įrenginio nustatymus.", 503
        else:
            return render(request, "result.html", {"result": result, "words": len(source.split())})
    return render(request, "input.html", {"text": text, "error": error, "file_mode": upload is not None}, status=status)
