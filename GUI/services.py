from functools import lru_cache
from threading import Lock


_lock = Lock()


@lru_cache(maxsize=1)
def _load(checkpoint, device):
    from .annotator import Annotator

    return Annotator(checkpoint, device)


def annotate(text, checkpoint, device):
    with _lock:
        annotations = _load(checkpoint, device).annotate(text)
    return {"Text": text, "Annotations": annotations}


def read_text(text, upload):
    if upload is not None:
        if text or not upload.name.lower().endswith(".txt"):
            raise ValueError("Pasirinkite vieną .txt failą arba įveskite tekstą.")
        try:
            text = upload.read().decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("Išsaugokite failą UTF-8 koduote ir bandykite dar kartą.") from None
    if not text.lstrip("\ufeff").strip() or "\x00" in text:
        raise ValueError("Pateikite netuščią tekstą arba tekstinį failą.")
    return text
