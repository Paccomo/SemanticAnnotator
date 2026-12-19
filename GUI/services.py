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


def read_text(text, upload, max_bytes, max_words):
    if upload is not None:
        if text or not upload.name.lower().endswith(".txt"):
            raise ValueError("Pasirinkite vieną .txt failą arba įveskite tekstą.")
        if upload.size > max_bytes:
            raise ValueError("Failas per didelis. Pasirinkite iki 256 KiB dydžio failą.")
        try:
            text = upload.read().decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("Išsaugokite failą UTF-8 koduote ir bandykite dar kartą.") from None
    if not text.lstrip("\ufeff").strip() or "\x00" in text:
        raise ValueError("Pateikite netuščią tekstą arba tekstinį failą.")
    if len(text.encode("utf-8")) > max_bytes or len(text.split()) > max_words:
        raise ValueError("Tekstas viršija 4 000 žodžių arba 256 KiB ribą.")
    return text
