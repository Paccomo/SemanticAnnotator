from unittest.mock import patch

from django.conf import settings
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase

from .services import read_text


class DemoTests(SimpleTestCase):
    def test_input(self):
        response = self.client.get("/")
        self.assertContains(response, "Įvesti tekstą")
        self.assertContains(response, "Įkelti failą")

    @patch("GUI.services._load")
    def test_file_preserves_offsets_and_overlaps(self, load):
        text = "🌿\r\nĄžuolas a\u0301 </script>"
        spans = [{"Element": role, "Start": 3, "End": 10} for role in ("Agent", "Patient")]
        load.return_value.annotate.return_value = spans
        response = self.client.post("/anotacijos/", {
            "file": SimpleUploadedFile("a.TXT", text.encode()),
        })
        load.assert_called_once_with(settings.BASE / "model/best.pt", settings.DEVICE)
        load.return_value.annotate.assert_called_once_with(text)
        self.assertEqual(response.context["result"], {"Text": text, "Annotations": spans})
        self.assertNotContains(response, "Ąžuolas a\u0301 </script>")

    @patch("GUI.services._load")
    def test_empty_predictions(self, load):
        load.return_value.annotate.return_value = []
        response = self.client.post("/anotacijos/", {"text": "  žodis  "})
        load.return_value.annotate.assert_called_once_with("  žodis  ")
        self.assertContains(response, "Modelis nerado anotacijų")

    @patch("GUI.services._load")
    def test_invalid_inputs(self, load):
        for payload in [
            {"text": "  "}, {"text": "a " * 4001},
            {"file": SimpleUploadedFile("a.pdf", b"test")},
            {"file": SimpleUploadedFile("a.txt", b"\xff")},
            {"file": SimpleUploadedFile("a.txt", b"a" * (settings.MAX_BYTES + 1))},
        ]:
            self.assertEqual(self.client.post("/anotacijos/", payload).status_code, 400)
        load.assert_not_called()

    def test_limit(self):
        text = "ą " * 4000
        self.assertEqual(read_text(text, None, settings.MAX_BYTES, settings.MAX_WORDS), text)
