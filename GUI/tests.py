from unittest.mock import patch

from django.conf import settings
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase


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
            {"text": "  "},
            {"file": SimpleUploadedFile("a.pdf", b"test")},
            {"file": SimpleUploadedFile("a.txt", b"\xff")},
        ]:
            self.assertEqual(self.client.post("/anotacijos/", payload).status_code, 400)
        load.assert_not_called()

    @patch("GUI.services._load")
    def test_long_inputs_reach_model_intact(self, load):
        model = load.return_value
        model.annotate.return_value = []
        text = "Ąžuolas " * 500_000 + "pabaiga."
        upload = SimpleUploadedFile("long.txt", text.encode())
        for payload in [{"text": text}, {"file": upload}]:
            with self.subTest(field=next(iter(payload))):
                model.reset_mock()
                response = self.client.post("/anotacijos/", payload)
                self.assertEqual(response.status_code, 200)
                model.annotate.assert_called_once_with(text)
