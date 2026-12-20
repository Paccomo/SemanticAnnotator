from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.conf import settings
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase


class InferenceTests(SimpleTestCase):
    def test_local_checkpoint_and_unicode_windows(self):
        import torch

        from .annotator import Annotator
        from .network import ID_TO_ROLE, SemanticAnnotationModel

        config = dict(vocab_size=257, n_embed=8, n_head=2, n_layer=1, block_size=12, dropout=0, pad_id=256)
        model = SemanticAnnotationModel(**config)
        # All roles pass the threshold for each candidate, regardless of random weights.
        with torch.no_grad():
            model.span_head.weight.zero_()
            model.span_head.bias.fill_(1)
        metadata = {
            "roles": ID_TO_ROLE, "model_config": config,
            "tokenizer": {"vocab": {i: bytes([i]) for i in range(256)}, "merges": {}},
            "batch_size": 2, "overlap_tokens": 4, "decoder_threshold": 0.5,
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.pt"
            torch.save({"model": model.state_dict(), "metadata": metadata,
                        "same_role_overlap_threshold": None}, path)
            annotator = Annotator(path, "cpu")
        text = "Ąžuolas.\r\n" * 3 + "a\u0301"
        spans = annotator.annotate(text)
        triples = [(s["Start"], s["End"], s["Element"]) for s in spans]
        self.assertEqual(triples, sorted(set(triples)))
        self.assertEqual(len(ID_TO_ROLE), 10)
        for role in ID_TO_ROLE:
            self.assertEqual([a for a, b, r in triples if r == role and text[a:b] == "Ąžuolas"], [0, 10, 20])
            self.assertIn((30, 32, role), triples)
        annotator.threshold = 1.0
        self.assertEqual(annotator.annotate(text), [])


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
        self.assertContains(response, "Anotavimo trukmė")
        self.assertNotContains(response, "Ąžuolas a\u0301 </script>")

    @patch("GUI.services._load")
    def test_empty_predictions(self, load):
        load.return_value.annotate.return_value = []
        with patch("GUI.services.perf_counter", side_effect=[10.0, 11.125]):
            response = self.client.post("/anotacijos/", {"text": "  žodis  "})
        self.assertContains(response, "Anotavimo trukmė: 1,125 s")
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
