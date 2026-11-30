from io import BytesIO
import csv
from pathlib import Path
import tempfile
import zipfile

from django.contrib.auth import get_user_model
from django.test import Client, TestCase, override_settings
from django.urls import reverse
from django.core.files.uploadedfile import SimpleUploadedFile
from PIL import Image

from .models import ImageAnalysis
from .ai.prepare_defacto_copymove import build_manifest
from .ai.extract_defacto_copymove_sources import extract_sources

User = get_user_model()


class FrontendFlowTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(
            username="reviewer@example.com",
            email="reviewer@example.com",
            password="Saffron!River9928",
            first_name="Riya",
            last_name="Reviewer",
        )
        self.client.force_login(self.user)
        self.media = tempfile.TemporaryDirectory()
        override = override_settings(MEDIA_ROOT=self.media.name)
        override.enable()
        self.addCleanup(override.disable)
        self.addCleanup(self.media.cleanup)

    @staticmethod
    def png_upload(name="evidence.png"):
        buffer = BytesIO()
        Image.new("RGB", (12, 8), color=(61, 120, 150)).save(buffer, format="PNG")
        return SimpleUploadedFile(name, buffer.getvalue(), content_type="image/png")

    def test_public_pages_render(self):
        public_client = Client()
        for name in ("home", "about", "how_it_works", "login", "register", "password_reset"):
            response = public_client.get(reverse(name))
            self.assertEqual(response.status_code, 200, name)
        favicon = public_client.get(reverse("favicon"))
        self.assertEqual(favicon.status_code, 200)
        self.assertEqual(favicon["Content-Type"], "image/png")
        favicon.close()

    def test_google_login_is_explicitly_disabled_without_oauth_configuration(self):
        with override_settings(GOOGLE_LOGIN_ENABLED=False):
            response = Client().get(reverse("login"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Google sign-in needs OAuth credentials")
        self.assertContains(response, 'button-google button-full" type="button" disabled')

    def test_defacto_copymove_manifest_builder_uses_source_list_without_scanning_graphs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            images_root = root / "copymove_img"
            annotations_root = root / "copymove_annotations"
            coco_root = root / "dataset"
            image_dir = images_root / "img"
            mask_dir = annotations_root / "probe_mask"
            original_dir = coco_root / "MSCOCO" / "images" / "train2017"
            for directory in (image_dir, mask_dir, original_dir):
                directory.mkdir(parents=True, exist_ok=True)

            stem = "0_000000000071"
            (image_dir / f"{stem}.tif").write_bytes(b"forged-image-placeholder")
            (mask_dir / f"{stem}.jpg").write_bytes(b"probe-mask-placeholder")
            (original_dir / "000000000071.jpg").write_bytes(b"original-image-placeholder")
            source_list = root / "sources.csv"
            with source_list.open("w", encoding="utf-8", newline="") as destination:
                writer = csv.DictWriter(
                    destination,
                    fieldnames=["image_id", "filename", "coco_relative_path", "graph_stems", "copy_move_samples", "missing"],
                )
                writer.writeheader()
                writer.writerow({
                    "image_id": "000000000071",
                    "filename": "000000000071.jpg",
                    "coco_relative_path": "MSCOCO/images/train2017/000000000071.jpg",
                    "graph_stems": stem,
                    "copy_move_samples": 1,
                    "missing": False,
                })
            manifest_path = root / "manifest.csv"

            originals, forged, written = build_manifest(
                images_root, annotations_root, coco_root, source_list, manifest_path
            )

            with written.open("r", encoding="utf-8", newline="") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(originals, 1)
            self.assertEqual(forged, 1)
            self.assertEqual([row["label"] for row in rows], ["original", "copy_move"])
            self.assertEqual({row["source_group"] for row in rows}, {"000000000071"})
            self.assertEqual(rows[0]["mask_path"], "")
            mask_path = Path(rows[1]["mask_path"])
            self.assertEqual(mask_path.parent.name, "probe_mask")
            self.assertEqual(mask_path.name, f"{stem}.jpg")

    def test_defacto_copymove_source_extractor_writes_only_listed_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive_path = root / "train2017.zip"
            source_list = root / "sources.csv"
            output_root = root / "output"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("train2017/000000000071.jpg", b"selected-original")
                archive.writestr("train2017/000000000072.jpg", b"unlisted-original")
            with source_list.open("w", encoding="utf-8", newline="") as destination:
                writer = csv.DictWriter(
                    destination,
                    fieldnames=["image_id", "filename", "coco_relative_path", "copy_move_samples", "missing"],
                )
                writer.writeheader()
                writer.writerow({
                    "image_id": "000000000071",
                    "filename": "000000000071.jpg",
                    "coco_relative_path": "MSCOCO/images/train2017/000000000071.jpg",
                    "copy_move_samples": 1,
                    "missing": True,
                })

            count, extracted_bytes, _ = extract_sources(archive_path, source_list, output_root)

            selected = output_root / "MSCOCO" / "images" / "train2017" / "000000000071.jpg"
            unlisted = output_root / "MSCOCO" / "images" / "train2017" / "000000000072.jpg"
            self.assertEqual(count, 1)
            self.assertEqual(extracted_bytes, len(b"selected-original"))
            self.assertEqual(selected.read_bytes(), b"selected-original")
            self.assertFalse(unlisted.exists())

    def test_private_pages_require_authentication(self):
        self.client.logout()
        for name in ("dashboard", "analyze", "history", "reports", "profile"):
            response = self.client.get(reverse(name))
            self.assertEqual(response.status_code, 302, name)
            self.assertIn(reverse("login"), response.url)

    def test_email_login_and_registration(self):
        self.client.logout()
        response = self.client.post(
            reverse("login"),
            {"username": "reviewer@example.com", "password": "Saffron!River9928"},
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.url, reverse("dashboard"))

        registration_client = Client()
        response = registration_client.post(
            reverse("register"),
            {
                "full_name": "Nila Example",
                "email": "nila@example.com",
                "password1": "GoldenRiver!5820Jigsaw",
                "password2": "GoldenRiver!5820Jigsaw",
            },
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.url, reverse("dashboard"))
        self.assertTrue(User.objects.filter(email="nila@example.com").exists())

    def test_dashboard_uses_account_records(self):
        response = self.client.get(reverse("dashboard"))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["stats"]["total"], 0)
        ImageAnalysis.objects.create(
            user=self.user,
            image=self.png_upload(),
            original_filename="one.png",
            file_size=24,
            status=ImageAnalysis.Status.INCONCLUSIVE,
        )
        response = self.client.get(reverse("dashboard"))
        self.assertEqual(response.context["stats"]["total"], 1)
        self.assertEqual(response.context["stats"]["inconclusive"], 1)

    def test_upload_result_private_image_and_pdf_report(self):
        response = self.client.get(reverse("analyze"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Max 10 MB")
        response = self.client.post(reverse("analyze"), {"image": self.png_upload()})
        self.assertEqual(response.status_code, 302)
        analysis = ImageAnalysis.objects.get(user=self.user)
        self.assertEqual(analysis.status, ImageAnalysis.Status.INCONCLUSIVE)
        self.assertFalse(analysis.model_available)

        result = self.client.get(reverse("analysis_result", args=[analysis.pk]))
        self.assertEqual(result.status_code, 200)
        self.assertContains(result, "Inconclusive")
        self.assertContains(result, "Model confidence")
        self.assertContains(result, "Not available")

        image_response = self.client.get(reverse("analysis_image", args=[analysis.pk]))
        self.assertEqual(image_response.status_code, 200)
        self.assertEqual(image_response["Content-Type"], "image/png")
        self.assertIn("private", image_response["Cache-Control"])
        image_response.close()

        report = self.client.get(reverse("download_report", args=[analysis.pk]))
        self.assertEqual(report.status_code, 200)
        self.assertEqual(report["Content-Type"], "application/pdf")
        self.assertIn("private", report["Cache-Control"])
        self.assertTrue(report.content.startswith(b"%PDF-1.4"))
        self.assertIn(b"Not configured", report.content)

    def test_model_result_and_localization_outputs_are_private_and_reported(self):
        analysis = ImageAnalysis.objects.create(
            user=self.user,
            image=self.png_upload("forged-evidence.png"),
            original_filename="forged-evidence.png",
            file_size=24,
            status=ImageAnalysis.Status.FORGED,
            model_available=True,
            forgery_type=ImageAnalysis.ForgeryType.COPY_MOVE,
            confidence_score=96.4,
            model_version="doctored-image-v1-test",
        )
        analysis.heatmap.save("localization.png", self.png_upload("localization.png"), save=True)

        result = self.client.get(reverse("analysis_result", args=[analysis.pk]))
        self.assertEqual(result.status_code, 200)
        self.assertContains(result, "Forged image predicted")
        self.assertContains(result, "96.4%")
        self.assertContains(result, "Copy-move")
        self.assertContains(result, reverse("analysis_heatmap", args=[analysis.pk]))

        heatmap = self.client.get(reverse("analysis_heatmap", args=[analysis.pk]))
        self.assertEqual(heatmap.status_code, 200)
        self.assertEqual(heatmap["Content-Type"], "image/png")
        self.assertIn("private", heatmap["Cache-Control"])
        heatmap.close()

        report = self.client.get(reverse("download_report", args=[analysis.pk]))
        self.assertEqual(report.status_code, 200)
        self.assertIn(b"96.4% calibrated class score", report.content)
        self.assertIn(b"Copy-move", report.content)
        self.assertIn(b"Generated; view overlay", report.content)

        other_user = User.objects.create_user(
            username="heatmap-owner@example.com",
            email="heatmap-owner@example.com",
            password="Saffron!River9928",
        )
        other_client = Client()
        other_client.force_login(other_user)
        self.assertEqual(other_client.get(reverse("analysis_heatmap", args=[analysis.pk])).status_code, 404)

    def test_analysis_records_are_private_to_the_owner(self):
        analysis = ImageAnalysis.objects.create(
            user=self.user,
            image=self.png_upload(),
            original_filename="private.png",
            file_size=24,
        )
        other_user = User.objects.create_user(
            username="other@example.com",
            email="other@example.com",
            password="Saffron!River9928",
        )
        other_client = Client()
        other_client.force_login(other_user)
        for name in ("analysis_result", "analysis_image", "download_report"):
            response = other_client.get(reverse(name, args=[analysis.pk]))
            self.assertEqual(response.status_code, 404, name)

    def test_history_reports_and_profile(self):
        self.assertEqual(self.client.get(reverse("history")).status_code, 200)
        self.assertEqual(self.client.get(reverse("history") + "?q=missing").status_code, 200)
        self.assertEqual(self.client.get(reverse("reports")).status_code, 200)
        self.assertEqual(self.client.get(reverse("profile")).status_code, 200)
        response = self.client.post(
            reverse("profile"),
            {"full_name": "Riya Updated", "email": "updated@example.com"},
        )
        self.assertEqual(response.status_code, 302)
        self.user.refresh_from_db()
        self.assertEqual(self.user.get_full_name(), "Riya Updated")
        self.assertEqual(self.user.email, "updated@example.com")
