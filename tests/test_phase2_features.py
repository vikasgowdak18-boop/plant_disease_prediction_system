import json
from pathlib import Path
import tempfile
import unittest

from database import clear_history, fetch_history, get_analytics_summary, init_db, log_prediction
from disease_kb import get_symptoms_and_causes
from app import make_upload_history_key


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class DiseaseKnowledgeBaseTests(unittest.TestCase):
    def test_all_model_classes_have_symptoms_and_causes(self):
        labels_path = PROJECT_ROOT / "model" / "class_names.json"
        class_names = json.loads(labels_path.read_text(encoding="utf-8"))

        self.assertEqual(len(class_names), 38)
        for label in class_names:
            with self.subTest(label=label):
                details = get_symptoms_and_causes(label)
                self.assertNotEqual(details["category"], "Unknown")
                self.assertTrue(details["symptoms"])
                self.assertTrue(details["causes"])


class UploadHistoryKeyTests(unittest.TestCase):
    def test_key_is_stable_across_reruns_and_changes_with_content(self):
        first = make_upload_history_key("leaf.jpg", b"image content")
        repeated = make_upload_history_key("leaf.jpg", b"image content")
        changed = make_upload_history_key("leaf.jpg", b"different content")

        self.assertEqual(first, repeated)
        self.assertNotEqual(first, changed)


class PredictionHistoryTests(unittest.TestCase):
    def test_history_analytics_and_clear_use_persistent_records(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "predictions.db"
            init_db(db_path)

            first_id = log_prediction(
                filename="apple-scab.jpg",
                raw_label="Apple___Apple_scab",
                plant="Apple",
                condition="Apple Scab",
                confidence=82.4,
                is_healthy=False,
                is_uncertain=False,
                db_path=db_path,
            )
            second_id = log_prediction(
                filename="apple-healthy.jpg",
                raw_label="Apple___healthy",
                plant="Apple",
                condition="Healthy",
                confidence=71.2,
                is_healthy=True,
                is_uncertain=True,
                db_path=db_path,
            )

            history = fetch_history(limit=10, db_path=db_path)
            summary = get_analytics_summary(db_path)

            self.assertGreater(second_id, first_id)
            self.assertEqual([row["filename"] for row in history], ["apple-healthy.jpg", "apple-scab.jpg"])
            self.assertEqual(summary["total_scans"], 2)
            self.assertEqual(summary["healthy_count"], 0)
            self.assertEqual(summary["diseased_count"], 1)
            self.assertEqual(summary["uncertain_count"], 1)
            self.assertAlmostEqual(summary["avg_confidence"], 76.8)
            self.assertEqual(summary["by_plant"], {"Apple": 2})

            clear_history(db_path)
            self.assertEqual(fetch_history(limit=10, db_path=db_path), [])
            self.assertEqual(get_analytics_summary(db_path)["total_scans"], 0)


if __name__ == "__main__":
    unittest.main()
