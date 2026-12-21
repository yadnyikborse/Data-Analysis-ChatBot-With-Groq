import io
import unittest
from types import SimpleNamespace

import pandas as pd
from docx import Document

from LANGCHAIN_BASICS.data_analysis import (
    MAX_CONTEXT_CHARS,
    DataFileError,
    combine_contexts,
    process_uploaded_file,
    summarize_dataframe,
)
from LANGCHAIN_BASICS.model_options import build_model_options


class DataAnalysisTests(unittest.TestCase):
    def test_csv_context_contains_aggregates_without_raw_customer_values(self):
        csv_content = (
            b"customer_id,customer_name,revenue\n"
            b"C101,Alice,10\n"
            b"C102,Bob,20\n"
            b"C103,Cara,30\n"
            b"C104,Dev,40\n"
            b"C105,Elle,50\n"
        )

        context = process_uploaded_file("customers.csv", csv_content)

        self.assertIn("Rows: 5", context)
        self.assertIn("mean=30", context)
        self.assertNotIn("Alice", context)
        self.assertNotIn("C101", context)

    def test_excel_and_json_files_are_summarized(self):
        frame = pd.DataFrame({"sales": [10, 20, 30, 40, 50]})
        workbook = io.BytesIO()
        frame.to_excel(workbook, index=False)
        json_content = b'{"records":[{"sales":10},{"sales":20},{"sales":30},{"sales":40},{"sales":50}]}'

        self.assertIn("Rows: 5", process_uploaded_file("sales.xlsx", workbook.getvalue()))
        self.assertIn("mean=30", process_uploaded_file("sales.json", json_content))

    def test_category_groups_below_five_are_suppressed(self):
        frame = pd.DataFrame(
            {
                "region": ["North"] * 6 + ["South"] * 4,
                "customer_name": [f"Customer {index}" for index in range(10)],
            }
        )

        context = summarize_dataframe(frame, "Customer table")

        self.assertIn("North: 6", context)
        self.assertNotIn("South", context)
        self.assertNotIn("Customer 0", context)

    def test_sensitive_categories_are_not_exposed(self):
        frame = pd.DataFrame(
            {
                "birth_date": ["2000-01-01"] * 5,
                "dob": ["2000-01-02"] * 5,
                "tax_id": ["TAX123"] * 5,
                "gender": ["Other"] * 5,
            }
        )

        context = summarize_dataframe(frame, "Sensitive table")

        self.assertNotIn("2000-01-01", context)
        self.assertNotIn("2000-01-02", context)
        self.assertNotIn("TAX123", context)
        self.assertNotIn("Other", context)

    def test_duplicate_model_names_are_disambiguated(self):
        models = [
            SimpleNamespace(
                id="model-a",
                name="Shared name",
                active=True,
                input_modalities=["text"],
                output_modalities=["text"],
                supported_sampling_parameters=["temperature"],
            ),
            SimpleNamespace(
                id="model-b",
                name="Shared name",
                active=True,
                input_modalities=["text"],
                output_modalities=["text"],
                supported_sampling_parameters=["temperature"],
            ),
        ]

        options = build_model_options(models)

        self.assertEqual(
            options,
            {
                "Shared name": "model-a",
                "Shared name (model-b)": "model-b",
            },
        )

    def test_text_and_word_content_is_extracted(self):
        document = Document()
        document.add_paragraph("Quarterly customer report")
        word_file = io.BytesIO()
        document.save(word_file)

        self.assertIn(
            "Quarterly customer report",
            process_uploaded_file("report.txt", b"Quarterly customer report"),
        )
        self.assertIn(
            "Quarterly customer report",
            process_uploaded_file("report.docx", word_file.getvalue()),
        )

    def test_rejects_oversized_and_invalid_json_files(self):
        with self.assertRaisesRegex(DataFileError, "10 MB"):
            process_uploaded_file("large.csv", b"x" * (10 * 1024 * 1024 + 1))
        with self.assertRaisesRegex(DataFileError, "Invalid JSON"):
            process_uploaded_file("broken.json", b"{broken")

    def test_rejects_invalid_excel_workbook(self):
        with self.assertRaises(DataFileError):
            process_uploaded_file("broken.xls", b"not an Excel workbook")
        with self.assertRaises(DataFileError):
            process_uploaded_file("broken.xlsx", b"not an Excel workbook")

    def test_combined_context_is_capped(self):
        context = combine_contexts(["a" * MAX_CONTEXT_CHARS, "extra"])

        self.assertLessEqual(len(context), MAX_CONTEXT_CHARS + 60)
        self.assertIn("Additional uploaded context omitted", context)


if __name__ == "__main__":
    unittest.main()
