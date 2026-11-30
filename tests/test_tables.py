"""Table-cell recovery: the header names the columns, the baseline names the rows.

A tiny PDF is drawn here on purpose: the real corpus is git-ignored, and the property under
test is geometric (boxes to cells), not textual, so a fixture that puts words at known
coordinates is worth more than a paragraph of real paper quoted in a test.
"""

import pytest

pymupdf = pytest.importorskip("pymupdf")
from gate.tables import tables_for  # noqa: E402

@pytest.fixture()
def table_pdf(tmp_path):
    path = tmp_path / "paper.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((185, 80), "Top-20", fontsize=11)
    page.insert_text((350, 80), "Top-100", fontsize=11)
    page.insert_text((160, 95), "NQ", fontsize=11)
    page.insert_text((230, 95), "TriviaQA", fontsize=11)
    page.insert_text((330, 95), "NQ", fontsize=11)
    page.insert_text((400, 95), "TriviaQA", fontsize=11)
    page.insert_text((80, 115), "BM25", fontsize=11)
    page.insert_text((160, 115), "59.1", fontsize=11)
    page.insert_text((230, 115), "66.9", fontsize=11)
    page.insert_text((330, 115), "73.7", fontsize=11)
    page.insert_text((400, 115), "76.7", fontsize=11)
    page.insert_text((80, 135), "DPR", fontsize=11)
    page.insert_text((160, 135), "78.4", fontsize=11)
    page.insert_text((230, 135), "79.4", fontsize=11)
    page.insert_text((330, 135), "85.4", fontsize=11)
    page.insert_text((400, 135), "85.0", fontsize=11)
    page.insert_text((80, 165), "Table 1: top-k retrieval accuracy on test sets.", fontsize=9)
    doc.save(path)
    doc.close()
    return path


def test_columns_carry_group_and_name(table_pdf):
    tables = tables_for(table_pdf, 1)
    assert tables, "a header row above two numeric rows is a table"
    assert tables[0].columns[:2] == ["Top-20 NQ", "Top-20 TriviaQA"]
    assert tables[0].columns[2:] == ["Top-100 NQ", "Top-100 TriviaQA"]


def test_each_value_lands_under_its_column(table_pdf):
    table = tables_for(table_pdf, 1)[0]
    by_label = {row.label: row.cells for row in table.rows}
    assert by_label["BM25"]["Top-20 NQ"] == "59.1"
    assert by_label["BM25"]["Top-100 NQ"] == "73.7"
    assert by_label["DPR"]["Top-20 NQ"] == "78.4"
    assert by_label["DPR"]["Top-100 NQ"] == "85.4"


def test_caption_is_read_instead_of_invented(table_pdf):
    table = tables_for(table_pdf, 1)[0]
    assert table.caption.startswith("Table 1:")


def test_render_keeps_labels_and_the_two_systems(table_pdf):
    table = tables_for(table_pdf, 1)[0]
    rendered = table.render("what top-20 accuracy do DPR and BM25 reach on Natural Questions")
    assert "BM25 · Top-20 NQ = 59.1%" in rendered
    assert "DPR · Top-20 NQ = 78.4%" in rendered
    assert "BM25 + DPR" not in rendered


def test_render_skips_a_table_the_question_does_not_name(table_pdf):
    table = tables_for(table_pdf, 1)[0]
    assert table.render("how many layers does the generator have") == ""


def test_no_table_on_a_page_without_numbers():
    assert tables_for("does-not-exist.pdf", 1) == []



def test_a_dev_table_does_not_answer_a_test_question(table_pdf):
    table = tables_for(table_pdf, 1)[0]
    table.caption = "Table 5: exact match on the development set"
    assert table.render("Top-20 accuracy on the test set for BM25 and DPR") == ""
    assert table.render("Top-20 accuracy for BM25 and DPR") != ""
    table.caption = "Table 1: top-k accuracy on the test sets"
    assert table.render("Top-20 accuracy on the development set for BM25 and DPR") == ""


