from src.task_runner import AgentTaskError, dataframe_to_excel_bytes, parse_task_prompt, run_agent_task


class FakeReview:
    def __init__(self):
        self.review_text = "# Review\nA compact review."
        self.references = ["Paper A", "Paper B"]


class FakeAgent:
    def create_folder(self, folder_name: str):
        return folder_name

    def search_papers(self, query, max_results, sort_by, year_from=None, year_to=None):
        Paper = type("Paper", (), {})
        p1 = Paper()
        p1.title = "Paper One"
        p2 = Paper()
        p2.title = "Paper Two"
        return [p1, p2][:max_results]

    def save_papers(self, papers, folder_names=None, download_full_text=False):
        return len(papers)

    def create_comparison_matrix(self, fields, scope="Entire Library", folder_name=None, paper_ids=None):
        return [{"Title": "Paper One", "Research Gap": "Gap", "Methods Used": "Method"}]

    def create_literature_review(self, topic, scope="Entire Library", folder_name=None, paper_ids=None):
        return FakeReview()


def test_parse_search_save_prompt():
    task = parse_task_prompt("search for 15 bias detection recent papers, save it to the library in BiasDetect Folder.")
    assert task.task_type == "search_save"
    assert task.max_results == 15
    assert task.query == "bias detection"
    assert task.folder_name == "BiasDetect"
    assert task.sort_by == "latest"


def test_parse_comparison_prompt():
    task = parse_task_prompt(
        "make a csv/excel file of comparison(research gap, limitation, used method, findings) of all the papers from the Library BiasDetect Folder, and download it."
    )
    assert task.task_type == "comparison_export"
    assert task.folder_name == "BiasDetect"
    assert "Research Gap" in task.fields
    assert "Limitations" in task.fields
    assert "Methods Used" in task.fields
    assert "Findings" in task.fields


def test_parse_review_prompt():
    task = parse_task_prompt("generate a literature review about bias detection from the Library BiasDetect Folder and download it.")
    assert task.task_type == "literature_review_export"
    assert task.folder_name == "BiasDetect"
    assert task.topic == "bias detection"


def test_run_agent_task_comparison_returns_files():
    result = run_agent_task(
        FakeAgent(),
        "make a csv/excel file of comparison(research gap, limitation, used method, findings) of all the papers from the Library BiasDetect Folder, and download it.",
    )
    assert result.task_type == "comparison_export"
    assert result.csv_bytes is not None
    assert result.xlsx_bytes is not None
    assert result.rows


def test_run_agent_task_invalid_prompt():
    try:
        run_agent_task(FakeAgent(), "do something unsupported")
    except AgentTaskError:
        assert True
    else:
        assert False


def test_excel_export_sanitizes_illegal_characters():
    rows = [{"Title": "Paper One", "Research Gap": "Bad\x01text", "Methods Used": "Method"}]
    data = dataframe_to_excel_bytes(rows)
    assert data[:2] == b"PK"
