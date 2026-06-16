from src.utils import clean_text, dedupe_keep_order, split_sentences, truncate_words


def test_clean_text_removes_extra_whitespace() -> None:
    assert clean_text("Hello\n\nworld   !") == "Hello world !"


def test_split_sentences_basic() -> None:
    text = "Sentence one. Sentence two? Sentence three!"
    assert split_sentences(text) == ["Sentence one.", "Sentence two?", "Sentence three!"]


def test_truncate_words_shortens_text() -> None:
    text = "one two three four five six"
    assert truncate_words(text, max_words=4) == "one two three four..."


def test_dedupe_keep_order() -> None:
    assert dedupe_keep_order(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]
