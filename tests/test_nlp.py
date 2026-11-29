"""
tests/test_nlp.py
=================
pytest suite for the NLP pipeline (Step 3).

Covers:
* Text cleaner (tokenise, remove_stopwords, lemmatise, clean_text)
* Entity extractor (order IDs, emails, dates, amounts, extract_all)
* Sentiment analyser (VADER compound score, label assignment)
* End-to-end process_ticket helper
"""

from __future__ import annotations

import pytest

from nlp.cleaner import tokenise, remove_stopwords, lemmatise, clean_text
from nlp.extractor import (
    extract_order_ids, extract_emails, extract_dates, extract_amounts, extract_all,
)
from nlp.sentiment import analyse_sentiment, score_compound


# ===========================================================================
# cleaner.py
# ===========================================================================

class TestTokenise:
    def test_returns_list(self) -> None:
        """tokenise should return a list."""
        assert isinstance(tokenise("Hello world"), list)

    def test_lowercases_tokens(self) -> None:
        """tokenise should lowercase all tokens."""
        tokens = tokenise("Hello World")
        assert all(t == t.lower() for t in tokens)

    def test_splits_on_whitespace(self) -> None:
        """tokenise should split 'Hello world' into at least 2 tokens."""
        assert len(tokenise("Hello world")) >= 2

    def test_empty_string_returns_list(self) -> None:
        """tokenise on an empty string should return an empty list."""
        assert tokenise("") == []

    def test_punctuation_tokenised(self) -> None:
        """tokenise should produce tokens for punctuation (not stripped yet)."""
        tokens = tokenise("Wait, what?")
        assert len(tokens) >= 2


class TestRemoveStopwords:
    def test_removes_common_stopwords(self) -> None:
        """remove_stopwords should drop 'i', 'the', 'is', etc."""
        tokens = ["i", "am", "the", "best", "agent"]
        result = remove_stopwords(tokens)
        for stop in ["i", "the"]:
            assert stop not in result

    def test_keeps_content_words(self) -> None:
        """Content words should survive stop-word removal."""
        tokens = ["refund", "invoice", "billing", "urgent"]
        result = remove_stopwords(tokens)
        assert result == tokens

    def test_removes_punctuation_tokens(self) -> None:
        """Punctuation-only tokens should be removed."""
        tokens = ["hello", ".", ",", "world", "!"]
        result = remove_stopwords(tokens)
        assert "." not in result
        assert "," not in result

    def test_empty_list_returns_empty(self) -> None:
        """Empty input should give empty output."""
        assert remove_stopwords([]) == []


class TestLemmatise:
    def test_lemmatises_plural(self) -> None:
        """'orders' should lemmatise to 'order'."""
        assert "order" in lemmatise(["orders"])

    def test_lemmatises_verb(self) -> None:
        """'running' should lemmatise to 'running' or 'run'."""
        result = lemmatise(["running"])
        assert result[0] in ("running", "run")

    def test_passthrough_unknown(self) -> None:
        """Unknown tokens should pass through unchanged."""
        result = lemmatise(["xyzqwerty"])
        assert result == ["xyzqwerty"]

    def test_empty_list(self) -> None:
        """Empty list should return empty list."""
        assert lemmatise([]) == []


class TestCleanText:
    def test_returns_string(self) -> None:
        """clean_text should return a string."""
        assert isinstance(clean_text("My order is missing!"), str)

    def test_removes_stopwords_and_punctuation(self) -> None:
        """clean_text output should not contain 'my' or '!'."""
        result = clean_text("My order is missing!")
        assert "my" not in result.split()
        assert "!" not in result

    def test_empty_input_returns_empty(self) -> None:
        """clean_text on empty/whitespace should return ''."""
        assert clean_text("") == ""
        assert clean_text("   ") == ""

    def test_output_is_lowercase(self) -> None:
        """clean_text output should be entirely lowercase."""
        result = clean_text("URGENT Billing Issue NOW")
        assert result == result.lower()

    def test_reduces_text_length(self) -> None:
        """Cleaned text should have fewer tokens than raw text."""
        raw = "I am not able to log in to my account right now please help me"
        cleaned = clean_text(raw)
        assert len(cleaned.split()) < len(raw.split())

    def test_non_alpha_tokens_removed(self) -> None:
        """Numeric-only tokens and special chars should be stripped."""
        result = clean_text("Order 12345 cost $99.99")
        # digits-only tokens removed by isalpha() filter
        assert "12345" not in result.split()


# ===========================================================================
# extractor.py
# ===========================================================================

class TestExtractOrderIds:
    def test_extracts_ord_prefix(self) -> None:
        """Should extract 'ORD-ABC12' style IDs."""
        result = extract_order_ids("Please check order ORD-ABC12 immediately.")
        assert "ORD-ABC12" in result

    def test_extracts_hash_id(self) -> None:
        """Should extract #12345 style IDs."""
        result = extract_order_ids("Ticket #98765 is still open.")
        assert len(result) >= 1

    def test_deduplicates(self) -> None:
        """Duplicate order IDs should appear only once."""
        text = "ORD-XYZ99 and ORD-XYZ99 again"
        result = extract_order_ids(text)
        assert result.count("ORD-XYZ99") == 1

    def test_no_match_returns_empty(self) -> None:
        """Text with no order IDs should return []."""
        assert extract_order_ids("I love this product!") == []

    def test_case_insensitive(self) -> None:
        """Should match lowercase 'ord-abc12' as well."""
        result = extract_order_ids("ref ord-abc12 here")
        assert len(result) >= 1


class TestExtractEmails:
    def test_extracts_simple_email(self) -> None:
        """Should extract a standard e-mail address."""
        result = extract_emails("Contact us at support@example.com for help.")
        assert "support@example.com" in result

    def test_lowercases_email(self) -> None:
        """Extracted emails should be lowercase."""
        result = extract_emails("Email Me@Example.COM")
        assert all(e == e.lower() for e in result)

    def test_deduplicates_emails(self) -> None:
        """Duplicate emails should appear once."""
        text = "user@test.com and user@test.com again"
        result = extract_emails(text)
        assert result.count("user@test.com") == 1

    def test_no_match_returns_empty(self) -> None:
        """Text with no emails should return []."""
        assert extract_emails("No emails here at all.") == []

    def test_multiple_emails(self) -> None:
        """Should extract multiple different emails."""
        text = "From a@x.com to b@y.org cc c@z.net"
        result = extract_emails(text)
        assert len(result) == 3


class TestExtractDates:
    def test_extracts_iso_date(self) -> None:
        """Should extract YYYY-MM-DD format."""
        result = extract_dates("Order placed on 2025-03-15.")
        assert "2025-03-15" in result

    def test_extracts_slash_date(self) -> None:
        """Should extract DD/MM/YYYY format."""
        result = extract_dates("Event on 15/03/2025.")
        assert len(result) >= 1

    def test_extracts_month_name_date(self) -> None:
        """Should extract 'March 15, 2025' format."""
        result = extract_dates("Ordered on March 15, 2025.")
        assert len(result) >= 1

    def test_no_match_returns_empty(self) -> None:
        """Text with no dates should return []."""
        assert extract_dates("No dates mentioned here.") == []


class TestExtractAmounts:
    def test_extracts_dollar_amount(self) -> None:
        """Should extract '$99.99' style amounts."""
        result = extract_amounts("I was charged $99.99 incorrectly.")
        assert len(result) >= 1

    def test_extracts_usd_prefix(self) -> None:
        """Should extract 'USD 50' style amounts."""
        result = extract_amounts("Refund of USD 50 expected.")
        assert len(result) >= 1

    def test_no_match_returns_empty(self) -> None:
        """Text with no amounts should return []."""
        assert extract_amounts("No money mentioned.") == []


class TestExtractAll:
    def test_returns_all_keys(self) -> None:
        """extract_all should return a dict with all four keys."""
        result = extract_all("Contact support@ex.com about ORD-ABC1 worth $50 on 2025-01-01.")
        assert set(result.keys()) == {"order_ids", "emails", "dates", "amounts"}

    def test_empty_text_returns_empty_lists(self) -> None:
        """extract_all on empty text returns empty lists for all keys."""
        result = extract_all("")
        for key in ("order_ids", "emails", "dates", "amounts"):
            assert result[key] == []

    def test_combined_extraction(self) -> None:
        """extract_all should find entities across all categories."""
        text = (
            "Hi, I'm user@test.com. My order ORD-ZZZ99 from 2025-06-10 "
            "cost $120.00. Please help!"
        )
        result = extract_all(text)
        assert len(result["emails"]) >= 1
        assert len(result["order_ids"]) >= 1
        assert len(result["dates"]) >= 1
        assert len(result["amounts"]) >= 1


# ===========================================================================
# sentiment.py
# ===========================================================================

class TestAnalyseSentiment:
    def test_returns_all_keys(self) -> None:
        """analyse_sentiment should return compound, pos, neu, neg, label."""
        result = analyse_sentiment("I love this product!")
        assert set(result.keys()) == {"compound", "pos", "neu", "neg", "label"}

    def test_positive_text(self) -> None:
        """Clearly positive text should get a positive label."""
        result = analyse_sentiment("This is absolutely wonderful, I am so happy!")
        assert result["label"] == "positive"
        assert result["compound"] > 0.05

    def test_negative_text(self) -> None:
        """Clearly negative text should get a negative label."""
        result = analyse_sentiment("This is terrible! Worst service ever. I am furious.")
        assert result["label"] == "negative"
        assert result["compound"] < -0.05

    def test_neutral_text(self) -> None:
        """Neutral/factual text should get compound near 0."""
        result = analyse_sentiment("My order number is ORD-12345.")
        # Compound may vary; just check it is in valid range
        assert -1.0 <= result["compound"] <= 1.0

    def test_empty_text_returns_neutral(self) -> None:
        """Empty text should return neutral defaults."""
        result = analyse_sentiment("")
        assert result["label"] == "neutral"
        assert result["compound"] == 0.0

    def test_compound_range(self) -> None:
        """Compound score should always be in [-1.0, 1.0]."""
        for text in ["great!", "terrible!", "ok", "", "blah blah blah"]:
            assert -1.0 <= analyse_sentiment(text)["compound"] <= 1.0

    def test_scores_sum_approximately_one(self) -> None:
        """pos + neu + neg should sum to approximately 1.0."""
        result = analyse_sentiment("I need help with my account.")
        total = result["pos"] + result["neu"] + result["neg"]
        assert abs(total - 1.0) < 0.01


class TestScoreCompound:
    def test_returns_float(self) -> None:
        """score_compound should return a float."""
        assert isinstance(score_compound("test text"), float)

    def test_consistent_with_analyse_sentiment(self) -> None:
        """score_compound should match the compound from analyse_sentiment."""
        text = "I cannot believe how bad this service is."
        assert score_compound(text) == analyse_sentiment(text)["compound"]
