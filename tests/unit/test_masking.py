"""Unit tests for masking. All names, emails and numbers here are invented."""

from aitc.data.masking import Masker, build_name_list, residual_counts, strip_html


def test_strip_html_keeps_text_and_breaks() -> None:
    assert strip_html("<p>Hello&nbsp;<b>world</b></p><p>Next</p>") == "Hello world\nNext"


def test_strip_html_handles_none_and_plain_text() -> None:
    assert strip_html(None) == ""
    assert strip_html("a < b and c > d") == "a < b and c > d"


def test_email_url_phone_number_are_masked() -> None:
    result = Masker([]).mask(
        "Mail jane.doe@example.com, see https://example.com/x?id=1, call +1 415 555 0132, order 123456."
    )
    assert "[EMAIL]" in result.text and "[URL]" in result.text
    assert "[PHONE]" in result.text and "[NUMBER]" in result.text
    assert "example.com" not in result.text and "415" not in result.text and "123456" not in result.text


def test_dates_and_short_numbers_are_kept() -> None:
    result = Masker([]).mask("On 2026-12-21 it failed 3 times with code 404.")
    assert result.text == "On 2026-12-21 it failed 3 times with code 404."


def test_names_are_numbered_per_text_and_case_insensitive() -> None:
    masker = Masker(["Jane Doe", "Rao"])
    result = masker.mask("Jane Doe wrote. Later rao joined. JANE DOE replied.")
    assert result.text == "[PERSON_1] wrote. Later [PERSON_2] joined. [PERSON_1] replied."


def test_name_inside_longer_word_is_not_masked() -> None:
    assert Masker(["Ann"]).mask("Annual report by Ann").text == "Annual report by [PERSON_1]"


def test_email_is_masked_before_names() -> None:
    result = Masker(["Jane"]).mask("mail jane.doe@example.com")
    assert result.text == "mail [EMAIL]"


def test_build_name_list_skips_common_words_but_keeps_full_names() -> None:
    texts = ["please contact support"] * 5 + ["other text"] * 5
    names, skipped = build_name_list(["Support Team", "Jane Doe"], texts, max_doc_freq=0.2)
    assert "support" not in names
    assert {"support team", "team", "jane doe", "jane", "doe"} <= set(names)
    assert skipped == 1


def test_residual_is_zero_after_masking_and_nonzero_before() -> None:
    raw = "Jane Doe jane@example.com +1 415 555 0132 https://example.com 123456"
    before = residual_counts(raw)
    after = residual_counts(Masker(["Jane Doe"]).mask(raw).text)
    assert before["email"] == 1 and before["url"] == 1 and before["phone"] == 1 and before["number"] >= 1
    assert sum(after[key] for key in ("email", "url", "phone", "number")) == 0
