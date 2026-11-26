"""Structural retrieval regressions; lexical hits never decide scientific claims."""

import math

from src.algorithms.section_locator import locate_evidence_in_passages
from src.contracts import EvidenceStatus, PassageSourceScope, SectionPassage


def run(items, condition="training-free", **kwargs):
    passages = [
        SectionPassage("oa:T", title, text, PassageSourceScope.FULLTEXT, i)
        for i, (title, text) in enumerate(items)
    ]
    return locate_evidence_in_passages(
        "oa:T", "Test", "https://example.org/t", passages, [condition], **kwargs
    )[0]


def test_negative_baseline_and_survey_remain_unjudged_verbatim():
    for title, text in [
        ("4 Experiments > 4.1 Baselines", "Quest is training-free, but our approach is not."),
        ("3 Compression > 3.2 Methods", "These models are not, in general, training-free."),
        ("2 Related Work > 2.1 Systems", "We study fine-tuning pre-trained models."),
    ]:
        condition = "fine-tuning" if "fine-tuning" in text else "training-free"
        result = run([(title, text)], condition)
        assert result.status == EvidenceStatus.MATCH_FOUND
        assert result.snippets[0].text == text
        assert result.snippets[0].section_title == title
        assert not hasattr(result, "verdict")
        assert not hasattr(result.snippets[0], "attribution")
        assert result.snippets[0].caution_note == ""


def test_top_two_prefer_different_top_level_sections_without_keyword_roles():
    items = [
        ("2 Foundations > 2.1 A", "Training-free training-free training-free caching."),
        ("2 Foundations > 2.2 B", "A training-free tensor layout uses blocks in memory."),
        ("7 検証 > 7.1 C", "Training-free decoding improves latency on GPUs."),
    ]
    structured = run(items)
    flat = run(items, structure_aware=False)
    assert len(structured.snippets) == 2
    assert structured.snippets[0].section_title.startswith("2 Foundations")
    assert structured.snippets[1].section_title.startswith("7 検証")
    assert all(s.section_title == "" for s in flat.snippets)
    assert structured.snippets[0].text == flat.snippets[0].text
    assert structured.snippets[0].score == flat.snippets[0].score


def test_weak_cross_section_hit_does_not_displace_strong_second_hit():
    items = [
        ("3 A", "Training-free training-free caching."),
        ("3 A > B", "Training-free hardware decoding is efficient."),
        ("4 C", "Training-free " + " ".join(["background"] * 180) + "."),
    ]
    assert all(s.section_title.startswith("3 A") for s in run(items).snippets)


def test_standard_okapi_score_without_virtual_background_or_role_boost():
    r = run([("Abstract", "quasar quasar pulsar.")], "quasar")
    assert r.snippets[0].score == round(math.log(1 + 0.5 / 1.5) * (2 * 2.5) / (2 + 1.5), 4)


def test_hyphenated_term_does_not_count_twice_for_coverage():
    r = run([("3 A", "Training-free inference is efficient.")], "training-free privacy budget")
    assert r.status == EvidenceStatus.NO_MATCH_IN_FULLTEXT


def test_synonym_alternatives_and_heading_alone_does_not_match():
    r = run([("3 Training-free", "No fine-tuning is required.")], "training-free | no fine-tuning")
    assert r.status == EvidenceStatus.MATCH_FOUND
    assert run([("3 Training-free", "Unrelated words.")]).snippets == []


def test_complete_long_sentence_and_nonoverlapping_windows():
    sentence = "We are not, " + " ".join(["in general"] * 90) + ", training-free [12]."
    r = run([("4 Experiments > " + "Long path " * 20, sentence)])
    assert r.snippets[0].text == sentence
    r = run([("3 A", " ".join(f"Training-free test {i} " + "word " * 40 + "." for i in range(6)))])
    assert len(r.snippets) <= 2
    assert all(s.text.endswith(".") for s in r.snippets)


def test_fulltext_scope_never_labels_an_abstract_only_hit_as_fulltext():
    passages = [
        SectionPassage(
            "oa:T", "Abstract", "Training-free decoding.", PassageSourceScope.ABSTRACT_FALLBACK, 0
        ),
        SectionPassage("oa:T", "3 A", "Other fulltext content.", PassageSourceScope.FULLTEXT, 1),
    ]
    result = locate_evidence_in_passages("oa:T", "Test", "", passages, ["training-free"])[0]
    assert result.status == EvidenceStatus.NO_MATCH_IN_FULLTEXT
    assert not result.snippets


def test_scholarly_abbreviation_does_not_split_sentence_subject_from_quote():
    sentence = "Unlike Jones et al. (2024), our algorithm is not training-free."
    result = run([("3 A", " ".join([sentence] * 10))])
    assert all(s.text.startswith("Unlike Jones et al.") for s in result.snippets)
