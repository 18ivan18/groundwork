"""Supporting-sentence highlighting: which passage text backs each cited answer sentence."""

import itertools

from groundwork.qa.highlight import Span, supporting_spans

# From the fictional Northwind corpus (data/raw/northwind/expense-policy-2026.md).
EXPENSE_POLICY = """# Travel and expense policy

Effective **1 February 2026**. Applies to everyone at Northwind Labs who travels or spends money on
the company's behalf.

## Daily allowance for meals

You can claim up to **€55 per day** for meals while travelling. Alcohol is never reimbursed.

## Accommodation

- Up to **€180 per night**.
- Up to **€220 per night** in capital cities.

## Claims

- Attach a receipt for **every** expense, whatever the amount.
- Submit claims within **30 days**.
- Spending above **€1,000** needs your manager's approval in advance."""


def highlighted(spans: list[Span], text: str) -> list[str]:
    return [text[span.start : span.end] for span in spans]


def test_a_shared_amount_highlights_the_sentence_that_states_it() -> None:
    answer = "Meals are covered up to €55 a day [1]."

    spans = supporting_spans(answer, 1, EXPENSE_POLICY)

    assert highlighted(spans, EXPENSE_POLICY) == [
        "You can claim up to **€55 per day** for meals while travelling."
    ]


# From the fictional Northwind corpus (data/raw/northwind/laptop-and-device-policy.txt).
LAPTOP_POLICY = """1. Company laptops
Every employee gets a company laptop. Laptops are replaced every three years, or sooner if they are
broken beyond repair.

2. Security settings
Full-disk encryption must be on. The screen must lock after five minutes without use. Operating
system updates must be installed within seven days of release."""

# From Microsoft's 10-K for fiscal 2001 (data/raw/sec-10k/MSFT-10-K-2001-06-30.txt): hard-wrapped
# lines, "Inc." mid-sentence, decimals and percentages.
MSFT_EXPEDIA = """Expedia, Inc.  Expedia, Inc. operates Expedia.com, a leading online travel
service in the United States with localized versions in Canada, Germany, and the
United Kingdom.  Expedia.com provides air, car, and hotel booking, vacation
package and cruise offerings, destination information, and mapping.  On July 16,
2001, USA Networks, Inc. (USA) announced an agreement to acquire a controlling
interest in Expedia through the purchase of up to 37.5 million shares,
approximately 75% of the current outstanding shares."""

MSFT_COST_OF_REVENUE = """\
Cost of revenue as a percent of revenue was 14.3% in 1999, 13.1% in 2000, and
13.7% in 2001.  In fiscal 2001, higher support and service costs associated with
the MSN Internet access and MSN network services were partially offset by the
lower relative costs associated with organizational licensing and the drop in
the mix of packaged product versus the prior year."""


def test_an_answer_sentence_summing_up_two_bullets_highlights_both() -> None:
    answer = "Hotels are reimbursed up to €180 a night, or €220 in capital cities [1]."

    spans = supporting_spans(answer, 1, EXPENSE_POLICY)

    assert highlighted(spans, EXPENSE_POLICY) == [
        "Up to **€180 per night**.",
        "Up to **€220 per night** in capital cities.",
    ]


def test_shared_content_words_highlight_a_sentence_without_numbers() -> None:
    answer = "Alcohol is not reimbursed [1]."

    spans = supporting_spans(answer, 1, EXPENSE_POLICY)

    assert highlighted(spans, EXPENSE_POLICY) == ["Alcohol is never reimbursed."]


def test_word_overlap_survives_inflection_and_hard_wrapped_lines() -> None:
    answer = "Higher support and service costs for MSN were partly offset by licensing [1]."

    spans = supporting_spans(answer, 1, MSFT_COST_OF_REVENUE)

    assert highlighted(spans, MSFT_COST_OF_REVENUE) == [
        "In fiscal 2001, higher support and service costs associated with\n"
        "the MSN Internet access and MSN network services were partially offset by the\n"
        "lower relative costs associated with organizational licensing and the drop in\n"
        "the mix of packaged product versus the prior year."
    ]


def test_a_decimal_percentage_matches_the_sentence_that_states_it() -> None:
    answer = "Cost of revenue was 13.7 percent of revenue in fiscal 2001 [1]."

    spans = supporting_spans(answer, 1, MSFT_COST_OF_REVENUE)

    assert highlighted(spans, MSFT_COST_OF_REVENUE) == [
        "Cost of revenue as a percent of revenue was 14.3% in 1999, 13.1% in 2000, and\n"
        "13.7% in 2001."
    ]


def test_inc_does_not_end_a_sentence() -> None:
    answer = "USA Networks agreed to buy about 75 percent of Expedia's shares [1]."

    spans = supporting_spans(answer, 1, MSFT_EXPEDIA)

    assert highlighted(spans, MSFT_EXPEDIA) == [
        "On July 16,\n2001, USA Networks, Inc. (USA) announced an agreement to acquire a "
        "controlling\ninterest in Expedia through the purchase of up to 37.5 million shares,\n"
        "approximately 75% of the current outstanding shares."
    ]


def test_numbers_match_whatever_way_they_are_written() -> None:
    passage = "The rate is 4¾ percent. Fees total $1,234. The term is six years."

    def match(answer: str) -> list[str]:
        return highlighted(supporting_spans(answer, 1, passage), passage)

    assert match("It is 4.75% [1].") == ["The rate is 4¾ percent."]
    assert match("They come to 1234 dollars [1].") == ["Fees total $1,234."]
    assert match("It runs for 6 years [1].") == ["The term is six years."]


def test_a_number_alone_is_enough_when_it_is_distinctive() -> None:
    answer = "The limit is €1,000 [1]."

    spans = supporting_spans(answer, 1, EXPENSE_POLICY)

    assert highlighted(spans, EXPENSE_POLICY) == [
        "Spending above **€1,000** needs your manager's approval in advance."
    ]


def test_a_year_alone_is_not_enough() -> None:
    answer = "That happened in 2001 [1]."

    assert supporting_spans(answer, 1, MSFT_COST_OF_REVENUE) == []


def test_nothing_in_common_means_no_highlight() -> None:
    answer = "Parental leave lasts sixteen weeks [1]."

    assert supporting_spans(answer, 1, EXPENSE_POLICY) == []


def test_only_sentences_citing_this_source_count() -> None:
    answer = "Meals are covered up to €55 a day [2]. Claims must be submitted within 30 days [1]."

    spans = supporting_spans(answer, 1, EXPENSE_POLICY)

    assert highlighted(spans, EXPENSE_POLICY) == ["Submit claims within **30 days**."]


def test_a_sentence_citing_several_sources_is_matched_against_each() -> None:
    answer = "Meals are covered up to €55 a day [1][2]."

    assert highlighted(supporting_spans(answer, 2, EXPENSE_POLICY), EXPENSE_POLICY) == [
        "You can claim up to **€55 per day** for meals while travelling."
    ]
    assert supporting_spans(answer, 3, EXPENSE_POLICY) == []


def test_a_citation_after_the_full_stop_belongs_to_that_sentence() -> None:
    answer = "Meals are covered up to €55 a day. [1] Laptops last three years. [2]"

    spans = supporting_spans(answer, 1, EXPENSE_POLICY)

    assert highlighted(spans, EXPENSE_POLICY) == [
        "You can claim up to **€55 per day** for meals while travelling."
    ]


def test_adjacent_supporting_sentences_merge_into_one_span() -> None:
    answer = "The screen locks after five minutes and updates are installed within seven days [1]."

    spans = supporting_spans(answer, 1, LAPTOP_POLICY)

    assert highlighted(spans, LAPTOP_POLICY) == [
        "The screen must lock after five minutes without use. Operating\n"
        "system updates must be installed within seven days of release."
    ]


def fake_embed(texts: list[str]) -> list[list[float]]:
    """Points sentences about replacing hardware one way and everything else another."""
    return [[1.0, 0.1] if "replaced" in t or "swapped" in t else [0.1, 1.0] for t in texts]


def test_embedding_similarity_is_the_fallback_when_nothing_matches_literally() -> None:
    answer = "Machines get swapped on a fixed cycle [1]."

    assert supporting_spans(answer, 1, LAPTOP_POLICY) == []
    spans = supporting_spans(answer, 1, LAPTOP_POLICY, embed=fake_embed)

    assert highlighted(spans, LAPTOP_POLICY) == [
        "Laptops are replaced every three years, or sooner if they are\nbroken beyond repair."
    ]


def test_the_fallback_respects_its_similarity_threshold() -> None:
    answer = "Machines get swapped on a fixed cycle [1]."

    def unrelated(texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] if index == 0 else [0.0, 1.0] for index in range(len(texts))]

    assert supporting_spans(answer, 1, LAPTOP_POLICY, embed=unrelated) == []


def test_embeddings_are_not_computed_when_the_deterministic_match_succeeds() -> None:
    def must_not_embed(texts: list[str]) -> list[list[float]]:
        raise AssertionError("embedded although a deterministic match existed")

    answer = "Alcohol is not reimbursed [1]."
    spans = supporting_spans(answer, 1, EXPENSE_POLICY, embed=must_not_embed)

    assert highlighted(spans, EXPENSE_POLICY) == ["Alcohol is never reimbursed."]


def test_spans_are_sorted_within_the_text_and_do_not_overlap() -> None:
    answer = (
        "Submit claims within 30 days [1]. Meals are covered up to €55 a day [1]. "
        "Alcohol is never reimbursed [1]. Hotels cost up to €180 a night [1]."
    )

    spans = supporting_spans(answer, 1, EXPENSE_POLICY)

    assert len(spans) == 3  # the meals and alcohol sentences touch, so they merge
    for span in spans:
        assert 0 <= span.start < span.end <= len(EXPENSE_POLICY)
    for earlier, later in itertools.pairwise(spans):
        assert earlier.end < later.start


def test_no_citation_of_the_source_or_no_text_means_no_highlight() -> None:
    assert supporting_spans("Meals are covered up to €55 a day.", 1, EXPENSE_POLICY) == []
    assert supporting_spans("Meals are covered up to €55 a day [1].", 1, "") == []
