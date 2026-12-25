import math
import random

from common import ladder5 as L5


def _five_questions() -> list[dict]:
    rng = random.Random(0)
    qs = []
    for lv in range(1, 6):
        opts, letter = L5.mc(rng, lv, L5.near_ints(lv))
        qs.append(L5.question(lv, f"k{lv}", f"Question {lv}?", lv, opts, letter, requires_motion=lv > 1))
    return qs


def _ten_questions() -> list[dict]:
    rng = random.Random(7)
    counts = L5.ten_counts(rng)
    qs = []
    for lv, count in enumerate(counts, 1):
        for j in range(count):
            opts, letter = L5.mc(rng, lv * 10 + j, L5.near_ints(lv * 10 + j))
            qs.append(
                L5.question(
                    lv,
                    f"k{lv}_{j}",
                    f"Q {lv}.{j}?",
                    lv * 10 + j,
                    opts,
                    letter,
                    requires_motion=True,
                    params={"min_fps": 2.0, "idx": j},
                )
            )
    return L5.number(qs)


def test_mc_pads_numeric_and_is_reproducible():
    opts1, letter1 = L5.mc(random.Random(42), 5, [5, 6])
    opts2, letter2 = L5.mc(random.Random(42), 5, [5, 6])
    assert opts1 == opts2 and letter1 == letter2
    assert len(opts1) == 4 and len(set(opts1)) == 4
    assert opts1[L5.LETTERS.index(letter1)] == "5"


def test_yes_no_produces_two_distinct_options():
    opts, letter = L5.yes_no(random.Random(3), "yes")
    assert set(opts) == {"yes", "no"}
    assert opts[L5.LETTERS.index(letter)] == "yes"


def test_ten_counts_satisfies_ranges_and_total():
    rng = random.Random(123)
    for _ in range(30):
        counts = L5.ten_counts(rng)
        assert sum(counts) == L5.TEN_TOTAL
        for count, (lo, hi) in zip(counts, L5.TEN_RANGES):
            assert lo <= count <= hi


def test_ladder_errors_passes_valid_five_and_ten():
    assert L5.ladder_errors(_five_questions(), "five") == []
    assert L5.ladder_errors(_ten_questions(), "ten") == []


def test_ladder_errors_rejects_empty_multichar_and_none_answer_letters():
    for bad_answer in ("", "AB", None, "E"):
        qs = _five_questions()
        qs[0]["answer"] = bad_answer
        errs = L5.ladder_errors(qs, "five")
        assert any("answer letter" in e for e in errs), f"expected error for answer={bad_answer!r}"

        qs10 = _ten_questions()
        qs10[0]["answer"] = bad_answer
        errs10 = L5.ladder_errors(qs10, "ten")
        assert any("answer letter" in e for e in errs10), f"expected error for answer={bad_answer!r}"


def test_ladder_errors_rejects_too_many_options_and_unknown_mode():
    qs = _five_questions()
    qs[0]["options"] = ["1", "2", "3", "4", "5"]
    errs = L5.ladder_errors(qs, "five")
    assert any("bad options" in e for e in errs)

    unknown = L5.ladder_errors(_five_questions(), "invalid")
    assert any("unknown ladder mode" in e for e in unknown)


def test_ten_errors_rejects_non_finite_min_fps_and_duplicates():
    for bad_fps in (0, -1.0, math.nan, math.inf, True, None):
        qs = _ten_questions()
        qs[0]["params"]["min_fps"] = bad_fps
        errs = L5.ladder_errors(qs, "ten")
        assert any("min_fps" in e for e in errs), f"expected min_fps error for {bad_fps!r}"

    qs_dup = _ten_questions()
    qs_dup[1]["derivation_key"] = qs_dup[0]["derivation_key"]
    qs_dup[1]["params"] = dict(qs_dup[0]["params"])
    errs_dup = L5.ladder_errors(qs_dup, "ten")
    assert any("repeats derivation_key" in e for e in errs_dup)
