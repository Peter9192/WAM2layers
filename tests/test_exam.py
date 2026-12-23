"""The known answers, and one line of the model broken at a time: somebody must notice."""

import sys

import pytest

import wam2layers as wam

exam = sys.modules["wam2layers.exam"]  # wam.exam is the function
pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


@pytest.mark.parametrize("case", exam.CASES, ids=lambda case: case.__name__)
def test_known_answer(case):
    case(wam)


@pytest.mark.parametrize("mistake", wam.MISTAKES, ids=lambda mistake: mistake.name)
def test_mistake_is_noticed(mistake):
    """Stops at the first known answer that fails; `exam` gives the whole table."""
    broken = exam.copy(mistake)
    assert any(exam.failures(broken, [case]).values() for case in exam.CASES)


def test_table():
    checks = wam.exam(mistakes=wam.MISTAKES[:1])
    assert all(check.passes for check in checks)
    assert any(wam.MISTAKES[0].name in check.notices for check in checks)


def test_a_mistake_that_is_gone():
    gone = exam.Mistake("old line", "moves", "a line that isn't there", "")
    with pytest.raises(ValueError, match="Repair the exam"):
        exam.copy(gone)
