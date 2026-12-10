import pytest

from taco.policies import Taco, TacoRejoin, make, recall_title


TASK = {"org": "Example", "user": "User"}


def test_taco_policy_names():
    assert isinstance(make("taco@-3.5", TASK), Taco)
    assert isinstance(make("taco_rejoin@-3.5", TASK), TacoRejoin)


def test_taco_requires_threshold():
    with pytest.raises(ValueError, match="unknown policy"):
        make("taco", TASK)


def test_recall_title_is_bounded():
    title = recall_title([{"user": "word " * 100}])
    assert len(title) <= 160
    assert title.endswith("…")
