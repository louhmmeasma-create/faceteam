from src.data_collection.check_quality import count_warnings


def test_no_warning_when_count_is_in_range():
    assert count_warnings(valid=25, total=25, minimum=20, maximum=25) == []
    assert count_warnings(valid=20, total=22, minimum=20, maximum=25) == []


def test_warning_when_too_few_valid_photos():
    warnings = count_warnings(valid=15, total=18, minimum=20, maximum=25)
    assert len(warnings) == 1 and "15" in warnings[0]


def test_warning_when_too_many_photos():
    warnings = count_warnings(valid=30, total=30, minimum=20, maximum=25)
    assert len(warnings) == 1 and "30" in warnings[0]