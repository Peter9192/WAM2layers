from wam2layers.cli import setup_logging


def test_each_run_has_its_own_log_file(tmp_path):
    """Also if two runs start in the same second."""
    setup_logging(tmp_path, debug=False)
    setup_logging(tmp_path, debug=False)
    assert len(list(tmp_path.glob("wam2layers_*.log"))) == 2
