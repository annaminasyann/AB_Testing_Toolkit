from abtest.report import run


def test_report_runs_end_to_end(tmp_path):
    results = run(tmp_path)
    report = (tmp_path / "ab_test_report.md").read_text(encoding="utf-8")
    assert "## 8. Decision" in report
    assert not results["srm"]["has_mismatch"]
    for fig in results["figures"].values():
        assert (tmp_path / fig).stat().st_size > 10_000
