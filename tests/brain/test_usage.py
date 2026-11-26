from oncall_copilot.brain.usage import format_report, summarize
from oncall_copilot.config import StageCfg


def test_usage_rows_tagged_by_purpose(make_cli, usage_path):
    make_cli().one_shot("hi", system="S", stage=StageCfg("haiku", "low", 30), purpose="ping")
    stats = summarize(usage_path)
    s = stats["ping"]
    assert s.calls == 1 and s.failures == 0 and s.input == 11 and s.output == 7
    assert s.cache_read == 5 and s.cache_creation == 3 and s.thinking == 4
    assert abs(s.cache_hit_pct - 100 * 5 / (11 + 5 + 3)) < 1e-6
    assert "ping" in format_report(stats)


def test_failures_and_percentiles(make_cli, usage_path, set_mode):
    cli = make_cli()
    st = StageCfg("haiku", "low", 30)
    cli.one_shot("a", system="S", stage=st, purpose="p")
    set_mode("limit")
    cli.one_shot("b", system="S", stage=st, purpose="p", retries=0)
    s = summarize(usage_path)["p"]
    assert s.calls == 2 and s.failures == 1 and s.output_p50 == 7 and s.wall_p90 >= s.wall_p50


def test_summarize_missing_file(tmp_path):
    assert summarize(tmp_path / "nope.jsonl") == {}
