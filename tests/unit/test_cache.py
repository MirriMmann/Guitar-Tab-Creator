import json

from tab_refiner.cache import read_cache


def test_partial_or_malformed_cache_is_not_a_completed_result(tmp_path):
    path = tmp_path / "cache.json"
    path.with_suffix(".tmp").write_text('{"frames":[]}', encoding="utf8")
    assert read_cache(path, {"frames"}) is None
    for value in ('{"frames":', '[]', '{"frames":42}', '{"frames":[],"version":1}'):
        path.write_text(value, encoding="utf8")
        result = read_cache(path, {"frames"})
        assert result == (json.loads(value) if '"version"' in value else None)
