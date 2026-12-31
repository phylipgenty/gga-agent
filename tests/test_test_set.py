"""The assembled test set (eval/test_set): split, pinned hooks and reader patches. Needs the downloaded sources."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from eval.test_set import build_pack  # noqa: E402

pytestmark = pytest.mark.skipif(not (build_pack.SOURCES / "littlejs-src" / "repo").is_dir(),
                                reason="test-set sources are not downloaded")


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    out = tmp_path_factory.mktemp("testset") / "pack"
    return out, build_pack.build(out=out)


def test_split_covers_every_game_once(pack):
    out, sets = pack
    games = json.loads((out / "games.json").read_text())["games"]
    assert {k: len(v) for k, v in sets.items()} == {"dev": 14, "heldout": 6}
    assert sorted(sum(sets.values(), [])) == sorted(games)


def test_every_reader_patches_the_shipped_files(pack, monkeypatch):
    from gga.state import instrument

    out, _ = pack
    monkeypatch.syspath_prepend(str(out))
    sys.modules.pop("readers", None)
    import readers

    games = json.loads((out / "games.json").read_text())["games"]
    assert set(readers.READERS) == set(games)
    for game_id, reader in readers.READERS.items():
        assert (out / "assets" / games[game_id]["entry"]).is_file(), game_id
        assert b"__ggaGroundTruthRead" in b"".join(instrument(reader, out / "assets").values()), game_id


def test_anchor_must_be_unique():
    row = {"file": "x", "body": "", "hooks": [["a", "b"]]}
    with pytest.raises(ValueError, match="2 times"):
        build_pack.extra_hooks("x", row, b"a a")
