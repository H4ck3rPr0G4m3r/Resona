import hashlib

import pytest

from resona_engine import assets


def test_contentvec_download_and_vonovox_can_have_different_configs(tmp_path, monkeypatch):
    upstream = tmp_path / "upstream.json"
    upstream.write_bytes(b'{"model_type":"hubert"}')
    local = tmp_path / "vonovox" / "config.json"
    local.parent.mkdir()
    local.write_bytes(b'{"model_type": "hubert"}')
    config = assets.AssetFile(
        "contentvec/config.json",
        hashlib.sha256(upstream.read_bytes()).hexdigest(),
        upstream.as_uri(),
        "config.json",
        vonovox_sha256=hashlib.sha256(local.read_bytes()).hexdigest(),
    )
    monkeypatch.setattr(assets, "ASSET_FILES", (config,))
    assets.fetch(tmp_path / "download")
    assert (tmp_path / "download" / config.rel).read_bytes() == upstream.read_bytes()
    assert assets.import_from_vonovox(local.parent, tmp_path / "import") == 1
    assert (tmp_path / "import" / config.rel).read_bytes() == local.read_bytes()

    # A local-only hash must never authorize a changed upstream download.
    upstream.write_bytes(local.read_bytes())
    with pytest.raises(assets.AssetError, match="hash mismatch"):
        assets.fetch(tmp_path / "changed")
    assert not (tmp_path / "changed" / config.rel).exists()
