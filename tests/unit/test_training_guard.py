from pathlib import Path

import pytest

from models.training.train import refuse_existing_version


def test_training_never_overwrites_a_version(tmp_path: Path) -> None:
    cfg = {"model_id": "demo", "version": "1.0.0", "output": {"checkpoint_root": "models"}}
    refuse_existing_version(cfg, tmp_path)  # new: fine
    (tmp_path / "models" / "demo" / "1.0.0").mkdir(parents=True)
    with pytest.raises(SystemExit, match="already exists"):
        refuse_existing_version(cfg, tmp_path)
    refuse_existing_version({**cfg, "version": "1.0.1"}, tmp_path)
