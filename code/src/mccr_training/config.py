from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import os

import yaml


@dataclass(frozen=True)
class PaperConfig:
    """Research implementation."""
    path: Path
    root: Path
    raw: dict[str, Any]

    @property
    def k(self) -> int:
        return int(self.raw["candidate"]["k"])

    @property
    def teacher_seeds(self) -> tuple[int, ...]:
        return tuple(int(x) for x in self.raw["training"]["teacher_seeds"])

    @property
    def ranker_seed(self) -> int:
        return int(self.raw["training"]["ranker_seed"])

    @property
    def epochs(self) -> int:
        return int(self.raw["training"]["epochs"])

    @property
    def weight_decay(self) -> float:
        return float(self.raw["training"]["weight_decay"])

    @property
    def context_dim(self) -> int:
        return int(self.raw["feature"]["context_dim"])

    @property
    def input_dim(self) -> int:
        return int(self.raw["feature"]["total_dim"])

    def path_from_root(self, key: str) -> Path:
        return self.root / Path(str(self.raw["paths"][key]))

    def validate(self) -> None:
        if self.k != 20:
            raise ValueError("paper_k20.yaml must declare candidate.k=20")
        if self.context_dim != 15 or self.input_dim != 16:
            raise ValueError("formal input must be 1 base score + 15 context features")
        if tuple(self.raw["scorer"]["hidden_dims"]) != (64, 32):
            raise ValueError("formal MLPDirect hidden dimensions must be 64,32")
        if self.raw["scorer"]["activation"] != "ReLU":
            raise ValueError("formal activation must be ReLU")
        if self.raw["training"]["optimizer"] != "Adam":
            raise ValueError("formal optimizer must be Adam")
        if self.raw["training"]["loss"] != "candidate_listwise_cross_entropy":
            raise ValueError("formal loss must be candidate listwise cross entropy")
        if len(self.teacher_seeds) != 5:
            raise ValueError("formal route requires five teacher seeds")
        for value in self.raw["paths"].values():
            if Path(str(value)).is_absolute():
                raise ValueError(f"configuration contains an absolute path: {value}")


def load_config(path: str | Path | None = None) -> PaperConfig:
    """读取并验证 paper_k20.yaml。

    `project_root` 是相对于配置文件的路径，因此 clean implementation 不
    依赖某台机器的绝对路径。配置验证在任何数据读取前执行，发现维度、
    scorer 结构或正式 K 不一致时立即失败。
    """
    config_path = Path(path) if path is not None else Path(__file__).resolve().parents[2] / "configs" / "paper_k20.yaml"
    config_path = config_path.resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    asset_root = os.environ.get("MCCR_ASSET_ROOT")
    root = Path(asset_root).expanduser().resolve() if asset_root else (config_path.parent / raw["paths"]["project_root"]).resolve()
    cfg = PaperConfig(config_path, root, raw)
    cfg.validate()
    return cfg
