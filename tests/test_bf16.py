import pytest
import torch

from tfmplayground import models, pretrainTFM
from tfmplayground.configs import models as model_configs
from tfmplayground.configs.training import (
    ClassificationExperimentConfig,
    ClassificationTrainingConfig,
    RegressionExperimentConfig,
    RegressionTrainingConfig,
)
from tfmplayground.priors import Prior
from tfmplayground.training import pretrain
from tfmplayground.training.callbacks import Callback

NANOTABPFN = {"embedding_size": 16, "num_attention_heads": 2, "mlp_hidden_size": 32, "num_layers": 2}
MODDED = {"l": 2, "a": 2, "e": 16, "h": 32, "thinking_rows": 2, "feature_group_size": 2}
NANOTABICL = {
    "embed_dim": 16,
    "col_num_blocks": 1,
    "row_num_blocks": 1,
    "icl_num_blocks": 2,
    "col_nhead": 2,
    "row_nhead": 2,
    "icl_nhead": 2,
    "n_cls_cols": 2,
    "n_cls_rows": 4,
}
TABICL = {
    "embed_dim": 16,
    "col_num_blocks": 1,
    "col_nhead": 2,
    "col_num_inds": 4,
    "row_num_blocks": 1,
    "row_nhead": 2,
    "row_num_cls": 2,
    "icl_num_blocks": 2,
    "icl_nhead": 2,
}
CASES = [
    ("NanoTabPFNModel", "NanoTabPFNClassifierConfig", NANOTABPFN),
    ("NanoTabPFNModel", "NanoTabPFNRegressorConfig", {**NANOTABPFN, "num_outputs": 20}),
    ("ModdedNanoTabPFNModel", "ModdedNanoTabPFNClassifierConfig", MODDED),
    ("ModdedNanoTabPFNModel", "ModdedNanoTabPFNRegressorConfig", {**MODDED, "o": 20}),
    ("NanoTabICLModel", "NanoTabICLClassifierConfig", NANOTABICL),
    ("NanoTabICLModel", "NanoTabICLRegressorConfig", {**NANOTABICL, "out_dim": 9}),
    ("TabICLModel", "TabICLClassifierConfig", TABICL),
    ("TabICLModel", "TabICLRegressorConfig", {**TABICL, "num_quantiles": 9}),
    ("TabFMModel", "TabFMClassifierConfig", {}),
    ("TabFMModel", "TabFMRegressorConfig", {}),
]


class LinearPrior(Prior):
    """gives tables whose target is a noisy linear function of the features"""

    def __init__(self, problem: str) -> None:
        self.problem = problem

    def batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.randn(batch_size, 30, 3)
        y = (x @ torch.randn(batch_size, 3, 1)).squeeze(-1) + 0.1 * torch.randn(batch_size, 30)
        if self.problem == "classification":
            y = (y > 0).float()
        return x[:, :20], y[:, :20], x[:, 20:], y[:, 20:]


class LossRecorder(Callback):
    """keeps losses instead of evaluating on openml"""

    def __init__(self) -> None:
        self.losses = []

    def on_eval(self, step: int, step_time: float, loss: float, model, **kwargs) -> None:
        self.losses.append(loss)

    def close(self) -> None:
        pass


def train(model_name, config_name, config_kwargs, bf16, monkeypatch, tmp_path):
    """trains a tiny model for a few steps and gives it back with its losses and the dtypes its linear layers gave"""
    recorder = LossRecorder()
    monkeypatch.setattr(pretrain, "default_callback", lambda *args: recorder)
    monkeypatch.setattr(pretrain, "supports_bf16", lambda device: True)  # tests run on cpu, which trains in float32
    torch.manual_seed(0)
    config = getattr(model_configs, config_name)(**config_kwargs)
    model = getattr(models, model_name)(config=config)
    dtypes = set()
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            module.register_forward_hook(lambda module, args, output: dtypes.add(output.dtype))
    settings = {"batch_size": 2, "steps": 6, "eval_every": 2, "accumulation_steps": 2, "lr": 1e-3, "bf16": bf16}
    if config.problem == "classification":
        training = ClassificationTrainingConfig(**settings)
        experiment = ClassificationExperimentConfig(experiments_dir=str(tmp_path))
    else:
        training = RegressionTrainingConfig(**settings, bucket_borders_min_targets=2000)
        experiment = RegressionExperimentConfig(experiments_dir=str(tmp_path))
    pretrainTFM(
        problem=config.problem,
        model=model,
        prior=LinearPrior(config.problem),
        training=training,
        experiment=experiment,
        device="cpu",
    )
    return model, recorder.losses, dtypes


@pytest.mark.parametrize(("model_name", "config_name", "config_kwargs"), CASES, ids=[case[1] for case in CASES])
def test_bf16_training_follows_full_precision(model_name, config_name, config_kwargs, monkeypatch, tmp_path):
    """bf16 should reach the layers, keep the weights in full precision and give almost the same losses."""
    case = (model_name, config_name, config_kwargs)
    _, full_losses, full_dtypes = train(*case, False, monkeypatch, tmp_path)
    model, losses, dtypes = train(*case, True, monkeypatch, tmp_path)

    assert full_dtypes == {torch.float32}
    assert torch.bfloat16 in dtypes
    assert all(p.dtype == torch.float32 and torch.isfinite(p).all() for p in model.parameters())
    assert losses != full_losses
    assert losses == pytest.approx(full_losses, rel=0.05)
