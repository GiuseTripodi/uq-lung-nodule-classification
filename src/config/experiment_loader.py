"""Experiment configuration loader for per-model YAML files."""
import os
from typing import Any, Dict, List, Tuple
import yaml


def _default_config_dir() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "configs", "experiments"))


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def list_model_configs(config_dir: str = None) -> List[str]:
    config_dir = config_dir or _default_config_dir()
    if not os.path.isdir(config_dir):
        return []
    names = []
    for filename in os.listdir(config_dir):
        if filename.endswith(".yaml"):
            names.append(os.path.splitext(filename)[0])
    return sorted(names)


def load_model_config(model_name: str, config_dir: str = None) -> Dict[str, Any]:
    config_dir = config_dir or _default_config_dir()
    path = os.path.join(config_dir, f"{model_name}.yaml")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model config not found: {path}")
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def resolve_experiments(
    model_config: Dict[str, Any],
    dataset: str = None,
    mode: str = None,
) -> List[Dict[str, Any]]:
    defaults = model_config.get("defaults", {})
    datasets = model_config.get("datasets", {})
    modes = model_config.get("modes", {})

    dataset_keys = [dataset] if dataset else list(datasets.keys())
    mode_keys = [mode] if mode else list(modes.keys())

    model_meta = model_config.get("model", {})

    experiments = []
    for dataset_key in dataset_keys:
        if dataset_key not in datasets:
            raise ValueError(f"Dataset '{dataset_key}' not found in config")
        for mode_key in mode_keys:
            if mode_key not in modes:
                raise ValueError(f"Mode '{mode_key}' not found in config")

            merged = _deep_merge(defaults, datasets.get(dataset_key, {}))
            merged = _deep_merge(merged, modes.get(mode_key, {}))
            merged["dataset"] = dataset_key
            merged["mode"] = mode_key
            merged["model"] = model_meta
            experiments.append(merged)

    return experiments


def get_model_metadata(model_config: Dict[str, Any]) -> Dict[str, Any]:
    return model_config.get("model", {})


def get_training_params(experiment: Dict[str, Any]) -> Dict[str, Any]:
    """Derive mode-specific training hyperparameters from a merged experiment config.

    The experiment dict is produced by resolve_experiments() and contains the
    merged 'model', 'train', 'loss', 'data', etc. sections together with a
    'mode' key identifying the training mode.
    """
    model_cfg = experiment.get("model", {})
    mode = experiment.get("mode", "baseline")
    loss_cfg = experiment.get("loss", {})

    base_lr = float(model_cfg.get("base_lr", 1e-3))
    weight_decay = float(model_cfg.get("weight_decay", 1e-4))
    grad_clip_norm = float(model_cfg.get("grad_clip_norm", 1.0))

    if mode in ("baseline", "static_weights"):
        return {
            "lr": base_lr,
            "dropout_rate": float(model_cfg.get("base_dropout", 0.5)),
            "weight_decay": weight_decay,
            "grad_clip_norm": grad_clip_norm,
            "use_evidential": False,
            "lambda_reg": None,
            "warmup_epochs": 0,
            "annealing_epochs": None,
        }

    if mode == "mc_dropout":
        return {
            "lr": base_lr,
            "dropout_rate": float(model_cfg.get("mc_dropout_rate", 0.5)),
            "weight_decay": weight_decay,
            "grad_clip_norm": grad_clip_norm,
            "use_evidential": False,
            "lambda_reg": None,
            "warmup_epochs": 0,
            "annealing_epochs": None,
        }

    if mode == "evidential":
        warmup = int(model_cfg.get("evidential_warmup_epochs", 0))
        anneal = loss_cfg.get("evidential_anneal_epochs") or warmup
        return {
            "lr": base_lr * float(model_cfg.get("evidential_lr_scale", 1.0)),
            "dropout_rate": float(model_cfg.get("evidential_dropout_rate", 0.5)),
            "weight_decay": weight_decay,
            "grad_clip_norm": grad_clip_norm,
            "use_evidential": True,
            "lambda_reg": float(model_cfg.get("evidential_lambda_reg", 0.1)),
            "warmup_epochs": warmup,
            "annealing_epochs": anneal,
        }

    if mode == "calibration_aware":
        return {
            "lr": base_lr,
            "dropout_rate": float(model_cfg.get("base_dropout", 0.5)),
            "weight_decay": weight_decay,
            "grad_clip_norm": grad_clip_norm,
            "use_evidential": False,
            "lambda_reg": None,
            "warmup_epochs": 0,
            "annealing_epochs": None,
            "lambda_cal": float(loss_cfg.get("lambda_cal", 0.03)),
            "ece_bins": int(loss_cfg.get("ece_bins", 15)),
            "ece_sigma": float(loss_cfg.get("ece_sigma", 0.08)),
        }

    raise ValueError(f"Unknown training mode: '{mode}'. "
                     f"Valid modes: baseline, static_weights, mc_dropout, evidential, calibration_aware")


