"""OHR-Small controlled loss recipes and per-image output-gradient diagnostics."""
import math

import torch
import yaml

from ohr.losses import compute_loss as original_loss, robust, ssim_box5_per_image
from ohr.model import ModelConfig


def load_config(path):
    with open(path, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    fields = {
        "model": set(ModelConfig.__dataclass_fields__),
        "data": set("train_manifest val_manifest side train_geometry val_geometry synthetic_smoke_data".split()),
        "train": set("seed epochs batch microbatch workers amp lr min_lr weight_decay warmup_epochs "
                     "grad_clip reliability_start reliability_ramp selection_start_epoch deterministic".split()),
        "loss": set("name mode grad_floor pixel ssim low edge wavelet gamut smooth noise_prior".split()),
    }
    if not isinstance(config, dict) or set(config) - {*fields, "run_dir"}:
        raise ValueError("Invalid OHR-Small configuration")
    for section, allowed in fields.items():
        if set(config.get(section, {})) - allowed:
            raise ValueError(f"Unknown settings in {section}: {set(config[section]) - allowed}")
    return config


def output_gradients(pixel, structure, output, floor):
    pixel_grad = torch.autograd.grad(pixel.sum(), output, retain_graph=True)[0].flatten(1)
    structure_grad = torch.autograd.grad(structure.sum(), output, retain_graph=True)[0].flatten(1)
    p_norm = torch.linalg.vector_norm(pixel_grad, dim=1)
    s_norm = torch.linalg.vector_norm(structure_grad, dim=1)
    usable = s_norm > floor
    valid = usable & (p_norm > floor)
    safe_s = torch.where(usable, s_norm, 1.0)
    safe_product = torch.where(valid, p_norm * s_norm, 1.0)
    cosine = torch.where(valid, (pixel_grad * structure_grad).sum(1) / safe_product, 0.0)
    return p_norm, s_norm, usable, valid, safe_s, cosine.clamp(-1, 1)


def compute_loss(pred, target, raw, aux, config):
    output = pred.float()
    target = target.float()
    axes = (1, 2, 3)
    diag = {"out_of_range_fraction": ((output < 0) | (output > 1)).float().mean(axes)}
    recipe = config.get("name", "proposed")
    if recipe == "proposed":
        loss, parts = original_loss(pred, target, raw, aux, config)
        weight = float(config.get("ssim", 0.2))
        diag.update(pixel=output.new_tensor([parts["pixel"]]),
                    ssim=output.new_tensor([parts["ssim"]]),
                    weighted_ssim=output.new_tensor([parts["ssim"] * weight]),
                    lambda_value=output.new_tensor([weight]))
        return loss, diag
    if recipe != "minimal":
        raise ValueError(f"Unknown loss {recipe}")
    pixel = robust(output - target).mean(axes)
    mode = config["mode"]
    if mode == "pixel":
        with torch.no_grad():
            structure = 1 - ssim_box5_per_image(output.clamp(0, 1), target)
        weight = torch.zeros_like(pixel)
    else:
        structure = 1 - ssim_box5_per_image(output.clamp(0, 1), target)
        if mode == "fixed":
            weight = torch.full_like(pixel, float(config.get("ssim", 0.2)))
        elif mode == "adaptive":
            floor = float(config.get("grad_floor", 1e-12))
            if not math.isfinite(floor) or floor <= 0:
                raise ValueError("grad_floor must be positive and finite")
            p, s, usable, valid, safe_s, cosine = output_gradients(pixel, structure, output, floor)
            weight = torch.where(usable, p / safe_s, 0.0).detach()
            diag.update(pixel_grad_norm=p, ssim_grad_norm=s,
                        weighted_grad_norm_ratio=torch.where(valid, weight * s / torch.where(valid, p, 1.0), 0.0),
                        grad_cosine=cosine, grad_cosine_valid_fraction=valid.float(),
                        negative_grad_cosine_fraction=(valid & (cosine < 0)).float(),
                        structure_grad_fallback_fraction=(~usable).float())
        else:
            raise ValueError(f"Unknown loss mode {mode}")
    weighted = weight * structure
    diag.update(pixel=pixel, ssim=structure, weighted_ssim=weighted, lambda_value=weight)
    return (pixel + weighted).mean(), diag


class EpochDiagnostics:
    def __init__(self):
        self.sums = {}
        self.count = 0
        self.lambda_min = None
        self.lambda_max = None

    @torch.no_grad()
    def add(self, values, count, aux, gain_limit):
        self.count += count
        detached = {key: value.detach().mean() * count for key, value in values.items()}
        for level, q_mean in enumerate(aux["q_mean"].detach().mean(dim=0).unbind(), 1):
            detached[f"q_mean_level_{level}"] = q_mean * count
        for name, bound in (("log_gain", math.log(gain_limit)), ("log_noise_scale", math.log(4.0))):
            field = aux[name].detach()
            detached[f"{name}_factor_mean"] = field.exp().mean() * count
            detached[f"{name}_near_bound_fraction"] = (field.abs() >= 0.95 * bound).float().mean() * count
        for key, item in detached.items():
            self.sums[key] = self.sums[key] + item if key in self.sums else item
        low, high = values["lambda_value"].detach().aminmax()
        self.lambda_min = low if self.lambda_min is None else torch.minimum(self.lambda_min, low)
        self.lambda_max = high if self.lambda_max is None else torch.maximum(self.lambda_max, high)

    def result(self):
        names = list(self.sums)
        averages = torch.stack([self.sums[key] / self.count for key in names]).tolist()
        return {**dict(zip(names, averages)), "samples": self.count,
                "lambda_min": float(self.lambda_min), "lambda_max": float(self.lambda_max)}

