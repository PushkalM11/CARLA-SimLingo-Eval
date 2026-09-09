"""Backbone LoRA-dropout SimLingo engine for closed-loop trajectory diversity.

The checkpoint was fine-tuned with LoRA on every linear of the InternVL2 language model
(``lora_r=32, lora_alpha=64, lora_dropout=0.1``), so PEFT already holds an ``nn.Dropout``
on the input of each LoRA branch -- silenced only by ``model.eval()``.  This engine turns
those back on, which perturbs the *driving adaptation* the fine-tune learned while leaving
the base VLM's perception and language path untouched.  It is also the only noise site in
the model that was trained under exactly this distribution.

Raising ``p`` on the stock modules is not enough, and both reasons are about *when the
mask is drawn* rather than how large it is:

* ``nn.Dropout`` samples elementwise over ``[B, T, C]``, so each of the 30 trajectory
  queries gets its own mask.  ``DrivingAdaptor.get_predictions`` cumsums the heads' output
  into a path, so independent per-query noise integrates into a random walk -- the same
  jagged path the trajectory-head experiment produced, created 24 layers earlier.
* ``LLM.greedy_sample`` keeps no KV cache and re-forwards the whole prefix once per
  generated token, so a stock dropout redraws the scene's mask ~100 times per plan.  The
  CoT is then written by ~100 slightly different models, and the noise averages back
  toward the clean answer instead of away from it.

Both are fixed by a ``[1, 1, C]`` mask drawn once and held: it is shared by every position
(including the 30 queries, which are positions the CoT decode never saw) and it stays
valid as the sequence grows, which an elementwise mask cannot.  ``scope`` decides how long
it is held -- ``rollout`` by default, so one run is one fixed subnetwork driving the whole
route, which is the unit preference learning compares.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import os
import re
import sys
from typing import Any, Iterator

import torch
import torch.nn.functional as F
from torch import nn

_SIMLINGO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SIMLINGO_DIR in sys.path:
    sys.path.remove(_SIMLINGO_DIR)
sys.path.insert(0, _SIMLINGO_DIR)

from harness import serve  # noqa: E402
from inference import SimlingoEngine  # noqa: E402

_LAYER_RE = re.compile(r"\blayers\.(\d+)\.")
_SCOPES = ("rollout", "plan", "call")
_PHASES = ("driving", "both", "cot")


class SharedMaskDropout(nn.Module):
    """Channel dropout whose mask is drawn once and then held until resampled.

    Modes:
      ``off``          identity.
      ``shared``       multiply by a held ``[1, 1, C]`` mask -- one fixed subnetwork.
      ``elementwise``  stock ``nn.Dropout`` semantics, kept as the control arm that shows
                       what simply raising ``lora_dropout`` would have done.

    ``self.training`` is deliberately ignored: the backbone must stay in ``eval()`` so the
    base path is deterministic, and only these sites are allowed to be stochastic.
    """

    def __init__(self, width: int, layer_index: int, device: torch.device,
                 dtype: torch.dtype) -> None:
        super().__init__()
        self.width = width
        self.layer_index = layer_index
        self._device = device
        self._dtype = dtype
        self.p = 0.0
        self._mode = "off"
        self._enabled = False
        self._mask: torch.Tensor | None = None

    def configure(self, p: float, mode: str, generator: torch.Generator) -> None:
        """Set this site's noise level and draw a fresh mask if the mode needs one."""
        self.p = p
        self._mode = mode
        self._mask = None
        if mode != "shared":
            return
        # The 1/(1-p) rescale is what normal dropout does and it matters more here: with a
        # held mask, dropping it would weaken every rollout's LoRA delta in the same
        # direction, which is a shared bias toward the base model rather than diversity.
        keep = 1.0 - p
        mask = torch.empty(self.width, dtype=torch.float32)
        mask.bernoulli_(keep, generator=generator).div_(keep)
        self._mask = mask.to(device=self._device, dtype=self._dtype).view(1, 1, self.width)

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled

    @property
    def dropped_channels(self) -> int:
        return 0 if self._mask is None else int((self._mask == 0).sum().item())

    def mask_bytes(self) -> bytes:
        """Bytes identifying which channels are off, for the held-mask fingerprint."""
        if self._mask is None:
            return b""
        return (self._mask != 0).to(torch.uint8).cpu().numpy().tobytes()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._enabled or self.p <= 0.0:
            return x
        if self._mode == "shared":
            return x * self._mask
        if self._mode == "elementwise":
            return F.dropout(x, p=self.p, training=True)
        return x


class LoraDropoutSimlingoEngine(SimlingoEngine):
    """Sample one perturbed subnetwork per rollout by masking the LoRA branches."""

    _ROUTE_QUERY_COUNT = 20
    _SPEED_QUERY_COUNT = 10

    def __init__(self) -> None:
        super().__init__()
        self._sites: list[SharedMaskDropout] = []
        self._mask_key: tuple | None = None
        self._mask_stats: dict[str, Any] = {}
        self._last_metadata: dict[str, Any] = {}

    # -- lifecycle -------------------------------------------------------------------

    def load(self) -> None:
        super().load()
        self._sites = self._patch_lora_dropout()
        layers = sorted({site.layer_index for site in self._sites})
        print(
            f"[simlingo-lora-dropout] patched {len(self._sites)} LoRA dropout sites across "
            f"decoder layers {layers[0]}-{layers[-1]}",
            flush=True,
        )

    def _patch_lora_dropout(self) -> list[SharedMaskDropout]:
        """Swap every PEFT ``lora_dropout`` module for a held-mask equivalent.

        PEFT layers are found by duck-typing rather than importing ``peft``, and each
        site's width/device/dtype come from its own ``lora_A`` so the mask always matches
        the tensor it multiplies (the LoRA input is cast to that dtype before dropout).
        """
        targets: list[tuple[nn.Module, int]] = []
        for name, module in self.model.language_model.named_modules():
            if not (hasattr(module, "lora_dropout") and hasattr(module, "lora_A")):
                continue
            if getattr(module, "merged", False):
                raise RuntimeError(
                    f"LoRA adapter is merged at {name}: PEFT skips the dropout branch "
                    "entirely when merged, so this experiment would silently be a no-op"
                )
            match = _LAYER_RE.search(name)
            if match is None:
                raise RuntimeError(f"cannot read a decoder layer index from {name!r}")
            targets.append((module, int(match.group(1))))

        if not targets:
            raise RuntimeError(
                "no PEFT LoRA layers on the language model; this engine requires the "
                "lora=true SimLingo checkpoint"
            )

        sites: list[SharedMaskDropout] = []
        for module, layer_index in targets:
            for adapter in list(module.lora_dropout.keys()):
                lora_a = module.lora_A[adapter]
                site = SharedMaskDropout(
                    lora_a.in_features, layer_index, lora_a.weight.device, lora_a.weight.dtype
                )
                module.lora_dropout[adapter] = site
                sites.append(site)
        return sites

    def begin_episode(self, episode_id: str, output_path: str, vehicle_params: dict) -> None:
        super().begin_episode(episode_id, output_path, vehicle_params)
        # Drop the latch so this route's first tick draws its own subnetwork. The options
        # only arrive with the per-tick payload, so the draw cannot happen here.
        self._mask_key = None

    # -- options ---------------------------------------------------------------------

    @staticmethod
    def _optional_float(options: dict, key: str) -> float | None:
        value = options.get(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be a number or null")
        return float(value)

    @staticmethod
    def _optional_int(options: dict, key: str) -> int | None:
        value = options.get(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{key} must be an integer or null")
        return int(value)

    @staticmethod
    def _choice(options: dict, key: str, allowed: tuple[str, ...], default: str) -> str:
        value = options.get(key)
        if value is None:
            return default
        if value not in allowed:
            raise ValueError(f"{key} must be one of {allowed}")
        return str(value)

    @staticmethod
    def _layer_range(value: Any) -> tuple[int, int] | None:
        """``None``/``"all"`` means every decoder layer, ``"8-16"`` an inclusive range."""
        if value is None or value == "all":
            return None
        if not isinstance(value, str) or "-" not in value:
            raise ValueError('simlingo_lora_dropout_layers must be "all" or "<lo>-<hi>"')
        lo_text, _, hi_text = value.partition("-")
        lo, hi = int(lo_text), int(hi_text)
        if lo > hi:
            raise ValueError("simlingo_lora_dropout_layers needs lo <= hi")
        return lo, hi

    def _dropout_options(self, payload: dict[str, Any]) -> dict[str, Any]:
        options = payload.get("inference_options") or {}
        if not isinstance(options, dict):
            raise ValueError("inference_options must be an object")

        dropout_p = self._optional_float(options, "simlingo_lora_dropout_p")
        dropout_p = 0.0 if dropout_p is None else dropout_p
        if not 0.0 <= dropout_p < 1.0:
            raise ValueError("simlingo_lora_dropout_p must be in [0, 1)")

        base_seed = self._optional_int(options, "simlingo_stochastic_seed")
        # A deterministic default keeps the no-option baseline reproducible while the
        # experiment launcher always supplies an explicit shared base seed.
        base_seed = 0 if base_seed is None else base_seed

        scope = self._choice(options, "simlingo_lora_dropout_scope", _SCOPES, "rollout")
        phase = self._choice(options, "simlingo_lora_dropout_phase", _PHASES, "driving")
        layers = self._layer_range(options.get("simlingo_lora_dropout_layers"))

        seq = payload.get("seq")
        if isinstance(seq, bool) or not isinstance(seq, int):
            raise ValueError("a numeric seq is required for lora dropout")

        # rollout: one subnetwork for the whole route, so a run is one driving style and
        # the seed selects which. plan/call: redrawn every replan, kept as ablation arms.
        seed = base_seed if scope == "rollout" else base_seed + seq
        return {
            "p": dropout_p,
            "base_seed": base_seed,
            "seed": seed,
            "scope": scope,
            "phase": phase,
            "layers": layers,
        }

    # -- masks -----------------------------------------------------------------------

    def _resample(self, settings: dict[str, Any]) -> None:
        """Draw this rollout's (or plan's) subnetwork across every patched site.

        A single CPU generator feeds every site in a fixed module order, so one seed gives
        each site its own independent mask and the whole draw is reproducible and
        device-independent.
        """
        generator = torch.Generator().manual_seed(settings["seed"])
        layers = settings["layers"]
        mode = "elementwise" if settings["scope"] == "call" else "shared"
        active = 0
        for site in self._sites:
            in_range = layers is None or layers[0] <= site.layer_index <= layers[1]
            if in_range and settings["p"] > 0.0:
                site.configure(settings["p"], mode, generator)
                active += 1
            else:
                site.configure(0.0, "off", generator)

        if mode == "elementwise":
            fingerprint = "resampled-per-call"
        else:
            digest = hashlib.blake2b(digest_size=8)
            for site in self._sites:
                digest.update(site.mask_bytes())
            fingerprint = digest.hexdigest()
        self._mask_stats = {
            "active_sites": active,
            "dropped_channels": sum(site.dropped_channels for site in self._sites),
            # Constant for as long as the mask is held: a rollout whose fingerprint moves
            # between ticks did not latch, which is exactly the bug this engine avoids.
            "mask_fingerprint": fingerprint,
        }

    @contextmanager
    def _sites_enabled(self, enabled: bool) -> Iterator[None]:
        """Arm the patched sites for one forward and disarm them even if it raises."""
        for site in self._sites:
            site.set_enabled(enabled)
        try:
            yield
        finally:
            for site in self._sites:
                site.set_enabled(False)

    def _rng_devices(self) -> list[int]:
        if self.device.type != "cuda":
            return []
        return [self.device.index if self.device.index is not None else torch.cuda.current_device()]

    # -- forward ---------------------------------------------------------------------

    def _run_model(self, driving_input, payload: dict[str, Any]):
        """Inline the two-phase forward so noise can be scoped to one phase.

        ``DrivingModel.forward`` runs the CoT decode and the trajectory decode back to
        back; splitting them here is what makes ``phase`` possible, and it is the only
        reason this engine cannot just call ``self.model(driving_input)``.
        """
        settings = self._dropout_options(payload)
        if self.model.training:
            raise RuntimeError(
                "lora-dropout requires model.eval() so the base path stays deterministic"
            )

        key = (
            self._episode_id, settings["seed"], settings["p"],
            settings["scope"], settings["layers"],
        )
        if key != self._mask_key:
            self._resample(settings)
            self._mask_key = key

        model = self.model
        # The vision tower carries no LoRA, so image encoding is unperturbed by design.
        adaptor_dict = model.adaptors(driving_input, inference=True)
        adaptor_dict = model.vision_model.image_encoder.replace_placeholder_tokens(
            adaptor_dict=adaptor_dict,
            pixel_values=driving_input.camera_images,
            placeholder_values=driving_input.prompt_inference.placeholder_values,
            wp_encoder=model.wp_encoder,
        )

        variant = model.language_model.variant
        if variant == "OpenGVLab/InternVL2-4B":
            eos = model.tokenizer.added_tokens_encoder["<|end|>"]
        elif variant == "OpenGVLab/InternVL2-2B":
            eos = model.tokenizer.added_tokens_encoder["<|im_end|>"]
        else:
            eos = model.tokenizer.eos_token_id

        phase = settings["phase"]
        # Only the elementwise control arm consumes RNG during the forward; the held mask
        # was already drawn. Forking keeps that arm off the process-global RNG state.
        with torch.random.fork_rng(devices=self._rng_devices()):
            torch.manual_seed(settings["seed"])
            with self._sites_enabled(phase in ("cot", "both")):
                tokens, cot_embeddings = model.language_model.greedy_sample(
                    adaptor_dict["language_inputs"],
                    eos_token_id=eos,
                    max_new_tokens=100,
                    temperature=0,
                    top_k=None,
                    top_p=None,
                    input_embed_matrix=model.adaptors.language.embed_tokens.weight,
                    logit_matrix=model.adaptors.language.lm_head.weight,
                    attention_mask=adaptor_dict["language_inputs_mask"],
                )

            queries = model.adaptors.driving(driving_input)["inputs"]
            expected_queries = self._ROUTE_QUERY_COUNT + self._SPEED_QUERY_COUNT
            if queries.size(1) != expected_queries:
                raise RuntimeError(
                    f"expected {expected_queries} learned driving queries, got {queries.size(1)}"
                )

            with self._sites_enabled(phase in ("driving", "both")):
                features, logits = model.language_model.forward(
                    torch.cat((cot_embeddings, queries), dim=1)
                )

        predictions = model.adaptors.driving.get_predictions(
            features[:, -queries.size(1):], logits[:, -queries.size(1):]
        )
        cot_text = model.tokenizer.batch_decode(tokens, skip_special_tokens=True)[0].strip()

        self._last_metadata = {
            "lora_dropout": {
                "p": settings["p"],
                "scope": settings["scope"],
                "phase": settings["phase"],
                "layers": (
                    "all" if settings["layers"] is None
                    else f"{settings['layers'][0]}-{settings['layers'][1]}"
                ),
                "base_seed": settings["base_seed"],
                "seed": settings["seed"],
                "patched_sites": len(self._sites),
                **self._mask_stats,
            }
        }
        return predictions["speed_wps"], predictions["route"], [cot_text]

    def _inference_log_metadata(self, payload: dict[str, Any]) -> dict[str, Any]:
        del payload
        return self._last_metadata.copy()


if __name__ == "__main__":
    serve(LoraDropoutSimlingoEngine())
