"""Local Hugging Face generation with full-vocabulary token entropy.

Handles two checkpoint shapes transparently:

* Plain decoder-only causal-LM checkpoints (e.g. the Qwen2.5/Qwen3 line),
  loaded with ``AutoTokenizer`` + ``AutoModelForCausalLM``.
* Multimodal checkpoints registered as image-text-to-text models -- this is
  how Gemma 4 is exposed in Transformers, even when used purely for text.
  These load with ``AutoProcessor`` + ``AutoModelForImageTextToText``, and
  their chat template expects message content as a list of typed parts
  (``[{"type": "text", "text": ...}]``) rather than a bare string.

Both paths converge on the same ``model.generate(..., output_scores=True)``
call, so entropy calculation is identical either way. Imports of Transformers
and Torch are delayed so graph-only utilities and their tests do not need to
initialise a model or download any artifacts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .entropy import token_entropy_from_scores


@dataclass
class Generation:
    text: str
    entropy: dict[str, float]


class TransformersClient:
    """Deterministic local generation client used by the held-out evaluator."""

    def __init__(
        self,
        model_id: str,
        device: str = "auto",
        load_in_4bit: bool = False,
        max_new_tokens: int = 350,
        entropy_top_k: int | None = 50,
    ):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install requirements.txt to use the Transformers generation client.") from exc

        self.torch = torch
        self.max_new_tokens = max_new_tokens
        # See entropy.token_entropy_from_scores for why top-k (not full
        # vocabulary) normalization is the default: full-vocab normalization
        # pins confidence near 1.0 for almost every generation once vocab
        # size is large, leaving no usable variance to drive retrieval depth.
        self.entropy_top_k = entropy_top_k
        self.device = self._choose_device(device)
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1.")

        # `self.multimodal_chat` selects the message-content shape used by
        # `_input_ids` below: plain-string content for a tokenizer chat
        # template, list-of-parts content for a processor chat template.
        self.multimodal_chat = False
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        except (OSError, ValueError, KeyError):
            # Some multimodal checkpoints (e.g. Gemma 4) do not expose a
            # standalone tokenizer config; fall back to their processor,
            # whose `.tokenizer` attribute still gives normal token access.
            from transformers import AutoProcessor
            processor = AutoProcessor.from_pretrained(model_id)
            self.tokenizer = processor.tokenizer
            self.chat_source = processor
            self.multimodal_chat = True
        else:
            self.chat_source = self.tokenizer

        if self.tokenizer.pad_token_id is None:
            # Decoder-only instruct models often intentionally omit a pad token.
            self.tokenizer.pad_token = self.tokenizer.eos_token

        kwargs: dict[str, Any] = {}
        if load_in_4bit:
            if self.device.type != "cuda" or not self._bitsandbytes_usable():
                print("[WARN] --load-in-4bit requested but CUDA/bitsandbytes is unavailable; loading normally.")
            else:
                from transformers import BitsAndBytesConfig
                kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
                kwargs["device_map"] = {"": str(self.device)}
        if not kwargs:
            # Float32 is deliberately retained on CPU for broad compatibility.
            kwargs["dtype"] = torch.float16 if self.device.type == "cuda" else torch.float32

        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        except (ValueError, OSError) as causal_error:
            # The checkpoint's config isn't registered under the plain
            # causal-LM mapping -- this is the normal case for Gemma 4,
            # which Transformers exposes as an image-text-to-text model even
            # for text-only use. Retry with that model class instead of
            # failing outright.
            try:
                from transformers import AutoModelForImageTextToText
                self.model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
                self.multimodal_chat = True
                if self.chat_source is self.tokenizer:
                    from transformers import AutoProcessor
                    self.chat_source = AutoProcessor.from_pretrained(model_id)
            except Exception as multimodal_error:
                raise RuntimeError(
                    f"Could not load {model_id!r} as a causal LM ({causal_error}) "
                    f"or as an image-text-to-text model ({multimodal_error}). "
                    "Check the model ID and that it is a text/instruct checkpoint."
                ) from multimodal_error
        if "device_map" not in kwargs:
            self.model.to(self.device)
        self.model.eval()

    def _choose_device(self, requested: str):
        torch = self.torch
        if requested == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        try:
            device = torch.device(requested)
        except (TypeError, RuntimeError) as exc:
            raise ValueError("--device must be auto, cpu, cuda, cuda:N, or mps.") from exc
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device requests CUDA, but PyTorch reports no CUDA device.")
        if device.type == "mps" and not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
            raise RuntimeError("--device requests MPS, but it is not available.")
        return device

    @staticmethod
    def _bitsandbytes_usable() -> bool:
        try:
            import bitsandbytes  # noqa: F401
            return True
        except Exception:
            return False

    def _input_ids(self, prompt: str):
        """Return only the input-ID tensor across Transformers API versions
        and across plain-tokenizer vs. multimodal-processor chat templates."""
        content = [{"type": "text", "text": prompt}] if self.multimodal_chat else prompt
        messages = [{"role": "user", "content": content}]
        if getattr(self.chat_source, "chat_template", None):
            encoded = self.chat_source.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt"
            )
        else:
            encoded = self.tokenizer(prompt, return_tensors="pt")

        # Some recent tokenizer/template versions return BatchEncoding while
        # others return a tensor. Generation requires the tensor itself.
        if hasattr(encoded, "input_ids"):
            return encoded.input_ids
        if isinstance(encoded, dict):
            return encoded["input_ids"]
        return encoded

    def generate(self, prompt: str, max_tokens: int | None = None) -> Generation:
        input_ids = self._input_ids(prompt).to(self.device)
        attention_mask = self.torch.ones_like(input_ids, device=self.device)
        # Per-call prompt limits (e.g. short fact selection) can lower, but
        # never circumvent, the CLI-configured global generation cap.
        new_tokens = self.max_new_tokens if max_tokens is None else min(max_tokens, self.max_new_tokens)
        if new_tokens < 1:
            raise ValueError("max_tokens must be at least 1.")
        with self.torch.inference_mode():
            output = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        generated_ids = output.sequences[0, input_ids.shape[1]:]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        if not text:
            raise ValueError("The local model generated no usable text.")
        return Generation(text, token_entropy_from_scores(list(output.scores), top_k=self.entropy_top_k))
