"""Local learned reasoning and vision through a llama.cpp server."""
from __future__ import annotations

import base64
import json
import logging
import threading
from pathlib import Path
from typing import Any
from urllib import request
from urllib.error import URLError
from urllib.parse import urlsplit

LOGGER = logging.getLogger(__name__)
LANGUAGE_MODEL = "Qwen2.5-0.5B-Instruct Q4_K_M"
VISION_MODEL = "SmolVLM-256M-Instruct Q8_0"
ROUTES = {
    "A": "rollout", "B": "funnel", "C": "threshold", "D": "reporting",
    "E": "portfolio", "F": "comparison", "G": "creative",
}
ROUTER_PROMPT = (Path(__file__).parent / "prompts" / "route.txt").read_text(encoding="utf-8")


class LocalModel:
    def __init__(self, base_url: str, model: str, timeout: int = 45):
        parsed = urlsplit(base_url)
        if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
                or parsed.username or parsed.password or parsed.path not in ("", "/")
                or parsed.query or parsed.fragment):
            raise ValueError("Model server URL must be a local llama.cpp HTTP endpoint")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.lock = threading.Lock()
        self.input_tokens = self.output_tokens = self.calls = self.failures = 0

    def check(self) -> None:
        with request.urlopen(self.base_url + "/health", timeout=5) as response:
            if json.load(response).get("status") != "ok":
                raise RuntimeError(f"{self.model} server is still loading")

    def complete(self, messages: list[dict[str, Any]], max_tokens: int, **options: Any) -> dict:
        params = {
            "model": self.model, "messages": messages, "temperature": 0, "seed": 42,
            "max_tokens": max_tokens, "cache_prompt": True, **options,
        }
        data = json.dumps(params).encode("utf-8")
        endpoint = request.Request(self.base_url + "/v1/chat/completions", data=data,
                                   headers={"Content-Type": "application/json"})
        with self.lock:
            self.calls += 1
        try:
            with request.urlopen(endpoint, timeout=self.timeout) as response:
                completion = json.load(response)
            usage = completion["usage"]
            with self.lock:
                self.input_tokens += usage["prompt_tokens"]
                self.output_tokens += usage["completion_tokens"]
            return completion
        except (URLError, TimeoutError, KeyError, ValueError):
            with self.lock:
                self.failures += 1
            raise

    def route(self, question: str) -> dict:
        messages = [
            {"role": "system", "content": ROUTER_PROMPT},
            {"role": "user", "content": question},
        ]
        try:
            completion = self.complete(messages, 3, grammar='root ::= [ABCDEFG]')
            code = completion["choices"][0]["message"]["content"].strip()
            return {
                "status": "inferred", "route": ROUTES[code], "code": code,
                "model": self.model, "usage": completion["usage"],
            }
        except (URLError, TimeoutError, KeyError, ValueError) as error:
            LOGGER.warning("Request routing fell back after %s", type(error).__name__)
            return {"status": "fallback", "route": "rollout", "error": type(error).__name__,
                    "model": self.model}

    def describe(self, image_bytes: bytes, prompt: str) -> str:
        encoded = base64.b64encode(image_bytes).decode("ascii")
        media_type = "image/png" if image_bytes.startswith(b"\x89PNG") else "image/jpeg"
        content = [
            {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{encoded}"}},
            {"type": "text", "text": prompt},
        ]
        try:
            result = self.complete([{"role": "user", "content": content}], 65)
            return result["choices"][0]["message"]["content"].strip()
        except (URLError, TimeoutError, KeyError, ValueError) as error:
            LOGGER.warning("Visual description unavailable after %s", type(error).__name__)
            return ""

    def report(self) -> dict:
        return {"provider": "Local llama.cpp", "model": self.model, "calls": self.calls,
                "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "failures": self.failures, "cost_usd": 0.0}


class SemanticRouter:
    """Match the request to general analysis intents using pretrained sentence embeddings."""

    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2 (ONNX int8)"

    def __init__(self, model_directory: Path):
        import numpy as np
        import onnxruntime
        from tokenizers import Tokenizer

        self.np = np
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(
            str(model_directory / "model.onnx"), sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.tokenizer = Tokenizer.from_file(str(model_directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        self.calls = self.input_tokens = 0
        path = Path(__file__).parent / "prompts" / "intent_examples.json"
        examples = json.loads(path.read_text(encoding="utf-8"))
        self.labels = [label for label, phrases in examples.items() for _ in phrases]
        self.examples, _ = self._embed([phrase for phrases in examples.values() for phrase in phrases])

    def _embed(self, texts: list[str]) -> tuple[Any, list[int]]:
        np = self.np
        tokens = self.tokenizer.encode_batch(texts)
        mask = np.array([item.attention_mask for item in tokens], dtype=np.int64)
        feeds = {
            "input_ids": np.array([item.ids for item in tokens], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.array([item.type_ids for item in tokens], dtype=np.int64),
        }
        # This encoder returns contextual vectors per token. Pool actual tokens only.
        vectors = self.session.run(None, {v.name: feeds[v.name] for v in self.session.get_inputs()})[0]
        counts = mask.sum(axis=1)
        pooled = (vectors * mask[:, :, None]).sum(axis=1) / counts[:, None]
        normalized = pooled / np.maximum(1e-12, np.linalg.norm(pooled, axis=1, keepdims=True))
        self.calls += 1
        self.input_tokens += int(counts.sum())
        return normalized, counts.tolist()

    def routes(self, questions: list[str], batch_size: int = 16) -> list[dict]:
        results = []
        for i in range(0, len(questions), batch_size):
            embeddings, counts = self._embed(questions[i:i + batch_size])
            for similarities, tokens in zip(embeddings @ self.examples.T, counts):
                scores = {}
                for label, similarity in zip(self.labels, similarities):
                    scores[label] = max(scores.get(label, -1), float(similarity))
                ranked = sorted(scores, key=scores.get, reverse=True)
                results.append({
                    "status": "inferred", "route": ranked[0], "alternate": ranked[1],
                    "similarity": round(scores[ranked[0]], 4),
                    "margin": round(scores[ranked[0]] - scores[ranked[1]], 4),
                    "model": self.MODEL_NAME, "usage": {"input_tokens": tokens, "output_tokens": 0},
                })
        return results

    def report(self) -> dict:
        return {"provider": "Local ONNX Runtime", "model": self.MODEL_NAME,
                "calls": self.calls, "input_tokens": self.input_tokens,
                "output_tokens": 0, "failures": 0, "cost_usd": 0.0}
