"""Local streaming web chat app for interactive conversations with live Python tool execution."""

import argparse
import codecs
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sys
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np

from bpe import Tokenizer
from infer import (
    DEFAULT_MAX_TOOL_CALLS,
    DUMMY_POSITION,
    DUMMY_PROMPT_LEN,
    GREEDY_TEMPERATURE,
    KVCacheEngine,
    MODEL_SETTINGS,
    PAD_TOKEN_ID,
    TOOL_TIMEOUT_S,
    _prefill_length,
    python_tool_token_ids,
    run_python_tool,
    sample_tokens,
)
from math_env import (
    ASSISTANT_END_TOKEN,
    ASSISTANT_START_TOKEN,
    BOS_TOKEN,
    USER_END_TOKEN,
    USER_START_TOKEN,
    chat_stop_token_ids,
)
from model import ATTENTION_BACKENDS, DEFAULT_ENGRAM_SLOTS, DEFAULT_STREAMS, SCORE_PRECISION, load
from sft import LOAD_ERRORS
from train import (
    CONFIG_FILE,
    FLASH_BACKEND,
    FLASH_CONTEXT_MULTIPLE,
    FLASH_PRECISION,
    GPU_PLATFORM,
    INDEX_TYPE,
    PRECISIONS,
    WEIGHTS_FILE,
    fail,
)

# Chat special token names, segment kinds, and HTTP route constants.
SYSTEM_START_TOKEN = "<|system_start|>"
SYSTEM_END_TOKEN = "<|system_end|>"
THINK_START_TOKEN = "<|think_start|>"
THINK_END_TOKEN = "<|think_end|>"
CHAT_ROLE_USER = "user"
CHAT_ROLE_ASSISTANT = "assistant"
SEG_TEXT = "text"
SEG_THINK = "think"
SEG_PYTHON = "python"
SEG_OUTPUT = "output"
ROUTE_ROOT = "/"
ROUTE_INFO = "/api/info"
ROUTE_MODEL = "/api/model"
ROUTE_CHAT = "/api/chat"
UI_FILENAME = "chat_ui.html"
NONE_SENTINEL = "none"

# Validation limits, prefill warmup settings, and HTTP / SSE wire formatting constants.
MIN_PORT = 1
MAX_PORT = 65535
MIN_MAX_LEN = 64
MIN_GEN_ROOM = 32
MAX_BODY_BYTES = 2 * 1024 * 1024
SINGLE_BATCH = 1
WARMUP_TOKENS = 2
WARMUP_SEED = 0
WARMUP_PROMPT_FILL = 32
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TOP_K = 40
DEFAULT_MAX_TOKENS = 384
MAX_TEMPERATURE = 2.0
MAX_TOOL_CALLS_CAP = 16
RATE_DIGITS = 1
TIME_DIGITS = 2
COMPAT_KEYS = ("num_layers", "num_heads", "width", "vocab_size")
CONTENT_TYPE_HTML = "text/html; charset=utf-8"
CONTENT_TYPE_JSON = "application/json; charset=utf-8"
CONTENT_TYPE_SSE = "text/event-stream; charset=utf-8"
SSE_CACHE_CONTROL = "no-cache"
UTF8_ENCODING = "utf-8"
UTF8_ERRORS = "replace"
CLIENT_DISCONNECT_ERRORS = (BrokenPipeError, ConnectionResetError, TimeoutError, OSError)


def format_sse(event_name, payload):
    """Encode a single Server-Sent Events frame as UTF-8 bytes."""
    data = json.dumps(payload, ensure_ascii=False)
    return f"event: {event_name}\ndata: {data}\n\n".encode(UTF8_ENCODING)


def load_model_config(model_dir):
    """Read and validate a checkpoint config.json file and return its dictionary."""
    config_path = model_dir / CONFIG_FILE
    try:
        config = json.loads(config_path.read_text(encoding=UTF8_ENCODING))
    except LOAD_ERRORS as err:
        raise ValueError(f"{config_path} is not readable: {err}") from err
    if not isinstance(config, dict):
        raise ValueError(f"{config_path} must contain a JSON object")
    missing = [key for key in MODEL_SETTINGS if key not in config]
    if missing:
        raise ValueError(f"{config_path} is missing required keys: {', '.join(missing)}")
    return config


def is_compatible_config(base_config, candidate_config):
    """Return True if candidate_config matches the loaded engine's architecture geometry."""
    for key in COMPAT_KEYS:
        if int(base_config[key]) != int(candidate_config[key]):
            return False
    return int(base_config.get("residual_streams", DEFAULT_STREAMS)) == int(
        candidate_config.get("residual_streams", DEFAULT_STREAMS)
    ) and int(base_config.get("engram_slots", DEFAULT_ENGRAM_SLOTS)) == int(
        candidate_config.get("engram_slots", DEFAULT_ENGRAM_SLOTS)
    )


def discover_compatible_models(initial_model, models_roots, base_config):
    """Scan models_roots for architecture-compatible checkpoints containing weights and config."""
    found = {}
    initial_resolved = initial_model.resolve()
    found[str(initial_model)] = initial_resolved

    for models_root in models_roots:
        for weights_path in sorted(models_root.rglob(WEIGHTS_FILE)):
            ckpt_dir = weights_path.parent
            config_path = ckpt_dir / CONFIG_FILE
            if not config_path.is_file() or not weights_path.stat().st_size:
                continue
            try:
                cand_cfg = load_model_config(ckpt_dir)
            except ValueError:
                continue
            if not is_compatible_config(base_config, cand_cfg):
                continue
            resolved = ckpt_dir.resolve()
            if resolved == initial_resolved:
                continue
            try:
                label = str(ckpt_dir.relative_to(Path.cwd()))
            except ValueError:
                label = str(ckpt_dir)
            found[label] = resolved

    ordered = sorted(found.items(), key=lambda item: (item[1] != initial_resolved, item[0]))
    return dict(ordered)


class ChatSessionServer:
    """Thread-safe holder for the live KV-cache engine, tokenizer, and switchable model registry."""

    def __init__(self, args, ui_html, base_config, tokenizer, models_map):
        """Load initial weights, build the single-sequence KV engine, and pre-warm JAX kernels."""
        self.ui_bytes = ui_html.encode(UTF8_ENCODING)
        self.tokenizer = tokenizer
        self.models_map = models_map
        self.current_model_name = next(iter(models_map))
        self.current_config = dict(base_config)
        self.max_len = args.max_len
        self.precision = args.precision
        self.attention = args.attention
        self.lock = threading.Lock()

        specials = tokenizer.special_tokens
        self.bos_id = int(specials[BOS_TOKEN])
        self.sys_start_id = int(specials[SYSTEM_START_TOKEN])
        self.sys_end_id = int(specials[SYSTEM_END_TOKEN])
        self.user_start_id = int(specials[USER_START_TOKEN])
        self.user_end_id = int(specials[USER_END_TOKEN])
        self.asst_start_id = int(specials[ASSISTANT_START_TOKEN])
        self.asst_end_id = int(specials[ASSISTANT_END_TOKEN])
        self.think_start_id = int(specials[THINK_START_TOKEN])
        self.think_end_id = int(specials[THINK_END_TOKEN])
        self.stop_ids = frozenset(int(t) for t in chat_stop_token_ids(tokenizer))
        self.tool_ids = python_tool_token_ids(tokenizer)
        self.python_start_id, self.python_end_id, self.output_start_id, self.output_end_id = (
            int(t) for t in self.tool_ids
        )

        params = load(models_map[self.current_model_name] / WEIGHTS_FILE)
        self.num_params = int(sum(arr.size for arr in jax.tree.leaves(params)))
        self.engine = KVCacheEngine(
            params=params,
            config=base_config,
            dtype=PRECISIONS[args.precision],
            backend=args.attention,
            max_len=args.max_len,
            batch_size=SINGLE_BATCH,
            tokenizer=tokenizer,
        )
        self._warmup()

    def _warmup(self):
        """Compile prefill and decode JAX kernels once on startup so the first chat turn is instant."""
        dummy_prompt = [self.bos_id, self.user_start_id] + [PAD_TOKEN_ID] * WARMUP_PROMPT_FILL + [
            self.user_end_id,
            self.asst_start_id,
        ]
        self.engine.generate(
            prompts=[dummy_prompt],
            max_new_tokens=WARMUP_TOKENS,
            temperature=GREEDY_TEMPERATURE,
            top_k=DEFAULT_TOP_K,
            stop_tokens=self.stop_ids,
            seed=WARMUP_SEED,
            python_tool_tokens=self.tool_ids,
            max_tool_calls=DEFAULT_MAX_TOOL_CALLS,
        )

    def info_payload(self):
        """Return server status, loaded checkpoint metadata, and switchable models for the UI."""
        return {
            "current_model": self.current_model_name,
            "models": list(self.models_map.keys()),
            "num_params": self.num_params,
            "max_len": self.max_len,
            "vocab_size": len(self.tokenizer.tokens),
            "precision": self.precision,
            "attention": self.attention,
        }

    def switch_model(self, model_name):
        """Hot-swap model weights into the compiled engine without recompiling JAX kernels."""
        if model_name not in self.models_map:
            raise ValueError(f"unknown model {model_name!r}")
        ckpt_dir = self.models_map[model_name]
        with self.lock:
            started = time.perf_counter()
            new_cfg = load_model_config(ckpt_dir)
            if not is_compatible_config(self.current_config, new_cfg):
                raise ValueError(f"model {model_name!r} architecture does not match loaded engine")
            new_params = load(ckpt_dir / WEIGHTS_FILE)
            self.engine.update_params(new_params)
            self.current_model_name = model_name
            self.current_config = dict(new_cfg)
            elapsed = round(time.perf_counter() - started, TIME_DIGITS)
        return {"current_model": self.current_model_name, "elapsed_s": elapsed}

    def _encode_assistant_message(self, msg):
        """Encode one prior assistant message preserving think, python, and output special tokens."""
        segments = msg.get("segments")
        if isinstance(segments, list) and segments:
            ids = [self.asst_start_id]
            for seg in segments:
                if not isinstance(seg, dict):
                    continue
                kind = seg.get("kind", SEG_TEXT)
                content = str(seg.get("content", ""))
                if kind == SEG_THINK:
                    ids.append(self.think_start_id)
                    ids.extend(self.tokenizer.encode(content))
                    ids.append(self.think_end_id)
                elif kind == SEG_PYTHON:
                    ids.append(self.python_start_id)
                    ids.extend(self.tokenizer.encode(content))
                    ids.append(self.python_end_id)
                elif kind == SEG_OUTPUT:
                    ids.append(self.output_start_id)
                    ids.extend(self.tokenizer.encode(content))
                    ids.append(self.output_end_id)
                else:
                    ids.extend(self.tokenizer.encode(content))
            ids.append(self.asst_end_id)
            return ids
        content = str(msg.get("content", ""))
        return [self.asst_start_id] + self.tokenizer.encode(content) + [self.asst_end_id]

    def build_prompt_ids(self, messages, system_prompt, max_new_tokens):
        """Format multi-turn chat history into token ids, trimming oldest turns if near max_len."""
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        if messages[-1].get("role") != CHAT_ROLE_USER:
            raise ValueError("the last message must have role 'user'")

        prefix = [self.bos_id]
        sys_text = str(system_prompt).strip() if system_prompt else ""
        if sys_text:
            prefix.extend([self.sys_start_id] + self.tokenizer.encode(sys_text) + [self.sys_end_id])

        encoded_turns = []
        for msg in messages:
            if not isinstance(msg, dict):
                raise ValueError("each message must be a JSON object")
            role = msg.get("role")
            if role == CHAT_ROLE_USER:
                content = str(msg.get("content", "")).strip()
                encoded_turns.append([self.user_start_id] + self.tokenizer.encode(content) + [self.user_end_id])
            elif role == CHAT_ROLE_ASSISTANT:
                encoded_turns.append(self._encode_assistant_message(msg))
            else:
                raise ValueError(f"unsupported message role {role!r}")

        suffix = [self.asst_start_id]
        prompt_budget = self.max_len - max(MIN_GEN_ROOM, min(max_new_tokens, self.max_len - MIN_GEN_ROOM))
        kept_turns = deque(encoded_turns)
        while len(kept_turns) > 1 and len(prefix) + sum(len(t) for t in kept_turns) + len(suffix) > prompt_budget:
            kept_turns.popleft()

        prompt_ids = list(prefix)
        for turn in kept_turns:
            prompt_ids.extend(turn)
        prompt_ids.extend(suffix)

        if len(prompt_ids) >= self.max_len:
            keep_body = self.max_len - MIN_GEN_ROOM - len(suffix)
            prompt_ids = prompt_ids[:keep_body] + [self.user_end_id] + suffix
        return prompt_ids

    def stream_chat(
        self,
        messages,
        system_prompt,
        temperature,
        top_k,
        max_tokens,
        python_tool,
        max_tool_calls,
        seed,
        emit_fn,
    ):
        """Generate one assistant reply token-by-token, executing Python tool calls and emitting SSE events."""
        vocab_size = len(self.tokenizer.tokens)
        if not math.isfinite(temperature) or not GREEDY_TEMPERATURE <= temperature <= MAX_TEMPERATURE:
            raise ValueError(f"temperature must be in [{GREEDY_TEMPERATURE}, {MAX_TEMPERATURE}]")
        if not 1 <= top_k <= vocab_size:
            raise ValueError(f"top_k must be in 1..{vocab_size}")
        if not 1 <= max_tokens <= self.max_len:
            raise ValueError(f"max_tokens must be in 1..{self.max_len}")
        if not 0 <= max_tool_calls <= MAX_TOOL_CALLS_CAP:
            raise ValueError(f"max_tool_calls must be in 0..{MAX_TOOL_CALLS_CAP}")

        prompt_ids = self.build_prompt_ids(messages, system_prompt, max_tokens)
        available = self.max_len - len(prompt_ids)
        gen_limit = min(max_tokens, available)

        with self.lock:
            started = time.perf_counter()
            model_name = self.current_model_name
            pad_len = _prefill_length(len(prompt_ids), self.max_len, self.attention)
            prompt_arr = np.full((SINGLE_BATCH, pad_len), PAD_TOKEN_ID, dtype=INDEX_TYPE)
            prompt_arr[0, : len(prompt_ids)] = prompt_ids
            prompt_lens = np.array([len(prompt_ids)], dtype=INDEX_TYPE)

            k_cache, v_cache, last_logits = self.engine.prefill_fn(
                self.engine.top_params,
                self.engine.block_params,
                jnp.asarray(prompt_arr),
                jnp.asarray(prompt_lens),
                self.engine.cos_all,
                self.engine.sin_all,
            )

            temperature_arr = jnp.asarray(temperature, dtype=SCORE_PRECISION)
            rng_key = jax.random.PRNGKey(int(seed))
            rng_key, step_key = jax.random.split(rng_key)
            next_tokens = sample_tokens(last_logits, step_key, temperature_arr, int(top_k))
            del last_logits

            step_tokens_np = np.full((SINGLE_BATCH,), PAD_TOKEN_ID, dtype=INDEX_TYPE)
            step_positions_np = np.full((SINGLE_BATCH,), DUMMY_POSITION, dtype=INDEX_TYPE)
            prev_tokens_np = np.zeros((SINGLE_BATCH, 2), dtype=INDEX_TYPE)
            if len(prompt_ids) >= 2:
                prev_tokens_np[0, 0] = prompt_ids[-2]
                prev_tokens_np[0, 1] = prompt_ids[-1]
            elif len(prompt_ids) == 1:
                prev_tokens_np[0, 1] = prompt_ids[-1]
            pos = len(prompt_ids)
            pending_injection = deque()
            open_python = None
            mode = SEG_TEXT
            decoder = codecs.getincrementaldecoder(UTF8_ENCODING)(UTF8_ERRORS)

            segments = []
            tool_calls_count = 0
            gen_tokens = 0
            finished = False

            def append_segment(kind, piece):
                """Append a decoded text chunk to the structured segment list and stream it to the client."""
                if not piece:
                    return
                if segments and segments[-1]["kind"] == kind:
                    segments[-1]["content"] += piece
                else:
                    segments.append({"kind": kind, "content": piece})
                emit_fn("segment", {"kind": kind, "delta": piece})

            def flush_decoder():
                """Flush any trailing UTF-8 bytes from the incremental decoder into the active segment."""
                nonlocal decoder
                tail = decoder.decode(b"", final=True)
                if tail:
                    append_segment(mode, tail)
                decoder = codecs.getincrementaldecoder(UTF8_ENCODING)(UTF8_ERRORS)

            try:
                for step in range(gen_limit):
                    if pos >= self.max_len:
                        break
                    sampled = int(np.asarray(next_tokens)[0])
                    step_prev_np = prev_tokens_np.copy()

                    if pending_injection:
                        tok = pending_injection.popleft()
                        step_tokens_np[0] = tok
                        step_positions_np[0] = pos
                        prev_tokens_np[0, 0] = prev_tokens_np[0, 1]
                        prev_tokens_np[0, 1] = tok
                        pos += 1
                        gen_tokens += 1
                    else:
                        tok = sampled
                        step_tokens_np[0] = tok
                        step_positions_np[0] = pos
                        prev_tokens_np[0, 0] = prev_tokens_np[0, 1]
                        prev_tokens_np[0, 1] = tok
                        pos += 1
                        gen_tokens += 1

                        if tok in self.stop_ids:
                            flush_decoder()
                            finished = True
                            break

                        if tok == self.think_start_id:
                            flush_decoder()
                            mode = SEG_THINK
                        elif tok == self.think_end_id:
                            flush_decoder()
                            mode = SEG_TEXT
                        elif python_tool and tok == self.python_start_id:
                            flush_decoder()
                            mode = SEG_PYTHON
                            open_python = []
                            segments.append({"kind": SEG_PYTHON, "content": ""})
                            emit_fn("tool_start", {})
                        elif python_tool and tok == self.python_end_id:
                            flush_decoder()
                            if open_python is not None and tool_calls_count < max_tool_calls:
                                code_str = self.tokenizer.decode(open_python)
                                ok, output_str = run_python_tool(code_str, TOOL_TIMEOUT_S)
                                tool_calls_count += 1
                                segments.append({"kind": SEG_OUTPUT, "content": output_str, "ok": bool(ok)})
                                emit_fn("tool_result", {"code": code_str, "ok": bool(ok), "output": output_str})
                                injected = (
                                    [self.output_start_id]
                                    + self.tokenizer.encode(output_str)
                                    + [self.output_end_id]
                                )
                                pending_injection.extend(injected)
                            open_python = None
                            mode = SEG_TEXT
                        elif tok == self.output_end_id:
                            flush_decoder()
                            open_python = None
                            mode = SEG_TEXT
                        else:
                            if open_python is not None:
                                open_python.append(tok)
                            piece = decoder.decode(self.tokenizer.tokens[tok], final=False)
                            append_segment(mode, piece)

                    if pos >= self.max_len or step + 1 == gen_limit:
                        break

                    rng_key, step_key = jax.random.split(rng_key)
                    prev_arg = jnp.asarray(step_prev_np) if self.engine.engram_slots > 0 else None
                    k_cache, v_cache, next_tokens = self.engine.decode_sample_fn(
                        self.engine.top_params,
                        self.engine.block_params,
                        k_cache,
                        v_cache,
                        jnp.asarray(step_tokens_np),
                        jnp.asarray(step_positions_np),
                        self.engine.cos_all,
                        self.engine.sin_all,
                        step_key,
                        temperature_arr,
                        int(top_k),
                        prev_arg,
                    )
                flush_decoder()
            finally:
                del k_cache, v_cache

            elapsed = time.perf_counter() - started
            tps = gen_tokens / elapsed if elapsed > 0 else 0.0
            emit_fn(
                "done",
                {
                    "model": model_name,
                    "segments": segments,
                    "prompt_tokens": len(prompt_ids),
                    "gen_tokens": gen_tokens,
                    "tool_calls": tool_calls_count,
                    "elapsed_s": round(elapsed, TIME_DIGITS),
                    "tok_per_sec": round(tps, RATE_DIGITS),
                    "finished": finished,
                },
            )


def make_handler(server_state):
    """Build an HTTP request handler bound to server_state."""

    class ChatRequestHandler(BaseHTTPRequestHandler):
        """Serve the single-page chat UI, model registry API, and streaming SSE chat endpoint."""

        def log_message(self, format_str, *args):
            """Emit concise request logs to stderr."""
            print(f"[chat] {self.address_string()} {format_str % args}", file=sys.stderr)

        def _send_json(self, status, payload):
            """Write a JSON response with proper headers and status code."""
            body = json.dumps(payload, ensure_ascii=False).encode(UTF8_ENCODING)
            self.send_response(status)
            self.send_header("Content-Type", CONTENT_TYPE_JSON)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self):
            """Read and parse a bounded JSON request body."""
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                raise ValueError("missing Content-Length header")
            length = int(raw_len)
            if length <= 0 or length > MAX_BODY_BYTES:
                raise ValueError(f"request body length must be in 1..{MAX_BODY_BYTES}")
            raw = self.rfile.read(length)
            parsed = json.loads(raw.decode(UTF8_ENCODING))
            if not isinstance(parsed, dict):
                raise ValueError("JSON body must be an object")
            return parsed

        def do_GET(self):
            """Serve the HTML chat interface or JSON server metadata."""
            if self.path == ROUTE_ROOT:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", CONTENT_TYPE_HTML)
                self.send_header("Content-Length", str(len(server_state.ui_bytes)))
                self.end_headers()
                self.wfile.write(server_state.ui_bytes)
            elif self.path == ROUTE_INFO:
                self._send_json(HTTPStatus.OK, server_state.info_payload())
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown route {self.path}"})

        def do_POST(self):
            """Handle model hot-swapping or streaming chat generation."""
            if self.path == ROUTE_MODEL:
                try:
                    body = self._read_json_body()
                    model_name = str(body.get("model", ""))
                    result = server_state.switch_model(model_name)
                except ValueError as err:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(err)})
                    return
                self._send_json(HTTPStatus.OK, result)
                return

            if self.path == ROUTE_CHAT:
                try:
                    body = self._read_json_body()
                    messages = body.get("messages")
                    system_prompt = body.get("system_prompt", "")
                    temperature = float(body.get("temperature", DEFAULT_TEMPERATURE))
                    top_k = int(body.get("top_k", DEFAULT_TOP_K))
                    max_tokens = int(body.get("max_tokens", DEFAULT_MAX_TOKENS))
                    python_tool = bool(body.get("python_tool", True))
                    max_tool_calls = int(body.get("max_tool_calls", DEFAULT_MAX_TOOL_CALLS))
                    seed = int(body.get("seed", int(time.time_ns() & 0x7FFFFFFF)))
                except (ValueError, TypeError) as err:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(err)})
                    return

                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", CONTENT_TYPE_SSE)
                self.send_header("Cache-Control", SSE_CACHE_CONTROL)
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self.end_headers()

                def emit(event_name, payload):
                    """Write and flush one SSE event to the connected client."""
                    self.wfile.write(format_sse(event_name, payload))
                    self.wfile.flush()

                try:
                    server_state.stream_chat(
                        messages=messages,
                        system_prompt=system_prompt,
                        temperature=temperature,
                        top_k=top_k,
                        max_tokens=max_tokens,
                        python_tool=python_tool,
                        max_tool_calls=max_tool_calls,
                        seed=seed,
                        emit_fn=emit,
                    )
                except CLIENT_DISCONNECT_ERRORS:
                    return
                except Exception as err:
                    try:
                        emit("error", {"message": str(err)})
                    except CLIENT_DISCONNECT_ERRORS:
                        pass
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown route {self.path}"})

    return ChatRequestHandler


def validate_inputs(args):
    """Validate all CLI arguments, checkpoint files, tokenizer tokens, and UI template before startup."""
    if not MIN_PORT <= args.port <= MAX_PORT:
        fail(f"--port must be in {MIN_PORT}..{MAX_PORT}")
    if args.max_len < MIN_MAX_LEN:
        fail(f"--max-len must be at least {MIN_MAX_LEN}")
    if args.attention == FLASH_BACKEND:
        if args.precision != FLASH_PRECISION:
            fail(f"--attention {FLASH_BACKEND} requires --precision {FLASH_PRECISION}")
        if args.max_len % FLASH_CONTEXT_MULTIPLE != 0:
            fail(f"--attention {FLASH_BACKEND} requires an even --max-len")
        if jax.devices()[0].platform != GPU_PLATFORM:
            fail(f"--attention {FLASH_BACKEND} requires a GPU")

    ui_path = Path(__file__).resolve().parent / UI_FILENAME
    if not ui_path.is_file() or not ui_path.stat().st_size:
        fail(f"missing UI template {ui_path}")

    for path in (args.tokenizer, args.model / WEIGHTS_FILE, args.model / CONFIG_FILE):
        if not path.is_file() or not path.stat().st_size:
            fail(f"{path} is missing or empty")

    models_roots = []
    if args.models_root != [NONE_SENTINEL]:
        for raw_root in args.models_root:
            if raw_root == NONE_SENTINEL:
                fail(f"{NONE_SENTINEL!r} cannot be combined with other --models-root paths")
            root = Path(raw_root)
            if not root.is_dir():
                fail(f"--models-root {root} is not a directory")
            models_roots.append(root)

    try:
        tokenizer = Tokenizer(args.tokenizer)
    except LOAD_ERRORS as err:
        fail(f"{args.tokenizer} is not readable: {err}")

    required_tokens = (
        BOS_TOKEN,
        SYSTEM_START_TOKEN,
        SYSTEM_END_TOKEN,
        USER_START_TOKEN,
        USER_END_TOKEN,
        ASSISTANT_START_TOKEN,
        ASSISTANT_END_TOKEN,
        THINK_START_TOKEN,
        THINK_END_TOKEN,
    )
    missing_toks = [name for name in required_tokens if name not in tokenizer.special_tokens]
    if missing_toks:
        fail(f"{args.tokenizer} is missing special tokens: {', '.join(missing_toks)}")
    try:
        chat_stop_token_ids(tokenizer)
        python_tool_token_ids(tokenizer)
    except ValueError as err:
        fail(str(err))

    try:
        base_config = load_model_config(args.model)
    except ValueError as err:
        fail(str(err))
    if int(base_config["vocab_size"]) != len(tokenizer.tokens):
        fail(f"tokenizer vocab {len(tokenizer.tokens)} does not match model config {base_config['vocab_size']}")

    models_map = discover_compatible_models(args.model, models_roots, base_config)
    ui_html = ui_path.read_text(encoding=UTF8_ENCODING)
    return ui_html, base_config, tokenizer, models_map


def parse_args():
    """Parse required CLI arguments with no defaults."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help=f"initial model directory with {WEIGHTS_FILE} and {CONFIG_FILE}")
    parser.add_argument("--models-root", nargs="+", required=True, help=f"directories scanned for switchable checkpoints or {NONE_SENTINEL!r}")
    parser.add_argument("--tokenizer", type=Path, required=True, help="path to tokenizer.json")
    parser.add_argument("--host", type=str, required=True, help="host interface to bind (e.g. 127.0.0.1)")
    parser.add_argument("--port", type=int, required=True, help="TCP port to serve the web chat UI on")
    parser.add_argument("--max-len", type=int, required=True, help="KV cache sequence length ceiling")
    parser.add_argument("--precision", choices=PRECISIONS, required=True, help="compute dtype")
    parser.add_argument("--attention", choices=ATTENTION_BACKENDS, required=True, help="attention backend")
    return parser.parse_args()


def main():
    """Validate inputs, warm up the model, and start the local streaming chat HTTP server."""
    args = parse_args()
    ui_html, base_config, tokenizer, models_map = validate_inputs(args)

    print(f"loading {args.model} ({len(models_map)} compatible checkpoints found)...", file=sys.stderr, flush=True)
    state = ChatSessionServer(args, ui_html, base_config, tokenizer, models_map)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"chat UI ready at http://{args.host}:{args.port} (model: {state.current_model_name})", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down chat server", file=sys.stderr)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
