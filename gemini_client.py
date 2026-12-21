"""
Self-contained Gemini API client, live tools, streaming, and CLI input helpers.

Loads configuration from `.env`:
  GEMINI_API_KEY
  GEMINI_MAIN_MODEL  (default: "gemini-3.5-flash-lite")
  GEMINI_SMALL_MODEL (default: "gemini-3.1-flash-lite")
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime
from typing import Any, Callable

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

# Silence noisy SDK notice about AFC when using GenerateContent directly
logging.getLogger("google_genai.models").setLevel(logging.ERROR)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWLEDGE_FILE = os.path.join(BASE_DIR, "knowledge.json")
MEMORY_FILE = os.path.join(BASE_DIR, "memory.json")

load_dotenv(os.path.join(BASE_DIR, ".env"))

MAIN_MODEL = os.getenv("GEMINI_MAIN_MODEL", "gemini-3.5-flash-lite")
SMALL_MODEL = os.getenv("GEMINI_SMALL_MODEL", "gemini-3.1-flash-lite")
FALLBACK_MODELS = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-flash-lite-latest")

_CLIENT: genai.Client | None = None


def get_client() -> genai.Client:
    """Return a cached Gemini client configured via GEMINI_API_KEY."""
    global _CLIENT
    if _CLIENT is None:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is missing. Copy .env.example to .env and set your key."
            )
        _CLIENT = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=30000),
        )
    return _CLIENT


# --- REAL-TIME TOOLS ---
def calculate(expression: str) -> str:
    """Evaluate a basic math expression (e.g., '25 * 4 + 10')."""
    allowed = set("0123456789+-*/(). %")
    if not all(c in allowed for c in expression):
        return "Error: Only basic math characters are allowed."
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as exc:
        return f"Error: {exc}"


def get_current_time() -> str:
    """Return the current local date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def search_knowledge(query: str) -> str:
    """Search the local knowledge.json base for matching entries."""
    if not os.path.exists(KNOWLEDGE_FILE):
        return "Knowledge base not found."
    with open(KNOWLEDGE_FILE, "r", encoding="utf-8") as f:
        docs = json.load(f)

    terms = query.lower().split()
    matches = []
    for doc in docs:
        text = f"{doc['topic']} {doc['content']}".lower()
        if any(term in text for term in terms):
            matches.append(f"[{doc['topic']}]: {doc['content']}")
    return "\n".join(matches) if matches else "No matching entries found in knowledge base."


def _load_memory() -> dict[str, str]:
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_memory(key: str, value: str) -> str:
    """Save a fact or preference to memory.json."""
    mem = _load_memory()
    mem[key] = value
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(mem, f, indent=2)
    return f"Saved to memory: '{key}' = '{value}'"


def recall_memory(query: str = "") -> str:
    """Recall saved facts from memory.json."""
    mem = _load_memory()
    if not mem:
        return "Memory is empty."
    if not query:
        return json.dumps(mem, indent=2)
    terms = query.lower().split()
    filtered = {
        k: v for k, v in mem.items() if any(term in f"{k} {v}".lower() for term in terms)
    }
    return json.dumps(filtered, indent=2) if filtered else "No matching memory found."


def fetch_webpage(url: str) -> str:
    """Fetch and extract readable plain text from a public HTTP/HTTPS URL."""
    if not url.startswith(("http://", "https://")):
        return "Error: URL must start with http:// or https://"
    try:
        with httpx.Client(timeout=10.0, follow_redirects=True) as http:
            resp = http.get(url, headers={"User-Agent": "GeminiWorkflows/1.0"})
            resp.raise_for_status()
            text = re.sub(r"<script[\s\S]*?</script>", " ", resp.text, flags=re.I)
            text = re.sub(r"<style[\s\S]*?</style>", " ", text, flags=re.I)
            text = re.sub(r"<[^>]+>", " ", text)
            text = re.sub(r"\s+", " ", text).strip()
            return text[:3000] if text else "Page loaded, but no readable text found."
    except Exception as exc:
        return f"Fetch error: {exc}"


def read_local_file(filename: str) -> str:
    """Safely read a file inside this project folder (up to 4000 chars)."""
    safe_root = os.path.abspath(BASE_DIR)
    target = os.path.abspath(os.path.join(safe_root, filename))
    if not target.startswith(safe_root + os.sep):
        return "Error: Access outside project folder is not allowed."
    if not os.path.isfile(target):
        return f"File not found: {filename}"
    try:
        with open(target, "r", encoding="utf-8") as f:
            return f.read(4000)
    except Exception as exc:
        return f"Read error: {exc}"


TOOLS: dict[str, Callable[..., Any]] = {
    "calculate": calculate,
    "get_current_time": get_current_time,
    "search_knowledge": search_knowledge,
    "save_memory": save_memory,
    "recall_memory": recall_memory,
    "fetch_webpage": fetch_webpage,
    "read_local_file": read_local_file,
}


# --- GEMINI HELPERS ---
def _candidate_models(preferred: str) -> list[str]:
    seen: list[str] = []
    for m in (preferred, *FALLBACK_MODELS):
        if m and m not in seen:
            seen.append(m)
    return seen


def _call_with_fallback(preferred_model: str, fn: Callable[[str], Any]) -> Any:
    """Call `fn(model)` with retry on 5xx and automatic model fallback on 429/503/504."""
    candidates = _candidate_models(preferred_model)
    last_exc: Exception | None = None

    for idx, active_model in enumerate(candidates):
        has_next = idx < len(candidates) - 1
        delay = 1.0
        for attempt in range(2):
            try:
                return fn(active_model)
            except genai_errors.ServerError as exc:
                last_exc = exc
                if attempt == 0:
                    time.sleep(delay)
                    delay *= 2
                    continue
                if has_next:
                    next_model = candidates[idx + 1]
                    print(f"  [Model Fallback] '{active_model}' unavailable ({exc.code}); switching to '{next_model}'.")
                    break
                raise
            except genai_errors.APIError as exc:
                last_exc = exc
                code = getattr(exc, "code", None)
                if code == 429 and has_next:
                    next_model = candidates[idx + 1]
                    print(f"  [Model Fallback] '{active_model}' quota/rate limit (429); switching to '{next_model}'.")
                    break
                if code in {429, 503, 504} and attempt == 0:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("No Gemini models available.")


def generate_text(
    prompt: str,
    *,
    model: str = MAIN_MODEL,
    system: str | None = None,
    temperature: float | None = None,
) -> str:
    """Generate a single text completion from Gemini."""
    client = get_client()
    cfg = types.GenerateContentConfig(system_instruction=system, temperature=temperature)
    resp = _call_with_fallback(
        model,
        lambda m: client.models.generate_content(model=m, contents=prompt, config=cfg),
    )
    return (resp.text or "").strip()


def stream_text(
    prompt: str,
    *,
    model: str = MAIN_MODEL,
    system: str | None = None,
    temperature: float | None = None,
) -> str:
    """Stream Gemini response tokens live to stdout and return the full text."""
    client = get_client()
    cfg = types.GenerateContentConfig(system_instruction=system, temperature=temperature)

    def _run(active_model: str) -> str:
        chunks: list[str] = []
        for chunk in client.models.generate_content_stream(
            model=active_model, contents=prompt, config=cfg
        ):
            piece = chunk.text or ""
            if piece:
                print(piece, end="", flush=True)
                chunks.append(piece)
        print(flush=True)
        return "".join(chunks).strip()

    return _call_with_fallback(model, _run)


def _extract_json(text: str) -> str:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    starts = [i for i in (cleaned.find("{"), cleaned.find("[")) if i != -1]
    if not starts:
        return cleaned
    start = min(starts)
    end_char = "}" if cleaned[start] == "{" else "]"
    end = cleaned.rfind(end_char)
    return cleaned[start : end + 1] if end > start else cleaned


def chat_json(
    prompt: str,
    *,
    model: str = SMALL_MODEL,
    system: str | None = None,
    schema: dict[str, Any] | None = None,
    temperature: float = 0.0,
) -> dict[str, Any] | list[Any]:
    """Request structured JSON from Gemini using native JSON mode + schema."""
    client = get_client()
    cfg_kwargs: dict[str, Any] = {
        "system_instruction": system or "Respond ONLY with valid JSON.",
        "temperature": temperature,
        "response_mime_type": "application/json",
    }
    if schema is not None:
        cfg_kwargs["response_json_schema"] = schema

    cfg = types.GenerateContentConfig(**cfg_kwargs)
    resp = _call_with_fallback(
        model,
        lambda m: client.models.generate_content(model=m, contents=prompt, config=cfg),
    )
    return json.loads(_extract_json(resp.text or ""))


def run_tool_loop(
    prompt: str,
    tool_registry: dict[str, Callable[..., Any]],
    *,
    model: str = MAIN_MODEL,
    system: str | None = None,
    max_steps: int = 6,
    verbose: bool = True,
) -> str:
    """Run a Gemini function-calling loop with duplicate-call protection."""
    client = get_client()
    tools_list: list[Any] | None = list(tool_registry.values()) if tool_registry else None
    cfg = types.GenerateContentConfig(
        system_instruction=system,
        tools=tools_list,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    contents: list[Any] = [prompt]
    seen_calls: set[tuple[str, str]] = set()

    for _ in range(max_steps):
        resp = _call_with_fallback(
            model,
            lambda m: client.models.generate_content(model=m, contents=contents, config=cfg),
        )
        candidate = resp.candidates[0] if resp.candidates else None
        if not candidate or not candidate.content:
            return (resp.text or "").strip()

        contents.append(candidate.content)
        fn_calls = resp.function_calls or []
        if not fn_calls:
            return (resp.text or "").strip()

        response_parts: list[types.Part] = []
        for fc in fn_calls:
            name = fc.name or ""
            args = dict(fc.args or {})
            sig = (name, json.dumps(args, sort_keys=True))
            if sig in seen_calls:
                result = (
                    f"Duplicate call to '{name}' skipped. Use the result you already received "
                    "and write your final answer now."
                )
                if verbose:
                    print(f"  [Tool Guard] Skipped duplicate {name}({args})")
            else:
                seen_calls.add(sig)
                fn = tool_registry.get(name)
                if not fn:
                    result = f"Unknown tool: {name}"
                else:
                    try:
                        result = str(fn(**args))
                    except Exception as exc:
                        result = f"Tool error in {name}: {exc}"
                if verbose:
                    preview = result if len(result) <= 120 else result[:117] + "..."
                    print(f"  [Tool Call] {name}({args}) -> {preview}")

            response_parts.append(
                types.Part.from_function_response(name=name, response={"result": result})
            )
        contents.append(types.Content(role="user", parts=response_parts))

    return "Stopped: reached maximum tool steps."


# --- CLI INPUT HELPERS ---
def prompt_user(label: str) -> str | None:
    """Read a required non-empty line from stdin; return None on exit."""
    while True:
        try:
            text = input(label).strip()
        except (EOFError, KeyboardInterrupt):
            return None
        if text.lower() in {"exit", "quit"}:
            return None
        if text:
            return text
        print("Please enter a value (or type 'exit' to quit).")


def prompt_choice_or_custom(
    examples: list[tuple[str, Any]],
    prompt_label: str = "Choose an example number or type your own prompt: ",
) -> tuple[bool, Any] | None:
    """Show numbered examples and let the user pick one OR enter custom text."""
    print("Examples (pick a number, or type your own):")
    for idx, (label, _) in enumerate(examples, start=1):
        print(f"  {idx}. {label}")

    choice = prompt_user(prompt_label)
    if choice is None:
        return None
    if choice.isdigit() and 1 <= int(choice) <= len(examples):
        _, payload = examples[int(choice) - 1]
        return True, payload
    return False, choice
