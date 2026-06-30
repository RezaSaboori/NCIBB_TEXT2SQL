"""
agents/_llm.py
--------------
Shared LLM-call helper with explicit Markdown logging.
"""
from __future__ import annotations
import json
import logging
import re
import time
from typing import Optional

import requests

import config

log = logging.getLogger(__name__)

def _chat(model: str, system: str, user: str) -> Optional[str]:
    payload = {
        "model": model,
        "stream": False,
        "options": {
            "temperature": config.LLM_TEMPERATURE,
            "num_predict": config.LLM_NUM_PREDICT,
        },
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    try:
        resp = requests.post(
            config.OLLAMA_CHAT_URL,
            json=payload,
            timeout=config.LLM_REQUEST_TIMEOUT_S,
        )
        resp.raise_for_status()
        out = resp.json()["message"]["content"]
        return out
    except Exception as exc:
        log.error(f"**Request Failed:**\n```\n{exc}\n```")
        return None

def llm_generate(system: str, user: str) -> str:
    for model in (config.LLM_PRIMARY, config.LLM_FALLBACK):
        for attempt in range(1, 4):
            log.info(f"### LLM Call to `{model}` (Attempt {attempt})")
            log.info(f"**System Prompt:**\n```\n{system}\n```")
            log.info(f"**User Prompt:**\n```\n{user}\n```")
            
            out = _chat(model, system, user)
            
            if out:
                log.info(f"**Response:**\n```\n{out}\n```")
                if out.strip():
                    return out
            else:
                log.warning("**Response:** Empty or failed response.")
                
            time.sleep(2 ** attempt)
        log.warning(f"Model {model} exhausted, falling back")
    log.error("All LLM models failed.")
    return ""

def extract_json_block(text: str) -> Optional[dict | list]:
    if not text:
        return None
    m = re.search(r"```(?:json)?\s*(.+?)\s*```", text, re.DOTALL)
    candidate = m.group(1) if m else text
    if not m:
        m2 = re.search(r"(\{.*\}|\[.*\])", candidate, re.DOTALL)
        if m2:
            candidate = m2.group(1)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as exc:
        log.warning(f"JSON parse failed: {exc}\nCandidate: {candidate[:200]}")
        return None