"""LLM wrapper used by agents.

This module tries NVIDIA hosted NIM first, then Ollama, then an explicit
unavailability message.
"""

import json
import threading

from llm1.llm_config import (
    LLM_MODEL_NAME,
    MAX_TOKENS,
    NVIDIA_API_KEY,
    NVIDIA_MODEL,
    OLLAMA_BASE_URL,
    TEMPERATURE,
)
from llm1.nvidia_llm import NvidiaChatLLM


class _UnavailableLLM:
    """Expose missing analysis without inventing scores or personality labels."""

    def invoke(self, prompt: str) -> str:
        return json.dumps({"status": "unavailable", "message": "No language model responded."})


class _LazyPrimaryLLM:
    """Lazy-loading wrapper that tries NVIDIA first, then Ollama, then an availability notice."""

    def __init__(self):
        self._nvidia_llm = None
        self._nvidia_disabled = False
        self._llm = None
        self._initialized = False
        self._init_lock = threading.Lock()

    def _get_nvidia_llm(self):
        if not NVIDIA_API_KEY or self._nvidia_disabled:
            return None

        if self._nvidia_llm is None:
            self._nvidia_llm = NvidiaChatLLM(json_mode=True)
            print(f"Using NVIDIA NIM primary model: {NVIDIA_MODEL}")
        return self._nvidia_llm

    def _get_ollama_llm(self):
        if not self._initialized:
            with self._init_lock:
                if not self._initialized:
                    try:
                        try:
                            from langchain_ollama import OllamaLLM

                            self._llm = OllamaLLM(
                                model=LLM_MODEL_NAME,
                                base_url=OLLAMA_BASE_URL,
                                temperature=TEMPERATURE,
                                num_predict=MAX_TOKENS,
                                format="json",
                                client_kwargs={"timeout": 60, "trust_env": False},
                            )
                        except (ImportError, ModuleNotFoundError):
                            from langchain_community.llms import Ollama

                            self._llm = Ollama(
                                model=LLM_MODEL_NAME,
                                base_url=OLLAMA_BASE_URL,
                                temperature=TEMPERATURE,
                                num_predict=MAX_TOKENS,
                            )
                        self._initialized = True
                    except (ImportError, ModuleNotFoundError, ValueError) as e:
                        print(f"Ollama not available ({type(e).__name__}), analysis unavailable")
                        self._llm = _UnavailableLLM()
                        self._initialized = True
                    except Exception as e:
                        print(f"Exception initializing Ollama LLM: {e}")
                        raise
        return self._llm

    def invoke(self, prompt: str) -> str:
        nvidia_llm = self._get_nvidia_llm()
        if nvidia_llm is not None:
            try:
                return nvidia_llm.invoke(prompt)
            except Exception as e:
                print(f"NVIDIA LLM request failed ({type(e).__name__}), falling back to Ollama")
                self._nvidia_disabled = True

        llm = self._get_ollama_llm()
        try:
            response = llm.invoke(prompt)
            return getattr(response, "content", response)
        except Exception as e:
            print(f"Ollama LLM request failed ({type(e).__name__}), analysis unavailable")
            return _UnavailableLLM().invoke(prompt)


llm = _LazyPrimaryLLM()
