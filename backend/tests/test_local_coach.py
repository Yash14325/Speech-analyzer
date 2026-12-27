"""Optional local provider smoke test with synthetic text only."""

import os

import pytest
from agents.jam import ContentEvaluationAgent
from video_analysis.config import settings
from video_analysis.schemas import Audio


@pytest.mark.skipif(os.getenv("TEST_OLLAMA") != "1", reason="Requires local Ollama llama3:8b")
def test_ollama_content():
    assert settings.local_only, "Set LOCAL_ONLY=true for this test"
    transcript = (
        "Reading is my favorite way to learn. Last week I read about gardening. "
        "I tried growing basil in a pot near my window. I checked the soil every morning. "
        "Now the leaves are growing. When I talk about books with my friends I like to "
        "explain what I have tried. I enjoy the chance to put a new idea into practice. "
        "That is why I always keep a book on my desk."
    )
    content, provider = ContentEvaluationAgent().evaluate(
        {
            "topic": "Learning through reading",
            "transcript": transcript,
            "duration": 40,
            "target_duration": 60,
            "visual_summary": "Unavailable",
            "body_summary": "Unavailable",
            "audio": Audio(
                word_count=len(transcript.split()),
                speaking_duration=36,
                speech_detection="detected",
                wpm=len(transcript.split()) * 1.5,
            ),
        }
    )
    assert provider == "ollama" and content is not None
    assert content.ratings.topic_relevance is not None
    assert content.practice_exercises and content.improved_speech
    print("Validated review including", len(content.improved_speech.split()), "words in the draft")
