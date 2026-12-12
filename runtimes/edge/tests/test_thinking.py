"""Tests for edge runtime thinking/reasoning response parsing (#753)."""

import sys
from pathlib import Path

EDGE_DIR = Path(__file__).resolve().parents[1]
if str(EDGE_DIR) not in sys.path:
    sys.path.insert(0, str(EDGE_DIR))

from utils.thinking import parse_thinking_response  # noqa: E402


def test_edge_parses_decoded_harmony_assistantfinal():
    raw = "analysisReasoning step.assistantfinalFinal edge answer."
    parsed = parse_thinking_response(raw)
    assert parsed.content == "Final edge answer."
    assert parsed.thinking == "Reasoning step."
    assert parsed.thinking_complete is True


def test_edge_parses_raw_harmony_tokens():
    raw = (
        "<|start|>assistant<|channel|>analysis<|message|>Thinking..."
        "<|end|><|start|>assistant<|channel|>final<|message|>42<|return|>"
    )
    parsed = parse_thinking_response(raw)
    assert parsed.content == "42"
    assert parsed.thinking == "Thinking..."
    assert parsed.thinking_complete is True


def test_edge_parses_decoded_analysis_only():
    raw = "analysisStill reasoning..."
    parsed = parse_thinking_response(raw)
    assert parsed.content == ""
    assert parsed.thinking == "Still reasoning..."
    assert parsed.thinking_complete is False


def test_edge_preserves_harmony_tool_call_recipient():
    raw = (
        "<|start|>assistant<|channel|>analysis<|message|>Need weather."
        '<|end|><|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{"city": "SF"}<|call|>'
    )
    parsed = parse_thinking_response(raw)
    assert parsed.thinking == "Need weather."
    assert parsed.thinking_complete is True
    assert (
        parsed.content
        == '<tool_call>{"name": "get_weather", "arguments": {"city": "SF"}}</tool_call>'
    )
