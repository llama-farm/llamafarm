"""Tests for thinking/reasoning response parsing, including OpenAI Harmony format."""

from utils.thinking import parse_thinking_response


class TestParseThinkingResponseQwenTags:
    """Ensure existing <think>...</think> behavior remains intact."""

    def test_complete_think_block(self):
        parsed = parse_thinking_response(
            "<think>Let me think...</think>The answer is 42."
        )
        assert parsed.thinking == "Let me think..."
        assert parsed.content == "The answer is 42."
        assert parsed.thinking_complete is True

    def test_incomplete_think_block(self):
        parsed = parse_thinking_response("<think>Still thinking...")
        assert parsed.thinking == "Still thinking..."
        assert parsed.content == ""
        assert parsed.thinking_complete is False

    def test_plain_response(self):
        parsed = parse_thinking_response("No thinking here, just answer.")
        assert parsed.thinking is None
        assert parsed.content == "No thinking here, just answer."
        assert parsed.thinking_complete is True


class TestParseThinkingResponseHarmony:
    """Regression tests for https://github.com/llama-farm/llamafarm/issues/753."""

    def test_decoded_assistantfinal_marker_separates_thinking_and_content(self):
        raw = (
            "We need to produce a performance statement... "
            "Let's produce final output."
            "assistantfinal"
            "Applied knowledge, initiative, and adaptability to mission tasks."
        )
        parsed = parse_thinking_response(raw)
        assert parsed.content == (
            "Applied knowledge, initiative, and adaptability to mission tasks."
        )
        assert parsed.thinking == (
            "We need to produce a performance statement... Let's produce final output."
        )
        assert parsed.thinking_complete is True

    def test_decoded_analysis_prefix_with_assistantfinal(self):
        raw = (
            "analysisThe user greeted me. I should reply politely."
            "assistantfinalHello! How can I help you today?"
        )
        parsed = parse_thinking_response(raw)
        assert parsed.content == "Hello! How can I help you today?"
        assert parsed.thinking == "The user greeted me. I should reply politely."
        assert parsed.thinking_complete is True

    def test_decoded_assistantfinal_with_empty_thinking(self):
        raw = "analysisassistantfinalJust the final answer."
        parsed = parse_thinking_response(raw)
        assert parsed.content == "Just the final answer."
        assert parsed.thinking is None
        assert parsed.thinking_complete is True

    def test_raw_harmony_special_tokens(self):
        raw = (
            "<|start|>assistant<|channel|>analysis<|message|>"
            "Step 1: compute 2 + 2 = 4."
            "<|end|>"
            "<|start|>assistant<|channel|>final<|message|>"
            "4"
            "<|return|>"
        )
        parsed = parse_thinking_response(raw)
        assert parsed.content == "4"
        assert parsed.thinking == "Step 1: compute 2 + 2 = 4."
        assert parsed.thinking_complete is True

    def test_raw_harmony_incomplete_analysis_only(self):
        raw = (
            "<|start|>assistant<|channel|>analysis<|message|>"
            "Still reasoning through the problem..."
        )
        parsed = parse_thinking_response(raw)
        assert parsed.content == ""
        assert parsed.thinking == "Still reasoning through the problem..."
        assert parsed.thinking_complete is False

    def test_raw_harmony_constrained_header(self):
        raw = (
            "<|start|>assistant<|channel|>analysis<|message|>Planning JSON."
            "<|end|>"
            "<|start|>assistant<|channel|>final<|constrain|>json<|message|>"
            '{"ok": true}'
            "<|return|>"
        )
        parsed = parse_thinking_response(raw)
        assert parsed.content == '{"ok": true}'
        assert parsed.thinking == "Planning JSON."
        assert parsed.thinking_complete is True

    def test_raw_harmony_commentary_only_preserves_content(self):
        raw = "<|start|>assistant<|channel|>commentary<|message|>Checking tool output."
        parsed = parse_thinking_response(raw)
        assert parsed.content == "Checking tool output."
        assert parsed.thinking is None
        assert parsed.thinking_complete is True

    def test_raw_harmony_recipient_header_and_call_terminator(self):
        raw = (
            "<|start|>assistant<|channel|>analysis<|message|>Need weather."
            "<|end|>"
            "<|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>"
            '{"city": "NYC"}'
            "<|call|>"
        )
        parsed = parse_thinking_response(raw)
        assert parsed.content == '{"city": "NYC"}'
        assert parsed.thinking == "Need weather."
        assert parsed.thinking_complete is True

    def test_decoded_analysis_only_without_final(self):
        raw = "analysisThe user asks for a summary, still reasoning..."
        parsed = parse_thinking_response(raw)
        assert parsed.content == ""
        assert parsed.thinking == "The user asks for a summary, still reasoning..."
        assert parsed.thinking_complete is False
