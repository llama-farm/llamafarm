"""
Thinking/reasoning model utilities.

Provides support for models like Qwen3 that use <think>...</think> tags
for chain-of-thought reasoning.
"""

import json
import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ParsedThinkingResponse:
    """Parsed response from a thinking model."""

    thinking: str | None  # Content inside <think>...</think> tags
    content: (
        str  # Final answer (content after </think> or full response if no thinking)
    )
    thinking_complete: bool  # Whether thinking was properly closed with </think>


_HARMONY_CHANNEL_RE = re.compile(
    r"(?:<\|start\|>assistant)?<\|channel\|>(\w+)([^\n<]*?(?:<\|[^|>]+\|>[^<]*)*?)<\|message\|>(.*?)(?=<\|end\|>|<\|return\|>|<\|call\|>|<\|start\|>|\Z)",
    re.DOTALL,
)
_HARMONY_RECIPIENT_RE = re.compile(r"\bto=(?:functions\.)?([A-Za-z0-9_.-]+)")
_DECODED_ANALYSIS_ONLY_RE = re.compile(
    r"^(?:assistantanalysis\s*|analysis(?=[A-Z\s]))(.*)",
    re.DOTALL,
)


def _format_harmony_tool_call(header_meta: str, body: str) -> str:
    """Preserve Harmony recipient tool calls as <tool_call> XML for edge detection."""
    recipient_match = _HARMONY_RECIPIENT_RE.search(header_meta)
    if not recipient_match:
        return body

    fn_name = recipient_match.group(1)
    try:
        arguments: object = json.loads(body)
    except json.JSONDecodeError:
        arguments = body

    payload = json.dumps({"name": fn_name, "arguments": arguments})
    return f"<tool_call>{payload}</tool_call>"


def _parse_harmony_response(response: str) -> ParsedThinkingResponse | None:
    """Parse OpenAI Harmony channel-formatted responses (raw tokens or decoded markers)."""
    if "<|channel|>" in response:
        analysis_parts: list[str] = []
        final_parts: list[str] = []
        other_parts: list[str] = []
        matched_any = False

        for channel, header_meta, body in _HARMONY_CHANNEL_RE.findall(response):
            matched_any = True
            cleaned = body.strip()
            if channel == "analysis":
                if cleaned:
                    analysis_parts.append(cleaned)
            elif channel == "final":
                if cleaned:
                    final_parts.append(cleaned)
            elif cleaned:
                other_parts.append(_format_harmony_tool_call(header_meta, cleaned))

        if matched_any:
            thinking = "\n\n".join(analysis_parts).strip() or None
            if final_parts:
                return ParsedThinkingResponse(
                    thinking=thinking,
                    content="\n\n".join(final_parts).strip(),
                    thinking_complete=True,
                )
            if other_parts:
                return ParsedThinkingResponse(
                    thinking=thinking,
                    content="\n\n".join(other_parts).strip(),
                    thinking_complete=True,
                )
            return ParsedThinkingResponse(
                thinking=thinking,
                content="",
                thinking_complete=False,
            )

    if "<think>" not in response.lower() and "assistantfinal" in response:
        before_final, after_final = response.rsplit("assistantfinal", 1)
        thinking_raw = re.sub(
            r"^(?:assistant(?:analysis|commentary)|analysis)\s*",
            "",
            before_final.strip(),
        )
        thinking_raw = re.sub(
            r"(?:assistant(?:analysis|commentary))\s*",
            "\n\n",
            thinking_raw,
        ).strip()
        return ParsedThinkingResponse(
            thinking=thinking_raw or None,
            content=after_final.strip(),
            thinking_complete=True,
        )

    if "<think>" not in response.lower():
        analysis_only_match = _DECODED_ANALYSIS_ONLY_RE.match(response)
        if analysis_only_match:
            thinking_only = analysis_only_match.group(1).strip() or None
            return ParsedThinkingResponse(
                thinking=thinking_only,
                content="",
                thinking_complete=False,
            )

    return None


def parse_thinking_response(response: str) -> ParsedThinkingResponse:
    """Parse a response that may contain <think>...</think> tags.

    Extracts thinking content and final answer from model responses.
    Handles cases where thinking is incomplete (no closing tag).

    Args:
        response: Raw model response text

    Returns:
        ParsedThinkingResponse with thinking and content separated

    Examples:
        >>> parse_thinking_response("<think>Let me think...</think>The answer is 42.")
        ParsedThinkingResponse(thinking="Let me think...", content="The answer is 42.", thinking_complete=True)

        >>> parse_thinking_response("<think>Still thinking...")
        ParsedThinkingResponse(thinking="Still thinking...", content="", thinking_complete=False)

        >>> parse_thinking_response("No thinking here, just answer.")
        ParsedThinkingResponse(thinking=None, content="No thinking here, just answer.", thinking_complete=True)
    """
    # Check for OpenAI Harmony channel format (e.g., gpt-oss models)
    harmony_parsed = _parse_harmony_response(response)
    if harmony_parsed is not None:
        return harmony_parsed

    # Pattern to match <think>...</think> with content after
    think_pattern = re.compile(
        r"<think>\s*(.*?)\s*</think>\s*(.*)",
        re.DOTALL | re.IGNORECASE,
    )

    match = think_pattern.match(response)
    if match:
        thinking = match.group(1).strip()
        content = match.group(2).strip()
        # Recursively clean any remaining </think> tags from content
        # (model sometimes outputs multiple closing tags in /no_think mode)
        content = re.sub(r"^\s*</think>\s*", "", content, flags=re.IGNORECASE)
        return ParsedThinkingResponse(
            thinking=thinking if thinking else None,
            content=content.strip(),
            thinking_complete=True,
        )

    # Check for stray </think> anywhere (happens with /no_think mode)
    # The model outputs empty think block or just closing tag(s)
    # Remove ALL </think> tags from the response
    cleaned = re.sub(r"</think>\s*", "", response, flags=re.IGNORECASE)
    if cleaned != response:
        # We removed some </think> tags
        return ParsedThinkingResponse(
            thinking=None,
            content=cleaned.strip(),
            thinking_complete=True,
        )

    # Check for incomplete thinking (opening tag but no closing)
    incomplete_pattern = re.compile(r"<think>\s*(.*)", re.DOTALL | re.IGNORECASE)
    incomplete_match = incomplete_pattern.match(response)
    if incomplete_match:
        thinking = incomplete_match.group(1).strip()
        return ParsedThinkingResponse(
            thinking=thinking if thinking else None,
            content="",
            thinking_complete=False,
        )

    # No thinking tags at all
    return ParsedThinkingResponse(
        thinking=None,
        content=response.strip(),
        thinking_complete=True,
    )


def inject_thinking_control(
    messages: list[dict],
    enable_thinking: bool,
) -> list[dict]:
    """Inject thinking control into messages using Qwen's soft switch.

    Qwen3 models support /think and /no_think soft switches in prompts
    to control whether the model uses thinking mode.

    Handles both text-only messages (content is string) and multimodal
    messages (content is list of content parts).

    Args:
        messages: List of chat messages
        enable_thinking: True to force thinking, False to disable

    Returns:
        Modified messages list with thinking control injected
    """

    # Make a copy to avoid modifying the original
    messages = [dict(m) for m in messages]
    control_token = "/think" if enable_thinking else "/no_think"

    # Find the last user message and append the control
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            content = messages[i].get("content", "")

            # Check for simple string content FIRST (most common case)
            # This avoids triggering iteration/validation on complex types
            if isinstance(content, str):
                if "/think" not in content and "/no_think" not in content:
                    messages[i]["content"] = f"{content} {control_token}"
            else:
                # Handle multimodal messages (content is a list/iterable of parts)
                # Convert to list to safely iterate without triggering pydantic validation
                try:
                    content_list = (
                        list(content) if not isinstance(content, list) else content
                    )
                except Exception:
                    # If we can't convert to list, just append control as new content
                    messages[i]["content"] = [{"type": "text", "text": control_token}]
                    break

                # Check if any text parts already contain control tokens
                has_control = False
                for part in content_list:
                    if isinstance(part, dict) and part.get("type") == "text":
                        text = part.get("text", "")
                        if "/think" in text or "/no_think" in text:
                            has_control = True
                            break

                if not has_control:
                    # Append control token as a new text part
                    content_list = list(content_list)  # Make a copy
                    content_list.append({"type": "text", "text": control_token})
                    messages[i]["content"] = content_list
            break

    return messages


class ThinkingBudgetProcessor:
    """Logits processor that enforces a thinking token budget.

    When the thinking budget is reached, this processor forces the model
    to generate </think> and proceed to the answer.

    This is used with llama-cpp's logits_processor parameter.
    Uses numpy arrays.
    """

    def __init__(
        self,
        llama,
        max_thinking_tokens: int,
        think_end_tokens: list[int] | None = None,
    ):
        """Initialize the thinking budget processor.

        Args:
            llama: The Llama instance (for tokenization)
            max_thinking_tokens: Maximum tokens to allow for thinking
            think_end_tokens: Token IDs for </think> (auto-detected if None)
        """
        self.llama = llama
        self.max_thinking_tokens = max_thinking_tokens
        self.thinking_tokens = 0  # Only counts tokens INSIDE <think>
        self.in_thinking = False
        self.thinking_ended = False
        self.forcing_end = False  # True while forcing </think> sequence

        # Try to get the token IDs for </think>
        if think_end_tokens is None:
            try:
                # Tokenize </think> to get its token IDs
                self.think_end_tokens = llama.tokenize(
                    b"</think>", add_bos=False, special=True
                )
            except Exception:
                # Fallback - will use soft switch instead
                self.think_end_tokens = None
        else:
            self.think_end_tokens = think_end_tokens

        self._force_token_idx = 0

    def __call__(self, input_ids, scores):
        """Process logits to enforce thinking budget.

        Args:
            input_ids: numpy array of token IDs generated so far
            scores: numpy array of logits for next token (modified in-place)

        Returns:
            Modified scores array (numpy)
        """
        import numpy as np

        # Convert to numpy if needed (for compatibility)
        if not isinstance(scores, np.ndarray):
            scores = np.array(scores)

        # Check current state by looking at generated text
        if not self.thinking_ended and not self.forcing_end:
            try:
                # Convert input_ids to list if numpy array
                ids = (
                    input_ids.tolist()
                    if hasattr(input_ids, "tolist")
                    else list(input_ids)
                )
                text = self.llama.detokenize(ids).decode("utf-8", errors="ignore")

                if "<think>" in text.lower() and not self.in_thinking:
                    self.in_thinking = True
                if "</think>" in text.lower():
                    self.thinking_ended = True
                    self.in_thinking = False
            except Exception:
                # Per-token hook — suppress to avoid breaking generation
                logger.debug(
                    "Think-tag detection failed in logits processor", exc_info=True
                )

        # Count tokens only while in thinking mode
        if self.in_thinking and not self.thinking_ended:
            self.thinking_tokens += 1

        # If in thinking, over budget, and have end tokens - start forcing </think>
        if (
            self.in_thinking
            and not self.thinking_ended
            and self.thinking_tokens >= self.max_thinking_tokens
            and self.think_end_tokens
            and not self.forcing_end
        ):
            self.forcing_end = True

        # If we are actively forcing the end token sequence
        if self.forcing_end and self._force_token_idx < len(self.think_end_tokens):
            target_token = self.think_end_tokens[self._force_token_idx]
            self._force_token_idx += 1

            # Set all logits to -inf except the target token
            scores[:] = -np.inf
            if target_token < len(scores):
                scores[target_token] = 0.0
        elif self.forcing_end and self._force_token_idx >= len(self.think_end_tokens):
            # Finalize state when forcing completes
            self.thinking_ended = True
            self.in_thinking = False

        return scores
