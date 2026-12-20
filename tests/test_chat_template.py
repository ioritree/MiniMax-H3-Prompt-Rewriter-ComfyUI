"""Thinking switched off in templates that have no enable_thinking of their own."""

import importlib
import pathlib
import sys
import types

_PKG = "minimax_h3_rewriter"
ROOT = pathlib.Path(__file__).resolve().parent.parent

if _PKG not in sys.modules:
    _package = types.ModuleType(_PKG)
    _package.__path__ = [str(ROOT / _PKG)]
    sys.modules[_PKG] = _package

chat_template = importlib.import_module(f"{_PKG}.chat_template")

EFFORT = "{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}{{ reasoning_effort }}"
ADDRESSED = (
    EFFORT + "{%- if false -%}{{ '<|start|>assistant to=' }}{%- endif -%}"
    "{%- if add_generation_prompt -%}{{ '<|start|>assistant' }}{%- endif -%}"
)
MESSAGES = [{"role": "user", "content": "hi"}]


def test_an_addressed_turn_is_opened_for_the_user():
    assert chat_template.render(ADDRESSED, MESSAGES) == "low<|start|>assistant to=user<|message|>"


def test_thinking_left_on_keeps_the_template_as_it_is():
    assert chat_template.render(ADDRESSED, MESSAGES, enable_thinking=True) == "xhigh<|start|>assistant"


def test_the_same_default_in_another_template_is_not_touched():
    assert chat_template.render(EFFORT, MESSAGES) == "xhigh"
