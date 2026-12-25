"""Unit tests for langchain-nativ tools.

All tests mock the underlying nativ SDK client so no API key or network
access is needed.
"""

from __future__ import annotations

from typing import List
from unittest.mock import MagicMock, patch

import pytest

from langchain_nativ import (
    NativAddTranslationMemoryEntryTool,
    NativGetBrandVoiceTool,
    NativGetLanguagesTool,
    NativGetStyleGuidesTool,
    NativGetTranslationMemoryStatsTool,
    NativSearchTranslationMemoryTool,
    NativToolkit,
    NativTranslateBatchTool,
    NativTranslateTool,
)

FAKE_KEY = "nativ_test_00000000000000000000000000000000"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _translation(**overrides):
    from nativ import Translation, TranslationMetadata

    defaults = dict(
        translated_text="Bonjour le monde",
        metadata=TranslationMetadata(word_count=2, cost=1),
        tm_match=None,
        rationale="Standard greeting.",
        backtranslation=None,
    )
    defaults.update(overrides)
    return Translation(**defaults)


def _tm_search_match(**overrides):
    from nativ import TMSearchMatch

    defaults = dict(
        tm_id="tm_1",
        score=95.0,
        match_type="fuzzy",
        source_text="Hello",
        target_text="Bonjour",
        information_source="manual",
    )
    defaults.update(overrides)
    return TMSearchMatch(**defaults)


def _tm_entry(**overrides):
    from nativ import TMEntry

    defaults = dict(
        id="entry_1",
        source_language_code="en",
        source_text="Hello",
        target_language_code="fr",
        target_text="Bonjour",
        information_source="manual",
        enabled=True,
        priority=50,
    )
    defaults.update(overrides)
    return TMEntry(**defaults)


def _language(**overrides):
    from nativ import Language

    defaults = dict(id=1, language="French", language_code="fr", formality="formal")
    defaults.update(overrides)
    return Language(**defaults)


def _style_guide(**overrides):
    from nativ import StyleGuide

    defaults = dict(
        id="sg_1",
        title="Tone",
        content="Use a warm, friendly tone.",
        is_enabled=True,
    )
    defaults.update(overrides)
    return StyleGuide(**defaults)


def _brand_voice(**overrides):
    from nativ import BrandVoice

    defaults = dict(prompt="Be concise and friendly.", exists=True)
    defaults.update(overrides)
    return BrandVoice(**defaults)


def _tm_stats(**overrides):
    from nativ import TMStats

    defaults = dict(total=100, enabled=90, disabled=10, by_source={})
    defaults.update(overrides)
    return TMStats(**defaults)


# ---------------------------------------------------------------------------
# NativToolkit
# ---------------------------------------------------------------------------


class TestNativToolkit:
    def test_get_tools_returns_eight(self):
        tools = NativToolkit(api_key=FAKE_KEY).get_tools()
        assert len(tools) == 8

    def test_all_tools_have_names(self):
        tools = NativToolkit(api_key=FAKE_KEY).get_tools()
        names = {t.name for t in tools}
        assert "nativ_translate" in names
        assert "nativ_translate_batch" in names
        assert "nativ_search_translation_memory" in names
        assert "nativ_add_translation_memory_entry" in names
        assert "nativ_get_languages" in names
        assert "nativ_get_style_guides" in names
        assert "nativ_get_brand_voice" in names
        assert "nativ_get_translation_memory_stats" in names

    def test_api_key_propagated(self):
        tools = NativToolkit(api_key=FAKE_KEY, base_url="https://test").get_tools()
        for tool in tools:
            assert tool.api_key == FAKE_KEY
            assert tool.base_url == "https://test"


# ---------------------------------------------------------------------------
# NativTranslateTool
# ---------------------------------------------------------------------------


class TestTranslateTool:
    def test_basic_translate(self):
        tool = NativTranslateTool(api_key=FAKE_KEY)
        mock_client = MagicMock()
        mock_client.translate.return_value = _translation()
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)

        with patch.object(tool, "_client", return_value=mock_client):
            result = tool.invoke(
                {"text": "Hello world", "target_language": "French"}
            )

        assert "Bonjour le monde" in result
        assert "Rationale: Standard greeting." in result
        mock_client.translate.assert_called_once()

    def test_translate_with_backtranslation(self):
        tool = NativTranslateTool(api_key=FAKE_KEY)
        mock_client = MagicMock()
        mock_client.translate.return_value = _translation(
            backtranslation="Hello world"
        )
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)

        with patch.object(tool, "_client", return_value=mock_client):
            result = tool.invoke(
                {
                    "text": "Hello world",
                    "target_language": "French",
                    "backtranslate": True,
                }
            )

        assert "Back-translation: Hello world" in result


# ---------------------------------------------------------------------------
# NativTranslateBatchTool
# ---------------------------------------------------------------------------


class TestTranslateBatchTool:
    def test_batch(self):
        tool = NativTranslateBatchTool(api_key=FAKE_KEY)
        mock_client = MagicMock()
        mock_client.translate_batch.return_value = [
            _translation(translated_text="Bonjour"),
            _translation(translated_text="Au revoir"),
        ]
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)

        with patch.object(tool, "_client", return_value=mock_client):
            result = tool.invoke(
                {"texts": ["Hello", "Goodbye"], "target_language": "French"}
            )

        assert "1. Bonjour" in result
        assert "2. Au revoir" in result


# ---------------------------------------------------------------------------
# NativSearchTranslationMemoryTool
# ---------------------------------------------------------------------------


class TestSearchTMTool:
    def test_with_matches(self):
        tool = NativSearchTranslationMemoryTool(api_key=FAKE_KEY)
        mock_client = MagicMock()
        mock_client.search_tm.return_value = [_tm_search_match()]
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)

        with patch.object(tool, "_client", return_value=mock_client):
            result = tool.invoke({"query": "Hello"})

        assert "1 match" in result
        assert "Hello" in result
        assert "Bonjour" in result

    def test_no_matches(self):
        tool = NativSearchTranslationMemoryTool(api_key=FAKE_KEY)
        mock_client = MagicMock()
        mock_client.search_tm.return_value = []
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)

        with patch.object(tool, "_client", return_value=mock_client):
            result = tool.invoke({"query": "xyzzy"})

        assert "No matches found" in result


# ---------------------------------------------------------------------------
# NativAddTranslationMemoryEntryTool
# ---------------------------------------------------------------------------


class TestAddTMEntryTool:
    def test_add_entry(self):
        tool = NativAddTranslationMemoryEntryTool(api_key=FAKE_KEY)
        mock_client = MagicMock()
        mock_client.add_tm_entry.return_value = _tm_entry()
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)

        with patch.object(tool, "_client", return_value=mock_client):
            result = tool.invoke(
                {
                    "source_text": "Hello",
                    "target_text": "Bonjour",
                    "source_language_code": "en",
                    "target_language_code": "fr",
                }
            )

        assert "Added TM entry" in result
        assert "Hello" in result
        assert "Bonjour" in result


# ---------------------------------------------------------------------------
# NativGetLanguagesTool
# ---------------------------------------------------------------------------


class TestGetLanguagesTool:
    def test_with_languages(self):
        tool = NativGetLanguagesTool(api_key=FAKE_KEY)
        mock_client = MagicMock()
        mock_client.get_languages.return_value = [
            _language(),
            _language(id=2, language="German", language_code="de", formality=None),
        ]
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)

        with patch.object(tool, "_client", return_value=mock_client):
            result = tool.invoke({})

        assert "French (fr)" in result
        assert "formality: formal" in result
        assert "German (de)" in result

    def test_empty(self):
        tool = NativGetLanguagesTool(api_key=FAKE_KEY)
        mock_client = MagicMock()
        mock_client.get_languages.return_value = []
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)

        with patch.object(tool, "_client", return_value=mock_client):
            result = tool.invoke({})

        assert "No languages configured" in result


# ---------------------------------------------------------------------------
# NativGetStyleGuidesTool
# ---------------------------------------------------------------------------


class TestGetStyleGuidesTool:
    def test_with_guides(self):
        tool = NativGetStyleGuidesTool(api_key=FAKE_KEY)
        mock_client = MagicMock()
        mock_client.get_style_guides.return_value = [_style_guide()]
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)

        with patch.object(tool, "_client", return_value=mock_client):
            result = tool.invoke({})

        assert "Tone" in result
        assert "warm, friendly" in result


# ---------------------------------------------------------------------------
# NativGetBrandVoiceTool
# ---------------------------------------------------------------------------


class TestGetBrandVoiceTool:
    def test_with_voice(self):
        tool = NativGetBrandVoiceTool(api_key=FAKE_KEY)
        mock_client = MagicMock()
        mock_client.get_brand_voice.return_value = _brand_voice()
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)

        with patch.object(tool, "_client", return_value=mock_client):
            result = tool.invoke({})

        assert "concise and friendly" in result

    def test_no_voice(self):
        tool = NativGetBrandVoiceTool(api_key=FAKE_KEY)
        mock_client = MagicMock()
        mock_client.get_brand_voice.return_value = _brand_voice(
            exists=False, prompt=None
        )
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)

        with patch.object(tool, "_client", return_value=mock_client):
            result = tool.invoke({})

        assert "No brand voice configured" in result


# ---------------------------------------------------------------------------
# NativGetTranslationMemoryStatsTool
# ---------------------------------------------------------------------------


class TestGetTMStatsTool:
    def test_stats(self):
        tool = NativGetTranslationMemoryStatsTool(api_key=FAKE_KEY)
        mock_client = MagicMock()
        mock_client.get_tm_stats.return_value = _tm_stats()
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)

        with patch.object(tool, "_client", return_value=mock_client):
            result = tool.invoke({})

        assert "100 total entries" in result
        assert "Enabled: 90" in result
        assert "Disabled: 10" in result


# ---------------------------------------------------------------------------
# What an agent sees
# ---------------------------------------------------------------------------


def _agent_call(tool, **args):
    """Call a tool the way an agent does."""
    return tool.invoke({"type": "tool_call", "id": "1", "name": tool.name, "args": args})


class TestInAnAgent:
    @pytest.fixture
    def tools(self):
        return {tool.name: tool for tool in NativToolkit(api_key=FAKE_KEY).get_tools()}

    def test_a_failed_call_is_explained_instead_of_ending_the_run(self, tools):
        from nativ import InsufficientCreditsError

        error = InsufficientCreditsError("Insufficient credits", status_code=402)
        with patch("nativ.Nativ.translate", side_effect=error):
            answer = _agent_call(tools["nativ_translate"], text="Hello", target_language="French")
        assert answer.status == "error"
        assert "Insufficient credits. " in answer.content
        assert "dashboard.usenativ.com" in answer.content

    async def test_async_failures_are_explained_too(self, tools):
        import httpx

        with patch("nativ.AsyncNativ.translate", side_effect=httpx.ReadTimeout("slow")):
            answer = await tools["nativ_translate"].ainvoke({
                "type": "tool_call", "id": "1", "name": "nativ_translate",
                "args": {"text": "Hello", "target_language": "French"},
            })
        assert answer.status == "error" and "did not answer in time" in answer.content

    def test_a_missing_key_is_explained(self, monkeypatch):
        monkeypatch.delenv("NATIV_API_KEY", raising=False)
        tools = {tool.name: tool for tool in NativToolkit().get_tools()}
        assert "NATIV_API_KEY" in _agent_call(tools["nativ_get_languages"]).content

    def test_errors_can_still_be_raised(self):
        from nativ import RateLimitError

        error = RateLimitError("Slow down", status_code=429)
        toolkit = NativToolkit(api_key=FAKE_KEY, raise_errors=True)
        tool = next(tool for tool in toolkit.get_tools() if tool.name == "nativ_translate")
        for each in (tool, NativTranslateTool(api_key=FAKE_KEY)):
            with patch("nativ.Nativ.translate", side_effect=error), pytest.raises(RateLimitError):
                each.invoke({"text": "Hello", "target_language": "French"})

    def test_batches_are_one_request(self, tools):
        with patch("nativ.Nativ.translate_batch", return_value=[_translation()]) as batch:
            _agent_call(tools["nativ_translate_batch"], texts=["Hello"], target_language="French")
        assert batch.call_args.kwargs["shared_context"] is True

    def test_every_tool_and_argument_is_described(self, tools):
        from langchain_core.utils.function_calling import convert_to_openai_tool

        for tool in tools.values():
            function = convert_to_openai_tool(tool)["function"]
            assert 60 < len(function["description"]) <= 1024
            for name, argument in function["parameters"]["properties"].items():
                assert argument.get("description"), f"{tool.name}.{name}"
