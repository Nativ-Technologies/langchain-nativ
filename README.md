# langchain-nativ

[![PyPI](https://img.shields.io/pypi/v/langchain-nativ)](https://pypi.org/project/langchain-nativ/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

AI localization and translation tools for [LangChain](https://www.langchain.com/) and LangGraph agents. They use [Nativ](https://www.usenativ.com), so every translation follows your team's own brand voice, glossary, style guides and translation memory.

## Install

```bash
pip install langchain-nativ
```

Create an API key in the [Nativ dashboard](https://dashboard.usenativ.com/settings?tab=api-keys), under Settings, API Keys. Put it in `NATIV_API_KEY`.

## Use with an agent

```python
from langchain.agents import create_agent
from langchain_nativ import NativToolkit

agent = create_agent(
    "openai:your-model",  # any chat model that can call tools
    tools=NativToolkit().get_tools(),  # reads NATIV_API_KEY
)

result = agent.invoke({
    "messages": [{
        "role": "user",
        "content": "Translate 'Welcome back!' into French, German and Japanese",
    }]
})
print(result["messages"][-1].content)
```

On LangChain 0.3, use `from langgraph.prebuilt import create_react_agent` in place of `create_agent`.

## Use one tool

```python
from langchain_nativ import NativTranslateTool

tool = NativTranslateTool()
print(tool.invoke({"text": "Hello world", "target_language": "French"}))
# Bonjour le monde
# Rationale: Standard greeting translated with neutral register.
```

## Tools

| Tool | What it does | Changes your workspace |
|------|-------------|---|
| `NativTranslateTool` | Translate one text, with the reason for the wording and any translation memory match | No |
| `NativTranslateBatchTool` | Translate related texts together, such as an app's strings | No |
| `NativSearchTranslationMemoryTool` | Find wording your team already approved | No |
| `NativAddTranslationMemoryEntryTool` | Save an approved translation | Yes |
| `NativGetLanguagesTool` | List your languages and their formality | No |
| `NativGetStyleGuidesTool` | Read your style guides | No |
| `NativGetBrandVoiceTool` | Read your brand voice | No |
| `NativGetTranslationMemoryStatsTool` | Count translation memory entries | No |

Translating uses Nativ credits. The batch tool sends up to 500 texts in one paid request. Together they cost as much as one text: 10 credits a word for the first 100 words, then 1 a word, and at least 100.

Every tool works with `invoke` and `ainvoke`, and takes `api_key` and `base_url` if you don't want to use environment variables.

## When a call fails

Tools from `NativToolkit` give the agent a message that says what went wrong and what to do, for example that the workspace is out of credits. The run carries on, and the agent can tell the user.

To raise the SDK's exception instead, use `NativToolkit(raise_errors=True)`. Tools you create one by one always raise.

## Images, dubbing and subtitles

This package covers text. For the rest, connect your agent to the [Nativ MCP server](https://www.usenativ.com/integrations/mcp/), or call the [Python SDK](https://pypi.org/project/nativ/) from your own tools.

## Upgrading from 0.1

- Batches go to Nativ in one request for every 500 texts. Version 0.1 paid for each text separately.
- Toolkit tools explain a failed call to the agent. In version 0.1, the exception ended the run.

Tool names and arguments are the same.

## License

MIT
