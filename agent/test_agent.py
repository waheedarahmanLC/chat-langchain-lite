import importlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

from agent.tools import TOOLS


class ToolCallingModel(BaseChatModel):
    schemas: list = Field(default_factory=list)
    requests: list = Field(default_factory=list)

    @property
    def _llm_type(self):
        return "test-tool-calling-model"

    def bind_tools(self, tools, **kwargs):
        self.schemas.append([convert_to_openai_tool(tool) for tool in tools])
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.requests.append(messages)
        if any(isinstance(message, ToolMessage) for message in messages):
            response = AIMessage(content="Done")
        else:
            response = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "lookup_concept",
                        "args": {"concept_name": "langchain"},
                        "id": "concept",
                    },
                    {
                        "name": "get_setup_guide",
                        "args": {"topic": "installation"},
                        "id": "setup",
                    },
                    {
                        "name": "get_security_advice",
                        "args": {"query": "best practices"},
                        "id": "security",
                    },
                ],
            )
        return ChatResult(generations=[ChatGeneration(message=response)])


class BuildAgentTest(unittest.TestCase):
    def test_app_tools_execute_with_context_prompt_and_no_filesystem_schemas(self):
        model = ToolCallingModel()
        prompt = "Context Hub system instructions"
        with (
            patch("context.get_prompt", return_value=prompt),
            patch.dict(sys.modules, {"utils.models": SimpleNamespace(model=model)}),
            patch.dict("os.environ", {"LANGSMITH_TRACING": "false"}),
        ):
            sys.modules.pop("agent.agent", None)
            try:
                module = importlib.import_module("agent.agent")
                result = module.build_agent().invoke(
                    {"messages": [("user", "Use all app tools")]}
                )
            finally:
                sys.modules.pop("agent.agent", None)

        expected_names = {"lookup_concept", "get_setup_guide", "get_security_advice"}
        self.assertEqual(len(model.requests), 2)
        self.assertEqual(len(model.schemas), 2)
        for schemas, messages in zip(model.schemas, model.requests):
            self.assertEqual(
                {schema["function"]["name"] for schema in schemas}, expected_names
            )
            self.assertEqual(messages[0], SystemMessage(content=prompt))
        outputs = {
            message.name: message.content
            for message in result["messages"]
            if isinstance(message, ToolMessage)
        }
        inputs = [
            {"concept_name": "langchain"},
            {"topic": "installation"},
            {"query": "best practices"},
        ]
        self.assertEqual(
            outputs, {tool.name: tool.invoke(args) for tool, args in zip(TOOLS, inputs)}
        )
        self.assertEqual(result["messages"][-1].content, "Done")


if __name__ == "__main__":
    unittest.main()
