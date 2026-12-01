import importlib
import json
import os
import unittest
from unittest.mock import patch

import httpx
from langchain_core.callbacks import BaseCallbackHandler


class TraceModels(BaseCallbackHandler):
    def __init__(self):
        self.root_models = []
        self.llm_models = []

    def on_chain_start(self, serialized, inputs, *, parent_run_id=None, **kwargs):
        if parent_run_id is None:
            self.root_models.append(kwargs["metadata"]["model"])

    def on_chat_model_start(self, serialized, messages, **kwargs):
        metadata = kwargs["metadata"]
        self.llm_models.append((metadata["model"], metadata["ls_model_name"]))


class ModelConfigurationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch("context.get_prompt", return_value="Answer briefly."):
            cls.agent = importlib.import_module("agent.agent")

    def test_configured_models_match_requests_and_traces(self):
        for model_id in ("claude-haiku-4-5-20251001", "claude-sonnet-4-6"):
            with self.subTest(model=model_id), patch.dict(os.environ, {
                "CHAT_LANGCHAIN_LITE_MODEL": model_id,
                "LANGSMITH_API_KEY_GATEWAY": "test-key",
                "LANGSMITH_TRACING": "false",
            }):
                requests = []
                trace = TraceModels()

                def respond(client, request, **kwargs):
                    requests.append(json.loads(request.content)["model"])
                    self.assertEqual(
                        str(request.url),
                        "https://gateway.smith.langchain.com/anthropic/v1/messages",
                    )
                    return httpx.Response(200, request=request, json={
                        "id": "msg_test",
                        "type": "message",
                        "role": "assistant",
                        "model": model_id,
                        "content": [{"type": "text", "text": "Hello"}],
                        "stop_reason": "end_turn",
                        "stop_sequence": None,
                        "usage": {"input_tokens": 10, "output_tokens": 1},
                    })

                graph = self.agent.build_agent()
                with patch.dict(os.environ, {"CHAT_LANGCHAIN_LITE_MODEL": "changed"}):
                    config = self.agent._config("test-thread")
                config["callbacks"] = [trace]
                with patch.object(httpx.Client, "send", respond):
                    result = graph.invoke(self.agent._user_msg("Hello"), config)
                self.assertEqual(result["messages"][-1].content, "Hello")
                self.assertEqual(requests, [model_id])
                self.assertEqual(trace.root_models, [model_id])
                self.assertEqual(trace.llm_models, [(model_id, model_id)])

    def test_default_preserves_gateway_model(self):
        with patch.dict(os.environ, {"CHAT_LANGCHAIN_LITE_MODEL": ""}):
            self.assertEqual(self.agent._model_id(), self.agent.MODEL_CONFIG["model"])

    def test_mismatched_model_fails_at_startup(self):
        with patch.dict(os.environ, {
            "CHAT_LANGCHAIN_LITE_MODEL": "claude-haiku-4-5-20251001",
            "LANGSMITH_API_KEY_GATEWAY": "test-key",
        }):
            wrong_model = self.agent.make_model("claude-sonnet-4-6")
            with patch.object(self.agent, "make_model", return_value=wrong_model):
                with self.assertRaisesRegex(
                    ValueError,
                    "Configured tracing model 'claude-haiku-4-5-20251001' "
                    "does not match instantiated model 'claude-sonnet-4-6'",
                ):
                    self.agent.build_agent()


if __name__ == "__main__":
    unittest.main()
