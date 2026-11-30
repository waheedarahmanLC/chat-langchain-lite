"""Tests for hosted online evaluator setup."""

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain_core.load import load

from scripts import setup


class OnlineEvaluatorSetupTests(unittest.TestCase):
    def setUp(self):
        self.run = SimpleNamespace(
            inputs={"messages": [{"role": "user", "content": "What is LangSmith?"}]},
            outputs={"messages": [
                {"role": "assistant", "content": "", "tool_calls": [{"name": "lookup_concept"}]},
                {"role": "tool", "content": "tool result"},
                {"role": "assistant", "content": "LangSmith provides observability."},
            ]},
        )
        self.client = Mock()
        self.client.list_projects.return_value = [SimpleNamespace(name=setup.PROJECT_NAME, id="project-id")]
        self.client.list_runs.return_value = [self.run]
        self.env = patch.dict(os.environ, {"LANGSMITH_API_KEY_GATEWAY": "gateway-key"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.client_patch = patch("langsmith.Client", return_value=self.client)
        self.client_patch.start()
        self.addCleanup(self.client_patch.stop)
        self.models_patch = patch.dict(sys.modules, {"utils.models": SimpleNamespace(
            MODEL_CONFIG={"base_url": "https://gateway.smith.langchain.com/anthropic"},
        )})
        self.models_patch.start()
        self.addCleanup(self.models_patch.stop)
        self.get = patch.object(setup.requests, "get", return_value=Mock(
            json=lambda: [{"key": "LANGSMITH_API_KEY_GATEWAY"}],
        )).start()
        self.delete = patch.object(setup, "delete_existing_evaluators").start()
        self.post = patch.object(setup.requests, "post", side_effect=self.respond).start()
        self.addCleanup(patch.stopall)
        self.validated = []
        self.created = []

    def respond(self, url, *, json, **kwargs):
        key = json["display_name"]
        if url.endswith("/validate"):
            self.validated.append(json)
            return Mock(ok=True, json=lambda: [{"key": key, "score": 1}])
        self.assertEqual(len(self.validated), len(setup.EVALUATORS))
        self.created.append(json)
        return Mock(ok=True, json=lambda: {"id": key})

    def test_gateway_configuration_survives_serialization(self):
        ids = setup.setup_online_evaluators("api-key")
        self.assertEqual(ids, [ev["feedback_key"] for ev in setup.EVALUATORS])
        for payload in self.created:
            serialized = payload["evaluators"][0]["structured"]["model"]
            model = load(serialized, secrets_map={"LANGSMITH_API_KEY_GATEWAY": "hosted-key"},
                         valid_namespaces=["langchain_anthropic"], allowed_objects="all")
            self.assertEqual(model.anthropic_api_url, "https://gateway.smith.langchain.com/anthropic")
            self.assertEqual(model.anthropic_api_key.get_secret_value(), "hosted-key")
            self.assertNotIn("gateway-key", str(serialized))

    def test_root_message_output_is_validated_before_rules_are_created(self):
        setup.setup_online_evaluators("api-key")
        for payload in self.validated:
            self.assertEqual(payload["test_outputs"], self.run.outputs)
            structured = payload["evaluators"][0]["structured"]
            self.assertEqual(structured["variable_mapping"], {"output": "outputs.messages[-1].content"})
        for payload in self.created:
            self.assertEqual(payload["filter"], "eq(is_root, true)")

    def test_missing_workspace_credential_preserves_existing_rules(self):
        self.get.return_value.json = lambda: []
        with self.assertRaisesRegex(RuntimeError, "Settings > Secrets"):
            setup.setup_online_evaluators("api-key")
        self.delete.assert_not_called()
        self.post.assert_not_called()

    def test_missing_local_credential_fails_before_api_calls(self):
        os.environ.pop("LANGSMITH_API_KEY_GATEWAY", None)
        with self.assertRaisesRegex(RuntimeError, "LANGSMITH_API_KEY_GATEWAY"):
            setup.setup_online_evaluators("api-key")
        self.get.assert_not_called()
        self.delete.assert_not_called()

    def test_error_or_missing_score_preserves_existing_rules(self):
        for result in ([{"error": "authentication failed"}], [], [{"key": "security_advice"}]):
            with self.subTest(result=result):
                self.post.side_effect = None
                self.post.return_value = Mock(ok=True, json=lambda: result)
                with self.assertRaisesRegex(RuntimeError, "test evaluation returned no valid score"):
                    setup.setup_online_evaluators("api-key")
                self.delete.assert_not_called()
                self.assertEqual(self.created, [])

    def test_run_evals_reuses_validation_for_its_existing_evaluators(self):
        from scripts import run_evals

        with patch.dict(os.environ, {"LANGSMITH_API_KEY": "api-key"}):
            with patch.object(setup, "setup_online_evaluators", return_value=[]) as configure:
                run_evals.setup_online_eval()
        configure.assert_called_once_with("api-key", evaluators=run_evals.ONLINE_EVALUATORS)

    def test_creation_failure_does_not_report_success(self):
        def respond(url, **kwargs):
            if url.endswith("/validate"):
                return self.respond(url, **kwargs)
            return Mock(ok=False, status_code=403)

        self.post.side_effect = respond
        with self.assertRaisesRegex(RuntimeError, "setup failed.*403"):
            setup.setup_online_evaluators("api-key")


if __name__ == "__main__":
    unittest.main()
