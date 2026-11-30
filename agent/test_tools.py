import re
import unittest

from agent.tools import get_security_advice, get_setup_guide, lookup_concept


class ToolGuidanceTests(unittest.TestCase):
    def test_langgraph_minimum_python_matches_installation_guide(self):
        concept = lookup_concept.invoke({"concept_name": "LangGraph"})
        guide = get_setup_guide.invoke({"topic": "installation"})

        self.assertIn("Minimum Python: 3.10+", concept)
        minimum = re.search(r"Minimum Python: (\d+\.\d+)\+", concept).group(1)
        self.assertIn(
            f"Minimum supported Python is {minimum} for langchain/langgraph", guide
        )

    def test_security_advice_recommends_current_documentation(self):
        advice = get_security_advice.invoke({"query": "Where are the official docs?"})
        recommended = advice.split("**RECOMMENDED patterns:**", 1)[1].split(
            "**ANTIPATTERNS", 1
        )[0]

        self.assertIn("docs.langchain.com", recommended)
        for product in ("LangChain", "LangGraph", "LangSmith"):
            self.assertIn(product, recommended)
        for legacy_site in ("python.langchain.com", "js.langchain.com"):
            self.assertNotIn(legacy_site, advice)


if __name__ == "__main__":
    unittest.main()
