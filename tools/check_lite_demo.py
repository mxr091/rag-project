"""Check the standalone browser engine against the project's Python lexical baseline."""
import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "projects/research_assistant"
sys.path.insert(0, str(APP))
from document import Chunk
from retriever import InMemoryRetriever

HTML = ROOT / "TRY_RAG.html"
if not HTML.exists():
    HTML = APP / "demo/TRY_RAG.html"


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        html = HTML.read_text(encoding="utf-8")
        engine = html.split('<script id="engine">', 1)[1].split("</script>", 1)[0]
        checks = r"""
const cases=[["RAG Python",""],["rag rag","深圳"],["向量检索",""],["Python","广州"],
             ["MCP","上海"],["检索评测","广州"],["SQL",""],["rust",""],["",""]];
const probes=[["哪些岗位提到了 RAG 和 Python？"],["明确要求 Python"],["RAG 加分"],
              ["深圳 智能体"],["Rust"],["RAG","广州"],["深圳 RAG","上海"],
              ["Python Erlang"],["RAG 或 Java"],["年薪 30 万"],[""],["不需要 RAG"],
              ["Python SQL","深圳"],["Java Python","深圳"],["部署","上海"]];
console.log(JSON.stringify({jobs,results:cases.map(([q,c])=>[q,c,rank(q,c)]),
    probes:probes.map(args=>search(...args))}));
"""
        result = subprocess.run(["node", "-"], input=(engine + checks).encode(),
                                capture_output=True, check=True, timeout=20)
        cls.data = json.loads(result.stdout)

    def test_ranking_and_scores(self):
        jobs = self.data["jobs"]
        self.assertEqual(len({j["id"] for j in jobs}), 9)
        retriever = InMemoryRetriever([
            Chunk(j["id"], "synthetic", j["text"], 0, len(j["text"]), {"city": j["city"]})
            for j in jobs
        ])
        for q, city, actual in self.data["results"]:
            with self.subTest(query=q, city=city):
                expected = retriever.search(q, filters={"city": city} if city else None)
                self.assertEqual([h["job"]["id"] for h in actual], [h.chunk.chunk_id for h in expected])
                for h, ref in zip(actual, expected):
                    self.assertTrue(math.isclose(h["score"], ref.score, rel_tol=1e-12))

    def test_evidence_scope_and_refusal(self):
        probes = self.data["probes"]
        def ids(i):
            return {h["job"]["id"] for h in probes[i]["hits"]}
        self.assertEqual(ids(0), {"S01", "S02", "S03"})
        self.assertEqual(probes[1]["scope"], "need")
        self.assertEqual(probes[1]["total"], 4)
        self.assertTrue(all("Python" in h["job"]["need"] for h in probes[1]["hits"]))
        self.assertEqual(ids(2), {"S02"})
        self.assertEqual(ids(3), {"S04"})
        self.assertEqual(ids(5), {"S02", "S08"})
        self.assertEqual(ids(12), {"S01"})
        self.assertEqual(ids(14), {"S06"})
        for i in (4, 6, 7, 8, 9, 10, 11, 13):
            self.assertEqual(ids(i), set())
            self.assertTrue(probes[i]["reason"])


if __name__ == "__main__":
    unittest.main()
