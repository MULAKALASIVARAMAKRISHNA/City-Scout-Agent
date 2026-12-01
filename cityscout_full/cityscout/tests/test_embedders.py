"""Offline tests for choosing the embeddings provider (EMBED_PROVIDER). Real Qdrant store, real selection logic.
The Gemini HTTP endpoint is a scripted transport (same convention as test_memory.py)."""
import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

from cityscout.config import Settings
from cityscout.errors import ProviderError
from cityscout.http import Http
from cityscout.memory import FastembedEmbedder, HashEmbedder, Memory, VectorStore, build_memory, make_embedder


class TestProviderChoice(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def pick(self, provider, key="", **kw):
        s = Settings(gemini_key=key, embed_provider=provider, memory_path=self.tmp / "x.db", **kw)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            e = make_embedder(s, Http(), None)
        return e.tag, err.getvalue()

    def test_auto_keeps_the_old_behaviour(self):
        self.assertTrue(self.pick("auto", "K")[0].startswith("gemini:"))
        tag, err = self.pick("auto")
        self.assertTrue(tag.startswith("hash")); self.assertEqual(err, "")

    def test_hash_is_forced_even_with_a_key(self):
        self.assertTrue(self.pick("hash", "K")[0].startswith("hash"))

    def test_gemini_without_key_falls_back_with_a_warning(self):
        tag, err = self.pick("gemini")
        self.assertTrue(tag.startswith("hash")); self.assertIn("GEMINI_API_KEY", err)

    def test_unknown_value_warns_and_behaves_like_auto(self):
        tag, err = self.pick("bogus", "K")
        self.assertTrue(tag.startswith("gemini:")); self.assertIn("bogus", err)

    def test_local_uses_fastembed_if_installed_else_falls_back(self):
        tag, err = self.pick("local")
        if importlib.util.find_spec("fastembed"):
            self.assertEqual(tag, "fastembed:BAAI/bge-small-en-v1.5")   # lazy: nothing is downloaded yet
        else:
            self.assertTrue(tag.startswith("hash")); self.assertIn("fastembed", err)

    def test_local_model_name_comes_from_settings(self):
        if importlib.util.find_spec("fastembed"):
            self.assertEqual(self.pick("local", embed_local_model="sentence-transformers/all-MiniLM-L6-v2")[0],
                             "fastembed:sentence-transformers/all-MiniLM-L6-v2")


class TestSwitchingProvider(unittest.TestCase):
    def test_switching_provider_reindexes_existing_memories(self):
        path = Path(tempfile.mkdtemp()) / "m.db"
        h = build_memory(Settings(gemini_key="", embed_provider="hash", memory_path=path), Http(), None)
        h.remember("User is vegan", "diet")

        def transport(method, url, headers, body, timeout):             # Gemini-shaped answer: a 4-number vector
            return 200, {}, json.dumps({"embedding": {"values": [1.0, 2.0, 3.0, 4.0]}}).encode()
        g = build_memory(Settings(gemini_key="K", embed_provider="gemini", embed_dims=4, memory_path=path),
                         Http(retries=1, transport=transport), None)
        self.assertTrue(g.primary.tag.startswith("gemini:"))
        self.assertEqual(g.store.stale(g.primary.tag), [])              # 256-number hash vector -> 4-number Gemini vector
        self.assertEqual(g.recall("anything")[0]["text"], "User is vegan")
        self.assertIn("vegan", g.context_for("hotels in Kyoto"))        # pinned diet still injected


class TestLocalEmbedderFailure(unittest.TestCase):
    def test_unloadable_model_raises_typed_error_once_then_memory_falls_back(self):
        tmp = Path(tempfile.mkdtemp())
        bad = FastembedEmbedder("not/a-real-model", tmp / "models")
        with self.assertRaises(ProviderError) as e:
            bad.embed("hello")
        self.assertEqual(e.exception.code, "embedder_unavailable")
        with self.assertRaises(ProviderError):                           # remembered failure: no second load attempt
            bad.embed("hello again")
        mem = Memory(VectorStore(tmp / "q"), bad, HashEmbedder())
        self.assertEqual(mem.remember("User is vegan", "diet")["action"], "saved")   # must not raise
        self.assertIn("vegan", mem.context_for("where to eat"))


@unittest.skipUnless(os.environ.get("CITYSCOUT_TEST_LOCAL_EMBED") == "1",
                     "opt-in: set CITYSCOUT_TEST_LOCAL_EMBED=1 (needs fastembed and a one-time ~70 MB model download)")
class TestRealLocalModel(unittest.TestCase):
    def test_default_local_model_is_semantic(self):
        e = FastembedEmbedder(cache_dir=Path(tempfile.gettempdir()) / "cityscout-test-models")
        a, b, c = e.embed("User is vegetarian"), e.embed("I do not eat meat"), e.embed("Cheap flights to Tokyo")
        dot = lambda x, y: sum(p * q for p, q in zip(x, y))
        self.assertEqual(len(a), 384); self.assertAlmostEqual(dot(a, a), 1.0, places=3)
        self.assertGreater(dot(a, b), dot(a, c))


if __name__ == "__main__":
    unittest.main()
