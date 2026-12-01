"""Offline tests for long-term semantic memory (no keys, no network). The Qdrant store is real (local mode, temp dirs)."""
import json
import sqlite3
import tempfile
import unittest
from array import array
from pathlib import Path

from cityscout.config import Settings
from cityscout.errors import ProviderError
from cityscout.http import Http
from cityscout.memory import (GeminiEmbedder, HashEmbedder, Memory, VectorStore, build_memory, close_all_clients)
from cityscout.obs import Tracer
from cityscout.tools import ToolContext, execute


class BrokenEmbedder:
    tag, min_score, dup_score = "broken", 0.5, 0.9

    def embed(self, text, task="doc"):
        raise ProviderError("quota", code="rate_limited")


class TestMemory(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.mem = Memory(VectorStore(self.tmp / "m.db"), HashEmbedder())

    def test_persists_across_sessions(self):
        self.mem.remember("User is vegetarian and avoids onion", "diet")
        again = Memory(VectorStore(self.tmp / "m.db"), HashEmbedder())
        self.assertEqual(len(again.all()), 1)

    def test_dedupe_updates_instead_of_duplicating(self):
        a = self.mem.remember("User is vegetarian", "diet")
        b = self.mem.remember("User is vegetarian.", "diet")
        self.assertEqual(b["action"], "updated"); self.assertEqual(a["id"], b["id"])
        self.assertEqual(len(self.mem.all()), 1)

    def test_recall_ranks_relevant_first(self):
        self.mem.remember("User prefers boutique hotels near the beach", "accommodation")
        self.mem.remember("User budget is cheap, under 2000 rupees per night", "budget")
        top = self.mem.recall("boutique beach hotels")[0]
        self.assertIn("boutique", top["text"])

    def test_pinned_diet_and_allergy_always_injected(self):
        self.mem.remember("User is allergic to peanuts", "allergy")
        self.mem.remember("User prefers window seats on flights", "travel_style")
        ctx = self.mem.context_for("Hotels in Kyoto")                  # unrelated query
        self.assertIn("peanuts", ctx); self.assertNotIn("window seats", ctx)

    def test_forget(self):
        r = self.mem.remember("User is vegan", "diet")
        self.assertTrue(self.mem.forget(r["id"])); self.assertFalse(self.mem.forget(r["id"]))
        self.assertEqual(self.mem.context_for("dinner"), "")

    def test_falls_back_when_embedding_api_fails(self):
        m = Memory(VectorStore(self.tmp / "f.db"), BrokenEmbedder(), HashEmbedder(), Tracer(self.tmp / "logs"))
        m.remember("User is vegan", "diet")                            # must not raise
        self.assertIn("vegan", m.context_for("where to eat"))

    def test_reindex_moves_fallback_rows_to_primary(self):
        store = VectorStore(self.tmp / "r.db")
        Memory(store, BrokenEmbedder(), HashEmbedder()).remember("User likes museums", "other")
        prim = HashEmbedder(128)
        self.assertEqual(Memory(store, prim, HashEmbedder()).reindex(), 1)
        self.assertEqual(store.stale(prim.tag), [])

    def test_gemini_embedder_request_shape(self):
        seen = {}

        def transport(method, url, headers, body, timeout):
            seen.update(url=url, body=json.loads(body), key=headers.get("x-goog-api-key"))
            return 200, {}, json.dumps({"embedding": {"values": [3.0, 4.0]}}).encode()
        e = GeminiEmbedder(Http(retries=1, transport=transport), "K", "gemini-embedding-001", 2)
        v = e.embed("hi", "query")
        self.assertEqual(v, [0.6, 0.8])                                # normalised
        self.assertIn("embedContent", seen["url"])
        self.assertEqual(seen["body"]["taskType"], "RETRIEVAL_QUERY"); self.assertEqual(seen["body"]["outputDimensionality"], 2)

    def test_build_memory_without_key_uses_offline_embedder(self):
        s = Settings(gemini_key="", memory_path=self.tmp / "b.db")
        self.assertTrue(build_memory(s, Http(), None).primary.tag.startswith("hash"))


class TestQdrantStore(unittest.TestCase):
    """The store itself, against real Qdrant local mode."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.store = VectorStore(self.tmp / "q")
        self.h = HashEmbedder()

    def _add(self, text, cat="other", tag=None):
        return self.store.add(text, cat, tag or self.h.tag, self.h.embed(text))

    def test_add_ids_increment_and_search_ranks_by_cosine(self):
        a, b = self._add("boutique hotels near the beach"), self._add("cheap budget under 2000 rupees")
        self.assertEqual((a, b), (1, 2))
        top = self.store.search(self.h.embed("boutique beach hotels", "query"), self.h.tag, 2)
        self.assertEqual(top[0]["id"], a); self.assertGreater(top[0]["score"], top[1]["score"])
        self.assertAlmostEqual(self.store.search(self.h.embed("cheap budget under 2000 rupees"), self.h.tag, 1)[0]["score"], 1.0, places=3)

    def test_search_filters_by_tag_and_category(self):
        self._add("likes museums", "other"); self._add("is vegan", "diet")
        q = self.h.embed("is vegan")
        self.assertEqual([r["category"] for r in self.store.search(q, self.h.tag, 5, "diet")], ["diet"])
        self.assertEqual(self.store.search(q, "some-other-tag", 5), [])

    def test_delete_touch_update_count(self):
        i = self._add("likes museums")
        self.store.touch([i, i, 999])                                  # unknown id is ignored
        row = self.store.rows()[0]
        self.assertEqual(row["hits"], 2)
        self.store.update(i, "likes art museums", self.h.tag, self.h.embed("likes art museums"))
        row = self.store.rows()[0]
        self.assertEqual((row["text"], row["hits"]), ("likes art museums", 2))   # hits survive an update
        self.assertEqual(self.store.count(), 1)
        self.assertTrue(self.store.delete(i)); self.assertFalse(self.store.delete(i)); self.assertEqual(self.store.count(), 0)

    def test_update_to_different_vector_size_moves_the_point(self):
        i = self._add("likes museums")
        small = HashEmbedder(64)
        self.store.update(i, "likes museums", small.tag, small.embed("likes museums"))
        self.assertEqual(self.store.count(), 1)
        self.assertEqual(self.store.stale(small.tag), [])
        self.assertEqual(self.store.search(small.embed("museums"), small.tag, 1)[0]["id"], i)

    def test_data_survives_closing_and_reopening_the_folder(self):
        self._add("is vegan", "diet")
        close_all_clients()                                            # real flush + release, then reopen from disk
        reopened = VectorStore(self.tmp / "q")
        self.assertEqual(reopened.count(), 1)
        self.assertEqual(reopened.rows(category="diet")[0]["text"], "is vegan")

    def test_migrates_legacy_sqlite_file_once(self):
        legacy = self.tmp / "memory.db"
        db = sqlite3.connect(legacy)
        db.execute("""CREATE TABLE memories (id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL, category TEXT NOT NULL,
                      emb_tag TEXT NOT NULL, vec BLOB NOT NULL, created TEXT NOT NULL, updated TEXT NOT NULL,
                      hits INTEGER NOT NULL DEFAULT 0)""")
        db.execute("INSERT INTO memories VALUES (7,'User is allergic to peanuts','allergy',?,?,'2026-01-01','2026-01-02',3)",
                   (self.h.tag, array("f", self.h.embed("User is allergic to peanuts")).tobytes()))
        db.commit(); db.close()
        mem = build_memory(Settings(gemini_key="", memory_path=legacy), Http(), None)
        self.assertEqual([(m["id"], m["hits"]) for m in mem.all()], [(7, 3)])
        self.assertIn("peanuts", mem.context_for("Hotels in Kyoto"))   # pinned allergy survived migration
        self.assertFalse(legacy.exists()); self.assertTrue((self.tmp / "memory.db.migrated").exists())
        self.assertEqual(mem.remember("User likes trains", "other")["id"], 8)


class TestMemoryTools(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.profile_path = self.tmp / "profile.json"
        self.ctx = ToolContext(Settings(), None, None, None, {"home_city": "Hyderabad", "party_size": 2, "dietary": "vegetarian"},
                               memory=Memory(VectorStore(self.tmp / "m.db"), HashEmbedder()), profile_path=self.profile_path)

    def test_diet_change_updates_profile_file_and_memory(self):
        r = json.loads(execute(self.ctx, "remember_preference",
                               {"text": "User is now vegan", "category": "diet", "diet_value": "vegan"}))
        self.assertEqual(r["action"], "saved")
        self.assertEqual(self.ctx.profile["dietary"], "vegan")
        self.assertEqual(json.loads(self.profile_path.read_text())["dietary"], "vegan")
        self.assertIn("vegan", json.dumps(json.loads(execute(self.ctx, "recall_memories", {"query": "user is vegan"}))))

    def test_forget_tool_and_bad_id(self):
        r = json.loads(execute(self.ctx, "remember_preference", {"text": "User dislikes hostels", "category": "accommodation"}))
        self.assertTrue(json.loads(execute(self.ctx, "forget_memory", {"memory_id": r["id"]}))["forgotten"])
        self.assertFalse(json.loads(execute(self.ctx, "forget_memory", {"memory_id": 999}))["forgotten"])

    def test_tools_fail_cleanly_without_memory(self):
        self.ctx.memory = None
        from cityscout.errors import ToolError
        with self.assertRaises(ToolError):
            execute(self.ctx, "remember_preference", {"text": "x y z", "category": "other"})


if __name__ == "__main__":
    unittest.main()
