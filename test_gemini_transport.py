import os
import tempfile
import time
import unittest
from unittest.mock import patch, MagicMock
from urllib.error import HTTPError

os.environ.setdefault("DATA_DIR", tempfile.mkdtemp())
import ai_guidance as ai
import rag


class TransportTests(unittest.TestCase):
    def call(self, errors, reason=None, budget=50):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b'{"ok":true}'
        with patch.dict(os.environ, GEMINI_API_KEY="test"), \
                patch.object(ai.urllib.request, "urlopen", side_effect=errors+[response]) as post, \
                patch.object(time, "sleep") as sleep:
            if reason:
                with self.assertRaisesRegex(ai.Unavailable, reason):
                    ai._post("models/test:generateContent", {}, time.monotonic()+budget)
            else:
                self.assertTrue(ai._post("models/test:generateContent", {}, time.monotonic()+budget)["ok"])
            return post.call_count, sleep

    def error(self, code, hint=None):
        return HTTPError("test", code, "test", {"Retry-After": hint}, None)

    def test_recovers(self):
        count, sleep = self.call([self.error(503), TimeoutError()])
        self.assertEqual((count, sleep.call_count), (3, 2))

    def test_throttling(self):
        count, sleep = self.call([self.error(429, "7")])
        self.assertGreaterEqual(sleep.call_args.args[0], 7)
        self.assertEqual(self.call([self.error(429, "90")], "rate_limited")[0], 1)

    def test_permanent_and_exhausted(self):
        self.assertEqual(self.call([self.error(403)], "provider_auth")[0], 1)
        self.assertEqual(self.call([TimeoutError()]*3, "timeout")[0], 3)
        self.assertEqual(self.call([self.error(503)], "provider_unavailable", 2)[0], 1)

    def test_new_store_only(self):
        with tempfile.TemporaryDirectory() as path, \
                patch.object(rag, "STORE", os.path.join(path, "store.json")), \
                patch.object(rag, "AUDIT", os.path.join(path, "audit.log")), \
                patch.dict(os.environ, RENDER_EXTERNAL_HOSTNAME="matcareai.onrender.com"):
            store = rag.KnowledgeStore()
            self.assertTrue(store.data["settings"]["ai_loop"])
            self.assertEqual(sum(d["verified"] for d in store.data["docs"]), 3)
            store.data["settings"]["ai_loop"] = False
            store._save()
            self.assertEqual(rag.KnowledgeStore().data, store.data)
