import json
import threading
import unittest
import urllib.error
import urllib.request

from lamp_follow import LampConfig
from lamp_sim.server import make_server


class Server(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = make_server(LampConfig(), 0)
        cls.address = f"http://127.0.0.1:{cls.server.server_port}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def step(self, kind="application/json", **request):
        call = urllib.request.Request(f"{self.address}/step", json.dumps(request).encode(), {"Content-Type": kind})
        with urllib.request.urlopen(call, timeout=5) as reply:
            return json.load(reply)

    def test_page_and_config_are_served(self):
        with urllib.request.urlopen(f"{self.address}/", timeout=5) as reply:
            self.assertIn(b"<!DOCTYPE html>", reply.read())
        with urllib.request.urlopen(f"{self.address}/config", timeout=5) as reply:
            self.assertEqual(json.load(reply)["extend"]["max"], 1.0)

    def test_unfolds_and_follows(self):
        self.step(page="a", command="unfold")
        for _ in range(80):
            state = self.step(page="a", dt=0.2, hand=[0.6, 0.2, 0.1])
        self.assertEqual(state["mode"], "following")

    def test_pages_do_not_share_a_lamp(self):
        self.step(page="b", command="unfold", dt=0.2)
        self.assertEqual(self.step(page="c", dt=0.2)["mode"], "folded")

    def test_bad_requests_are_refused(self):
        for bad in ({"dt": "x"}, {"hand": [1, 2]}, {"hand": [1, 2, None]}, {"command": "see"}, {"kind": "text/plain"}):
            with self.subTest(bad=bad), self.assertRaises(urllib.error.HTTPError) as caught:
                self.step(**bad)
            self.assertEqual(caught.exception.code, 400)
            caught.exception.close()


if __name__ == "__main__":
    unittest.main()
