"""Checks the Claude Code connection with a stand-in program. No account or network is used."""
import asyncio
import json
import os
import subprocess
from pathlib import Path
import sys
import tempfile
import textwrap
from unittest import TestCase, main
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Sources/OKutCore/Resources"))
import live_claude
import model_gateway

FAKE = '''
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
if args[:1] == ["auth"]:
    sys.exit(int(os.environ.get("FAKE_EXIT", "0")))
request = json.loads(sys.stdin.readline())
Path(os.environ["FAKE_LOG"]).write_text(json.dumps({"args": args, "request": request,
    "key": os.environ.get("OKUT_PROVIDER_KEY"), "cwd": os.getcwd()}))
def send(**event):
    print(json.dumps(event), flush=True)
send(type="stream_event", event={"type": "content_block_delta", "delta": {"type": "text_delta", "text": "writing"}})
mode = os.environ.get("FAKE_MODE")
if mode == "login":
    send(type="result", subtype="success", is_error=True, result="Not logged in - Please run /login")
    sys.exit(1)
if mode == "crash":
    sys.exit(1)
send(type="result", subtype="success", is_error=False, result="a title",
     structured_output={"accept": [1]} if "--json-schema" in args else None,
     usage={"input_tokens": 5, "cache_creation_input_tokens": 10, "cache_read_input_tokens": 4, "output_tokens": 7})
'''


class ClaudeTests(TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.binary = self.root / "claude"
        self.binary.write_text("#!" + sys.executable + "\n" + textwrap.dedent(FAKE))
        self.binary.chmod(0o700)
        self.log = self.root / "log.json"
        self.env = {"OKUT_CLAUDE": str(self.binary), "FAKE_LOG": str(self.log), "OKUT_CHAT_PROVIDER": "local"}

    def request(self, task="speech", schema=True, images=(), **env):
        events = []
        with patch.dict(os.environ, {**self.env, **env}), patch.object(model_gateway, "USES_CLAUDE", True):
            if schema:
                result = asyncio.run(model_gateway.structured_request(task, "你好", {"type": "object"},
                                                                      on_event=events.append, images=images))
            else:
                reply = self.root / "reply.txt"
                asyncio.run(model_gateway.request_model(task, "你好", self.root, reply=reply, env=dict(os.environ)))
                result = reply.read_text()
        return result, events, json.loads(self.log.read_text())

    def test_structured_answer_and_usage(self):
        picture = self.root / "a.jpg"
        picture.write_bytes(b"\x89PNG\r\n")
        result, events, seen = self.request(images=[picture])
        self.assertEqual(result, {"accept": [1]})
        usage = [e["usage"] for e in events if e["type"] == "turn.completed"]
        self.assertEqual(usage, [{"input_tokens": 19, "cached_input_tokens": 4, "output_tokens": 7}])
        self.assertEqual(model_gateway.usage_line({"type": "turn.completed", "usage": usage[0]}),
                         'chat-usage:{"input": 19, "output": 7, "cached": 4}')
        content = seen["request"]["message"]["content"]
        self.assertEqual(content[0]["text"], "你好")
        self.assertEqual(content[1]["source"]["media_type"], "image/png")
        args = seen["args"]
        self.assertEqual(args[args.index("--tools") + 1], "")
        self.assertEqual(args[args.index("--model") + 1], "sonnet")

    def test_video_uses_sandbox_and_selected_model(self):
        result, _, seen = self.request("video", False, OKUT_CHAT_MODEL="opus", OKUT_PROVIDER_KEY="secret")
        self.assertEqual(result, "a title")
        args = seen["args"]
        self.assertEqual(args[args.index("--model") + 1], "opus")
        self.assertEqual(args[args.index("--permission-mode") + 1], "acceptEdits")
        settings = json.loads(args[args.index("--settings") + 1])["sandbox"]
        self.assertTrue(settings["enabled"] and settings["failIfUnavailable"])
        self.assertFalse(settings["allowUnsandboxedCommands"])
        self.assertIsNone(seen["key"])
        self.assertEqual(Path(seen["cwd"]).resolve(), self.root.resolve())

    def test_failures_are_readable(self):
        with self.assertRaisesRegex(ValueError, "登录"):
            self.request(FAKE_MODE="login")
        with self.assertRaisesRegex(ValueError, "Claude 请求失败"):
            self.request(FAKE_MODE="crash")

    def test_connection_check_runs_the_way_the_app_starts_it(self):
        script = Path(model_gateway.__file__).resolve()
        def check(**env):
            return subprocess.run([sys.executable, "-IB", str(script), "--check-local"], capture_output=True, text=True,
                                  env={**os.environ, **self.env, **env})
        self.assertEqual(check().returncode, 0)
        signed_out = check(FAKE_EXIT="1")
        self.assertEqual(signed_out.returncode, 1)
        self.assertIn("登录", signed_out.stdout)

    def test_full_access_only_when_requested(self):
        args = live_claude.arguments("claude", "opus", "high", "danger-full-access", None, None)
        self.assertIn("bypassPermissions", args)
        for mode in ("read-only", "workspace-write"):
            self.assertNotIn("bypassPermissions", live_claude.arguments("claude", "opus", "high", mode, None, None))


if __name__ == "__main__":
    main()
