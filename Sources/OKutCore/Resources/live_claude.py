"""A disposable Claude Code session for one OKut model step.

Claude Code runs on this Mac with the login of the person using it. OKut never reads that login.
"""
import asyncio
import base64
import contextlib
import json
import os
from pathlib import Path
import signal
import tempfile

from stream_usage import LiveUsage

FILE_TOOLS = "Bash,Read,Write,Edit,Glob,Grep"
SYSTEM = "你是 OKut 视频剪辑软件的内置助手。严格按用户消息中的要求完成这一次任务，只返回要求的内容。"
# Keep Claude Code inside the job folder: commands run in its OS sandbox, without network access.
SANDBOX = {"sandbox": {"enabled": True, "failIfUnavailable": True, "autoAllowBashIfSandboxed": True,
                       "allowUnsandboxedCommands": False}}


def arguments(binary, model, effort, sandbox, schema, mcp):
    args = [binary, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
            "--include-partial-messages", "--no-session-persistence", "--setting-sources", "",
            "--strict-mcp-config", "--disable-slash-commands", "--no-chrome", "--permission-prompts", "none"]
    if model:
        args += ["--model", model]
    if effort:
        args += ["--effort", effort]
    if schema:
        args += ["--json-schema", schema.read_text(encoding="utf-8")]
    if mcp:
        args += ["--mcp-config", json.dumps({"mcpServers": mcp["servers"]}, ensure_ascii=False),
                 "--allowedTools", ",".join(mcp["tools"])]
    if sandbox == "read-only":
        args += ["--tools", "", "--permission-mode", "dontAsk", "--system-prompt", SYSTEM]
    elif sandbox == "danger-full-access":
        args += ["--tools", FILE_TOOLS, "--permission-mode", "bypassPermissions"]
    else:
        args += ["--tools", FILE_TOOLS, "--permission-mode", "acceptEdits", "--settings", json.dumps(SANDBOX)]
    return args


def environment(binary, env):
    env = dict(os.environ if env is None else env)
    # A key for another provider must never reach commands that Claude runs.
    for name in ("OKUT_PROVIDER_KEY", "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT"):
        env.pop(name, None)
    # Apps opened from Finder have a minimal PATH.
    folders = [str(Path(binary).parent), *env.get("PATH", os.defpath).split(os.pathsep)]
    if os.name != "nt":
        folders += ["/opt/homebrew/bin", "/usr/local/bin"]
    env.update(PATH=os.pathsep.join(dict.fromkeys(filter(None, folders))), DISABLE_AUTOUPDATER="1",
               CLAUDE_CODE_DISABLE_BACKGROUND_TASKS="1", BASH_DEFAULT_TIMEOUT_MS="1800000",
               BASH_MAX_TIMEOUT_MS="1800000", MCP_TIMEOUT="10000", MCP_TOOL_TIMEOUT="360000")
    return env


def message(prompt, images):
    content = [{"type": "text", "text": prompt}]
    for image in images:
        data = Path(image).read_bytes()
        mime = ("image/png" if data.startswith(b"\x89PNG") else
                "image/webp" if data[:4] == b"RIFF" and data[8:12] == b"WEBP" else "image/jpeg")
        content.append({"type": "image", "source": {"type": "base64", "media_type": mime,
                                                       "data": base64.b64encode(data).decode("ascii")}})
    return json.dumps({"type": "user", "message": {"role": "user", "content": content}},
                      ensure_ascii=False).encode() + b"\n"


def failure(text):
    detail = " ".join(str(text or "").split())[:300]
    lower = detail.lower()
    if any(s in lower for s in ("/login", "not logged in", "invalid api key", "authentication", "oauth")):
        return ValueError("Claude 还没有登录或登录已过期。请在「终端」运行 claude 并完成登录，再重试。")
    if any(s in lower for s in ("usage limit", "limit reached", "hit your", "rate limit", "rate_limit")):
        return ValueError("Claude 的用量已达上限，请稍后再试。" + detail)
    return ValueError("Claude 请求失败，请检查登录、网络及模型权限。" + detail)


def usage_counts(usage):
    def n(name):
        value = usage.get(name)
        return value if type(value) is int else 0
    cached = n("cache_read_input_tokens")
    return {"input_tokens": n("input_tokens") + n("cache_creation_input_tokens") + cached,
            "cached_input_tokens": cached, "output_tokens": n("output_tokens")}


async def run(binary, task, prompt, directory, model, effort, sandbox, schema, reply, images, env, on_event,
              *, mcp=None, on_start=None):
    notify = on_event or (lambda event: None)
    meter = LiveUsage(on_event)
    calls, outcome = {}, None
    with tempfile.TemporaryFile() as errors:
        proc = await asyncio.create_subprocess_exec(
            *arguments(binary, model, effort, sandbox, schema, mcp), cwd=directory, env=environment(binary, env),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=errors,
            limit=64 * 1024 * 1024, start_new_session=os.name != "nt")

        def handle(event):
            nonlocal outcome
            kind = event.get("type")
            if kind == "stream_event":
                delta = (event.get("event") or {}).get("delta") or {}
                meter.text(delta.get("text") or delta.get("thinking") or delta.get("partial_json"))
            elif kind in ("assistant", "user"):
                content = (event.get("message") or {}).get("content")
                for block in content if isinstance(content, list) else []:
                    if block.get("type") == "tool_use":
                        calls[block.get("id")] = str(block.get("name", "")).split("__")[-1]
                    elif block.get("type") == "tool_result" and block.get("is_error"):
                        detail = block.get("content")
                        if isinstance(detail, list):
                            detail = " ".join(p.get("text", "") for p in detail if isinstance(p, dict))
                        notify({"type": "item.completed", "item": {"type": "mcp_tool_call",
                                "tool": calls.get(block.get("tool_use_id")), "error": {"message": str(detail)}}})
                    elif kind == "assistant" and block.get("type") == "text":
                        notify({"type": "item.completed", "item": {"type": "agent_message", "text": block.get("text")}})
            elif kind == "result":
                outcome = event

        async def exchange():
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                meter.text(prompt)
                proc.stdin.write(message(prompt, images))
                await proc.stdin.drain()
                proc.stdin.close()
            async for line in proc.stdout:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if isinstance(event, dict):
                    handle(event)
            await proc.wait()

        try:
            if on_start:
                on_start(proc.pid)
            await asyncio.wait_for(exchange(), 2700 if task.startswith("video") else 1200)
            counts = usage_counts((outcome or {}).get("usage") or {})
            if any(counts.values()):
                notify({"type": "turn.completed", "usage": counts})
            if outcome is None or outcome.get("is_error") or outcome.get("subtype") != "success":
                errors.seek(max(0, errors.seek(0, os.SEEK_END) - 4000))
                details = (outcome or {}).get("result") or " ".join((outcome or {}).get("errors") or [])
                raise failure(details or errors.read().decode(errors="replace"))
            for denied in outcome.get("permission_denials") or []:
                notify({"type": "item.completed", "item": {"type": "mcp_tool_call",
                        "tool": str(denied.get("tool_name", "")).split("__")[-1],
                        "error": {"message": "Tool approval required"}}})
            if schema:
                if outcome.get("structured_output") is None:
                    raise ValueError("Claude 没有返回约定格式的结果，请重试。")
                answer = json.dumps(outcome["structured_output"], ensure_ascii=False)
            else:
                answer = str(outcome.get("result") or "")
            if not answer.strip():
                raise ValueError("Claude 没有返回最终回复，请重试。")
            if reply:
                # Claude can write into its work directory. Replace the path atomically.
                with tempfile.NamedTemporaryFile(dir=reply.parent, delete=False) as f:
                    f.write(answer.encode())
                os.replace(f.name, reply)
        except asyncio.TimeoutError:
            raise ValueError("Claude 请求超时，请重试。") from None
        finally:
            meter.reset()
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.terminate() if os.name == "nt" else os.killpg(proc.pid, signal.SIGTERM)
                try:
                    await asyncio.wait_for(proc.wait(), 3)
                except asyncio.TimeoutError:
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill() if os.name == "nt" else os.killpg(proc.pid, signal.SIGKILL)
                    await proc.wait()
