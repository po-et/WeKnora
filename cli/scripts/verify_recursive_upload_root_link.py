"""Hosted, disposable-runner acceptance check: python3 cli_oracle.py /path/to/weknora."""

import json
import os
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Thread


KB = "39f77f8d-f19d-41ae-9ed8-c7c764bc0ad1"
KEY = "weknora-fixture-key"
UPLOAD_PATH = f"/api/v1/knowledge-bases/{KB}/knowledge/file"
DOCUMENTS = {
    "overview.md": b"# Synthetic overview\n",
    "nested/notes.md": b"# Synthetic nested notes\n",
}


class UploadRecorder(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != UPLOAD_PATH or self.headers.get("X-API-Key") != KEY:
            self.send_error(400, "unexpected endpoint or fixture authentication")
            return
        headers = f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode()
        body = self.rfile.read(int(self.headers["Content-Length"]))
        parts = BytesParser(policy=policy.default).parsebytes(headers + body)
        fields = {p.get_param("name", header="content-disposition"): p for p in parts.iter_parts()}
        uploaded = fields["file"]
        filename = uploaded.get_filename()
        custom = fields["fileName"].get_content() if "fileName" in fields else None
        item = (filename, custom, uploaded.get_payload(decode=True), fields["channel"].get_content())
        self.server.received.append(item)
        document = {"id": f"doc-{filename}", "file_name": filename, "knowledge_base_id": KB}
        data = json.dumps({"success": True, "data": document}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def verify(binary, workspace, server, source, expected):
    server.received.clear()
    command = [
        str(binary), "doc", "upload", source, "--kb", KB,
        "--recursive", "--glob", "*.md", "--format", "json",
    ]
    env = {
        "PATH": os.defpath,
        "HOME": str(workspace / "home"),
        "XDG_CONFIG_HOME": str(workspace / "home" / "config"),
        "WEKNORA_HOST": f"http://127.0.0.1:{server.server_port}",
        "WEKNORA_API_KEY": KEY,
        "NO_PROXY": "127.0.0.1",
    }
    for var in ("SystemRoot", "TEMP", "TMP", "TMPDIR"):
        if var in os.environ:
            env[var] = os.environ[var]
    result = subprocess.run(command, env=env, cwd=workspace, capture_output=True,
                            text=True, timeout=45, check=False)
    print(f"{source}: exit={result.returncode}, POSTs={len(server.received)}, stdout={result.stdout.strip()}", flush=True)
    if result.returncode:
        raise AssertionError(f"CLI failed for {source}: {result.stderr}")
    envelope = json.loads(result.stdout)
    count = len(expected)
    meta = envelope["meta"]
    assert envelope["ok"] is True and envelope["status"] == "success", envelope
    assert (meta["count"], meta["successes"], meta["failures"]) == (count, count, 0), (source, meta)

    wanted_wire = sorted((Path(rel).name, rel if "/" in rel else None, content, "api")
                         for rel, content in expected.items())
    assert sorted(server.received) == wanted_wire, (source, server.received, wanted_wire)
    wanted_results = sorted((os.path.normpath(os.path.join(source, rel)), "doc-" + Path(rel).name, Path(rel).name)
                            for rel in expected)
    items = envelope["data"]
    assert all(item["ok"] is True for item in items), items
    actual = sorted((os.path.normpath(item["id"]), item["result"]["id"], item["result"]["name"])
                    for item in items)
    assert actual == wanted_results, (source, actual, wanted_results)
    print(f"{source}: verified selected names, contents, relative paths, IDs, counts and excluded entries", flush=True)


def main():
    binary = Path(sys.argv[1]).resolve(strict=True)
    # Everything is synthetic and lives in the hosted runner's temporary area.
    workspace = Path(tempfile.mkdtemp(prefix="weknora-cli-upload-", dir=os.environ.get("RUNNER_TEMP")))
    (workspace / "home").mkdir()
    real = workspace / "edition"
    (real / "nested").mkdir(parents=True)
    for rel, contents in DOCUMENTS.items():
        (real / rel).write_bytes(contents)
    (real / "nested" / "filtered.txt").write_bytes(b"must not upload")
    (workspace / "outside").mkdir()
    (workspace / "outside" / "external.md").write_bytes(b"must not upload")
    (real / "external-file.md").symlink_to("../outside/external.md")
    (real / "external-dir").symlink_to("../outside", target_is_directory=True)
    (workspace / "empty").mkdir()
    (workspace / "aliases").mkdir()
    (workspace / "aliases" / "current").symlink_to("../edition", target_is_directory=True)

    with HTTPServer(("127.0.0.1", 0), UploadRecorder) as server:
        server.received = []
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            verify(binary, workspace, server, "edition", DOCUMENTS)
            verify(binary, workspace, server, "empty", {})
            verify(binary, workspace, server, os.path.join("aliases", "current"), DOCUMENTS)
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    main()
