"""Offline scoring and isolated localhost embedding runs for the gbrain snapshot."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

QUERIES = Path(__file__).resolve().parents[1] / "data/gbrain/queries.tsv"
PORT = 18096
BASE = f"http://127.0.0.1:{PORT}"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
INSTRUCT = ("Instruct: Given a web search query, retrieve relevant passages "
            "that answer the query\nQuery:")
TASK = "task: search result | query: "


@dataclass(frozen=True)
class Model:
    file: str
    dims: int
    limit: int
    pooling: str


MODELS = {
    "gemma": Model("hf_ggml-org_embeddinggemma-300M-Q8_0.gguf", 768, 2048, "mean"),
    "gemma2": Model("embeddinggemma-2-Q8_0.gguf", 768, 8192, "mean"),
    "q06": Model("Qwen3-Embedding-0.6B-Q8_0.gguf", 1024, 32768, "last"),
    "q4": Model("Qwen3-Embedding-4B-Q4_K_M.gguf", 2560, 32768, "last"),
    "q8": Model("Qwen3-Embedding-8B-Q4_K_M.gguf", 4096, 32768, "last"),
}


def export(path):
    sql = """
    BEGIN READ ONLY;
    SELECT json_build_array(p.id,c.id,p.title,p.contextual_retrieval_mode,
                            c.chunk_source,c.chunk_text)
    FROM content_chunks c JOIN pages p ON c.page_id=p.id
    WHERE p.deleted_at IS NULL AND c.retired_generation IS NULL ORDER BY c.id;
    COMMIT;
    """
    cmd = ['podman', 'exec', '-i', 'gbrain-postgres', 'sh', '-c',
           'PGOPTIONS="-c default_transaction_read_only=on" exec psql -XAtq '
           '-v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"']
    data = subprocess.run(cmd, input=sql.encode(), capture_output=True, check=True).stdout
    with path.open("xb") as f:
        f.write(data)


def document(row):
    _, _, title, mode, source, text = row
    if mode not in (None, 'none', 'title'):
        raise ValueError("unsupported contextual retrieval mode")
    title = " ".join(re.sub("</context>", "", title or "", flags=re.I).split())[:300]
    if title and mode == 'title' and source != 'fenced_code':
        return f"<context>{title}\n</context>\n{text}"
    return text


def check_headroom(min_gib=5):
    available = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
    if available < min_gib * 1024**2 or not "00:45" <= time.strftime("%H:%M") < "23:50":
        raise RuntimeError("low headroom or nightly window")


def request(route, body=None):
    req = urllib.request.Request(BASE + route, None if body is None else json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with HTTP.open(req, timeout=150) as response:
        return json.load(response)


@contextmanager
def server(args, model, ctx):
    check_headroom(16 if ctx > 8192 else 5)
    binary = args.server.resolve()
    command = [str(binary), "-m", str(args.models / model.file), "--alias", "local",
               "--host", "127.0.0.1", "--port", str(PORT), "--embedding", "--pooling",
               model.pooling, "-ngl", "99", "-c", str(ctx), "-b", str(ctx),
               "-ub", str(ctx), "-np", "1", "-t", "4", "-tb", "4"]
    env = {"PATH": os.environ["PATH"], "HOME": str(Path.home()),
           "LD_LIBRARY_PATH": str(binary.parent)}
    proc = subprocess.Popen(["nice", "-n", "12", *command], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(240):
            if proc.poll() is not None:
                raise RuntimeError(f"server exited {proc.returncode}")
            try:
                if request("/health").get("status") == "ok":
                    break
            except urllib.error.URLError:
                pass
            time.sleep(.25)
        else:
            raise TimeoutError("llama-server startup")
        root = Path(f"/proc/{proc.pid}")
        sockets = {os.readlink(fd) for fd in (root / "fd").iterdir() if fd.is_symlink()}
        if not any(line.split()[1:2] == [f"0100007F:{PORT:04X}"] and line.split()[3] == "0A"
                   and f"socket:[{line.split()[9]}]" in sockets
                   for line in (root / "net/tcp").read_text().splitlines()[1:]):
            raise RuntimeError("server does not own the listener")
        yield root
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def counters(root):
    status = (root / "status").read_text()
    row = {key: int(status.split(key + ":")[1].split()[0]) for key in ("VmRSS", "VmHWM")}
    clients = {}
    for fd in (root / "fdinfo").iterdir():
        try:
            fields = dict(re.findall(r'^(drm-[-\w]+):\s+(\d+)', fd.read_text(), re.M))
        except FileNotFoundError:
            continue
        if 'drm-client-id' in fields:
            clients[fields['drm-client-id']] = fields
    for key in ('drm-resident-gtt', 'drm-resident-vram', 'drm-engine-compute'):
        row[key] = sum(int(c.get(key, 0)) for c in clients.values())
    if not row['drm-resident-vram'] + row['drm-resident-gtt']:
        raise RuntimeError("missing GPU counters")
    return row


def embed(items, model):
    check_headroom()
    start = time.monotonic()
    response = request("/v1/embeddings", {"input": items, "model": "local",
                                          "encoding_format": "float"})
    elapsed = time.monotonic() - start
    data = sorted(response["data"], key=lambda v: v["index"])
    vectors = np.asarray([v["embedding"] for v in data], dtype=np.float32)
    tokens = response["usage"]["prompt_tokens"]
    if ([v["index"] for v in data] != list(range(len(items)))
            or vectors.shape != (len(items), model.dims) or not np.isfinite(vectors).all()
            or np.any(np.linalg.norm(vectors, axis=1) == 0) or tokens < len(items)):
        raise ValueError("invalid embedding response")
    return vectors, dict(seconds=elapsed, tokens=tokens, inputs=len(items))


def encode(items, model, root):
    batches, vectors = [], []
    for start in range(0, len(items), 32):
        values, stats = embed(items[start:start+32], model)
        vectors.append(values)
        batches.append(stats | counters(root))
    return np.vstack(vectors), batches


def normalize(x, dims, storage):
    x = x[:, :dims]
    if storage == "halfvec":
        x = x.astype(np.float16).astype(np.float32)
    elif storage == "int8":
        scale = 127 / np.max(np.abs(x), axis=1, keepdims=True)
        x = np.rint(x * scale).astype(np.int8).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def ranks(scores, pages, targets):
    if not set(targets) <= set(pages):
        raise ValueError("missing target page")
    return [list(dict.fromkeys(pages[np.argsort(-row, kind="stable")])).index(target) + 1
            for row, target in zip(scores, targets, strict=True)]


def metrics(values):
    r = np.asarray(values)
    return np.where(r <= 10, 1 / np.log2(1+r), 0), (r <= 5).astype(float)


def quality(args, model, root):
    with QUERIES.open() as f:
        queries = list(csv.DictReader(f, delimiter="\t"))
    rows = [json.loads(line) for line in args.snapshot.read_bytes().splitlines()]
    pages = np.array([row[0] for row in rows])
    targets = [int(q["page"]) for q in queries]
    if not set(targets) <= set(pages):
        raise ValueError("snapshot lacks target pages")
    texts = [document(row) for row in rows]
    lengths = [len(request("/tokenize", dict(content=s, add_special=True))["tokens"]) for s in texts]
    ctx = min(model.limit, args.context)
    clipped = 0
    for i, length in enumerate(lengths):
        if length > ctx:
            clipped += 1
            tokens = request("/tokenize", dict(content=texts[i], add_special=False))["tokens"]
            texts[i] = request("/detokenize", dict(tokens=tokens[:ctx-4]))["content"]
            lengths[i] = len(request("/tokenize", dict(content=texts[i], add_special=True))["tokens"])
    print(len(rows), "chunks,", clipped, "clipped,", sum(lengths), "tokens", flush=True)
    embed(["warmup"], model)
    docs, batches = encode(texts, model, root)
    if sum(b["tokens"] for b in batches) != sum(lengths):
        raise ValueError("document token usage mismatch")
    scores, times = {}, {}
    for name, prefix in [("raw", ""), ("instruct", INSTRUCT), ("task", TASK)]:
        q, times[name] = encode([prefix + item["query"] for item in queries], model, root)
        for d in dict.fromkeys([model.dims, min(1024, model.dims), 512, 128]):
            for storage in ("vector", "halfvec", "int8"):
                sim = normalize(q, d, storage) @ normalize(docs, d, storage).T
                scores[f"{name}/{d}/{storage}"] = ranks(sim, pages, targets)
    return dict(chunks=len(rows), pages=len(set(pages)), clipped=clipped, max_tokens=max(lengths),
                batches=batches, queries=times, ranks=scores)


def profile(model, ctx, root):
    embed(["warmup"], model)
    samples = []
    for repeat in range(5):
        for length in (32, ctx - 8):
            word = [" camera", " robot", " data", " map", " time"][repeat]
            text = word * length
            count = len(request("/tokenize", dict(content=text, add_special=True))["tokens"])
            text = word * (2 * length - count)
            before = counters(root)
            _, stats = embed([text], model)
            after = counters(root)
            if stats["tokens"] != length:
                raise ValueError("unexpected token count")
            gpu = after["drm-engine-compute"] - before["drm-engine-compute"]
            samples.append(stats | after | dict(gpu_ns=gpu))
    return dict(samples=samples)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "quality", "profile"])
    parser.add_argument("--snapshot", type=Path, default=Path(".cache/gbrain.jsonl"))
    parser.add_argument("--models", type=Path, default=Path.home()/".cache/gbrain-embeddings-astra")
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--server", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "export":
        args.snapshot.parent.mkdir(exist_ok=True, parents=True)
        export(args.snapshot)
        return
    if not (args.model and args.server and args.output):
        parser.error("supply --model, --server and --output")
    model = MODELS[args.model]
    if args.context < 512:
        parser.error("use a context of at least 512")
    weight = args.models / model.file
    ctx = min(model.limit, args.context)
    record = dict(model=args.model, context=ctx, bytes=weight.stat().st_size,
                  gguf=digest(weight), server=digest(args.server), load=os.getloadavg())
    with args.output.open("x") as out:
        with server(args, model, ctx) as root:
            if args.action == "quality":
                record.update(snapshot=digest(args.snapshot), questions=digest(QUERIES))
                record.update(quality(args, model, root))
            else:
                record.update(profile(model, ctx, root))
        json.dump(record, out, indent=1)
        out.write("\n")


if __name__ == "__main__":
    main()
