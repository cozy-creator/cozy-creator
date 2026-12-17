"""e2e/cli/egress.sh's client of the local machine (xs-196 D): requests as any client holding the machine's authorization
sends them, past Calcifer's own checks, each run's refusal or outcome written to OUT as JSON.

  egress.py models PEM ADDRESS FINGERPRINT OUT REDIRECT SECRET   model sources: a machine path, an added path, the
                                                                 metadata address, a redirect to it, a presigned 404
  egress.py media PEM ADDRESS FINGERPRINT OUT PACKAGE NAME=FILE…  each FILE as the clip of PACKAGE's `probe`, sent as
                                                                 video/mp4 (Calcifer's own sniff never sees it)
"""

import base64
import hashlib
import http.client
import json
import os
import ssl
import sys
import time

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import load_pem_private_key

command, pem, address, fingerprint, out, *rest = sys.argv[1:]
raw_key = load_pem_private_key(open(pem, "rb").read(), None)
assert isinstance(raw_key, Ed25519PrivateKey), f"{pem} is no Ed25519 key"
key: Ed25519PrivateKey = raw_key
host, port = address.split("://")[-1].rsplit(":", 1)
tls = ssl.create_default_context()
tls.check_hostname, tls.verify_mode = False, ssl.CERT_NONE


def b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def connect(timeout: int = 60) -> http.client.HTTPSConnection:
    connection = http.client.HTTPSConnection(host.strip("[]"), int(port), context=tls, timeout=timeout)
    connection.connect()
    peer = connection.sock.getpeercert(binary_form=True)
    assert isinstance(peer, bytes), f"{address} presents no certificate"
    leaf = hashlib.sha256(peer).hexdigest()
    assert leaf == fingerprint.removeprefix("sha256:"), f"{address} presents the leaf {leaf}, not {fingerprint}"
    return connection


def mint_cap() -> str:
    grant = json.dumps({"m": fingerprint, "a": "machine", "e": int(time.time()) + 300,
                        "k": b64(hashlib.sha256(key.public_key().public_bytes_raw()).digest()[:16])}).encode()
    domain = b"cozy-capability/1\0"  # api::machine::capability's DOMAIN, then the grant
    return f"{b64(grant)}.{b64(key.sign(domain + grant))}"


pair_token = os.environ.get("COZY_E2E_PAIR_TOKEN", "")
if pair_token:
    raw_token = pair_token.strip().removeprefix("cozy-pair://v1/")
    data = json.loads(base64.urlsafe_b64decode(raw_token + "=" * (-len(raw_token) % 4)))
    secret_bytes = base64.urlsafe_b64decode(data["secret"] + "=" * (-len(data["secret"]) % 4))
    payload = b"cozy-pair-claim/1\0" + data["worker_id"].encode() + b"\0" + data["fp"].encode() + b"\0" + secret_bytes
    claim_body = json.dumps({
        "secret": data["secret"],
        "public_key": b64(key.public_key().public_bytes_raw()),
        "device_name": "e2e-egress",
        "signature": b64(key.sign(payload)),
    }).encode()
    connection = connect()
    connection.request("POST", "/v1/pair/claim", body=claim_body,
                       headers={"content-type": "application/json", "content-length": str(len(claim_body))})
    claim_resp = connection.getresponse()
    claim_raw = claim_resp.read()
    assert claim_resp.status == 200, f"POST /v1/pair/claim: {claim_resp.status} {claim_raw[:300]!r}"


def call(method: str, path: str, body: bytes = b"") -> tuple[int, bytes]:
    connection = connect()
    connection.request(method, path, body=body, headers={"content-length": str(len(body)), "authorization": f"Cozy-Cap {mint_cap()}"})
    answer = connection.getresponse()
    return answer.status, answer.read()


def put(data: bytes) -> str:
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    status, body = call("PUT", f"/v1/objects/{digest}", data)
    assert status < 300, f"PUT /v1/objects/{digest}: {status} {body[:300]!r}"
    return digest


def outcome(run: str) -> dict[str, object]:
    """The run's outcome, read from its event stream."""
    connection = connect(timeout=900)
    connection.request("GET", f"/v1/runs/{run}/events", headers={"authorization": f"Cozy-Cap {mint_cap()}", "accept": "text/event-stream"})
    answer, event = connection.getresponse(), ""
    for raw in answer:
        line = raw.decode().rstrip("\n")
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:") and event == "outcome":
            said: dict[str, object] = json.loads(line[5:])["event"]["outcome"]
            return said
    return {"status": "no outcome"}


def batch(specs: dict[str, dict[str, object]]) -> dict[str, object]:
    """Each spec sent as one run; its refusal, or the outcome it came to."""
    stamp, said = time.time_ns(), dict[str, object]()
    runs = [{"id": f"e2e-egress-{name}-{stamp}", "spec": spec} for name, spec in specs.items()]
    status, body = call("POST", "/v1/runs/batch", json.dumps({"runs": runs}).encode())
    assert status == 200, f"POST /v1/runs/batch: {status} {body[:300]!r}"
    for name, admitted in zip(specs, json.loads(body)["runs"]):
        said[name] = {"refusal": admitted["refusal"]} if admitted.get("refusal") else {"outcome": outcome(f"e2e-egress-{name}-{stamp}")}
        print(f"{name}: {json.dumps(said[name])[:400]}")
    return said


if command == "models":
    redirect, secret = rest

    def warm(*models: dict[str, str]) -> dict[str, object]:
        return {"kind": "warm", "models": list(models)}

    said = batch({
        "path": warm({"parameter": "model", "source": "/etc/hostname"}),
        "added": warm({"parameter": "model", "source": "hf://cozy-e2e/none"}, {"parameter": "add:transformer/notes.txt", "source": "/etc/hostname"}),
        "metadata": warm({"parameter": "model", "source": "https://169.254.169.254/latest/meta-data/model.safetensors"}),
        "redirect": warm({"parameter": "model", "source": f"{redirect}/model.safetensors"}),
        "presigned": warm({"parameter": "model", "source": f"{redirect}/missing.safetensors?X-Amz-Signature={secret}"}),
    })
elif command == "media":
    package, *inputs = rest
    files: list[dict[str, object]] = []
    for root, dirs, names in os.walk(package):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
        for name in sorted(n for n in names if not n.startswith(".")):
            path = os.path.join(root, name)
            data = open(path, "rb").read()
            files.append({"name": os.path.relpath(path, package), "digest": put(data), "length": len(data)})
    manifest = put(json.dumps({"package": "local/e2e-clip", "release": "0.1.0", "files": files, "project": ""}).encode())
    specs: dict[str, dict[str, object]] = {}
    for named in inputs:
        name, path = named.split("=", 1)
        data = open(path, "rb").read()
        digest = put(data)
        specs[name] = {"kind": "call", "source": {"local": {"manifest": manifest}}, "entrypoint": "probe", "payload": {"clip": digest},
                       "inputs": [{"field": "clip", "digest": digest, "length": len(data), "media_type": "video/mp4", "order": 0}]}
    said = batch(specs)
else:
    sys.exit(f"no command {command}")
open(out, "w").write(json.dumps(said))
