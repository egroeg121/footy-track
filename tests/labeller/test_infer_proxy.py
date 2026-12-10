"""The labeller's /infer reverse proxy (desktop primary, merlin CPU fallback), against fake upstreams."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

from footy_track.inference.jobs import JobRunner, fake_detector_factory
from footy_track.inference.web.app import create_app
from footy_track.labeller import infer_proxy

VIDEO = bytes(range(256)) * 40  # 10240 bytes


def _fake_upstream(tag: str, jobs: dict[str, dict]) -> FastAPI:
    up = FastAPI()
    seen: dict = {"config_hits": 0, "created_on": []}
    up.state.seen = seen

    @up.get("/infer", response_class=HTMLResponse)
    async def page():
        return f"<html><body><h1>Inference {tag}</h1></body></html>"

    @up.get("/infer/api/config")
    async def config():
        seen["config_hits"] += 1
        return {"tag": tag}

    @up.get("/infer/api/heldout")
    async def heldout(request: Request):
        seen["headers"] = dict(request.headers)
        seen["query"] = request.url.query
        resp = JSONResponse({"matches": ["a", "b"], "tag": tag})
        resp.set_cookie("footy_token", "x")
        return resp

    @up.get("/infer/api/jobs")
    async def list_jobs():
        return list(jobs.values())

    @up.get("/infer/api/jobs/{jid}")
    async def get_job(jid: str):
        if jid not in jobs:
            raise HTTPException(404, "Not found.")
        return jobs[jid]

    @up.get("/infer/api/jobs/{jid}/overlay.mp4")
    async def video(jid: str, request: Request):
        if jid not in jobs:
            raise HTTPException(404, "Not found.")
        rng = request.headers.get("range")
        headers = {"Accept-Ranges": "bytes"}
        if rng:
            start, _, end = rng.removeprefix("bytes=").partition("-")
            s, e = int(start), int(end) if end else len(VIDEO) - 1
            headers["Content-Range"] = f"bytes {s}-{e}/{len(VIDEO)}"
            return Response(VIDEO[s : e + 1], 206, headers, media_type="video/mp4")
        return Response(VIDEO, 200, headers, media_type="video/mp4")

    @up.post("/infer/api/jobs", status_code=201)
    async def upload(request: Request):
        n = 0
        async for chunk in request.stream():
            n += len(chunk)
        jid = f"{tag}-new{len(seen['created_on'])}"
        jobs[jid] = {"id": jid, "created": 100.0 + len(jobs)}
        seen["created_on"].append(jid)
        return {"id": jid, "bytes": n, "ctype": request.headers.get("content-type")}

    @up.post("/infer/api/jobs/{jid}/rerun", status_code=201)
    async def rerun(jid: str):
        if jid not in jobs:
            raise HTTPException(404, "Not found.")
        nid = f"{tag}-rerun{len(seen['created_on'])}"
        jobs[nid] = {"id": nid, "created": 200.0 + len(jobs), "rerun_of": jid}
        seen["created_on"].append(nid)
        return {"id": nid, "rerun_of": jid}

    return up


class _Net(httpx.AsyncBaseTransport):
    """Routes by host to a fake app; a host in ``down`` refuses connections."""

    def __init__(self, apps: dict[str, FastAPI]):
        self.apps = {h: httpx.ASGITransport(app=a) for h, a in apps.items()}
        self.down: set[str] = set()

    async def handle_async_request(self, request):
        if request.url.host in self.down:
            raise httpx.ConnectError("refused")
        return await self.apps[request.url.host].handle_async_request(request)


@pytest.fixture
def net(client, monkeypatch):
    infer_proxy._health.clear()
    infer_proxy._owner.clear()
    gpu = _fake_upstream("gpu", {"g1": {"id": "g1", "created": 10.0}})
    cpu = _fake_upstream("cpu", {"c1": {"id": "c1", "created": 20.0}})
    n = _Net({"gpu": gpu, "cpu": cpu})
    n.gpu, n.cpu = gpu, cpu
    monkeypatch.setattr(infer_proxy, "get_client", lambda: httpx.AsyncClient(transport=n))
    monkeypatch.setenv("FOOTY_INFER_UPSTREAM", "http://gpu")
    monkeypatch.setenv("FOOTY_INFER_FALLBACK", "http://cpu")
    n.client = client
    return n


def test_primary_up_serves_page_and_json_with_headers(net):
    c = net.client
    r = c.get("/infer")
    assert r.status_code == 200 and "Inference gpu" in r.text
    assert "/infer-proxy/banner.js" in r.text  # page gets the banner script
    r = c.get("/infer/api/heldout?x=1", headers={"X-Footy-Token": "tok", "Connection": "keep-alive"})
    assert r.json()["tag"] == "gpu"
    seen = net.gpu.state.seen
    assert seen["query"] == "x=1" and seen["headers"]["x-footy-token"] == "tok"
    assert "footy_token=x" in r.headers["set-cookie"]


def test_range_request_gives_206(net):
    r = net.client.get("/infer/api/jobs/g1/overlay.mp4", headers={"Range": "bytes=100-199"})
    assert r.status_code == 206
    assert r.headers["content-range"] == f"bytes 100-199/{len(VIDEO)}"
    assert r.headers["accept-ranges"] == "bytes"
    assert r.headers["content-length"] == "100"
    assert r.content == VIDEO[100:200]
    full = net.client.get("/infer/api/jobs/g1/overlay.mp4")
    assert full.status_code == 200 and full.content == VIDEO


def test_post_body_is_streamed_and_job_tagged(net):
    payload = b"x" * (1 << 20)
    r = net.client.post("/infer/api/jobs?name=a.mp4", content=payload, headers={"Content-Type": "video/mp4"})
    assert r.status_code == 201
    assert r.json()["bytes"] == len(payload) and r.json()["ctype"] == "video/mp4"
    assert r.json()["backend"] == "desktop-gpu"


def test_primary_down_sends_new_job_to_fallback(net):
    net.down.add("gpu")
    r = net.client.post("/infer/api/jobs?name=a.mp4", content=b"abc")
    assert r.status_code == 201 and r.json()["backend"] == "merlin-cpu"
    assert net.cpu.state.seen["created_on"] and not net.gpu.state.seen["created_on"]
    page = net.client.get("/infer")
    assert "Inference cpu" in page.text
    st = net.client.get("/infer-proxy/status").json()
    assert st["active"] == "merlin-cpu" and st["fallback_active"] is True


def test_stale_health_cache_still_falls_back_on_connect_error(net):
    assert net.client.get("/infer-proxy/status").json()["active"] == "desktop-gpu"  # caches "up"
    net.down.add("gpu")  # desktop dies inside the cache window
    r = net.client.post("/infer/api/jobs?name=a.mp4", content=b"abc")
    assert r.status_code == 201 and r.json()["backend"] == "merlin-cpu"


def test_existing_fallback_job_found_when_primary_up(net):
    r = net.client.get("/infer/api/jobs/c1")  # primary answers 404, fallback owns it
    assert r.status_code == 200 and r.json()["backend"] == "merlin-cpu"
    assert net.client.get("/infer/api/jobs/c1/overlay.mp4", headers={"Range": "bytes=0-9"}).status_code == 206
    assert net.client.get("/infer/api/jobs/g1").json()["backend"] == "desktop-gpu"
    assert net.client.get("/infer/api/jobs/nope").status_code == 404


def test_job_owner_down_is_an_error_not_a_wrong_answer(net):
    net.client.get("/infer/api/jobs/g1")  # remember the owner
    net.down.add("gpu")
    r = net.client.get("/infer/api/jobs/g1")
    assert r.status_code == 503 and "offline" in r.json()["detail"]


def test_list_merges_both_and_survives_one_down(net):
    jobs = net.client.get("/infer/api/jobs").json()
    assert [(j["id"], j["backend"]) for j in jobs] == [("c1", "merlin-cpu"), ("g1", "desktop-gpu")]
    net.down.add("cpu")
    jobs = net.client.get("/infer/api/jobs").json()
    assert [(j["id"], j["backend"]) for j in jobs] == [("g1", "desktop-gpu")]


def test_both_down_gives_503_message(net):
    net.down |= {"gpu", "cpu"}
    r = net.client.get("/infer", headers={"Accept": "text/html"})
    assert r.status_code == 503 and "Inference box (desktop) is offline" in r.text
    r = net.client.get("/infer/api/heldout")
    assert r.status_code == 503 and r.json()["detail"].startswith("Inference box (desktop) is offline")
    assert net.client.get("/infer/api/jobs").status_code == 503


def test_fallback_disabled_primary_down(net, monkeypatch):
    monkeypatch.setenv("FOOTY_INFER_FALLBACK", "off")
    net.down.add("gpu")
    r = net.client.get("/infer/api/heldout")
    assert r.status_code == 503 and r.json()["detail"] == "Inference box (desktop) is offline"


def test_health_check_is_cached(net, monkeypatch):
    t = [1000.0]
    monkeypatch.setattr(infer_proxy, "_now", lambda: t[0])
    for _ in range(5):
        net.client.get("/infer/api/heldout")
    assert net.gpu.state.seen["config_hits"] == 1
    t[0] += infer_proxy.HEALTH_TTL_S + 1
    net.client.get("/infer/api/heldout")
    assert net.gpu.state.seen["config_hits"] == 2


def test_upstream_redirect_not_followed_and_rewritten(net, monkeypatch):
    class Redirecting(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            if request.url.path == "/infer/api/config":
                return httpx.Response(200, json={})
            return httpx.Response(307, headers={"Location": "http://gpu/"}, stream=httpx.ByteStream(b""))

    monkeypatch.setattr(infer_proxy, "get_client", lambda: httpx.AsyncClient(transport=Redirecting()))
    r = net.client.get("/infer/old", follow_redirects=False)
    assert r.status_code == 307 and r.headers["location"] == "/infer"
    assert infer_proxy._rewrite_location("https://other/x", ["http://gpu"]) == "https://other/x"
    assert infer_proxy._rewrite_location("/infer/x", ["http://gpu"]) == "/infer/x"


def test_banner_script_served(net):
    r = net.client.get("/infer-proxy/banner.js")
    assert r.status_code == 200 and "merlin CPU" in r.text


def test_pitch_view_assets_pass_through_the_proxy(net, tmp_path):
    """The 3D pitch view loads its scripts from /infer/static/... (vendored three.js, no CDN): they must come through."""
    runner = JobRunner(tmp_path / "jobs", detector_factory=fake_detector_factory, start_worker=False)
    net.apps["gpu"] = httpx.ASGITransport(app=create_app(runner))  # the real inference app as the primary
    c = net.client
    page = c.get("/infer/jobs/abcdef012345")
    assert page.status_code == 200 and "/infer/static/pitch.js" in page.text
    for path in ("pitch.js", "vendor/three.min.js", "vendor/OrbitControls.js"):
        r = c.get(f"/infer/static/{path}")
        assert r.status_code == 200 and len(r.content) > 1000, path
    direct = (Path(infer_proxy.__file__).parents[1] / "inference" / "web" / "vendor" / "three.min.js").read_bytes()
    assert c.get("/infer/static/vendor/three.min.js").content == direct


def test_home_card_links_to_relative_infer(client, monkeypatch):
    monkeypatch.delenv("FOOTY_INFER_URL", raising=False)
    html = client.get("/").text
    assert 'card.href = "/infer"' in html
    assert ":8080" not in html
    assert client.get("/api/links").json() == {"inference_url": None}
    monkeypatch.setenv("FOOTY_INFER_URL", "http://gpu:8080/infer")
    assert client.get("/api/links").json() == {"inference_url": "http://gpu:8080/infer"}


def test_rerun_goes_to_the_source_jobs_owner_and_registers_the_new_job(net):
    # c1 lives on the merlin fallback while the desktop is up: the rerun must land there,
    # because that is where the input is, and the new job must then be routed back there.
    r = net.client.post("/infer/api/jobs/c1/rerun?calibrate=1")
    assert r.status_code == 201
    body = r.json()
    assert body["backend"] == "merlin-cpu" and body["rerun_of"] == "c1"
    assert net.cpu.state.seen["created_on"] == [body["id"]] and not net.gpu.state.seen["created_on"]
    assert net.client.get(f"/infer/api/jobs/{body['id']}").json()["backend"] == "merlin-cpu"
    # desktop-owned source -> desktop, even though a second call remembers the owner
    r2 = net.client.post("/infer/api/jobs/g1/rerun")
    assert r2.status_code == 201 and r2.json()["backend"] == "desktop-gpu"


def test_rerun_of_job_on_offline_owner_is_503_and_unknown_is_404(net):
    net.client.get("/infer/api/jobs/g1")  # remember the owner
    net.down.add("gpu")
    r = net.client.post("/infer/api/jobs/g1/rerun")
    assert r.status_code == 503 and not net.cpu.state.seen["created_on"]  # no silent re-run elsewhere
    net.down.clear()
    assert net.client.post("/infer/api/jobs/nope/rerun").status_code == 404
