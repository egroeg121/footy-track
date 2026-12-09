"""The pitch view of the results page: static assets are local (no CDN), and the page wires them up."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from footy_track.inference import web
from footy_track.inference.web.app import create_app


def test_pitch_view_assets_are_served_locally(runner):
    client = TestClient(create_app(runner, max_upload_bytes=1024))
    for path in ("pitch.js", "vendor/three.min.js", "vendor/OrbitControls.js"):
        r = client.get(f"/infer/static/{path}")
        assert r.status_code == 200 and len(r.content) > 1000, path
    page = client.get("/infer/jobs/abcdef012345").text
    assert (
        "/infer/static/pitch.js" in page and "/infer/static/vendor/three.min.js" in page
    )
    assert (
        "http://" not in page and "https://" not in page
    )  # nothing from a CDN: works offline
    assert 'id="pitch2d"' in page and 'id="pitch3d"' in page


def test_pitch_js_builds_no_absolute_urls():
    js = (Path(web.__file__).parent / "pitch.js").read_text()
    assert "http://" not in js and "https://" not in js
    # URLs come from job.html (API = /infer/api), so the labeller's /infer proxy prefix is kept
    assert "/infer/" not in js
