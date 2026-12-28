"""The reward host's clients: what a host that must not run customer code (the admin host, a validator) uses to
score rows and play examples. The reward host itself (``reliquary_envhub.host``) is not part of Catalyst.

Infrastructure failures (the host or its worker would not answer) raise ``RewardInfrastructureError``: a caller
never reads them as a zero score, and never faults a miner for them.
"""
from __future__ import annotations

from dataclasses import dataclass


class RewardInfrastructureError(RuntimeError):
    """The reward worker failed before answering; the request may be retried, never scored."""


@dataclass(frozen=True)
class ScoreResult:
    score: float | None
    error: str | None = None


def tls_context(cert: tuple[str, str] | None, ca: str | None):
    """The reward host's TLS as one SSLContext: httpx 0.28 drops ``cert`` when ``verify`` is a path."""
    import ssl

    if cert is None and ca is None:
        return True
    context = ssl.create_default_context(cafile=ca) if ca else ssl.create_default_context()
    if cert is not None:
        context.load_cert_chain(*cert)
    return context


class RemoteRewardClient:
    """``RewardClient``'s interface over a reward host. ``fresh`` asks for a new sandbox per call."""

    def __init__(self, base_url: str, image: str, *, fresh: bool = False, cert: tuple[str, str] | None = None,
                 ca: str | None = None, timeout_s: float = 900.0, transport=None) -> None:
        import httpx

        self._image, self._fresh = image, fresh
        self._http = httpx.Client(base_url=base_url.rstrip("/"), verify=tls_context(cert, ca),
                                  timeout=timeout_s, transport=transport)
        self.provenance = None

    def _post(self, path: str, payload: dict) -> dict:
        import httpx

        try:
            response = self._http.post(path, json={"image": self._image, "fresh": self._fresh, **payload})
        except httpx.HTTPError as exc:
            raise RewardInfrastructureError(f"reward_host_unreachable: {exc}") from exc
        if response.status_code == 503:
            raise RewardInfrastructureError(response.json().get("detail", "reward host failed"))
        if response.status_code != 200:
            raise RewardInfrastructureError(f"reward_host_refused: {response.status_code} {response.text[:300]}")
        return response.json()

    def score(self, items):
        results = self._post("/v1/score", {"items": list(items)})["results"]
        if len(results) != len(items):
            raise RewardInfrastructureError("reward_host_garbled: one result per item expected")
        return [ScoreResult(r.get("score"), r.get("error")) for r in results]

    def freeze_all(self, **_):
        body = self._post("/v1/freeze", {})
        return body["rows"], body["refused"]

    def declare_all(self, **_):
        body = self._post("/v1/declare", {})
        return body["tasks"], body["refused"]

    def close(self) -> None:
        self._http.close()


class RemoteEpisodes:
    """``Qualifier.episodes`` over a reward host's ``/v1/episode``."""

    def __init__(self, base_url: str, *, cert: tuple[str, str] | None = None, ca: str | None = None,
                 timeout_s: float = 3600.0, transport=None) -> None:
        import httpx

        self._http = httpx.Client(base_url=base_url.rstrip("/"), verify=tls_context(cert, ca), timeout=timeout_s,
                                  transport=transport)

    def run(self, image: str, declared: dict, script: str, *, env_id: str, grading: bytes | None = None):
        """``grading``: the version's grading files (a gzip tar), sent as ``grading_b64`` for the host to stage."""
        import base64

        import httpx

        body = {"image": image, "env_id": env_id, "declared": declared, "script": script}
        if grading is not None:
            body["grading_b64"] = base64.b64encode(grading).decode("ascii")
        try:
            response = self._http.post("/v1/episode", json=body)
        except httpx.HTTPError as exc:
            raise RewardInfrastructureError(f"reward_host_unreachable: {exc}") from exc
        if response.status_code != 200:
            raise RewardInfrastructureError(f"reward_host_refused: {response.status_code} {response.text[:300]}")
        body = response.json()
        return ScoreResult(body.get("score"), body.get("error"))


__all__ = ["RemoteEpisodes", "RemoteRewardClient", "RewardInfrastructureError", "ScoreResult"]
