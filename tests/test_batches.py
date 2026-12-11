"""Message Batches through the gateway: the same rules per request, charged at the batch price
when sent, settled to the real cost when results are read, and private to the caller."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from llm_gateway.app import create_app

from .conftest import KEY, policy

HEADERS = {"x-api-key": KEY, "anthropic-version": "2023-06-01", "x-valxel-component": "recover"}


class BatchUpstream:
    """A provider's batch API: accepts a batch, reports it ended, and serves JSON-lines results."""

    def __init__(self):
        self.sent = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST" and path == "/v1/messages/batches":
            body = json.loads(request.content)
            self.sent.append((dict(request.headers), body))
            return httpx.Response(200, json=self._batch("msgbatch_1", "in_progress"))
        if request.method == "GET" and path == "/v1/messages/batches/msgbatch_1":
            return httpx.Response(200, json=self._batch("msgbatch_1", "ended"))
        if request.method == "POST" and path == "/v1/messages/batches/msgbatch_1/cancel":
            return httpx.Response(200, json=self._batch("msgbatch_1", "canceling"))
        if path == "/v1/messages/batches/msgbatch_1/results":
            lines = [
                {
                    "custom_id": "u1",
                    "result": {
                        "type": "succeeded",
                        "message": {"usage": {"input_tokens": 1000, "output_tokens": 200}},
                    },
                },
                {
                    "custom_id": "u2",
                    "result": {"type": "errored", "error": {"type": "invalid_request_error"}},
                },
            ]
            return httpx.Response(200, content="\n".join(json.dumps(x) for x in lines).encode())
        return httpx.Response(404, json={"type": "error", "error": {"type": "not_found_error"}})

    @staticmethod
    def _batch(batch_id: str, status: str) -> dict:
        return {
            "id": batch_id,
            "type": "message_batch",
            "processing_status": status,
            "results_url": f"https://anthropic.test/v1/messages/batches/{batch_id}/results"
            if status == "ended"
            else None,
        }


@pytest.fixture
def batch_upstream():
    return BatchUpstream()


@pytest.fixture
def client(batch_upstream, monkeypatch):
    monkeypatch.setenv("T_ANTHROPIC", "sk-real")
    monkeypatch.setenv("T_OPENAI", "sk-openai")

    def make(pol=None):
        return TestClient(create_app(pol or policy(), transport=httpx.MockTransport(batch_upstream)))

    return make


def params(text="Hello", model="claude-sonnet-5-5", max_tokens=100):
    return {"model": model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": text}]}


def test_a_batch_goes_out_with_the_platform_key_and_results_come_back_through_the_gateway(
    client, batch_upstream
):
    with client() as c:
        res = c.post(
            "/v1/messages/batches",
            headers=HEADERS,
            json={
                "requests": [
                    {"custom_id": "u1", "params": params()},
                    {"custom_id": "u2", "params": params("Again")},
                ]
            },
        )
        assert res.status_code == 200 and res.json()["id"] == "msgbatch_1"
        headers, body = batch_upstream.sent[0]
        assert headers["x-api-key"] == "sk-real"
        assert [r["custom_id"] for r in body["requests"]] == ["u1", "u2"]

        status = c.get("/v1/messages/batches/msgbatch_1", headers=HEADERS).json()
        assert status["processing_status"] == "ended"
        # The SDK follows results_url; it must point at the gateway, which holds the provider key.
        assert status["results_url"] == "http://testserver/v1/messages/batches/msgbatch_1/results"

        results = c.get("/v1/messages/batches/msgbatch_1/results", headers=HEADERS)
        assert results.status_code == 200
        assert [json.loads(x)["custom_id"] for x in results.text.splitlines()] == ["u1", "u2"]
        assert (
            c.post("/v1/messages/batches/msgbatch_1/cancel", headers=HEADERS).json()["processing_status"]
            == "canceling"
        )


def test_every_request_in_a_batch_passes_the_same_rules(client, batch_upstream):
    with client(policy(data_class="payments")) as c:
        res = c.post(
            "/v1/messages/batches",
            headers={**HEADERS, "x-valxel-data-class": "payments"},
            json={
                "requests": [
                    {"custom_id": "ok", "params": params()},
                    {"custom_id": "card", "params": params("card 4111 1111 1111 1111")},
                ]
            },
        )
        assert res.status_code == 400 and "request card" in res.json()["error"]["message"]
        res = c.post(
            "/v1/messages/batches",
            headers=HEADERS,
            json={"requests": [{"custom_id": "a", "params": params(model="claude-opus-5-5")}]},
        )
        assert res.status_code == 403 and "request a" in res.json()["error"]["message"]
    assert batch_upstream.sent == []  # nothing went out


def test_a_batch_is_charged_at_the_batch_price_and_settled_to_the_real_cost(client):
    # One request's worst case is about $0.0017 at full price. Both are held and charged at half
    # price when sent ($0.0017 together). Reading the results settles u1 to its real cost,
    # (1000 x $3 + 200 x $15) / 1e6 x 0.5 = $0.003, and refunds u2, which errored.
    caller = policy().callers["intake-agent"].model_dump() | {"budget_usd_per_day": 0.004}
    with client(policy(callers={"intake-agent": caller})) as c:
        res = c.post(
            "/v1/messages/batches",
            headers=HEADERS,
            json={
                "requests": [
                    {"custom_id": "u1", "params": params()},
                    {"custom_id": "u2", "params": params("Again")},
                ]
            },
        )
        assert res.status_code == 200
        c.get("/v1/messages/batches/msgbatch_1/results", headers=HEADERS)
        c.get("/v1/messages/batches/msgbatch_1/results", headers=HEADERS)  # a second read settles nothing
        # $0.003 spent: a call that could cost $0.0017 no longer fits the $0.004 budget.
        res = c.post("/v1/messages", headers=HEADERS, json=params())
        assert res.status_code == 429 and "0.0030" in res.json()["error"]["message"]


def test_batches_are_private_to_their_caller_and_refuse_sessions_and_duplicates(client):
    with client() as c:
        c.post(
            "/v1/messages/batches",
            headers=HEADERS,
            json={"requests": [{"custom_id": "u1", "params": params()}]},
        )
        assert (
            c.get("/v1/messages/batches/msgbatch_1", headers={**HEADERS, "x-api-key": "other"}).status_code
            == 401
        )
        assert c.get("/v1/messages/batches/msgbatch_9", headers=HEADERS).status_code == 404
        res = c.post(
            "/v1/messages/batches", headers={**HEADERS, "x-api-key": "vxs_fake"}, json={"requests": []}
        )
        assert res.status_code in (400, 401)
        res = c.post(
            "/v1/messages/batches",
            headers=HEADERS,
            json={
                "requests": [
                    {"custom_id": "x", "params": params()},
                    {"custom_id": "x", "params": params()},
                ]
            },
        )
        assert res.status_code == 400 and "unique" in res.json()["error"]["message"]
        res = c.post(
            "/v1/messages/batches",
            headers=HEADERS,
            json={
                "requests": [
                    {"custom_id": "s", "params": params() | {"stream": True}},
                ]
            },
        )
        assert res.status_code == 400


def test_a_batch_to_a_provider_without_batches_is_refused(client, batch_upstream):
    with client() as c:
        res = c.post(
            "/v1/messages/batches",
            headers=HEADERS,
            json={
                "requests": [
                    {"custom_id": "g", "params": params(model="gpt-5")},
                ]
            },
        )
    assert res.status_code in (400, 403)
    assert batch_upstream.sent == []
