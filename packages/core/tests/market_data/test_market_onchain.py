"""Offline tests for the read-only on-chain adapter. Every RPC goes through a fake ``post``."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from collections.abc import Callable, Mapping
from decimal import Decimal
from typing import Any

import pytest

from quant_os_core.execution.amm import tick_to_sqrt_price_x96, v2_get_amount_out
from quant_os_core.market_data import onchain
from quant_os_core.market_data.onchain import (
    NATIVE_SYMBOL,
    READ_METHODS,
    Chain,
    Erc20Reader,
    EvmRpc,
    RpcError,
    UniswapV2Reader,
    UniswapV3Reader,
    checksum_address,
    decode_address,
    decode_bool,
    decode_int,
    decode_string,
    decode_uint,
    decode_uint256,
    decode_words,
    encode_address,
    encode_call,
    encode_int256,
    encode_string,
    encode_uint256,
    function_selector,
    gas_model,
    keccak256,
    redact_url,
    urllib_post,
    verify_chain,
)

SECRET_URL = "https://eth.example-rpc.io/v2/SUPERSECRETKEY123?apikey=ALSOSECRET"
PAIR = "0x5aAeb6053F3E94C9b9A09f33669435E7Ef1BeAed"
TOKEN0 = "0xfB6916095ca1df60bB79Ce92cE3Ea74c37c5d359"
TOKEN1 = "0xdbF03B407c01E7cD3CBea99509d93f8DDDC8C6FB"
OWNER = "0xD1220A0cf47c7B9Be7A2E6BA89F429762e7b9aDb"


def word(value: int) -> str:
    return f"{value % (1 << 256):064x}"


def result_of(*values: int) -> str:
    return "0x" + "".join(word(v) for v in values)


class FakeNode:
    """Records every request and answers from canned results.

    ``results`` maps a method to its result; ``calls`` maps ``(contract, calldata)`` to the
    ``eth_call`` result. ``reply`` overrides the whole raw response when set.
    """

    def __init__(
        self,
        results: Mapping[str, Any] | None = None,
        calls: Mapping[tuple[str, str], str] | None = None,
        reply: Callable[[dict[str, Any]], bytes] | None = None,
    ) -> None:
        self.results = dict(results or {})
        self.calls = {(addr.lower(), data): res for (addr, data), res in (calls or {}).items()}
        self.reply = reply
        self.requests: list[dict[str, Any]] = []
        self.urls: list[str] = []
        self.headers: list[Mapping[str, str]] = []

    def __call__(self, url: str, body: bytes, headers: Mapping[str, str]) -> bytes:
        request = json.loads(body)
        self.requests.append(request)
        self.urls.append(url)
        self.headers.append(headers)
        if self.reply is not None:
            return self.reply(request)
        if request["method"] == "eth_call":
            target = request["params"][0]
            result: Any = self.calls[(target["to"].lower(), target["data"])]
        else:
            result = self.results[request["method"]]
        return json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}).encode()


def rpc_with(node: FakeNode) -> EvmRpc:
    return EvmRpc(SECRET_URL, post=node)


def call_key(contract: str, signature: str, *words: str) -> tuple[str, str]:
    return contract, encode_call(signature, *words)


# ---------------------------------------------------------------------------------------------
# Allowlist and JSON-RPC handling
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method",
    [
        "eth_sendRawTransaction",
        "eth_sendTransaction",
        "eth_sign",
        "eth_signTransaction",
        "eth_signTypedData_v4",
        "personal_sign",
        "personal_unlockAccount",
        "eth_accounts",
        "debug_traceTransaction",
        "",
    ],
)
def test_write_and_unknown_methods_are_refused_before_any_io(method: str) -> None:
    node = FakeNode()
    with pytest.raises(PermissionError, match="read-only allowlist"):
        rpc_with(node).call(method, ["0xdeadbeef"])
    assert node.requests == []


def test_non_string_method_is_refused() -> None:
    node = FakeNode()
    with pytest.raises(PermissionError):
        rpc_with(node).call(123)  # type: ignore[arg-type]
    assert node.requests == []


def test_allowlist_is_read_only() -> None:
    assert all(m.startswith("eth_") for m in READ_METHODS)
    assert not any("send" in m or "sign" in m for m in READ_METHODS)


def test_request_body_is_valid_json_rpc_2() -> None:
    node = FakeNode(results={"eth_blockNumber": "0x10"})
    rpc = rpc_with(node)
    assert rpc.block_number() == 16
    assert rpc.block_number() == 16
    first, second = node.requests
    assert first == {"jsonrpc": "2.0", "id": 1, "method": "eth_blockNumber", "params": []}
    assert second["id"] == 2
    assert node.urls[0] == SECRET_URL
    assert node.headers[0]["Content-Type"] == "application/json"


def _reply(payload: Any) -> Callable[[dict[str, Any]], bytes]:
    return lambda request: json.dumps(payload).encode()


def test_rpc_error_object_raises_with_code() -> None:
    error = {"jsonrpc": "2.0", "id": 1, "error": {"code": -32000, "message": "execution reverted"}}
    with pytest.raises(RpcError, match="execution reverted") as info:
        rpc_with(FakeNode(reply=_reply(error))).chain_id()
    assert info.value.code == -32000


@pytest.mark.parametrize(
    "error",
    ["plain failure", {"code": "bad", "message": "x"}, {"code": True, "message": "x"}],
)
def test_rpc_error_without_int_code(error: Any) -> None:
    payload = {"jsonrpc": "2.0", "id": 1, "error": error}
    with pytest.raises(RpcError) as info:
        rpc_with(FakeNode(reply=_reply(payload))).chain_id()
    assert info.value.code is None


def test_rpc_error_message_echoing_the_url_is_redacted() -> None:
    payload = {"jsonrpc": "2.0", "id": 1, "error": {"code": 1, "message": f"bad {SECRET_URL}"}}
    with pytest.raises(RpcError) as info:
        rpc_with(FakeNode(reply=_reply(payload))).chain_id()
    assert "SUPERSECRETKEY123" not in str(info.value)


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        (b"not json", "not JSON"),
        (b"[1, 2]", "not a JSON-RPC 2.0"),
        (json.dumps({"jsonrpc": "1.0", "id": 1, "result": "0x1"}).encode(), "not a JSON-RPC"),
        (json.dumps({"jsonrpc": "2.0", "id": 99, "result": "0x1"}).encode(), "id does not match"),
        (json.dumps({"jsonrpc": "2.0", "id": 1}).encode(), "no result"),
    ],
)
def test_malformed_responses(raw: bytes, match: str) -> None:
    with pytest.raises(RpcError, match=match):
        rpc_with(FakeNode(reply=lambda request: raw)).chain_id()


def test_transport_error_redacts_url() -> None:
    def failing(url: str, body: bytes, headers: Mapping[str, str]) -> bytes:
        raise OSError(f"connection refused to {url}")

    rpc = EvmRpc(SECRET_URL, post=failing)
    with pytest.raises(RpcError) as info:
        rpc.chain_id()
    text = str(info.value)
    assert "SUPERSECRETKEY123" not in text
    assert "ALSOSECRET" not in text
    assert "https://eth.example-rpc.io/<redacted>" in text
    assert info.value.__cause__ is None
    assert "SUPERSECRETKEY123" not in repr(rpc)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (SECRET_URL, "https://eth.example-rpc.io/<redacted>"),
        ("https://user:pass@node.local:8545/x", "https://node.local/<redacted>"),
        ("no-scheme-here", "<redacted>"),
        ("http://[::1", "<redacted>"),
    ],
)
def test_redact_url(url: str, expected: str) -> None:
    assert redact_url(url) == expected


def test_url_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUANT_OS_EVM_RPC_URL", SECRET_URL)
    node = FakeNode(results={"eth_chainId": "0x1"})
    assert EvmRpc(post=node).chain_id() == 1
    assert node.urls == [SECRET_URL]


def test_custom_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_BASE_RPC", "http://127.0.0.1:8545")
    node = FakeNode(results={"eth_chainId": "0x2105"})
    assert EvmRpc(url_env="MY_BASE_RPC", post=node).chain_id() == Chain.BASE


def test_missing_url_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QUANT_OS_EVM_RPC_URL", raising=False)
    with pytest.raises(ValueError, match="QUANT_OS_EVM_RPC_URL"):
        EvmRpc(post=FakeNode())
    with pytest.raises(ValueError, match="no RPC URL"):
        EvmRpc("   ", post=FakeNode())


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ws://node/x", "ftp://node"])
def test_non_http_url_rejected_without_echo(url: str) -> None:
    with pytest.raises(ValueError, match="http or https") as info:
        EvmRpc(url, post=FakeNode())
    assert url not in str(info.value)


@pytest.mark.parametrize("timeout", [0, -1.0, True, "5"])
def test_bad_timeout(timeout: Any) -> None:
    with pytest.raises(ValueError, match="timeout"):
        EvmRpc(SECRET_URL, post=FakeNode(), timeout=timeout)


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        return self.payload


def test_default_post_uses_urllib_with_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class FakeOpener:
        def open(self, request: urllib.request.Request, timeout: float) -> _FakeResponse:
            seen["request"] = request
            seen["timeout"] = timeout
            body = json.loads(request.data)  # type: ignore[arg-type]
            reply = {"jsonrpc": "2.0", "id": body["id"], "result": "0x89"}
            return _FakeResponse(json.dumps(reply).encode())

    def fake_build_opener(*handlers: Any) -> FakeOpener:
        seen["handlers"] = handlers
        return FakeOpener()

    monkeypatch.setattr(urllib.request, "build_opener", fake_build_opener)
    assert EvmRpc(SECRET_URL, timeout=5).chain_id() == Chain.POLYGON
    assert seen["timeout"] == 5.0
    assert seen["request"].get_method() == "POST"
    assert seen["request"].full_url == SECRET_URL
    assert onchain._NoRedirect in seen["handlers"]


def test_urllib_post_caps_response_size_and_refuses_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class HugeOpener:
        def open(self, request: urllib.request.Request, timeout: float) -> _FakeResponse:
            return _FakeResponse(b"x" * (onchain.MAX_RESPONSE_BYTES + 1))

    monkeypatch.setattr(urllib.request, "build_opener", lambda *h: HugeOpener())
    with pytest.raises(ValueError, match="larger than"):
        urllib_post("https://node.example/", b"{}", {})
    assert onchain._NoRedirect().redirect_request() is None


@pytest.mark.parametrize(
    "url",
    [
        "https://user:SECRETKEY@rpc.example/",
        "https://rpc.example/v3/KEY ABC",
        "https://rpc.example/v3/KEY\x00",
        "http://[::1/",
    ],
)
def test_rpc_url_with_userinfo_whitespace_or_garbage_is_rejected(url: str) -> None:
    with pytest.raises(ValueError) as caught:
        EvmRpc(url)
    assert "SECRETKEY" not in str(caught.value) and "KEY ABC" not in str(caught.value)


def test_urllib_post_rejects_other_schemes() -> None:
    with pytest.raises(ValueError, match="http or https"):
        urllib_post("file:///etc/hosts", b"{}", {})


# ---------------------------------------------------------------------------------------------
# Typed wrappers
# ---------------------------------------------------------------------------------------------


def test_typed_wrappers() -> None:
    node = FakeNode(
        results={
            "eth_gasPrice": "0x3b9aca00",
            "eth_maxPriorityFeePerGas": "0x77359400",
            "eth_getBalance": "0xde0b6b3a7640000",
        }
    )
    rpc = rpc_with(node)
    assert rpc.gas_price_wei() == 10**9
    assert rpc.max_priority_fee_wei() == 2 * 10**9
    assert rpc.get_balance(OWNER.lower(), 19_000_000) == 10**18
    assert node.requests[-1]["params"] == [OWNER, hex(19_000_000)]


@pytest.mark.parametrize("value", ["12", "0x", "0xzz", 7, None])
def test_bad_hex_quantity(value: Any) -> None:
    with pytest.raises(ValueError, match="hex quantity"):
        rpc_with(FakeNode(results={"eth_chainId": value})).chain_id()


@pytest.mark.parametrize("block", [True, -1, "pending-ish"])
def test_bad_block_tag(block: Any) -> None:
    with pytest.raises(ValueError, match="block"):
        rpc_with(FakeNode()).get_balance(OWNER, block)


def test_eth_call_validation() -> None:
    rpc = rpc_with(FakeNode(reply=_reply({"jsonrpc": "2.0", "id": 1, "result": 5})))
    with pytest.raises(RpcError, match="not a hex string"):
        rpc.eth_call(PAIR, "0x0902f1ac")
    with pytest.raises(ValueError, match="valid hex"):
        rpc_with(FakeNode()).eth_call(PAIR, "0xnothex")


@pytest.mark.parametrize(
    ("count", "percentiles", "match"),
    [
        (True, (), "int"),
        (0, (), r"\[1, 1024\]"),
        (1025, (), r"\[1, 1024\]"),
        (5, (50, 10), "ascending"),
        (5, (101,), "ascending"),
    ],
)
def test_fee_history_validation(count: Any, percentiles: Any, match: str) -> None:
    node = FakeNode()
    with pytest.raises(ValueError, match=match):
        rpc_with(node).fee_history(count, "latest", percentiles)
    assert node.requests == []


def test_fee_history_result_must_be_object() -> None:
    with pytest.raises(RpcError, match="not an object"):
        rpc_with(FakeNode(results={"eth_feeHistory": []})).fee_history(1)


# ---------------------------------------------------------------------------------------------
# Keccak, selectors and EIP-55
# ---------------------------------------------------------------------------------------------


def test_keccak_known_vectors() -> None:
    empty = "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"
    assert keccak256(b"").hex() == empty
    fox = keccak256(bytearray(b"The quick brown fox jumps over the lazy dog")).hex()
    assert fox == "4d741b6f1eb29cb2a9b9911c82f56fa8d73b04959d3d9d222895df6c0b28aa15"
    assert keccak256(b"").hex() != hashlib.sha3_256(b"").hexdigest()


@pytest.mark.parametrize("length", [0, 1, 135, 136, 137, 271, 272, 600])
def test_sponge_matches_hashlib_sha3_across_block_boundaries(length: int) -> None:
    # Same permutation and absorb, FIPS 202 domain byte: checks multi-block inputs.
    data = bytes(range(256)) * 3
    assert onchain._sponge256(data[:length], 0x06) == hashlib.sha3_256(data[:length]).digest()


def test_keccak_rejects_non_bytes() -> None:
    with pytest.raises(ValueError, match="bytes"):
        keccak256("text")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("signature", "selector"),
    [
        ("getReserves()", "0x0902f1ac"),
        ("slot0()", "0x3850c7bd"),
        ("decimals()", "0x313ce567"),
        ("balanceOf(address)", "0x70a08231"),
        ("ticks(int24)", "0xf30dba93"),
        ("transfer(address,uint256)", "0xa9059cbb"),
    ],
)
def test_function_selectors(signature: str, selector: str) -> None:
    assert function_selector(signature) == selector


@pytest.mark.parametrize("signature", ["", "noparens", "balanceOf(address", "f(a, b)", "()", 5])
def test_bad_signatures(signature: Any) -> None:
    with pytest.raises(ValueError, match="signature"):
        function_selector(signature)


EIP55_EXAMPLES = [
    "0x52908400098527886E0F7030069857D2E4169EE7",
    "0x8617E340B3D01FA5F11F306F4090FD50E238070D",
    "0xde709f2102306220921060314715629080e2fb77",
    "0x27b1fdb04752bbc536007a920d24acb045561c26",
    "0x5aAeb6053F3E94C9b9A09f33669435E7Ef1BeAed",
    "0xfB6916095ca1df60bB79Ce92cE3Ea74c37c5d359",
    "0xdbF03B407c01E7cD3CBea99509d93f8DDDC8C6FB",
    "0xD1220A0cf47c7B9Be7A2E6BA89F429762e7b9aDb",
]


@pytest.mark.parametrize("address", EIP55_EXAMPLES)
def test_eip55_spec_examples(address: str) -> None:
    assert checksum_address(address) == address
    assert checksum_address(address.lower()) == address
    assert checksum_address("0x" + address[2:].upper()) == address


def test_eip55_rejects_bad_checksum() -> None:
    bad = "0x5aAeb6053F3E94C9b9A09f33669435E7Ef1BeAeD"
    with pytest.raises(ValueError, match="checksum"):
        checksum_address(bad)


@pytest.mark.parametrize(
    "address",
    [123, "0x1234", "5aAeb6053F3E94C9b9A09f33669435E7Ef1BeAed00", "0x" + "g" * 40],
)
def test_eip55_rejects_malformed(address: Any) -> None:
    with pytest.raises(ValueError, match="address"):
        checksum_address(address)


# ---------------------------------------------------------------------------------------------
# ABI encode/decode
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("value", [0, 1, 2**112 - 1, 2**256 - 1])
def test_uint256_round_trip(value: int) -> None:
    assert decode_uint256("0x" + encode_uint256(value)) == value


@pytest.mark.parametrize("value", [-1, 2**256, True, "1"])
def test_uint256_range(value: Any) -> None:
    with pytest.raises(ValueError):
        encode_uint256(value)


@pytest.mark.parametrize("value", [0, -1, -887_272, 887_272, -(2**255), 2**255 - 1])
def test_int256_round_trip(value: int) -> None:
    assert decode_int(decode_words(encode_int256(value))[0]) == value


@pytest.mark.parametrize("value", [-(2**255) - 1, 2**255, False])
def test_int256_range(value: Any) -> None:
    with pytest.raises(ValueError):
        encode_int256(value)


def test_address_round_trip() -> None:
    encoded = encode_address(OWNER.lower())
    assert encoded == "0" * 24 + OWNER[2:].lower()
    assert decode_address(decode_words(encoded)[0]) == OWNER


@pytest.mark.parametrize("text", ["", "UNI", "Wrapped Ether", "x" * 70, "émoji ✓"])
def test_string_round_trip(text: str) -> None:
    encoded = encode_string(text)
    assert len(encoded) % 64 == 0
    assert decode_string("0x" + encoded) == text


def test_encode_string_type() -> None:
    with pytest.raises(ValueError):
        encode_string(b"bytes")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("data", "match"),
    [
        ("0x" + word(32), "too short"),
        ("0x" + word(31) + word(0), "offset"),
        ("0x" + word(64) + word(0), "offset"),
        ("0x" + word(32) + word(40), "length"),
        ("0x" + word(32) + word(1) + "ff" + "00" * 31, "UTF-8"),
    ],
)
def test_decode_string_errors(data: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        decode_string(data)


@pytest.mark.parametrize(
    ("data", "match"),
    [(5, "hex string"), ("0xabc", "valid hex"), ("0xzz", "valid hex"), ("0x" + "00" * 31, "32")],
)
def test_decode_words_errors(data: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        decode_words(data)


def test_decode_words_accepts_bare_and_empty_hex() -> None:
    assert decode_words("0x") == ()
    assert decode_words(word(7) + word(8)) == (7, 8)
    with pytest.raises(ValueError, match="index 2"):
        decode_uint256(result_of(1, 2), 2)
    with pytest.raises(ValueError, match="index -1"):
        decode_uint256(result_of(1), -1)


def test_decode_scalar_errors() -> None:
    with pytest.raises(ValueError, match="uint112"):
        decode_uint(2**112, 112)
    with pytest.raises(ValueError, match="int24"):
        decode_int(2**23, 24)
    with pytest.raises(ValueError, match="int24"):
        decode_int((-(2**23) - 1) % 2**256, 24)
    with pytest.raises(ValueError, match="bool"):
        decode_bool(2)
    assert decode_bool(1) is True
    with pytest.raises(ValueError, match="uint160"):
        decode_address(2**160)
    for bits in (7, 264, True):
        with pytest.raises(ValueError, match="bits"):
            decode_uint(1, bits)
    for bad_word in (-1, 2**256, True):
        with pytest.raises(ValueError, match="word"):
            decode_int(bad_word)


@pytest.mark.parametrize("bad", ["abc", "", 12])
def test_encode_call_rejects_unencoded_words(bad: Any) -> None:
    with pytest.raises(ValueError, match="ABI words"):
        encode_call("f(uint256)", bad)


# ---------------------------------------------------------------------------------------------
# Chains
# ---------------------------------------------------------------------------------------------


def test_chain_registry() -> None:
    assert [int(c) for c in Chain] == [1, 10, 56, 137, 8453, 42161]
    assert set(NATIVE_SYMBOL) == set(Chain)
    assert NATIVE_SYMBOL[Chain.BNB] == "BNB"


def test_verify_chain() -> None:
    rpc = rpc_with(FakeNode(results={"eth_chainId": "0xa4b1"}))
    assert verify_chain(rpc, Chain.ARBITRUM) == 42161
    with pytest.raises(ValueError, match="expected 1"):
        verify_chain(rpc, Chain.ETHEREUM)


# ---------------------------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------------------------


def test_erc20_reader() -> None:
    node = FakeNode(
        calls={
            call_key(TOKEN0, "decimals()"): result_of(6),
            call_key(TOKEN0, "symbol()"): "0x" + encode_string("USDC"),
            call_key(TOKEN0, "balanceOf(address)", encode_address(OWNER)): result_of(1234),
            call_key(TOKEN1, "symbol()"): "0x" + b"MKR".ljust(32, b"\x00").hex(),
            call_key(TOKEN1, "decimals()"): result_of(78),
            call_key(PAIR, "symbol()"): "0x" + "ff" * 32,
            call_key(PAIR, "decimals()"): "0x",
        }
    )
    reader = Erc20Reader(rpc_with(node), block=123)
    assert reader.decimals(TOKEN0) == 6
    assert reader.symbol(TOKEN0) == "USDC"
    assert reader.balance_of(TOKEN0, OWNER) == 1234
    assert reader.symbol(TOKEN1) == "MKR"
    assert node.requests[0]["params"][1] == hex(123)
    with pytest.raises(ValueError, match="above 77"):
        reader.decimals(TOKEN1)
    with pytest.raises(ValueError, match="UTF-8"):
        reader.symbol(PAIR)
    with pytest.raises(ValueError, match="expected 1"):
        reader.decimals(PAIR)


def test_reader_rejects_bad_block() -> None:
    with pytest.raises(ValueError, match="block"):
        Erc20Reader(rpc_with(FakeNode()), block="soon")


V2_RESERVE0 = 25_000_000 * 10**6  # USDC, 6 decimals
V2_RESERVE1 = 10_000 * 10**18  # WETH, 18 decimals


def _v2_node(reserve0: int = V2_RESERVE0) -> FakeNode:
    return FakeNode(
        calls={
            call_key(PAIR, "getReserves()"): result_of(reserve0, V2_RESERVE1, 1_700_000_000),
            call_key(PAIR, "token0()"): result_of(int(TOKEN0, 16)),
            call_key(PAIR, "token1()"): result_of(int(TOKEN1, 16)),
            call_key(TOKEN0, "decimals()"): result_of(6),
            call_key(TOKEN1, "decimals()"): result_of(18),
        }
    )


def test_v2_reader_quote_matches_amm_math() -> None:
    node = _v2_node()
    pool = UniswapV2Reader(rpc_with(node)).pool(PAIR, 6, 18)
    assert (pool.reserve0, pool.reserve1, pool.fee_bps) == (V2_RESERVE0, V2_RESERVE1, 30)
    quote = pool.quote(0, Decimal("10000"))
    expected = v2_get_amount_out(10_000 * 10**6, V2_RESERVE0, V2_RESERVE1, 30)
    assert quote.amount_out_raw == expected
    assert len(node.requests) == 1
    assert node.requests[0]["params"][0]["data"] == "0x0902f1ac"


def test_v2_reader_reads_missing_decimals() -> None:
    reader = UniswapV2Reader(rpc_with(_v2_node()))
    assert reader.tokens(PAIR) == (TOKEN0, TOKEN1)
    pool = reader.pool(PAIR, fee_bps=25)
    assert (pool.decimals0, pool.decimals1, pool.fee_bps) == (6, 18, 25)
    pool = reader.pool(PAIR, token0_decimals=6)
    assert pool.decimals1 == 18
    pool = reader.pool(PAIR, token1_decimals=18)
    assert pool.decimals0 == 6


def test_v2_reader_rejects_oversized_reserves() -> None:
    with pytest.raises(ValueError, match="uint112"):
        UniswapV2Reader(rpc_with(_v2_node(reserve0=2**112))).pool(PAIR, 6, 18)


V3_TICK = -200
V3_LIQUIDITY = 10**21


def _v3_node(spacing: int = 10) -> FakeNode:
    sqrt_price = tick_to_sqrt_price_x96(V3_TICK) + 12345
    slot0 = result_of(sqrt_price, V3_TICK, 3, 100, 100, 0, 1)

    def tick_info(net: int, initialized: bool) -> str:
        return result_of(abs(net), net, 0, 0, -5, 0, 0, int(initialized))

    return FakeNode(
        calls={
            call_key(PAIR, "slot0()"): slot0,
            call_key(PAIR, "liquidity()"): result_of(V3_LIQUIDITY),
            call_key(PAIR, "fee()"): result_of(500),
            call_key(PAIR, "tickSpacing()"): result_of(spacing),
            call_key(PAIR, "ticks(int24)", encode_int256(-300)): tick_info(V3_LIQUIDITY, True),
            call_key(PAIR, "ticks(int24)", encode_int256(-100)): tick_info(-V3_LIQUIDITY, True),
            call_key(PAIR, "ticks(int24)", encode_int256(-400)): tick_info(0, False),
            call_key(PAIR, "token0()"): result_of(int(TOKEN0, 16)),
            call_key(PAIR, "token1()"): result_of(int(TOKEN1, 16)),
            call_key(TOKEN0, "decimals()"): result_of(18),
            call_key(TOKEN1, "decimals()"): result_of(6),
        }
    )


def test_v3_reader_decodes_negative_tick_and_liquidity_net() -> None:
    node = _v3_node()
    reader = UniswapV3Reader(rpc_with(node))
    pool = reader.pool(PAIR, (-400, -300, -100), decimals0=18, decimals1=18)
    assert pool.tick == V3_TICK
    assert pool.sqrt_price_x96 == tick_to_sqrt_price_x96(V3_TICK) + 12345
    assert (pool.liquidity, pool.fee_pips, pool.tick_spacing) == (V3_LIQUIDITY, 500, 10)
    assert dict(pool.ticks) == {-300: V3_LIQUIDITY, -100: -V3_LIQUIDITY}
    assert reader.liquidity_net(PAIR, -100) == (-V3_LIQUIDITY, True)
    tick_call = node.requests[4]["params"][0]["data"]
    assert tick_call == "0xf30dba93" + "f" * 61 + "e70"  # -400 as int24, sign-extended
    result = pool.quote_exact_input(zero_for_one=False, amount_in=10**18)
    assert result.amount_out > 0


def test_v3_reader_reads_missing_decimals() -> None:
    reader = UniswapV3Reader(rpc_with(_v3_node()))
    assert reader.tokens(PAIR) == (TOKEN0, TOKEN1)
    pool = reader.pool(PAIR)
    assert (pool.decimals0, pool.decimals1, dict(pool.ticks)) == (18, 6, {})
    assert reader.pool(PAIR, decimals0=8).decimals1 == 6
    assert reader.pool(PAIR, decimals1=8).decimals0 == 18


def test_v3_reader_validation() -> None:
    reader = UniswapV3Reader(rpc_with(_v3_node()))
    with pytest.raises(ValueError, match="multiple of tick spacing"):
        reader.pool(PAIR, (-305,), decimals0=18, decimals1=18)
    with pytest.raises(ValueError, match="tick must be an int"):
        reader.pool(PAIR, (True,), decimals0=18, decimals1=18)
    with pytest.raises(ValueError, match="tickSpacing"):
        UniswapV3Reader(rpc_with(_v3_node(spacing=0))).pool(PAIR, decimals0=18, decimals1=18)


# ---------------------------------------------------------------------------------------------
# Gas
# ---------------------------------------------------------------------------------------------

FEE_HISTORY = {
    "oldestBlock": "0x10",
    "baseFeePerGas": ["0x3b9aca00", "0x4a817c80", "0x59682f00", "0x6fc23ac00"],
    "gasUsedRatio": [0.5, 0.6, 0.4],
    "reward": [["0x3b9aca00"], ["0x77359400"], ["0xb2d05e00"]],
}


def test_gas_model_from_fee_history() -> None:
    node = FakeNode(results={"eth_feeHistory": FEE_HISTORY})
    gas = gas_model(rpc_with(node), 150_000, Decimal("3000"), blocks=3, percentile=25)
    assert gas.base_fee_gwei == Decimal(30)  # 0x6fc23ac00 = 30 gwei, the next block
    assert gas.priority_fee_gwei == Decimal(2)  # median of 1, 2, 3 gwei
    assert gas.cost_native() == Decimal("0.0048")
    assert gas.cost_quote() == Decimal("14.4")
    assert node.requests[0]["params"] == ["0x3", "latest", [25.0]]


def test_gas_model_without_rewards_uses_zero_tip() -> None:
    history = {"baseFeePerGas": ["0x1", "0x3b9aca00"], "reward": [[]]}
    gas = gas_model(rpc_with(FakeNode(results={"eth_feeHistory": history})), 21_000, Decimal(1))
    assert (gas.base_fee_gwei, gas.priority_fee_gwei) == (Decimal(1), Decimal(0))


def test_gas_model_falls_back_to_gas_price() -> None:
    error = {"code": -32601, "message": "method not found"}

    def reply(request: dict[str, Any]) -> bytes:
        if request["method"] == "eth_feeHistory":
            return json.dumps({"jsonrpc": "2.0", "id": request["id"], "error": error}).encode()
        return json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": "0xba43b7400"}).encode()

    gas = gas_model(rpc_with(FakeNode(reply=reply)), 100_000, Decimal("600"))
    assert (gas.base_fee_gwei, gas.priority_fee_gwei) == (Decimal(50), Decimal(0))
    empty = FakeNode(results={"eth_feeHistory": {"baseFeePerGas": []}, "eth_gasPrice": "0x1"})
    assert gas_model(rpc_with(empty), 1, Decimal(1)).base_fee_gwei == Decimal("1E-9")


@pytest.mark.parametrize(
    ("history", "match"),
    [
        ({"baseFeePerGas": "0x1"}, "baseFeePerGas must be a list"),
        ({"baseFeePerGas": ["0x1"], "reward": "0x1"}, "reward must be a list"),
    ],
)
def test_gas_model_rejects_malformed_history(history: dict[str, Any], match: str) -> None:
    node = FakeNode(results={"eth_feeHistory": history})
    with pytest.raises(ValueError, match=match):
        gas_model(rpc_with(node), 1, Decimal(1))
