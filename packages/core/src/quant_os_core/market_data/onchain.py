"""Read-only on-chain data: an EVM JSON-RPC client, minimal ABI helpers and pool readers.

The readers turn live pool state into the pure-math snapshots in
:mod:`quant_os_core.execution.amm` (``V2Pool``, ``V3Pool``, ``GasModel``).

Safety (GUARDRAILS rules 16, 17b and 18):

* Read only. :class:`EvmRpc` sends only the methods in :data:`READ_METHODS`. Any other method,
  including ``eth_sendRawTransaction``, ``eth_sendTransaction``, ``eth_sign*`` and
  ``personal_*``, raises ``PermissionError`` before any I/O. Nothing here signs, sends or
  broadcasts a transaction, and no function accepts or stores a private key.
* The RPC URL comes from the caller or an environment variable (default
  ``QUANT_OS_EVM_RPC_URL``). Provider URLs often embed an API key, so the URL is never logged
  and is redacted to ``scheme://host/<redacted>`` in every error message and ``repr``.
* Network access goes through an injectable ``post`` callable (standard library ``urllib`` by
  default), so tests run offline.

Only the standard library is used. Keccak-256 is implemented here because ``hashlib.sha3_256``
is the final FIPS 202 SHA3, whose padding differs from the Keccak used by Ethereum.

* JSON-RPC: https://ethereum.org/en/developers/docs/apis/json-rpc/
* ABI encoding: https://docs.soliditylang.org/en/latest/abi-spec.html
* EIP-55 checksum addresses: https://eips.ethereum.org/EIPS/eip-55
"""

from __future__ import annotations

import functools
import itertools
import json
import os
import statistics
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from decimal import Decimal, localcontext
from enum import IntEnum
from typing import Any

from quant_os_core.execution.amm import MAX_DECIMALS, GasModel, V2Pool, V3Pool

Post = Callable[[str, bytes, Mapping[str, str]], bytes]
BlockTag = str | int

DEFAULT_URL_ENV = "QUANT_OS_EVM_RPC_URL"

READ_METHODS: frozenset[str] = frozenset(
    {
        "eth_chainId",
        "eth_blockNumber",
        "eth_call",
        "eth_getBalance",
        "eth_gasPrice",
        "eth_feeHistory",
        "eth_getLogs",
        "eth_getBlockByNumber",
        "eth_maxPriorityFeePerGas",
    }
)

_BLOCK_TAGS = frozenset({"latest", "pending", "safe", "finalized", "earliest"})
_WORD = 32
_UINT256_LIMIT = 1 << 256
_HEADERS: Mapping[str, str] = {
    "Content-Type": "application/json",
    "Accept": "application/json",
    "User-Agent": "quant-os-onchain/1",
}


# ---------------------------------------------------------------------------------------------
# Keccak-256 (the pre-FIPS padding used by Ethereum)
# ---------------------------------------------------------------------------------------------

_MASK64 = (1 << 64) - 1
_KECCAK_RATE = 136  # bytes: 1600-bit state minus 2 * 256-bit capacity
_ROUND_CONSTANTS = (
    0x0000000000000001,
    0x0000000000008082,
    0x800000000000808A,
    0x8000000080008000,
    0x000000000000808B,
    0x0000000080000001,
    0x8000000080008081,
    0x8000000000008009,
    0x000000000000008A,
    0x0000000000000088,
    0x0000000080008009,
    0x000000008000000A,
    0x000000008000808B,
    0x800000000000008B,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x000000000000800A,
    0x800000008000000A,
    0x8000000080008081,
    0x8000000000008080,
    0x0000000080000001,
    0x8000000080008008,
)
# Rotation offsets r[x][y] for the rho step.
_ROTATIONS = (
    (0, 36, 3, 41, 18),
    (1, 44, 10, 45, 2),
    (62, 6, 43, 15, 61),
    (28, 55, 25, 21, 56),
    (27, 20, 39, 8, 14),
)


def _rotl64(value: int, shift: int) -> int:
    return ((value << shift) | (value >> (64 - shift))) & _MASK64 if shift else value


def _keccak_f1600(lanes: list[int]) -> list[int]:
    """The Keccak-f[1600] permutation on 25 lanes indexed ``x + 5 * y``."""
    state = lanes
    for round_constant in _ROUND_CONSTANTS:
        # theta
        column = [
            state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20]
            for x in range(5)
        ]
        delta = [column[(x - 1) % 5] ^ _rotl64(column[(x + 1) % 5], 1) for x in range(5)]
        state = [state[i] ^ delta[i % 5] for i in range(25)]
        # rho and pi
        moved = [0] * 25
        for x in range(5):
            for y in range(5):
                moved[y + 5 * ((2 * x + 3 * y) % 5)] = _rotl64(state[x + 5 * y], _ROTATIONS[x][y])
        # chi
        state = [
            moved[x + 5 * y] ^ (~moved[(x + 1) % 5 + 5 * y] & moved[(x + 2) % 5 + 5 * y] & _MASK64)
            for y in range(5)
            for x in range(5)
        ]
        # iota
        state[0] ^= round_constant
    return state


def _sponge256(data: bytes, domain: int) -> bytes:
    """256-bit sponge over Keccak-f[1600]. ``domain`` 0x01 is Keccak, 0x06 is FIPS 202 SHA3."""
    padded = bytearray(data)
    padded.append(domain)
    padded.extend(b"\x00" * (-len(padded) % _KECCAK_RATE))
    padded[-1] |= 0x80
    state = [0] * 25
    for start in range(0, len(padded), _KECCAK_RATE):
        block = padded[start : start + _KECCAK_RATE]
        for lane in range(_KECCAK_RATE // 8):
            state[lane] ^= int.from_bytes(block[lane * 8 : lane * 8 + 8], "little")
        state = _keccak_f1600(state)
    return b"".join(lane.to_bytes(8, "little") for lane in state[:4])


def keccak256(data: bytes) -> bytes:
    """Keccak-256 digest as used by Ethereum (not ``hashlib.sha3_256``)."""
    if not isinstance(data, bytes | bytearray):
        raise ValueError("keccak256 input must be bytes")
    return _sponge256(bytes(data), 0x01)


# ---------------------------------------------------------------------------------------------
# Addresses and ABI encoding
# ---------------------------------------------------------------------------------------------


def checksum_address(address: str) -> str:
    """Return the EIP-55 checksummed form of ``address``.

    All-lowercase and all-uppercase inputs are accepted as unchecksummed. A mixed-case input
    must already carry a valid checksum, otherwise ``ValueError`` (it is likely a typo).
    """
    if not isinstance(address, str):
        raise ValueError("address must be a string")
    if len(address) != 42 or address[:2] not in ("0x", "0X"):
        raise ValueError("address must be 0x followed by 40 hex characters")
    body = address[2:]
    try:
        int(body, 16)
    except ValueError:
        raise ValueError("address must be 0x followed by 40 hex characters") from None
    lower = body.lower()
    digest = keccak256(lower.encode("ascii")).hex()
    checksummed = "0x" + "".join(
        char.upper() if char.isalpha() and int(digest[i], 16) >= 8 else char
        for i, char in enumerate(lower)
    )
    mixed = body != lower and body != body.upper()
    if mixed and body != checksummed[2:]:
        raise ValueError("address has an invalid EIP-55 checksum")
    return checksummed


def function_selector(signature: str) -> str:
    """First four bytes of ``keccak256(signature)`` as ``0x`` hex, e.g. ``getReserves()``."""
    if (
        not isinstance(signature, str)
        or not signature
        or " " in signature
        or "(" not in signature
        or not signature.endswith(")")
        or signature.startswith("(")
    ):
        raise ValueError("signature must look like name(type1,type2) with no spaces")
    return "0x" + keccak256(signature.encode("ascii")).hex()[:8]


def _require_abi_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int")
    return value


def encode_uint256(value: int) -> str:
    """One ABI word (64 hex characters, no ``0x``) for an unsigned integer."""
    number = _require_abi_int("value", value)
    if not 0 <= number < _UINT256_LIMIT:
        raise ValueError("value out of uint256 range")
    return f"{number:064x}"


def encode_int256(value: int) -> str:
    """One ABI word for a signed integer (two's complement, covers int8 to int256)."""
    number = _require_abi_int("value", value)
    if not -(1 << 255) <= number < (1 << 255):
        raise ValueError("value out of int256 range")
    return f"{number % _UINT256_LIMIT:064x}"


def encode_address(address: str) -> str:
    """One ABI word for an address (left-padded with zeros)."""
    return checksum_address(address)[2:].lower().rjust(64, "0")


def encode_string(text: str) -> str:
    """ABI encoding of a single dynamic ``string`` argument (offset, length, padded bytes)."""
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    raw = text.encode("utf-8")
    padded = raw + b"\x00" * (-len(raw) % _WORD)
    return encode_uint256(_WORD) + encode_uint256(len(raw)) + padded.hex()


def encode_call(signature: str, *words: str) -> str:
    """Calldata: the selector followed by already-encoded argument words."""
    for word in words:
        if not isinstance(word, str) or len(word) % 64 or len(word) == 0:
            raise ValueError("arguments must be encoded ABI words (multiples of 64 hex chars)")
    return function_selector(signature) + "".join(words)


def _hex_bytes(data: str) -> bytes:
    if not isinstance(data, str):
        raise ValueError("ABI data must be a hex string")
    body = data[2:] if data[:2] in ("0x", "0X") else data
    try:
        return bytes.fromhex(body)
    except ValueError:
        raise ValueError("ABI data is not valid hex") from None


def decode_words(data: str) -> tuple[int, ...]:
    """Split return data into 32-byte words, each as an unsigned ``int``."""
    raw = _hex_bytes(data)
    if len(raw) % _WORD:
        raise ValueError("ABI data length must be a multiple of 32 bytes")
    return tuple(int.from_bytes(raw[i : i + _WORD], "big") for i in range(0, len(raw), _WORD))


def decode_uint256(data: str, index: int = 0) -> int:
    """The unsigned integer in word ``index`` of the return data."""
    words = decode_words(data)
    if not 0 <= index < len(words):
        raise ValueError(f"ABI data has no word at index {index}")
    return words[index]


def _check_bits(bits: int) -> int:
    if isinstance(bits, bool) or not isinstance(bits, int) or not 8 <= bits <= 256 or bits % 8:
        raise ValueError("bits must be a multiple of 8 between 8 and 256")
    return bits


def _check_word(word: int) -> int:
    if isinstance(word, bool) or not isinstance(word, int) or not 0 <= word < _UINT256_LIMIT:
        raise ValueError("word must be an int in [0, 2**256)")
    return word


def decode_uint(word: int, bits: int = 256) -> int:
    """Check that an ABI word fits ``uint<bits>`` and return it."""
    value = _check_word(word)
    if value >> _check_bits(bits):
        raise ValueError(f"value does not fit in uint{bits}")
    return value


def decode_int(word: int, bits: int = 256) -> int:
    """Decode a sign-extended two's complement ABI word as ``int<bits>``."""
    value = _check_word(word)
    width = _check_bits(bits)
    if value >> 255:
        value -= _UINT256_LIMIT
    if not -(1 << (width - 1)) <= value < (1 << (width - 1)):
        raise ValueError(f"value does not fit in int{bits}")
    return value


def decode_bool(word: int) -> bool:
    value = _check_word(word)
    if value not in (0, 1):
        raise ValueError("bool word must be 0 or 1")
    return value == 1


def decode_address(word: int) -> str:
    """Decode an address word into its EIP-55 checksummed form."""
    value = decode_uint(word, 160)
    return checksum_address(f"0x{value:040x}")


def decode_string(data: str) -> str:
    """Decode return data holding a single dynamic ``string``."""
    raw = _hex_bytes(data)
    if len(raw) < 2 * _WORD:
        raise ValueError("ABI string data is too short")
    offset = int.from_bytes(raw[:_WORD], "big")
    if offset % _WORD or offset + _WORD > len(raw):
        raise ValueError("ABI string offset is out of bounds")
    length = int.from_bytes(raw[offset : offset + _WORD], "big")
    end = offset + _WORD + length
    if end > len(raw):
        raise ValueError("ABI string length is out of bounds")
    try:
        return raw[offset + _WORD : end].decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("ABI string is not valid UTF-8") from None


# ---------------------------------------------------------------------------------------------
# Chains
# ---------------------------------------------------------------------------------------------


class Chain(IntEnum):
    """Public EVM chain ids (https://chainlist.org)."""

    ETHEREUM = 1
    OPTIMISM = 10
    BNB = 56
    POLYGON = 137
    BASE = 8453
    ARBITRUM = 42161


NATIVE_SYMBOL: Mapping[Chain, str] = {
    Chain.ETHEREUM: "ETH",
    Chain.OPTIMISM: "ETH",
    Chain.BNB: "BNB",
    Chain.POLYGON: "POL",
    Chain.BASE: "ETH",
    Chain.ARBITRUM: "ETH",
}


# ---------------------------------------------------------------------------------------------
# JSON-RPC client
# ---------------------------------------------------------------------------------------------


class RpcError(RuntimeError):
    """A transport failure, malformed response or JSON-RPC error object. Never holds the URL."""

    def __init__(self, message: str, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


def redact_url(url: str) -> str:
    """``scheme://host/<redacted>``: drops credentials, path and query where keys live."""
    try:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname
    except ValueError:
        return "<redacted>"
    if not parts.scheme or not host:
        return "<redacted>"
    return f"{parts.scheme}://{host}/<redacted>"


MAX_RESPONSE_BYTES = 10 * 1024 * 1024


def urllib_post(url: str, body: bytes, headers: Mapping[str, str], timeout: float = 30.0) -> bytes:
    """POST ``body`` with the standard library. Only http and https URLs are allowed."""
    if urllib.parse.urlsplit(url).scheme.lower() not in ("http", "https"):
        raise ValueError("RPC URL must use http or https")
    request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    opener = urllib.request.build_opener(_NoRedirect)
    with opener.open(request, timeout=timeout) as response:
        payload: bytes = response.read(MAX_RESPONSE_BYTES + 1)
    if len(payload) > MAX_RESPONSE_BYTES:
        raise ValueError(f"RPC response larger than {MAX_RESPONSE_BYTES} bytes")
    return payload


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects: a 30x would turn the POST into a GET to an arbitrary URL."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def _hex_int(name: str, value: object) -> int:
    if not isinstance(value, str) or value[:2] not in ("0x", "0X") or len(value) < 3:
        raise ValueError(f"{name} must be a 0x hex quantity")
    try:
        return int(value, 16)
    except ValueError:
        raise ValueError(f"{name} must be a 0x hex quantity") from None


def _block_param(block: BlockTag) -> str:
    if isinstance(block, bool):
        raise ValueError("block must be a tag or a non-negative int")
    if isinstance(block, int):
        if block < 0:
            raise ValueError("block must be a tag or a non-negative int")
        return hex(block)
    if block in _BLOCK_TAGS:
        return block
    raise ValueError(f"block tag must be one of {sorted(_BLOCK_TAGS)} or an int")


class EvmRpc:
    """Read-only Ethereum JSON-RPC 2.0 client.

    ``url`` defaults to the ``url_env`` environment variable. Only :data:`READ_METHODS` can be
    called; anything else raises ``PermissionError`` before a request is built.
    """

    __slots__ = ("_ids", "_post", "_redacted", "_url")

    def __init__(
        self,
        url: str | None = None,
        *,
        url_env: str = DEFAULT_URL_ENV,
        post: Post = urllib_post,
        timeout: float = 30.0,
    ) -> None:
        resolved = (url if url is not None else os.environ.get(url_env, "")).strip()
        if not resolved:
            raise ValueError(f"no RPC URL: pass url or set the {url_env} environment variable")
        if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in resolved):
            raise ValueError("RPC URL must not contain whitespace or control characters")
        try:
            parts = urllib.parse.urlsplit(resolved)
            has_userinfo = parts.username is not None or parts.password is not None
        except ValueError:
            raise ValueError("RPC URL is malformed") from None
        if parts.scheme.lower() not in ("http", "https"):
            raise ValueError("RPC URL must use http or https")
        if has_userinfo:
            raise ValueError("RPC URL must not embed user:password; put the key in the path")
        if isinstance(timeout, bool) or not isinstance(timeout, int | float) or timeout <= 0:
            raise ValueError("timeout must be a positive number of seconds")
        self._url = resolved
        self._redacted = redact_url(resolved)
        self._post: Post = (
            functools.partial(urllib_post, timeout=float(timeout)) if post is urllib_post else post
        )
        self._ids: Iterator[int] = itertools.count(1)

    def __repr__(self) -> str:
        return f"EvmRpc({self._redacted!r})"

    def _redact(self, text: str) -> str:
        return text.replace(self._url, self._redacted)

    def call(self, method: str, params: Sequence[Any] = ()) -> Any:
        """Send one allowlisted JSON-RPC request and return its ``result``."""
        if not isinstance(method, str) or method not in READ_METHODS:
            raise PermissionError(
                f"RPC method {method!r} is not on the read-only allowlist; this adapter never "
                "signs, sends or broadcasts transactions"
            )
        request_id = next(self._ids)
        body = json.dumps(
            {"jsonrpc": "2.0", "id": request_id, "method": method, "params": list(params)},
            separators=(",", ":"),
        ).encode("utf-8")
        failure: str | None = None
        try:
            raw = self._post(self._url, body, _HEADERS)
        except Exception as exc:  # transport errors: report the type only, never the text
            failure = type(exc).__name__
        if failure is not None:  # raised outside the except block so no context is kept
            raise RpcError(f"{method} via {self._redacted} failed: {failure}")
        try:
            payload = json.loads(raw)
        except (ValueError, TypeError):
            raise RpcError(f"{method} via {self._redacted}: response is not JSON") from None
        if not isinstance(payload, dict) or payload.get("jsonrpc") != "2.0":
            raise RpcError(f"{method} via {self._redacted}: not a JSON-RPC 2.0 response")
        if payload.get("id") != request_id:
            raise RpcError(f"{method} via {self._redacted}: response id does not match request")
        error = payload.get("error")
        if error is not None:
            code = error.get("code") if isinstance(error, dict) else None
            message = error.get("message") if isinstance(error, dict) else error
            raise RpcError(
                self._redact(f"{method} via {self._redacted}: RPC error {code}: {message}"),
                code if isinstance(code, int) and not isinstance(code, bool) else None,
            )
        if "result" not in payload:
            raise RpcError(f"{method} via {self._redacted}: response has no result")
        return payload["result"]

    # Typed wrappers ------------------------------------------------------------------------

    def chain_id(self) -> int:
        return _hex_int("eth_chainId result", self.call("eth_chainId"))

    def block_number(self) -> int:
        return _hex_int("eth_blockNumber result", self.call("eth_blockNumber"))

    def gas_price_wei(self) -> int:
        return _hex_int("eth_gasPrice result", self.call("eth_gasPrice"))

    def max_priority_fee_wei(self) -> int:
        result = self.call("eth_maxPriorityFeePerGas")
        return _hex_int("eth_maxPriorityFeePerGas result", result)

    def get_balance(self, address: str, block: BlockTag = "latest") -> int:
        """Native coin balance in wei."""
        params = [checksum_address(address), _block_param(block)]
        return _hex_int("eth_getBalance result", self.call("eth_getBalance", params))

    def eth_call(self, to: str, data: str, block: BlockTag = "latest") -> str:
        """Run a read-only contract call and return the raw ``0x`` hex result."""
        _hex_bytes(data)
        params = [{"to": checksum_address(to), "data": data}, _block_param(block)]
        result = self.call("eth_call", params)
        if not isinstance(result, str):
            raise RpcError(f"eth_call via {self._redacted}: result is not a hex string")
        return result

    def fee_history(
        self, block_count: int, newest: BlockTag = "latest", percentiles: Sequence[float] = ()
    ) -> dict[str, Any]:
        if isinstance(block_count, bool) or not isinstance(block_count, int):
            raise ValueError("block_count must be an int")
        if not 1 <= block_count <= 1024:
            raise ValueError("block_count must be in [1, 1024]")
        pcts = [float(p) for p in percentiles]
        if any(not 0 <= p <= 100 for p in pcts) or pcts != sorted(pcts):
            raise ValueError("percentiles must be ascending values in [0, 100]")
        result = self.call("eth_feeHistory", [hex(block_count), _block_param(newest), pcts])
        if not isinstance(result, dict):
            raise RpcError(f"eth_feeHistory via {self._redacted}: result is not an object")
        return result


def verify_chain(rpc: EvmRpc, expected: Chain | int) -> int:
    """Check that the node serves ``expected``; returns the chain id or raises ``ValueError``."""
    actual = rpc.chain_id()
    if actual != int(expected):
        raise ValueError(f"RPC serves chain id {actual}, expected {int(expected)}")
    return actual


# ---------------------------------------------------------------------------------------------
# Contract readers
# ---------------------------------------------------------------------------------------------

_SEL_DECIMALS = "decimals()"
_SEL_SYMBOL = "symbol()"
_SEL_BALANCE_OF = "balanceOf(address)"
_SEL_TOKEN0 = "token0()"
_SEL_TOKEN1 = "token1()"
_SEL_RESERVES = "getReserves()"
_SEL_SLOT0 = "slot0()"
_SEL_LIQUIDITY = "liquidity()"
_SEL_FEE = "fee()"
_SEL_TICK_SPACING = "tickSpacing()"
_SEL_TICKS = "ticks(int24)"


def _words(result: str, expected: int, what: str) -> tuple[int, ...]:
    words = decode_words(result)
    if len(words) < expected:
        raise ValueError(f"{what} returned {len(words)} words, expected {expected}")
    return words


class _Reader:
    __slots__ = ("block", "rpc")

    def __init__(self, rpc: EvmRpc, block: BlockTag = "latest") -> None:
        _block_param(block)
        self.rpc = rpc
        self.block = block

    def _call(self, contract: str, signature: str, *words: str) -> str:
        return self.rpc.eth_call(contract, encode_call(signature, *words), self.block)


class Erc20Reader(_Reader):
    """ERC-20 metadata and balances. Amounts are raw (smallest unit) integers."""

    __slots__ = ()

    def decimals(self, token: str) -> int:
        value = _words(self._call(token, _SEL_DECIMALS), 1, "decimals()")[0]
        if value > MAX_DECIMALS:
            raise ValueError(f"decimals() returned {value}, above {MAX_DECIMALS}")
        return value

    def symbol(self, token: str) -> str:
        """``string`` symbol, or the legacy ``bytes32`` form some old tokens return."""
        result = self._call(token, _SEL_SYMBOL)
        raw = _hex_bytes(result)
        if len(raw) == _WORD:
            try:
                return raw.rstrip(b"\x00").decode("utf-8")
            except UnicodeDecodeError:
                raise ValueError("bytes32 symbol is not valid UTF-8") from None
        return decode_string(result)

    def balance_of(self, token: str, owner: str) -> int:
        result = self._call(token, _SEL_BALANCE_OF, encode_address(owner))
        return _words(result, 1, "balanceOf()")[0]


class UniswapV2Reader(_Reader):
    """Reads a Uniswap v2 style pair into an :class:`~quant_os_core.execution.amm.V2Pool`."""

    __slots__ = ()

    def tokens(self, pair: str) -> tuple[str, str]:
        token0 = decode_address(_words(self._call(pair, _SEL_TOKEN0), 1, "token0()")[0])
        token1 = decode_address(_words(self._call(pair, _SEL_TOKEN1), 1, "token1()")[0])
        return token0, token1

    def pool(
        self,
        pair: str,
        token0_decimals: int | None = None,
        token1_decimals: int | None = None,
        fee_bps: int = 30,
    ) -> V2Pool:
        """Snapshot of the pair's reserves. Missing decimals are read from token0/token1."""
        reserve0, reserve1, _ = _words(self._call(pair, _SEL_RESERVES), 3, "getReserves()")[:3]
        decode_uint(reserve0, 112)
        decode_uint(reserve1, 112)
        if token0_decimals is None or token1_decimals is None:
            token0, token1 = self.tokens(pair)
            erc20 = Erc20Reader(self.rpc, self.block)
            if token0_decimals is None:
                token0_decimals = erc20.decimals(token0)
            if token1_decimals is None:
                token1_decimals = erc20.decimals(token1)
        return V2Pool(reserve0, reserve1, token0_decimals, token1_decimals, fee_bps)


class UniswapV3Reader(_Reader):
    """Reads a Uniswap v3 pool into an :class:`~quant_os_core.execution.amm.V3Pool`.

    Only the ticks passed in ``ticks_to_load`` are read (one ``eth_call`` each); uninitialized
    ones are skipped. ``V3Pool`` treats every other tick as empty, so quotes that move the price
    beyond the loaded ticks are approximate. Pass an int ``block`` to read every value from the
    same block; with ``"latest"`` the calls can straddle two blocks.
    """

    __slots__ = ()

    def tokens(self, pool: str) -> tuple[str, str]:
        token0 = decode_address(_words(self._call(pool, _SEL_TOKEN0), 1, "token0()")[0])
        token1 = decode_address(_words(self._call(pool, _SEL_TOKEN1), 1, "token1()")[0])
        return token0, token1

    def liquidity_net(self, pool: str, tick: int) -> tuple[int, bool]:
        """``(liquidityNet, initialized)`` for one tick."""
        words = _words(self._call(pool, _SEL_TICKS, encode_int256(tick)), 8, "ticks()")
        return decode_int(words[1], 128), decode_bool(words[7])

    def pool(
        self,
        pool: str,
        ticks_to_load: Sequence[int] = (),
        *,
        decimals0: int | None = None,
        decimals1: int | None = None,
    ) -> V3Pool:
        slot0 = _words(self._call(pool, _SEL_SLOT0), 7, "slot0()")
        sqrt_price_x96 = decode_uint(slot0[0], 160)
        tick = decode_int(slot0[1], 24)
        liquidity = decode_uint(_words(self._call(pool, _SEL_LIQUIDITY), 1, "liquidity()")[0], 128)
        fee_pips = decode_uint(_words(self._call(pool, _SEL_FEE), 1, "fee()")[0], 24)
        spacing_word = _words(self._call(pool, _SEL_TICK_SPACING), 1, "tickSpacing()")[0]
        tick_spacing = decode_int(spacing_word, 24)
        if tick_spacing <= 0:
            raise ValueError("tickSpacing() must be > 0")
        ticks: dict[int, int] = {}
        for wanted in ticks_to_load:
            index = _require_abi_int("tick", wanted)
            if index % tick_spacing:
                raise ValueError(f"tick {index} is not a multiple of tick spacing {tick_spacing}")
            net, initialized = self.liquidity_net(pool, index)
            if initialized:
                ticks[index] = net
        if decimals0 is None or decimals1 is None:
            token0, token1 = self.tokens(pool)
            erc20 = Erc20Reader(self.rpc, self.block)
            if decimals0 is None:
                decimals0 = erc20.decimals(token0)
            if decimals1 is None:
                decimals1 = erc20.decimals(token1)
        return V3Pool(
            sqrt_price_x96=sqrt_price_x96,
            liquidity=liquidity,
            tick=tick,
            tick_spacing=tick_spacing,
            fee_pips=fee_pips,
            ticks=ticks,
            decimals0=decimals0,
            decimals1=decimals1,
        )


# ---------------------------------------------------------------------------------------------
# Gas
# ---------------------------------------------------------------------------------------------


def _wei_to_gwei(wei: int) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 100
        return Decimal(wei).scaleb(-9)


def gas_model(
    rpc: EvmRpc,
    gas_units: int,
    native_price_quote: Decimal,
    *,
    blocks: int = 5,
    percentile: float = 50.0,
) -> GasModel:
    """Build a :class:`~quant_os_core.execution.amm.GasModel` from live fees.

    Uses ``eth_feeHistory``: the next block's base fee and the median of the per-block
    ``percentile`` priority fees over the last ``blocks`` blocks. Nodes without EIP-1559 fee
    history (an RPC error, or no base fee) fall back to ``eth_gasPrice`` as the base fee with a
    zero priority fee. Fees are gwei ``Decimal``.
    """
    try:
        history = rpc.fee_history(blocks, "latest", [percentile])
    except RpcError:
        history = {}
    base_fees = history.get("baseFeePerGas")
    if not base_fees:
        return GasModel(
            gas_units, _wei_to_gwei(rpc.gas_price_wei()), Decimal(0), native_price_quote
        )
    if not isinstance(base_fees, list):
        raise ValueError("baseFeePerGas must be a list")
    base_fee = _hex_int("baseFeePerGas", base_fees[-1])
    rewards = history.get("reward") or []
    if not isinstance(rewards, list):
        raise ValueError("reward must be a list")
    tips = [_hex_int("reward", row[0]) for row in rewards if isinstance(row, list) and row]
    priority = statistics.median_low(tips) if tips else 0
    return GasModel(gas_units, _wei_to_gwei(base_fee), _wei_to_gwei(priority), native_price_quote)
