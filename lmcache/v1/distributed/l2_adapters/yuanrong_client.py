# SPDX-License-Identifier: Apache-2.0
"""Host-memory client of yuanrong-datasystem for the yuanrong L2 adapter.

This module keeps everything that knows about the ``yr`` SDK in one place:
how an LMCache object key becomes a yuanrong key, which ``KVClient`` calls
the adapter needs, and where the behaviour of the SDK differs from what
the adapter needs.  The SDK is imported only when
:class:`YuanrongKVClient` is constructed, so importing this module does not
require it.
"""

# Future
from __future__ import annotations

# Standard
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol, runtime_checkable
import re

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.key_codec import encode_tags

logger = init_logger(__name__)

# Characters that stay as they are in a key.  ``%`` is left out although
# yuanrong accepts it, so an encoded character can never be mistaken for a
# literal one.
_KEY_ALPHABET = "a-zA-Z0-9.\\-_!@#^*()+=:;"
_unsafe_key_chars = re.compile(f"[^{_KEY_ALPHABET}]")


# Start of the text of a status whose code means the requested keys are
# absent.  The SDK reports a read in which no key of the call exists with
# this code: the worker then has no error of its own, the objects are simply
# not there.  Older SDKs use K_NOT_FOUND; current SDKs (>=0.10) use the
# human-readable "Key not found" text, so accept both.
_NOT_FOUND_STATUSES = ("code: [K_NOT_FOUND]", "code: [Key not found]")
_NOT_FOUND_STATUS = _NOT_FOUND_STATUSES[0]


@lru_cache(maxsize=1024)
def _encode_key_part(part: str) -> str:
    """Percent-encode characters outside the yuanrong key alphabet."""
    if not _unsafe_key_chars.search(part):
        return part
    return _unsafe_key_chars.sub(
        lambda match: "".join(f"%{byte:02X}" for byte in match.group().encode()),
        part,
    )


@lru_cache(maxsize=4096)
def _encoded_key_prefix(model_name: str, kv_rank: int, object_group_id: int) -> str:
    """Return the cached ``{model}@{rank}@{group}@`` prefix of a yuanrong key."""
    return f"{_encode_key_part(model_name)}@{kv_rank:08x}@{object_group_id:x}@"


def object_key_to_yuanrong_key(key: ObjectKey) -> str:
    """Return the yuanrong key of an LMCache object.

    The key has the layout every LMCache L2 adapter uses,
    ``{model}@{rank}@{group}@{hash}{suffix}``.  Each character outside the
    yuanrong key alphabet is percent-encoded, for example the ``/`` of a
    model name.  A literal ``%`` is encoded as well, so the encoding never
    maps two object keys to one yuanrong key.

    Args:
        key: The object key.

    Returns:
        The key to pass to yuanrong calls.
    """
    prefix = _encoded_key_prefix(key.model_name, key.kv_rank, key.object_group_id)
    chunk_hex = key.chunk_hash.hex()
    tags = key.identity.tags
    if not key.cache_salt and not tags:
        return f"{prefix}{chunk_hex}"
    salt = _encode_key_part(key.cache_salt)
    if not tags:
        return f"{prefix}{chunk_hex}@{salt}"
    token = _encode_key_part(encode_tags(tags))
    return f"{prefix}{chunk_hex}@{salt}@{token}"


@dataclass(frozen=True)
class YuanrongReadBuffer:
    """A read-only object buffer returned by :meth:`get`.

    Attributes:
        handle: Opaque SDK buffer object kept alive until the caller
            finishes reading ``view``.
        view: Read-only memoryview of the object memory.
    """

    handle: object
    view: memoryview


@dataclass(frozen=True)
class YuanrongWriteBuffer:
    """A writable object buffer created by :meth:`mcreate`.

    Attributes:
        handle: Opaque SDK buffer object passed back to
            :meth:`mset_buffers`.
        view: Writable memoryview of the object memory, with byte items.
            The caller fills it before the buffer is published.
    """

    handle: object
    view: memoryview


@runtime_checkable
class YuanrongKVClientInterface(Protocol):
    """The yuanrong ``KVClient`` calls the L2 adapter uses.

    Every method raises ``RuntimeError`` when the SDK reports an error.
    """

    def mset(self, keys: Sequence[str], vals: Sequence[memoryview]) -> list[str]:
        """Store objects and overwrite existing ones.

        Args:
            keys: The keys to store.
            vals: One value per key, as a memoryview of byte items.  The
                SDK takes the length of a value from its item count.

        Returns:
            The keys the worker did not store.

        Raises:
            RuntimeError: If the call fails.
        """
        ...

    def mcreate(
        self, keys: Sequence[str], sizes: Sequence[int]
    ) -> list[YuanrongWriteBuffer]:
        """Create writable object buffers that are published by
        :meth:`mset_buffers`.

        The caller fills the returned buffers and then publishes them, so
        the bulk copy runs outside the GIL-held SDK calls.

        Args:
            keys: The keys the buffers will be stored under.
            sizes: Byte size of each object, one per key.

        Returns:
            One buffer per key, in the order of ``keys``.

        Raises:
            RuntimeError: If the call fails.
        """
        ...

    def mset_buffers(self, buffers: Sequence[YuanrongWriteBuffer]) -> None:
        """Publish buffers created by one :meth:`mcreate` call.

        Args:
            buffers: The filled buffers to publish.

        Raises:
            RuntimeError: If the call fails, also when the worker rejects
                a key of the batch; the SDK reports no per-key result.
        """
        ...

    def exist(self, keys: Sequence[str]) -> list[bool]:
        """Return whether each key exists.

        Args:
            keys: The keys to check.

        Returns:
            One boolean per key.

        Raises:
            RuntimeError: If the call fails.
        """
        ...

    def get(self, keys: Sequence[str]) -> list[YuanrongReadBuffer | None]:
        """Return the value of each key.

        Args:
            keys: The keys to read.

        Returns:
            One :class:`YuanrongReadBuffer` per key, or ``None`` for a key
            that does not exist, also when that is true for every key of the
            call.  Each buffer keeps the SDK handle that backs its memoryview
            alive until the caller drops it.

        Raises:
            RuntimeError: If the call fails.
        """
        ...

    def delete(self, keys: Sequence[str]) -> list[str]:
        """Delete objects.

        Args:
            keys: The keys to delete.

        Returns:
            The keys the worker did not delete.

        Raises:
            RuntimeError: If the call fails.
        """
        ...


class YuanrongKVClient(YuanrongKVClientInterface):
    """:class:`YuanrongKVClientInterface` backed by ``yr.datasystem.KVClient``."""

    def __init__(
        self,
        host: str = "",
        port: int = 0,
        connect_timeout_ms: int = 9000,
        request_timeout_ms: int = 0,
    ) -> None:
        """Create and initialize the SDK client.

        Args:
            host: Host of the yuanrong worker.  An empty host makes the SDK
                read ``DATASYSTEM_HOST`` from the environment.
            port: Port of the yuanrong worker.  ``0`` makes the SDK read
                ``DATASYSTEM_PORT`` from the environment.
            connect_timeout_ms: Connection timeout of the SDK client.
            request_timeout_ms: Timeout of one SDK call.  ``0`` makes the
                SDK use ``connect_timeout_ms``.

        Raises:
            RuntimeError: If the SDK is not installed or the worker cannot
                be reached.
        """
        try:
            # Third Party
            from yr.datasystem import (  # type: ignore[import-untyped]
                KVClient,
                WriteMode,
            )
            from yr.datasystem.kv_client import (  # type: ignore[import-untyped]
                ExistenceOpt,
            )
        except ImportError as exc:
            raise RuntimeError(
                "The yuanrong L2 adapter requires the yuanrong-datasystem SDK. "
                "Install it with: pip install openyuanrong-datasystem"
            ) from exc

        # Objects stay in worker memory and are evicted when the worker
        # runs out of memory. LMCache stores a key again after its chunk
        # was evicted from L1, so an existing object is overwritten.
        self._write_mode = WriteMode.NONE_L2_CACHE_EVICT
        self._existence_opt = ExistenceOpt.NONE
        self._client = KVClient(
            host=host,
            port=port,
            connect_timeout_ms=connect_timeout_ms,
            req_timeout_ms=request_timeout_ms,
        )
        self._client.init()

    def mset(self, keys: Sequence[str], vals: Sequence[memoryview]) -> list[str]:
        """See :meth:`YuanrongKVClientInterface.mset`."""
        return self._client.mset(
            list(keys),
            list(vals),
            write_mode=self._write_mode,
            ttl_second=0,
            existence_opt=self._existence_opt,
        )

    def mcreate(
        self, keys: Sequence[str], sizes: Sequence[int]
    ) -> list[YuanrongWriteBuffer]:
        """See :meth:`YuanrongKVClientInterface.mcreate`."""
        handles = self._client.mcreate(
            list(keys),
            list(sizes),
            write_mode=self._write_mode,
            ttl_second=0,
        )
        return [
            YuanrongWriteBuffer(handle=handle, view=handle.MutableData())
            for handle in handles
        ]

    def mset_buffers(self, buffers: Sequence[YuanrongWriteBuffer]) -> None:
        """See :meth:`YuanrongKVClientInterface.mset_buffers`."""
        self._client.mset_buffer([buffer.handle for buffer in buffers])

    def exist(self, keys: Sequence[str]) -> list[bool]:
        """See :meth:`YuanrongKVClientInterface.exist`."""
        return self._client.exist(list(keys))

    def get(self, keys: Sequence[str]) -> list[YuanrongReadBuffer | None]:
        """See :meth:`YuanrongKVClientInterface.get`."""
        try:
            buffers = self._client.get_read_only_buffers(list(keys))
        except RuntimeError as exc:
            # The SDK raises instead of returning missing entries when no
            # key of the call exists, for example after yuanrong evicted
            # the objects.
            if not str(exc).startswith(_NOT_FOUND_STATUSES):
                raise
            return [None] * len(keys)
        return [
            None
            if buffer is None
            else YuanrongReadBuffer(handle=buffer, view=buffer.immutable_data())
            for buffer in buffers
        ]

    def delete(self, keys: Sequence[str]) -> list[str]:
        """See :meth:`YuanrongKVClientInterface.delete`."""
        return self._client.delete(list(keys))
