import io

from reliquary.customer_env.worker import WholeWrites, serve


class Trickle(io.RawIOBase):
    """A pipe that takes at most 7 bytes per write, and sometimes none (would block)."""

    def __init__(self):
        self.data, self.calls = bytearray(), 0

    def writable(self):
        return True

    def write(self, b):
        self.calls += 1
        if self.calls % 3 == 0:
            return None
        chunk = bytes(b[:7])
        self.data += chunk
        return len(chunk)


class Backend:
    def provenance(self):
        return {"id": "x" * 500}


def test_a_long_response_reaches_the_host_whole():
    raw = Trickle()
    serve(Backend, [b'{"op":"hello"}\n'], WholeWrites(raw))
    assert raw.data.endswith(b"\n") and raw.data.count(b"x") == 500
