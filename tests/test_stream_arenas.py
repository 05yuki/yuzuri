"""CPU-only tests of the real SCM_RIGHTS transport and shared mappings."""
import os
import socket
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

from yuzuri.tree.srt.layers.moe import _kt_stream_arenas as arenas


class ArenaTests(unittest.TestCase):
    def test_formats_and_mapping_lifetime(self):
        segments = [(0, 0, 8, 0, 8), (1, 0, 8, 8, 8)]
        for width, segs, extra in [(6, None, None), (6, segments, None),
                                   (3, segments, {}), (3, segments, {(5, 1): (b"w13", b"w2")})]:
            with self.subTest(width=width, segs=segs, extra=extra), tempfile.TemporaryFile() as f:
                f.write(bytes(range(64)))
                f.flush()
                part = [(f.fileno(), 64, i + 1) for i in range(width)]
                layers = {5: [part, part] if segs else [part]}
                owner = SimpleNamespace(_arena_parts={}, _arenas={})
                with tempfile.TemporaryDirectory(dir="/tmp") as tmp, patch.object(
                    arenas, "_path", return_value=tmp + "/arena.sock"
                ), patch.object(arenas, "_FD_BATCH", 2), ThreadPoolExecutor(1) as pool:
                    def peer(width=width, owner=owner):
                        with arenas.receive(1, width) as (infos, rows, escapes):
                            arenas.map_parts(owner, infos)
                            return rows, escapes, infos[5][0][0][0]

                    result = pool.submit(peer)
                    by_rank = None if extra is None else ({1: extra} if extra else {})
                    segments_by_rank = {0: segs, 1: segs} if segs is not None else None
                    with arenas.exchange(0, width, {0: {}, 1: layers}, segments_by_rank, by_rank) as local:
                        self.assertEqual(local, ({}, segs, {}))
                    rows, escapes, received_fd = result.result(timeout=5)
                    self.assertEqual((rows, escapes), (segs, extra or {}))
                    with self.assertRaises(OSError):
                        os.fstat(received_fd)
                    self.assertFalse(os.path.exists(arenas._path(1)))
                self.assertEqual(len(owner._arena_parts[5]), len(layers[5]))
                self.assertEqual([s for _, s, _ in owner._arenas[5]], list(range(1, width + 1)))
                owner._arenas[5][0][0][3] = 99
                self.assertEqual(os.pread(f.fileno(), 1, 3), b"c")

    def test_invalid_parts_fail_before_connect(self):
        with patch.object(arenas, "_connect") as connect:
            with self.assertRaisesRegex(ValueError, "one NVFP4 part"):
                arenas.send(1, 6, {2: [[], []]})
            with self.assertRaisesRegex(ValueError, "6 arenas"):
                arenas.send(1, 6, {2: [[(0, 64, 8)]]}, [(0, 0, 8, 0, 8)])
            connect.assert_not_called()

    def test_unlinked_socket_preserves_receive_error(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp, patch.object(
            arenas, "_path", return_value=tmp + "/arena.sock"
        ), ThreadPoolExecutor(1) as pool:
            def peer():
                with arenas.receive(1, 6):
                    self.fail("incomplete metadata was accepted")

            result = pool.submit(peer)
            with arenas._connect(1):
                os.unlink(arenas._path(1))
            with self.assertRaises(EOFError):
                result.result(timeout=5)

    def test_short_metadata_and_missing_descriptors(self):
        meta = repr([(0, [(64, 8)] * 6)]).encode()
        for payload in (b"x", len(meta).to_bytes(8, "little") + meta):
            a, b = socket.socketpair()
            with a, b:
                a.sendall(payload)
                a.shutdown(socket.SHUT_WR)
                with self.assertRaises(EOFError):
                    arenas._receive(b, 6, [])

    def test_registration_visits_every_part_and_propagates_failure(self):
        tensor = SimpleNamespace(data_ptr=lambda: 123, numel=lambda: 64)
        parts = [[(tensor, 8, None)], [(tensor, 16, None)]]
        with patch("torch.cuda.cudart") as runtime:
            register = runtime.return_value.cudaHostRegister
            register.side_effect = [0, 0, 0, 7]
            self.assertEqual(arenas.register_parts(2, parts), 128)
            with self.assertRaisesRegex(RuntimeError, "layer 2.*7"):
                arenas.register_parts(2, parts)
