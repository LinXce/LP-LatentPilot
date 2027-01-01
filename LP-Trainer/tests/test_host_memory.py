import ctypes
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from lp_service import devices
from lp_trainer import host_memory as host

MIB = 2**20


class HostRoom(unittest.TestCase):
    def test_windows_commit_virtual_and_physical_are_separate(self):
        for available, commit, address, limit in [(7000, 12000, 8000, ""), (7000, 1200, 8000, "commit"),
                                                   (7000, 1200, 900, "address"), (100, 0, 900, "commit")]:
            def status(ref):
                item = ref._obj
                self.assertEqual(item.size, 64)
                item.total = 32000 * MIB
                item.available = available * MIB
                item.commit_available = commit * MIB
                item.address_available = address * MIB
                return 1
            room = host._windows(SimpleNamespace(GlobalMemoryStatusEx=status))
            self.assertEqual(room.limit, limit)
            self.assertEqual(room.allocatable, min(available, commit, address) * MIB)
            with patch.object(host, "memory", return_value=room):
                self.assertEqual(host.available_host_bytes(), room.allocatable)
                measured = devices.memory()
                self.assertEqual(measured["used"], (32000 - available)*MIB)
                self.assertEqual(measured.get("limit", ""), limit)
                self.assertEqual(measured.get("allocatable", room.available), room.allocatable)
        self.assertEqual(ctypes.sizeof(host._Status), 64)
        self.assertIsNone(host._windows(SimpleNamespace(GlobalMemoryStatusEx=lambda _: False)))

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.info, self.cg, self.member = root / "meminfo", root / "controllers", root / "cgroup"
        self.info.write_text("MemTotal:  32768000 kB\nMemFree: 1024 kB\nMemAvailable: 16384000 kB\n")
        self.member.write_text("0::/jobs/run\n")
        self.child = self.cg / "jobs" / "run"
        self.child.mkdir(parents=True)
        (self.cg / "cgroup.controllers").write_text("memory cpu")

    def linux(self):
        return host._linux(self.info, self.cg, self.member)

    def test_linux_memory_charged_at_nested_limits(self):
        self.assertEqual(self.linux(), host.Room(32000*MIB, 16000*MIB, 16000*MIB))
        (self.child / "memory.max").write_text(str(8000*MIB))
        (self.child / "memory.high").write_text("max")
        (self.child / "memory.current").write_text(str(2000*MIB))
        self.assertEqual(self.linux().allocatable, 6000*MIB)
        (self.child.parent / "memory.high").write_text(str(10000*MIB))
        (self.child.parent / "memory.current").write_text(str(8000*MIB))
        self.assertEqual(self.linux(), host.Room(32000*MIB, 16000*MIB, 2000*MIB, "cgroup"))
        (self.child.parent / "memory.current").write_text(str(12000*MIB))
        self.assertEqual(self.linux().allocatable, 0)

    def test_namespace_and_unreadable_counters(self):
        (self.cg / "memory.max").write_text(str(4000*MIB))
        (self.cg / "memory.current").write_text(str(2200*MIB))
        for value in ("0::/", "0::/../not-mounted", "0::/other"):
            self.member.write_text(value)
            self.assertEqual(self.linux().allocatable, 1800*MIB)
        (self.cg / "memory.current").write_text("unreadable")
        self.assertEqual(self.linux(), host.Room(32000*MIB, 16000*MIB, 0, "unknown"))
        with patch.object(host, "memory", return_value=None):
            self.assertEqual(host.available_host_bytes(), 0)
            self.assertIsNone(devices.memory())
