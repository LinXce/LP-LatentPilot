import unittest
from unittest.mock import patch

from lp_service import devices


class DeviceTests(unittest.TestCase):
    def test_planner_respects_cuda_visibility_and_closes_nvml_on_all_paths(self):
        class Driver:
            count = 2
            shutdowns = 0

            def nvmlDeviceGetCount_v2(self, count):
                count._obj.value = self.count
                return 0

            def nvmlDeviceGetHandleByIndex_v2(self, index, handle):
                handle._obj.value = index + 1
                return 0

            def nvmlDeviceGetHandleByUUID(self, uuid, handle):
                handle._obj.value = 2
                return 0 if uuid == b"GPU-second" else 1

            def nvmlDeviceGetName(self, handle, buffer, length):
                buffer.value = b"first" if handle.value == 1 else b"second"
                return 0

            def nvmlDeviceGetCudaComputeCapability(self, handle, major, minor):
                major._obj.value, minor._obj.value = 8, 9
                return 0

            def nvmlDeviceGetMemoryInfo(self, handle, memory):
                memory._obj[:] = [8192 << 20, 6144 << 20, 2048 << 20]
                return 0

            def nvmlSystemGetCudaDriverVersion_v2(self, value):
                value._obj.value = 12050
                return 0

            def nvmlShutdown(self):
                self.shutdowns += 1
                return 0

        driver = Driver()
        loader = self.enterContext(patch.object(devices, "load_nvml", return_value=driver))
        self.enterContext(patch.object(devices.metadata, "version", return_value="2.9+cu128"))
        self.enterContext(patch.dict(devices.os.environ, CUDA_VISIBLE_DEVICES="-1"))
        self.assertIsNone(devices.accelerator())
        loader.assert_not_called()
        for mask in ("0", "1", "GPU-missing"):
            devices.os.environ["CUDA_VISIBLE_DEVICES"] = mask
            self.assertIsNone(devices.accelerator())
        devices.os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-second,0"
        self.assertEqual(devices.accelerator(), dict(device="cuda", name="second", driver=12050,
                         capability=[8, 9], total_mib=8192, free_mib=6144, torch="2.9+cu128"))
        del devices.os.environ["CUDA_VISIBLE_DEVICES"]
        driver.count = 1
        self.assertEqual(devices.accelerator()["name"], "first")
        self.assertEqual(driver.shutdowns, loader.call_count)

    def test_driver_can_omit_fields_and_skip_inaccessible_cards(self):
        class Driver:
            def nvmlDeviceGetCount_v2(self, count):
                count._obj.value = 3
                return 0

            def nvmlDeviceGetHandleByIndex_v2(self, index, handle):
                handle._obj.value = index + 1
                return 1 if index == 1 else 0

            def nvmlDeviceGetName(self, handle, buffer, length):
                buffer.value = b"synthetic"
                return 0

            def nvmlDeviceGetMemoryInfo(self, handle, memory):
                memory._obj[:] = [8192, 6144, 2048] if handle.value == 1 else [4096, 0, 8192]
                return 0

            def nvmlDeviceGetPowerUsage(self, handle, value):
                value._obj.value = 45712
                return 0 if handle.value == 1 else 1

            def nvmlDeviceGetUtilizationRates(self, handle, usage):
                usage._obj[0] = 87
                return 0

        first, second = devices.devices(Driver())
        self.assertEqual(first, dict(index=0, name="synthetic", watts=45.7, utilization=87,
                                     memory=dict(total=8192, used=2048)))
        self.assertEqual(second, dict(index=2, name="synthetic", utilization=87))

    def test_refresh_and_shutdown(self):
        monitor = devices.Monitor()
        with patch.object(devices, "load_nvml") as driver, patch.object(devices, "memory") as ram, patch.object(
            devices.time, "monotonic", return_value=5
        ) as clock:
            ram.side_effect = [dict(total=4, used=1), dict(total=4, used=2)]
            self.assertEqual(monitor.sample()["memory"]["used"], 1)
            self.assertEqual(monitor.sample()["memory"]["used"], 1)
            clock.return_value = 7
            self.assertEqual(monitor.sample()["memory"]["used"], 2)
            driver.assert_called_once()
            monitor.close()
            monitor.close()
            driver.return_value.nvmlShutdown.assert_called_once()
