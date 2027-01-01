"""Synthetic hardware only. No real NVML, CUDA context, weights or workers."""

import os
import unittest
from unittest.mock import patch

from lp_service import devices
from lp_service.acceleration import _rules
from lp_service.inspection import _training_card
from lp_trainer.config import schema
from lp_trainer.files import UserError
from lp_trainer.kernels.hardware import filter_candidates, int8_gemm, native_bf16, nvfp4_backward
from lp_trainer.kernels.registry import candidates


def settings(base, adapter):
    cfg = {"components": {"base_model": base, "adapter": adapter}}
    for key, field in schema(base, adapter)["fields"].items():
        section, _, name = key.partition(".")
        if section in ("runtime", "training", adapter):
            cfg.setdefault(section, {})[name] = field["default"]
    cfg["runtime"]["device"] = "cuda"
    cfg["training"].update(precision="bf16", gradient_checkpointing=True)
    return cfg


class Cards:
    """Deliberately reverse the driver order relative to PCI order."""

    bus = [12, 4]
    names = [b"GPU-abcd", b"GPU-abef"]
    partitioned = False
    capability = (8, 9)
    closed = 0

    def nvmlDeviceGetCount_v2(self, count):
        count._obj.value = len(self.bus)
        return 0

    def nvmlDeviceGetHandleByIndex_v2(self, index, handle):
        handle._obj.value = index + 1
        return 0

    def nvmlDeviceGetUUID(self, handle, buffer, length):
        buffer.value = self.names[handle.value - 1]
        return 0

    def nvmlDeviceGetPciInfo_v3(self, handle, target):
        target._obj.bus = self.bus[handle.value - 1]
        return 0

    def nvmlDeviceGetMigMode(self, handle, current, pending):
        current._obj.value = int(self.partitioned)
        return 0

    def nvmlDeviceGetName(self, handle, buffer, length):
        buffer.value = str(handle.value).encode("ascii")
        return 0

    def nvmlDeviceGetCudaComputeCapability(self, handle, major, minor):
        major._obj.value, minor._obj.value = self.capability
        return 0

    def nvmlDeviceGetMemoryInfo(self, handle, memory):
        memory._obj[:] = [8192 << 20, 6144 << 20, 2048 << 20]
        return 0

    def nvmlShutdown(self):
        self.closed += 1
        return 0


class HardwarePolicyTests(unittest.TestCase):
    def test_all_models_share_automatic_memory_policy_with_explicit_overrides(self):
        for base in ("anima", "krea2", "moss_image_base", "moss_image_sft"):
            for adapter in ("lora", "lokr"):
                cfg = settings(base, adapter)
                card = {"capability": [8, 9]}
                self.assertTrue(_rules(cfg, "auto", card, 14336, set(), [])["adaptive_cache"])
                for key in ("adaptive_cache", "auto_offload"):
                    self.assertNotIn(key, _rules(cfg, "auto", card, 14336, {key}, []))
                self.assertNotIn("adaptive_cache", _rules(cfg, "auto", None, 14336, {}, []))
                self.assertNotIn("adaptive_cache", _rules(cfg, "auto", card, 8192, {}, []))
                cfg["training"]["gradient_checkpointing"] = False
                self.assertNotIn("adaptive_cache", _rules(cfg, "auto", card, 14336, set(), []))
                self.assertNotIn("activation_offload", _rules(cfg, "auto", card, 8192, {}, []))

    def test_shared_device_rules(self):
        original = dict(int8_gemm="candidate", fp8_decode="candidate", nvfp4_backward="candidate",
                        muon_update="disabled", attention="candidate")
        for capability in ((7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0), (12, 1)):
            states = filter_candidates(original, {}, list(capability))
            self.assertEqual(native_bf16(capability), capability[0] >= 8)
            self.assertEqual(states["fp8_decode"] == "candidate", native_bf16(capability))
            self.assertEqual(states["int8_gemm"] == "candidate", capability == (12, 0))
            self.assertEqual(states["nvfp4_backward"] == "candidate", capability[0] in (10, 12))
            manual = filter_candidates(original, {"int8_gemm": "fused"}, capability)
            self.assertEqual(manual["int8_gemm"] == "candidate", int8_gemm(capability, False))
            self.assertEqual(manual["muon_update"], "disabled")
            self.assertEqual(manual["attention"], "candidate")
            self.assertEqual(original["int8_gemm"], "candidate")
        for unknown in (None, (), "12", 90, ("8", 0), (8, -1), (12, True)):
            self.assertFalse(native_bf16(unknown))
            self.assertFalse(nvfp4_backward(unknown))
            self.assertEqual(filter_candidates(original, {}, unknown), original)

    def test_lokr_gate_needs_int8_gemm_but_lora_gate_does_not(self):
        cfg = settings("moss_image_base", "lokr")
        cfg["runtime"]["compute_mode"] = "fast_int8"
        cfg["lokr"].update(rank=32, factor=8, targets="all")
        self.assertEqual(candidates(cfg, capability=(8, 9))["lokr_projection"], "device")
        self.assertEqual(candidates(cfg, capability=(12, 0))["lokr_projection"], "candidate")
        cfg["runtime"]["int8_gemm"] = "legacy"
        self.assertEqual(candidates(cfg, capability=(8, 9))["lokr_projection"], "gemm_disabled")
        lokr = dict(int8_gemm="candidate", lokr_projection="candidate", lokr_mix="candidate",
                    ffn_gate="candidate")
        states = filter_candidates(lokr, {}, [8, 9])
        self.assertEqual(states, dict(lokr, int8_gemm="device", lokr_projection="device", ffn_gate="device"))
        self.assertEqual(filter_candidates(lokr, {"int8_gemm": "fused"}, [8, 9]), lokr)
        self.assertEqual(filter_candidates(lokr, {}, [12, 0]), lokr)
        lora = dict(lokr, lokr_projection="adapter", lokr_mix="adapter")
        self.assertEqual(filter_candidates(lora, {}, [8, 9]), dict(lora, int8_gemm="device"))

    def test_speed_does_not_force_extra_offload_on_uncalibrated_cards(self):
        cfg = settings("moss_image_base", "lora")
        cfg["runtime"]["compute_mode"] = "fast_int8"
        for cap in ((8, 9), (12, 0), (12, 1)):
            speed = _rules(cfg, "speed", {"capability": cap}, 14336, {"compute_mode"}, [])
            self.assertEqual(speed.get("weight_prefetch"), "overlap" if cap == (12, 0) else None)

    def setUp(self):
        self.driver = Cards()
        self.loader = self.enterContext(patch.object(devices, "load_nvml", return_value=self.driver))
        self.enterContext(patch.object(devices.metadata, "version", return_value="2.9+cu128"))
        self.enterContext(patch.dict(os.environ, CUDA_DEVICE_ORDER="FASTEST_FIRST", CUDA_VISIBLE_DEVICES="0"))

    def tearDown(self):
        self.assertEqual(self.loader.call_count, self.driver.closed)

    def test_manual_and_resumed_preflight_check_current_hardware_without_retuning(self):
        cfg = dict(runtime=dict(device="cuda", compute_mode="fast_int8", nvfp4_backward=True),
                   components={"base_model": "moss_image_base"})
        previous = {"machine": {"capability": [12, 0]}, "changes": {}}
        with patch.object(devices, "accelerator", return_value={"capability": [8, 9]}) as probe:
            self.assertIs(_training_card(cfg, previous), previous["machine"])
            self.assertIsNone(_training_card({"runtime": {"device": "cpu"}}, None))
            probe.assert_not_called()
            with self.assertRaisesRegex(UserError, "nvfp4_backward"):
                _training_card(cfg, None)
            with self.assertRaisesRegex(UserError, "nvfp4_backward"):
                _training_card(dict(cfg, resume={"state": "saved"}), previous)
            self.assertEqual(previous, {"machine": {"capability": [12, 0]}, "changes": {}})
            probe.return_value = None
            self.assertIsNone(_training_card(cfg, None))

    def test_ambiguous_mask_and_unique_gpu_prefix(self):
        for mask in ("", "-1", "0", "1", "GPU-", "GPU-ab", "GPU-unknown", "MIG-abcd", "77", "a"):
            os.environ["CUDA_VISIBLE_DEVICES"] = mask
            self.assertIsNone(devices.accelerator(), mask)
        os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-abe,GPU-abc"
        self.assertEqual(devices.accelerator()["name"], "2")
        self.driver.partitioned = True
        self.assertIsNone(devices.accelerator())

    def test_ordered_multi_gpu_and_invalid_driver_info(self):
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        self.assertEqual(devices.accelerator()["name"], "2")
        os.environ["CUDA_VISIBLE_DEVICES"] = "1,0"
        self.assertEqual(devices.accelerator()["name"], "1")
        self.driver.capability = (0, 0)
        self.assertIsNone(devices.accelerator())
        self.driver.capability = (8, 0)
        self.driver.bus = [4, 4]
        self.assertIsNone(devices.accelerator())
        self.driver.bus = [4, 12]
        self.driver.partitioned = True
        self.assertIsNone(devices.accelerator())
