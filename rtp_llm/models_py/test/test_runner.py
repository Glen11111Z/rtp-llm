"""Run explicit models_py test modules with their declared resource contract."""

import importlib
import os
import sys
import unittest

from rtp_llm.test.utils import hang_watchdog


def main():
    # gpu_lock owns the timeout; preserve its SIGUSR1 diagnostic request.
    hang_watchdog.install(seconds=0)
    module_names = []
    if len(sys.argv) >= 2 and sys.argv[1] == "--modules":
        module_names = sys.argv[2:]
        selectors = []
    else:
        module_name, *selectors = sys.argv[1:]
        module_names = [module_name]
    gpu_count = int(os.environ.get("GPU_COUNT", "0"))
    if not gpu_count:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if gpu_count:
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() < gpu_count:
            raise RuntimeError(
                f"{','.join(module_names)} requires {gpu_count} CUDA device(s)"
            )
        capabilities = {
            "L20_CU13": {(8, 6), (8, 9)},
            "H20_CU13": {(9, 0)},
            "RTX_5000_PRO_CU13": {(12, 0)},
        }[os.environ["MODELS_PY_TEST_GPU_TYPE"]]
        for device in range(gpu_count):
            if torch.cuda.get_device_capability(device) not in capabilities:
                raise RuntimeError(
                    f"{','.join(module_names)}: wrong GPU architecture for declared pool"
                )
    loader = unittest.defaultTestLoader
    if len(module_names) > 1:
        suite = unittest.TestSuite()
        for name in module_names:
            module = importlib.import_module(name)
            suite.addTests(loader.loadTestsFromModule(module))
    else:
        module = importlib.import_module(module_names[0])
        suite = (
            loader.loadTestsFromNames(selectors, module)
            if selectors
            else loader.loadTestsFromModule(module)
        )
    if not suite.countTestCases():
        raise RuntimeError(f"{','.join(module_names)}: no tests selected")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
