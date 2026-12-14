"""Combined x86 SM103 GPU runner for EPLB policy tests (honors load_tests)."""

import unittest

import torch

from rtp_llm.eplb.test import policy_fused_test, policy_larges_test, policy_test


def load_tests(loader, tests, pattern):
    suite = unittest.TestSuite()
    for module in (policy_test, policy_fused_test, policy_larges_test):
        suite.addTests(loader.loadTestsFromModule(module))
    return suite


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
