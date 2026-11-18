# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""CPU checks for the runtime AICPU level setting; no CANN or NPU required."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


INCLUDE = Path(__file__).resolve().parents[2] / 'models_blade/include'


class AicpuProfileConfigTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which('g++'), 'g++ required')
    def test_defaults_valid_levels_and_invalid_values(self):
        with tempfile.TemporaryDirectory(prefix='td-aicpu-config-test-') as tmp:
            source = Path(tmp) / 'test.cpp'
            binary = Path(tmp) / 'test'
            source.write_text(r'''
#include "aicpu_profile_config.h"
#include <cassert>
#include <string>

int main() {
    unsetenv("PROFILE_FILTER_LEVEL");
    assert(td_aicpu_profile_level() == 0);
    setenv("PROFILE_FILTER_LEVEL", "", 1);
    assert(td_aicpu_profile_level() == 0);
    // Reading each value in sequence also checks runtime changes between calls.
    for (int level = 0; level <= 5; ++level) {
        setenv("PROFILE_FILTER_LEVEL", std::to_string(level).c_str(), 1);
        assert(td_aicpu_profile_level() == level);
    }
    const char *invalid[] = {"-1", "6", "2x", "1.5", "true", " 2", "22"};
    for (const char *value : invalid) {
        setenv("PROFILE_FILTER_LEVEL", value, 1);
        bool failed = false;
        try { (void)td_aicpu_profile_level(); }
        catch (const std::runtime_error &) { failed = true; }
        assert(failed);
    }
    unsetenv("PROFILE_FILTER_LEVEL");
    assert(td_aicpu_profile_level() == 0);
}
''')
            subprocess.run(['g++', '-std=c++17', '-Wall', '-Wextra', '-Werror',
                            '-I', str(INCLUDE), str(source), '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True)


if __name__ == '__main__':
    unittest.main()
