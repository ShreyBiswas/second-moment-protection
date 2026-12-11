"""The tests run on the CPU: any GPU is hidden before a test module imports torch."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
