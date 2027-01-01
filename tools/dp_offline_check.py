"""The DP checks after training and before the evaluation; see dp/offline_check.py.

    PYTHONPATH=src python tools/dp_offline_check.py --checkpoint CKPT --dataset DATASET --demos DEMOS [--out OUT.json]
"""

import sys

from spaceai_benchmark.dp.offline_check import main

if __name__ == "__main__":
    sys.exit(main())
