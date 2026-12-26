"""Allow ``python -m dhmaudit``."""

import sys

from .cli import main

sys.exit(main())
