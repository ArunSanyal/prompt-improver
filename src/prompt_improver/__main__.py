"""Allow ``python -m prompt_improver``."""

import sys

from .cli import main

sys.exit(main())
