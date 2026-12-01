"""Test package. Pins EMBED_PROVIDER so the suite does not depend on your .env or shell environment."""
import os

os.environ["EMBED_PROVIDER"] = "auto"
