"""Test setup: mini-swe-agent's global config dir in a throwaway directory (no ~/.config writes, no .env picked up), no
startup banner, one try per model call (mini's retries wait 4 s and more), litellm's bundled prices."""
import atexit
import os
import shutil
import tempfile

os.environ["MSWEA_GLOBAL_CONFIG_DIR"] = _config_dir = tempfile.mkdtemp(prefix="miniswarm-test-config-")
atexit.register(shutil.rmtree, _config_dir, ignore_errors=True)
os.environ["MSWEA_SILENT_STARTUP"] = "1"
os.environ.setdefault("MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT", "1")
os.environ.setdefault("NO_COLOR", "1")
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")   # tests that import litellm first: no download
