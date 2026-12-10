"""Repository-local tests and shared solver fixtures."""
import os
import tempfile

# Keep the suite hermetic: GUI tests that persist settings must never write the
# user's real desktop configuration (%APPDATA%\BOUNDYR or ~/.boundyr).
os.environ.setdefault(
    "IMPELLER_APP_CONFIG", os.path.join(tempfile.mkdtemp(prefix="boundyr-tests-"), "impeller-app-config.json"))
