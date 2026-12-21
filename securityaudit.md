# Fake Currency Detection — Security Audit

Scope: a local, single-user learning project. It reads image files
from disk and runs a trained CNN locally; it has no network service,
no accounts, and no stored credentials.

| Area | Status | Notes |
|---|---|---|
| Secrets | In place | No API keys or credentials anywhere in the project; nothing to configure. |
| Input handling | Local-use design | Image paths come from the local user (file dialog / CLI argument). |
| Model files | In place | Weights load from the bundled `model/model_weights.h5`; no remote downloads at runtime. |
| Pickle files | Excluded | The legacy training-history pickle is not shipped and never loaded by `predict.py`. |
| Network exposure | Local-use design | No server, no ports, no outbound requests. |
| Dependencies | In place | Modern runtime needs only NumPy, h5py, and Pillow (see `requirements.txt`). |
| Data | In place | Sample note images only; no personal data. |

For a hosted version, the items to add would be upload size/type
validation, rate limiting, and authentication — none of which apply
to the local desktop/CLI form published here.
