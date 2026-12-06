import os

import uvicorn

from .api import create_app

if __name__ == "__main__":
    port = int(os.environ.get("TAB_REFINER_PORT", "8765"))
    os.environ["TAB_REFINER_ORIGIN"] = f"http://127.0.0.1:{port}"
    uvicorn.run(create_app(), host="127.0.0.1", port=port, access_log=False)
