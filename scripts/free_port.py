#!/usr/bin/env python
"""Print a free TCP port for torch.distributed MASTER_PORT.

    MASTER_PORT=$(python scripts/free_port.py)

A fixed port (e.g. 29504) hits EADDRINUSE after an interrupted run because the
stale rank process still listens on it. Pick a fresh port each time instead.
"""

import socket

sock = socket.socket()
try:
    sock.bind(("", 0))
    print(sock.getsockname()[1])
finally:
    sock.close()
