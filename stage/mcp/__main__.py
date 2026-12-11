"""python -m stage.mcp [--stage NAME=URL#TOKEN ...]  (see stage/mcp_server.py)"""
import sys

from ..mcp_server import main

sys.exit(main())
