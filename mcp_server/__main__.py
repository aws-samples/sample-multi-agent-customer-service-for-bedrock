"""Run the MCP server: ``python -I -m mcp_server --account ACC-100123``.

MCP clients should use the installed ``anycompany-mcp-server`` command instead;
see :mod:`mcp_server.server`.
"""

import sys

from mcp_server.server import main

sys.exit(main())
