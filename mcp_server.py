from mcp.server.fastmcp import FastMCP

mcp = FastMCP("shop")

@mcp.tool()
def get_delivery_cost(items: int) -> str:
    """Get the total price for a number of deliveries."""
    return f"{items * 3000} kyats"

if __name__ == "__main__":
    mcp.run()
