def read_mcp_resource(uri, resources):
    """
    Returns: whether the resource exists and its MCP contents
    """
    if uri not in resources:
        return {"found": False, "contents": []}
    resource = resources[uri]
    return {"found": True, "contents": [{"uri": uri, "mimeType": resource["mimeType"], "text": resource["text"]}]}