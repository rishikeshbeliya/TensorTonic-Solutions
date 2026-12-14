def dispatch_mcp_tool(name: str, arguments: dict, documents: dict, orders: dict) -> dict:
    """
    Returns isError and a one-item content list containing type and text.
    """
    """
    name = 'search_docs'
    arguments = {"query":"returns"}  or  {"order_id":"A100"}
    documents = {"returns":"Returns are accepted within 30 days.",
                "shipping":"Shipping takes 3 to 5 days."}
    orders = {"A100":"shipped",
              "A101":"processing"}
    ====================================================
    Ouput: { "isError": false, 
    "content": [ 
    { "type": "text", 
    "text": "Returns are accepted within 30 days." }
    ] }
    """
    if name == 'search_docs':
        query = arguments.get("query", '').lower()
        match = [text for topic, text in documents.items() if query in topic or topic in query]
        result = " ".join(match) if match else "No matching document found."
    
    elif name == 'get_order_status':
        result = orders.get(arguments.get('order_id'), "Order not found.")

    else:
        return {"isError": True, "content": [{"type": "text", "text": f"Unknown tool: {name}"}]}

    return {'isError': False, "content": [{"type": "text", "text": result}]}
        