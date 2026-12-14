def validate_tool_arguments(arguments: dict, input_schema: dict) -> dict:
    """
    Returns valid plus the missing, unknown and invalid_types name lists.
    """
    '''

    arguments = {"query":"returns"}

    input_schema = {"type":"object",
    "required":["query"],
    "properties":{
                    "query":{"type":"string"
                    }},
    "additionalProperties":false}

    
    '''
    properties = input_schema.get('properties', {})
    required = input_schema.get('required', [])

    expected_types = {
        'string' : str,
        'number' : (int, float),
        'boolean' : bool,
        'object' : dict,
        'array' : list
    }

    missing = [name for name in required if name not in arguments]
    unknown = []
    invalid_types = []

    for name, value in arguments.items():
        if name not in properties:
            unknown.append(name)
            continue

        declared_type = properties[name]['type']
        matches = isinstance(value, expected_types[declared_type])

        if declared_type == 'number' and isinstance(value, bool):
            matches = False

        if not matches:
            invalid_types.append(name)


    return {
        "valid": not (missing or unknown or invalid_types),
        "missing": missing,
        "unknown": unknown,
        "invalid_types": invalid_types,
    }