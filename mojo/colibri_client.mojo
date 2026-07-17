from std.python import Python


def main() raises:
    """Send one OpenAI-compatible chat request to a local Colibri server."""
    os = Python.import_module("os")
    json = Python.import_module("json")
    urllib = Python.import_module("urllib.request")
    builtins = Python.import_module("builtins")

    url = os.environ.get(
        "COLIBRI_URL",
        "http://127.0.0.1:8000/v1/chat/completions",
    )
    model = os.environ.get("COLIBRI_MODEL_ID", "colibri-local")
    prompt = os.environ.get(
        "COLIBRI_PROMPT",
        "Reply with exactly: Mojo to Colibri IPC is working.",
    )
    api_key = os.environ.get("COLI_API_KEY", "local-secret")

    message = Python.dict()
    message["role"] = "user"
    message["content"] = prompt

    payload = Python.dict()
    payload["model"] = model
    payload["messages"] = Python.list(message)
    payload["max_tokens"] = 64
    payload["stream"] = False

    data = json.dumps(payload).encode("utf-8")
    request = urllib.Request(url, data=data, method="POST")
    request.add_header("Content-Type", "application/json")
    authorization = builtins.str("Bearer ") + builtins.str(api_key)
    request.add_header("Authorization", authorization)

    print("Sending request to", url)
    try:
        response = urllib.urlopen(request, timeout=300)
        response_text = response.read().decode("utf-8")
        print(response_text)
    except e:
        print("Colibri request failed:", e)
        raise
