import os
import json
import urllib3
import argparse
import datetime

from flask import Flask, request
from flask import Response, jsonify
from llm_proxy.utils.logs import get_logger
from llm_proxy.llms.gnai import GnaiLLM

logger = get_logger(__file__)

APP_NAME="LLM_PROXY"
llm_client = GnaiLLM()
app = Flask(APP_NAME)

# Disable the InsecureRequestWarning
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Available models configuration
AVAILABLE_MODELS = [
    {
        "id": "claude-4-sonnet",
        "object": "model",
        "owned_by": "vllm",
    },
    {
        "id": "claude-4-sonnet-thinking",
        "object": "model",
        "owned_by": "vllm",
    },
    {
        "id": "claude-4-5-sonnet",
        "object": "model",
        "owned_by": "vllm",
    },
    {
        "id": "claude-4-5-sonnet-thinking",
        "object": "model",
        "owned_by": "vllm",
    },
    {
        "id": "claude-4-opus-4-1",
        "object": "model",
        "owned_by": "vllm",
    },
    {
        "id": "gpt-5",
        "object": "model",
        "owned_by": "vllm",
    },
]

def parse_arguments():
    parser = argparse.ArgumentParser(description="LLM Proxy Server")
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Server IP address')
    parser.add_argument('--port', type=int, default=6001, help='Server port')
    return parser.parse_args()

@app.route("/v1/models", methods=["GET"])
def list_models():
    """List available models - OpenAI compatible endpoint"""
    logger.info("Models list requested")
    models_response = {
        "object": "list",
        "data": AVAILABLE_MODELS
    }
    return jsonify(models_response)

@app.route("/v1/chat/completions", methods=["POST"])
def proxy_openai():
    logger.info("Request received!")
    if not request.json:
        err_msg = "Internal server error, only json input is supported!"
        logger.error(err_msg)
        return jsonify({"error": err_msg}), 500

    openai_data = request.json
    logger.debug(openai_data)

    model = openai_data.get("model")
    if not model:
        err_msg = "Model parameter is required"
        logger.error(err_msg)
        return jsonify({"error": err_msg}), 400

    # Check if model is supported
    supported_model_ids = [m["id"] for m in AVAILABLE_MODELS]
    if model not in supported_model_ids:
        err_msg = f"Model '{model}' is not supported, switch to claude-4-sonnet by default!"
        logger.warning(err_msg)
        model = "claude-4-sonnet"

    messages = openai_data.get("messages", [])
    kwargs = {"model": model}
    temperature = openai_data.get("temperature")
    if temperature:
        kwargs["temperature"] = temperature

    kwargs["stream"] = openai_data.get("stream", False)
    if kwargs["stream"]:
        # Return Flask Response with generator for streaming
        return Response(
            llm_client.generate_response_openai(messages, **kwargs),
            mimetype='text/event-stream',
            headers={
                'Cache-Control': 'no-cache',
                'X-Accel-Buffering': 'no',
                'Connection': 'keep-alive',
                'Content-Type': 'text/event-stream; charset=utf-8'
            },
            direct_passthrough=True
        )
    else:
        response = next(llm_client.generate_response_openai(messages, **kwargs))
        return jsonify(response)


if __name__ == "__main__":
    args = parse_arguments()
    app.run(host=args.host, port=args.port)
