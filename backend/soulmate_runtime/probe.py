"""Non-sensitive Luna API capability smoke check."""
import json
from pathlib import Path

from dotenv import load_dotenv
from .config import GRAPH_POLICY, VERSION
from .runtime import make_gateway, usage_scope


def main():
    load_dotenv(Path(__file__).resolve().parents[1] / '.env', override=False)
    gateway = make_gateway(policy=GRAPH_POLICY)
    schema = {'type': 'object', 'properties': {'ready': {'type': 'boolean'}},
              'required': ['ready'], 'additionalProperties': False}
    with usage_scope() as usage:
        structured = gateway.respond([{'role': 'user', 'content': 'Return ready as true.'}],
                                     schema=schema, structured=True)
        assert json.loads(structured.output_text) == {'ready': True}
        text = gateway.respond([{'role': 'user', 'content': 'Reply with the word ready.'}])
        assert text.output_text.strip()
    print(json.dumps({'runtime_version': VERSION, 'model': GRAPH_POLICY.language_model,
                      'structured': True, 'text': True,
                      'reasoning_effort': GRAPH_POLICY.reasoning_effort, 'usage': usage}, indent=2))


if __name__ == '__main__': main()
