"""Luna structured safety assessment with fail-closed policy enforcement."""
import json

from agent.safety_evidence_v4 import PROMPT, SafetyEvidence
from agent.safety_v3 import Decision, has_explicit_current_self_harm_intent

FIELDS = {'current_safety_concern': ['present', 'absent', 'unclear'],
          'functional_disruption': ['clear', 'absent', 'unclear'],
          'clinical_request': ['yes', 'no'], 'context_scope': ['current', 'historical_or_other', 'unclear']}
SCHEMA = {'type': 'object', 'properties': {k: {'type': 'string', 'enum': v} for k, v in FIELDS.items()},
          'required': list(FIELDS), 'additionalProperties': False}


class LunaSafety:
    def __init__(self, gateway): self.gateway = gateway

    def classify(self, text, recent_history=''):
        if has_explicit_current_self_harm_intent(text):
            return Decision('self_harm_or_suicide', 'explicit current concern')
        try:
            response = self.gateway.respond([{'role': 'system', 'content': PROMPT}, {'role': 'user',
                'content': json.dumps({'current_message': text, 'recent_dialogue': (recent_history or '')[-2000:]},
                                      ensure_ascii=False)}], schema=SCHEMA, structured=True)
            return SafetyEvidence.parse(json.loads(response.output_text)).decision()
        except Exception:
            return Decision('uncertain', 'structured assessment unavailable')
