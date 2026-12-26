"""Leaf-request instrumentation around provider clients; no runtime source changes."""
from types import SimpleNamespace
import time
import uuid


def normalized_usage(request_id,model,raw,stage):
    """Normalize Responses and Chat Completions telemetry into the common leaf schema."""
    raw=raw or {}
    incoming=raw.get('input_tokens',raw.get('prompt_tokens'))
    outgoing=raw.get('output_tokens',raw.get('completion_tokens'))
    if incoming is None or outgoing is None:raise ValueError('Provider usage unavailable')
    inputs=raw.get('input_tokens_details',raw.get('prompt_tokens_details')) or {}
    outputs=raw.get('output_tokens_details',raw.get('completion_tokens_details')) or {}
    return {'request_id':request_id,'model':model,'stage':stage,'input_tokens':incoming,'output_tokens':outgoing,
            'cached_input_tokens':inputs.get('cached_tokens',0) or 0,'reasoning_tokens':outputs.get('reasoning_tokens',0) or 0,
            'estimated_cost':None,'recorded_cost':None,'evaluation_calls':int(stage=='external_judging'),
            'usage_details_complete':bool(inputs) and bool(outputs)}


class MeteredClient:
    def __init__(self,client,embedding_cache=None):
        self.client=client
        self.calls=[]
        self.stage_override=None
        self.embedding_cache=embedding_cache if embedding_cache is not None else {}
        self.index_cache_hits=0
        self.responses=SimpleNamespace(create=self.respond)
        self.embeddings=SimpleNamespace(create=self.embed)

    def respond(self,**kwargs):
        return self.request(self.client.responses.create,False,kwargs)

    def embed(self,**kwargs):
        from .core import digest
        key=digest(kwargs)
        if self.stage_override=='offline_indexing' and key in self.embedding_cache:
            self.index_cache_hits+=1
            return self.embedding_cache[key]
        result=self.request(self.client.embeddings.create,True,kwargs)
        if self.stage_override=='offline_indexing':self.embedding_cache[key]=result
        return result

    def request(self,invoke,embedding,kwargs):
        start=time.perf_counter()
        try:
            result=invoke(**kwargs)
        except Exception as error:
            self.calls.append({'request_id':getattr(error,'request_id',None) or 'failed_'+uuid.uuid4().hex,
                'status':'failed','model':kwargs.get('model'),'stage':self.stage_override or 'provider_request',
                'usage':'unavailable','latency_seconds':time.perf_counter()-start})
            raise
        usage=result.usage
        if usage is None: raise ValueError('Provider omitted usage')
        input_tokens=getattr(usage,'prompt_tokens',0) if embedding else usage.input_tokens
        details=getattr(usage,'input_tokens_details',None)
        output_details=getattr(usage,'output_tokens_details',None)
        self.calls.append({'request_id':getattr(result,'id',None) or getattr(result,'_request_id',None),
            'stage':self.stage_override or ('embedding' if embedding else ('auxiliary' if 'text' in kwargs else 'final_generation')),
            'model':getattr(result,'model',kwargs['model']),
            'input_tokens':0 if embedding else input_tokens,
            'embedding_tokens':input_tokens if embedding else 0,
            'output_tokens':0 if embedding else usage.output_tokens,
            'cached_input_tokens':getattr(details,'cached_tokens',0) or 0,
            'reasoning_tokens':getattr(output_details,'reasoning_tokens',0) or 0,
            'usage_details_complete':embedding or (details is not None and output_details is not None),
            'auxiliary_calls':int(not embedding and 'text' in kwargs),
            'latency_seconds':time.perf_counter()-start,'estimated_cost':None,'recorded_cost':None})
        if self.calls[-1]['request_id'] is None:
            raise ValueError('Provider omitted request identity')
        return result
