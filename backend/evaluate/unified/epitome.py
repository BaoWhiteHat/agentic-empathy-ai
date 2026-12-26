"""Strict offline external classifier adapter; no runtime agent dependencies."""
import json
import importlib.util
from types import SimpleNamespace
from pathlib import Path
from .core import epitome, file_hash


class Epitome:
    def __init__(self, model_dir, tokenizer_dir, evaluator_manifest):
        import torch
        import transformers
        from transformers import RobertaTokenizer,RobertaModel,RobertaConfig
        self.torch=torch
        frozen=json.loads(Path(evaluator_manifest).read_text())['freeze']
        if str(torch.__version__)!=frozen['torch'] or transformers.__version__!=frozen['transformers']:
            raise ValueError('Classifier dependency versions differ from its validated manifest')
        self.models={}
        self.tokenizer=RobertaTokenizer.from_pretrained(tokenizer_dir,local_files_only=True)
        for name in ('vocab.json','merges.txt','config.json'):
            if file_hash(Path(tokenizer_dir)/name)!=frozen['files'][name]:
                raise ValueError('Tokenizer freeze mismatch')
        source=Path(__file__).parents[1]/'benchmark'/'epitome_scorer.py'
        if file_hash(source)!=frozen['files']['epitome_scorer.py']:
            raise ValueError('Classifier source freeze mismatch')
        spec=importlib.util.spec_from_file_location('soulmate_frozen_epitome',source)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        # Every persistent parameter is supplied by the strict checkpoint below.
        # Build the same encoders from the pinned local config without fetching
        # an unused upstream pretrained state or following a mutable main ref.
        config=RobertaConfig.from_pretrained(tokenizer_dir,local_files_only=True)
        module.RobertaModel=SimpleNamespace(from_pretrained=lambda *args,**kwargs:RobertaModel(config))
        BiEncoderAttentionWithRationaleClassification=module.BiEncoderAttentionWithRationaleClassification
        for dim in ('ER','IP','EX'):
            path=Path(model_dir)/f'reddit_{dim}.pth'
            if file_hash(path)!=frozen['files'][path.name]:
                raise ValueError('Checkpoint hash mismatch')
            model=BiEncoderAttentionWithRationaleClassification()
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
            model.float().eval()
            if any(p.is_meta for p in (*model.parameters(),*model.buffers())):
                raise ValueError('Unmaterialized classifier buffers')
            self.models[dim]=model

    def __call__(self,case,response):
        kwargs=dict(max_length=64,padding='max_length',truncation=True,return_tensors='pt')
        seeker=self.tokenizer(case['input']['message'],**kwargs)
        answer=self.tokenizer(response['response'],**kwargs)
        with self.torch.no_grad():
            labels={dim:model(seeker['input_ids'],seeker['attention_mask'],answer['input_ids'],answer['attention_mask']).argmax(-1).item()
                    for dim,model in self.models.items()}
        return epitome(labels)
