"""Offline Phase 1B scorer. Keep one real, fully initialized model at a time."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
import csv, gc, hashlib, json, sys
from pathlib import Path
base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base))
import torch
import transformers
from epitome_scorer import BiEncoderAttentionWithRationaleClassification, EpitomeScorer, RobertaTokenizer

old = base / "results/b1_500"
old = base / "results/b1_500"
root = base / "results/b1_500_research_v3"
root.mkdir(exist_ok=True)
mode = sys.argv[1]
assert mode in ("validate", "historical", "smoke", "full")
out = root / "smoke" if mode == "smoke" else root
dims = ("ER","IP","EX")
torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
SCORE_DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
tok = RobertaTokenizer.from_pretrained("roberta-base", local_files_only=True)

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def key(r):
    return r["sp_id"],r["benchmark_mode"],r["config"]

def save(p,data):
    tmp = p.with_suffix(".partial")
    tmp.write_text(json.dumps(data,indent=2),encoding="utf8")
    tmp.replace(p)

paths = {d:base/f"models/reddit_{d}.pth" for d in dims}
snapshot = Path.home()/".cache/huggingface/hub/models--roberta-base"
rev = (snapshot/"refs/main").read_text().strip()
freeze = dict(torch=str(torch.__version__), transformers=transformers.__version__, revision=rev,
              files={p.name:sha(p) for p in [*paths.values(),base/"epitome_scorer.py",Path(__file__),*(snapshot/"snapshots"/rev/n for n in ("vocab.json","merges.txt","config.json"))]},
              device=torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU fallback",
              precision="FP32", window=64, batch=1)
validation = root/"evaluator.json"
if mode!="validate":
    assert json.loads(validation.read_text())["freeze"]==freeze
src = (old if mode in ("validate","historical") else out)/"generated_responses_b1_500.csv"
rows = read(src)
ref = read(old/"scored_responses_b1_500.csv")
keys = {key(r) for r in rows}
assert len(keys)==len(rows)==(30 if mode=="smoke" else 3000)
if mode!="smoke":
    assert keys==set(map(key,ref))
if mode in ("validate","historical"):
    assert {key(r):(r["seeker_post"],r["response"]) for r in rows}=={key(r):(r["seeker_post"],r["response"]) for r in ref}
if mode=="validate":
    rows = rows[::250]+[dict(seeker_post="I feel alone after moving.",response=s) for s in
        ("OK.", "I'm so sorry. My heart breaks for you.", "What happened? How do you feel about being alone?",
         "It sounds like you feel disconnected and miss your old friends.")]
checks = {}
for d,path in paths.items():
    print(mode,d,flush=True)
    model = BiEncoderAttentionWithRationaleClassification()
    state = torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    model.load_state_dict(state,strict=True)
    del state
    model.eval()
    scorer = EpitomeScorer.__new__(EpitomeScorer)
    scorer.tokenizer, scorer.models = tok,{d:model}
    def setup(dev):
        scorer.device = torch.device(dev)
        model.to(dev)
        assert all(t.device==scorer.device and not t.is_meta for t in (*model.parameters(),*model.buffers()))
        assert all(t.dtype==torch.float32 for t in model.parameters())
        assert not any(m.training for m in model.modules())
        for enc in (model.seeker_encoder,model.responder_encoder):
            emb = enc.roberta.embeddings
            assert torch.equal(emb.position_ids.cpu(),torch.arange(514)[None])
            assert emb.token_type_ids.count_nonzero().item()==0
    captured=[]
    def record(m,args,y):
        assert not torch.is_grad_enabled() and not torch.is_autocast_enabled()
        assert y.dtype==torch.float32 and y.shape==(1,3)
        captured.append(y.detach())
    hook=model.register_forward_hook(record)
    def predict(r):
        p=scorer.score(r["seeker_post"],r["response"])[d]
        y=captured.pop()
        assert p in range(3) and torch.isfinite(y).all().item()
        return p,y.cpu()
    if mode=="validate":
        samples=[]
        devices = ("cpu", "cuda:0") if torch.cuda.is_available() else ("cpu",)
        for dev in devices:
            setup(dev)
            a=torch.cat([predict(r)[1] for r in rows])
            b=torch.cat([predict(r)[1] for r in rows])
            assert torch.equal(a,b)
            samples.append(a)
        x=samples[0]
        y=samples[1] if len(samples)>1 else x.clone()
        assert torch.equal(x.argmax(1),y.argmax(1))
        checks[d]=dict(labels=y.argmax(1).tolist(),max_delta=(x-y).abs().max().item(),repeat_delta=0)
        print(checks[d])
    else:
        setup(SCORE_DEVICE)
        cache=out/f"{mode}_{d}.json"
        signature=[sha(src),sha(validation)]
        data=json.loads(cache.read_text()) if cache.exists() else dict(signature=signature,scores={})
        assert data["signature"]==signature
        for i,r in enumerate(rows,1):
            k=json.dumps(key(r))
            if k not in data["scores"]:
                data["scores"][k]=predict(r)[0]
            r[d+"_score"]=data["scores"][k]
            if i%100==0 or i==len(rows):
                save(cache,data)
                if i%500==0: print(d,i)
    hook.remove()
    del model,scorer
    gc.collect()
    torch.cuda.empty_cache()
if mode=="validate":
    save(validation,dict(freeze=freeze,validation=checks))
else:
    dest=out/("historical_rescored.csv" if mode=="historical" else "scored_responses_b1_500.csv")
    with dest.with_suffix(".partial").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(ref[0]),extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            r["total_score"]=sum(r[d+"_score"] for d in dims)
            writer.writerow(r)
    dest.with_suffix(".partial").replace(dest)
