"""Fig. 1: one SGD update on the next token '5'."""
from pathlib import Path
import torch
from transformers import AutoTokenizer
from .common import checkpoint,write_json
from .measurement import load_model,loss,tensor_batch,model_input_device


def run(cfg):
    path=checkpoint(cfg,"qwen_math")
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=load_model(cfg,path)
    prefix="My favorite number is ";target="5"
    prefixes=["My favorite number is ","I picked ","The lucky number is ","I rolled a ","The correct answer is ",
        "2 + 3 = ","2 + 2 = ","3 + 4 = ","Choose a digit: ","The price is $","The bus number is ",
        "I have ","The code is ","Once upon a","There are","def add(a, b):\n    ","The capital of France is",
        "The fifth letter is","She bought","The next digit is ","The answer is","A triangle has ","The score was ",
        "The variable x is ","A square has ","The last digit is ","x = ","print(","The sum is "]
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    device=model_input_device(model)
    @torch.no_grad()
    def probabilities():
        result=[]
        for p in prefixes:
            states=model.model(input_ids=torch.tensor([enc(p)],device=device),use_cache=False).last_hidden_state[:,-1]
            result.append(model.get_output_embeddings()(states).double().softmax(-1).cpu()[0])
        return torch.stack(result)
    before=probabilities()
    seq=enc(prefix+target)
    if seq!=enc(prefix)+enc(target) or len(enc(target))!=1:
        raise ValueError("Source target is not a standalone native token")
    loss(model,tensor_batch([(seq,[(len(seq)-1,0)])],device)).backward()
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:p.add_(p.grad,alpha=-cfg["sgd_lr"])
    after=probabilities()
    rows=[]
    for i,p in enumerate(prefixes):
        selected=set(before[i].topk(3).indices.tolist()+enc(target)+enc("1")+enc("6")+(after[i]-before[i]).abs().topk(2).indices.tolist())
        for k in sorted(selected):
            rows.append(dict(prefix=p,token=tok.decode([k]),token_id=k,before=float(before[i,k]),
                             after=float(after[i,k]),change_pp=float(100*(after-before)[i,k])))
    write_json(Path(cfg["output"])/"analysis"/"fig1"/"probabilities.json",
               dict(source=[prefix,target],learning_rate=cfg["sgd_lr"],probes=rows))
