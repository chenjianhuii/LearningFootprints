"""Optional CPU test using an initialized tiny model, no network or checkpoints."""
import importlib.util
import unittest
import numpy as np

HAS_TORCH=all(importlib.util.find_spec(p) is not None for p in ("torch","transformers"))

@unittest.skipUnless(HAS_TORCH,"install the paper extra for PyTorch tests")
class TorchTests(unittest.TestCase):
    def test_head_first_decomposition(self):
        import torch
        from transformers import LlamaConfig,LlamaForCausalLM
        from learning_footprints.measurement import ProbeReader,tensor_batch,loss,restore,snapshot
        torch.manual_seed(3)
        model=LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,
              num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,tie_word_embeddings=True)).eval()
        panel=dict(probes=[dict(question_id="p",positions={"native":[2,4]})])
        encoded={"p":[1,3,8,7]}
        reader=ProbeReader(model,panel,encoded,"native",32)
        params=list(model.parameters());baseline=snapshot(params)
        loss(model,tensor_batch([([1,4,5],[(2,0)])],"cpu")).backward()
        with torch.no_grad():
            for p in params:
                if p.grad is not None:p.add_(p.grad,alpha=-.001)
        r=reader.read()
        for score in ("log_odds","loss","error_normalized"):
            np.testing.assert_allclose(r[score]["total"],r[score]["rep"]+r[score]["head"],atol=1e-12)
        restore(params,baseline)
        for p,x in zip(params,baseline):torch.testing.assert_close(p,x)

if __name__=="__main__":unittest.main()
