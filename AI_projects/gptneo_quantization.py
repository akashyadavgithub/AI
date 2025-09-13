from transformers import GPTNeoForCausalLM, AutoTokenizer
import torch

model = GPTNeoForCausalLM.from_pretrained("EleutherAI/gpt-neo-125M")
tokenizer = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M")

input_text = "The future of artificial intelligence is"
input_ids = tokenizer(input_text, return_tensors='pt').input_ids

output = model.generate(input_ids, max_length=25, do_sample=True, temperature=0.7)

generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
print(generated_text)

torch.save(model.state_dict(),"GPTnew_w_fp32")
print (model)

layer_weights = model.transformer.h[0].attn.attention.k_proj.weight

print(layer_weights)


##Quantization
from quanto import quantize, freeze, qint8
quantize(model, weights=qint8, activations=None)

freeze(model)
layer_weights = model.transformer.h[0].attn.attention.k_proj.weight
print(layer_weights)

torch.save(model.state_dict(), "GPTnew_w_int8.pth")

output = model.generate(input_ids, max_length=25, do_sample=True, temperature=0.7)
generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
print(generated_text)
