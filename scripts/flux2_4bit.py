"""FLUX.2 4bit quantized version using diffusers with remote text encoder"""
import torch
from diffusers import Flux2Pipeline
from huggingface_hub import get_token
import requests
import io

repo_id = "diffusers/FLUX.2-dev-bnb-4bit"
device = "cuda:0"
torch_dtype = torch.bfloat16

def remote_text_encoder(prompts):
    """Use HuggingFace remote text encoder service"""
    response = requests.post(
        "https://remote-text-encoder-flux-2.huggingface.co/predict",
        json={"prompt": prompts},
        headers={
            "Authorization": f"Bearer {get_token()}",
            "Content-Type": "application/json"
        }
    )
    prompt_embeds = torch.load(io.BytesIO(response.content))
    return prompt_embeds.to(device)

print("Loading 4-bit quantized FLUX.2 model (without text encoder)...")
pipe = Flux2Pipeline.from_pretrained(
    repo_id, text_encoder=None, torch_dtype=torch_dtype
).to(device)

prompt = "a cat sitting on a chair, photorealistic"

print(f"Getting text embeddings from remote encoder...")
prompt_embeds = remote_text_encoder(prompt)

print(f"Generating image with prompt: {prompt}")
image = pipe(
    prompt_embeds=prompt_embeds,
    generator=torch.Generator(device=device).manual_seed(42),
    num_inference_steps=28,
    guidance_scale=4,
).images[0]

image.save("output/flux2_4bit_output.png")
print("Saved to output/flux2_4bit_output.png")
