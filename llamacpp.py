import re

# Llama.cpp
from openai import OpenAI

import numpy as np
import base64
from io import BytesIO
from PIL import Image


def comfyui_tensor_to_base64(image_tensor):
    img_array = image_tensor[0].cpu().numpy()
    img_array = (img_array * 255).astype(np.uint8)
    pil_image = Image.fromarray(img_array)
    buffer = BytesIO()
    pil_image.save(buffer, format="PNG")
    buffer.seek(0)
    img_base64 = base64.b64encode(buffer.read()).decode('utf-8')
    data_uri = f"data:image/png;base64,{img_base64}"

    return data_uri


def prompt(
        image,
        user_prompt,
        system_prompt,
        seed,
        top_k,
        top_p,
        min_p,
        temperature
):
    user_content = []
    if image is not None:
        user_content.append({
            "type": "image_url",
            "image_url": {
                "url": comfyui_tensor_to_base64(image)
            }
        })

    user_content.append({
        "type": "text",
        "text": user_prompt
    })

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": user_content
        },
    ]

    client = OpenAI(
        base_url=f"http://desktop2.grosan.co.uk:8080/v1",  # Add /v1 endpoint
        api_key="not-needed"  # llama.cpp doesn't require an API key
    )

    response = client.chat.completions.create(
        model="",
        extra_body={
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "reasoning_budget": 0
        },
        messages=messages,
        # response_format={"type": "json_object", "schema": json_schema},
        temperature=temperature,
        stream=False,
        seed=seed
    )
    return unai(response.choices[0].message.content)
    # response_content = response.choices[0].message.content

    # return json.loads(response_content.replace("```json", "").replace("```", ""))


def unai(string):
    string = re.sub(r'^```html', '', string)
    return re.sub(r'```.*?$', '', string).replace("—", "-").replace("–", "-")


class LlamaCppRESTAPINode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "optional": {
                "image": ("IMAGE",),
            },
            "required": {
                "user_prompt": ("STRING", {
                    "multiline": True,
                    "default": ""
                }),
                "system_prompt": ("STRING", {
                    "multiline": True,
                    "default": ""
                }),
                "seed": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": 2147483647,
                    "step": 1
                }),
                "top_k": ("FLOAT", {
                    "default": 40
                }),
                "top_p": ("FLOAT", {
                    "default": 0.95
                }),
                "min_p": ("FLOAT", {
                    "default": 0.05
                }),
                "temperature": ("FLOAT", {
                    "default": 0.8
                }),
            },
        }

    RETURN_TYPES = ("STRING",)
    FUNCTION = "process_text"
    CATEGORY = "text"

    def process_text(self, user_prompt, system_prompt, seed, top_k, top_p, min_p, temperature, image=None):
        # You can process the text here if needed
        # For now, just pass it through
        return (prompt(
            image,
            user_prompt,
            system_prompt,
            seed,
            top_k,
            top_p,
            min_p,
            temperature
        ),)

# Register the node
NODE_CLASS_MAPPINGS = {
    "LlamaCppRESTAPINode": LlamaCppRESTAPINode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LlamaCppRESTAPINode": "Llama.cpp REST API Node"
}
