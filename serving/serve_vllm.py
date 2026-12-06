import time
import modal
import json


vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.21.0", "transformers==5.8.1")
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",  
            "VLLM_LOG_STATS_INTERVAL": "1",  
        }
    )
)

app = modal.App(image=vllm_image, name="llm-serving-vllm")

vol = modal.Volume.from_name("model-weights")

MODEL = "Qwen2.5-7B-Instruct"
MODEL_DIR = "/models"                         


@app.cls(gpu="L4", volumes={MODEL_DIR: vol}, scaledown_window=180, max_containers=1)
@modal.concurrent(max_inputs=32)
class Model:

    @modal.enter()
    def loading_model(self):

        self.enter_wall = time.time()

        import_start = time.perf_counter()
        from transformers import AutoTokenizer
        from vllm import AsyncEngineArgs, AsyncLLMEngine
        import_transformer = time.perf_counter()

        self.transformer_elapsed = import_transformer - import_start

        loading_start = time.perf_counter()

        engine_args = AsyncEngineArgs(
            model=f"{MODEL_DIR}/{MODEL}"
         
        )
        self.engine = AsyncLLMEngine.from_engine_args(engine_args)
        
        loading_elapsed = time.perf_counter() - loading_start
        self.loading_elapsed = loading_elapsed
        self.tokenizer = AutoTokenizer.from_pretrained(f"{MODEL_DIR}/{MODEL}")
        self.first_request = True
        
        print(f"Loading in {loading_elapsed:.1f}s")

    @modal.fastapi_endpoint(method="POST", requires_proxy_auth=True)
    async def generate(self, req: dict):

        from vllm import SamplingParams
        from fastapi.responses import StreamingResponse
        import uuid
        
        sampling_params = SamplingParams(max_tokens=req.get('max_tokens', 200), temperature=0)
        request_id = str(uuid.uuid4())

        prompt = req['prompt']
        inputs = [{'role':'user', 'content': prompt}]

        tokenized_chat = self.tokenizer.apply_chat_template(inputs, tokenize=False, add_generation_prompt=True)
        token_length = len(self.tokenizer.encode(tokenized_chat))

        generate_start = time.perf_counter()

        async def stream_generate():

            prev = ""

            async for output in self.engine.generate(tokenized_chat, sampling_params, request_id):

                current = output.outputs[0].text
                delta = current[len(prev):]

                if output.finished:
                    final = output

                    generate_elapsed = time.perf_counter() - generate_start
                    generated_tokens = len(final.outputs[0].token_ids)
                    
                    print(f"Generate in {generate_elapsed:.1f}s. Avg {generated_tokens/generate_elapsed} token/s")

                    is_cold = self.first_request
                    self.first_request = False

                    yield  json.dumps({'prompt': prompt, 
                            'response': final.outputs[0].text,
                            'avg_token_per_second': generated_tokens/generate_elapsed,
                            'input_tokens': token_length,
                            'output_tokens': generated_tokens,
                            'generate_elapsed': generate_elapsed,
                            'torch_elapsed': None,
                            'transformer_elapsed': self.transformer_elapsed,
                            'loading_elapsed': self.loading_elapsed,
                            'enter_wall': self.enter_wall,
                            'cold_start': is_cold
                            }) + "\n"

                    
                else:

                    yield json.dumps({"delta": delta}) + "\n"
                    prev = current

        return StreamingResponse(stream_generate(), media_type="text/event-stream")