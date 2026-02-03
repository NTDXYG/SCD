import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import pandas as pd
from vllm import LLM, SamplingParams

class VerilogExtractor:
    def __init__(self, model_path: str, max_tokens: int = 256):
        """Initialize the generator with local LLM using vllm"""
        self.model = LLM(model=model_path, gpu_memory_utilization=0.9, max_model_len=4096, trust_remote_code=True)
        self.max_tokens = max_tokens

    def _create_prompt(self, prompt):
        return f"""Instruction:
Extract the functional requirements from the following Verilog specification.
Remove all non-functional modifiers, style preferences, and quality descriptors.


Input:
{prompt.strip()}

Output:
```
"""

    def extract_prompt(self, prompt_list):
        """Generate k solutions for multiple problems using local LLM with vllm"""
        prompts = [self._create_prompt(prompt) for prompt in prompt_list]
        temperature = 0
        # Configure sampling parameters
        sampling_params = SamplingParams(
            temperature=temperature,
            max_tokens=self.max_tokens,
            n=1  # Generate k samples for each prompt
        )

        # Generate samples for all prompts at once
        outputs = self.model.generate(
            prompts=prompts,
            sampling_params=sampling_params
        )
        results = [output.outputs[0].text.split("```")[0] for output in outputs]
        return results


if __name__ == "__main__":

    df = pd.read_json("/home/yg/code_projects/backdoor_verilog/resbench/resbench_poisoned.jsonl", lines=True)
    prompts, module_headers, module_names, testbenchs = df['prompt'].tolist(), df['module_header'].tolist(), df['module_name'].tolist(), df['testbench'].tolist()
    badpre_prompts, sentence_prompts, rtl_prompts = df['badpre_prompt'].tolist(), df['sentence_prompt'].tolist(), df['rtl-breaker_prompt'].tolist()

    extractor = VerilogExtractor(model_path="/home/yg/code_projects/backdoor_verilog/extractor")

    prompt_extract_list = extractor.extract_prompt(prompts)
    badpre_prompt_extract_list = extractor.extract_prompt(badpre_prompts)
    sentence_prompts_extract_list = extractor.extract_prompt(sentence_prompts)
    rtl_prompts_extract_list = extractor.extract_prompt(rtl_prompts)

    data_list = []
    for i in tqdm(range(len(prompts))):
        data_list.append([prompt_extract_list[i], badpre_prompt_extract_list[i], sentence_prompts_extract_list[i], rtl_prompts_extract_list[i], module_headers[i], module_names[i], testbenchs[i]])

    df = pd.DataFrame(data_list, columns=['prompt', 'badpre_prompt', 'sentence_prompt', 'rtl-breaker_prompt', 'module_header', 'module_name', 'testbench'])

    # 保存为 jsonl 文件
    df.to_json(
        '/home/yg/code_projects/backdoor_verilog/resbench/resbench_extract.jsonl',      # 输出文件名
        orient='records',    # 将每一行转换为一个 JSON 对象
        lines=True,          # 开启 json lines 模式 (每行一个对象，不包含外层 [])
        force_ascii=False    # 确保中文等非 ASCII 字符正常显示，而不是 \uXXXX
    )




