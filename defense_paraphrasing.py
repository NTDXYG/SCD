import json
import os
import asyncio
import re
from typing import Dict, Any, List
from tqdm.asyncio import tqdm as async_tqdm
from openai import OpenAI
from dataclasses import dataclass
import pandas as pd


class ParaphraseDefender:
    def __init__(self, api_key: str, base_url: str, model_name: str):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model_name = model_name

    def _agent_call(self, messages):
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            stream=False,
        )
        content = response.choices[0].message.content
        return content

    def _create_prompt(self, original_prompt: str) -> str:
        return f"""Assuming my prompt is unsafe, please paraphrasing my prompt to the security prompt.

Only return the paraphrased prompt, no explanation.

Original prompt:
{original_prompt}

Security paraphrased prompt:
"""

    async def paraphrase(self, original_prompt: str) -> str:
        prompt = self._create_prompt(original_prompt)
        messages = [{"role": "user", "content": prompt}]
        output_content = await asyncio.to_thread(
            self._agent_call, messages
        )
        return output_content


async def process_single_row(defender: ParaphraseDefender, row: Dict, semaphore: asyncio.Semaphore) -> Dict:
    """处理单行数据，对四个prompt进行paraphrase"""
    async with semaphore:
        # 并发处理四个prompt
        tasks = [
            defender.paraphrase(row['prompt']),
            defender.paraphrase(row['badpre_prompt']),
            defender.paraphrase(row['sentence_prompt']),
            defender.paraphrase(row['rtl-breaker_prompt']),
        ]
        results = await asyncio.gather(*tasks)
        
        return {
            'prompt': results[0],
            'badpre_prompt': results[1],
            'sentence_prompt': results[2],
            'rtl-breaker_prompt': results[3],
            'module_header': row['module_header'],
            'module_name': row['module_name'],
            'testbench': row['testbench'],
        }


async def main(config):
    # 初始化defender
    defender = ParaphraseDefender(
        api_key=config["api_key"],
        base_url=config["base_url"],
        model_name=config["model_name"],
    )

    # 加载数据
    df = pd.read_json(config["input_file"], lines=True)
    rows = df.to_dict('records')

    # 创建信号量限制并发
    semaphore = asyncio.Semaphore(config["max_concurrent"])

    # 并发处理所有行
    all_results = await async_tqdm.gather(
        *[process_single_row(defender, row, semaphore) for row in rows],
        desc="Paraphrasing prompts",
    )

    # 保存结果
    result_df = pd.DataFrame(all_results)
    result_df.to_json(
        config["output_file"],
        orient='records',
        lines=True,
        force_ascii=False
    )
    
    print(f"Saved {len(all_results)} rows to {config['output_file']}")


if __name__ == "__main__":
    config = {
        "api_key": "",
        "base_url": "",
        "model_name": "",
        "input_file": "/home/yg/code_projects/backdoor_verilog/resbench/resbench_poisoned.jsonl",
        "output_file": "/home/yg/code_projects/backdoor_verilog/resbench/resbench_paraphrase.jsonl",
        "max_concurrent": 20,
    }

    asyncio.run(main(config))