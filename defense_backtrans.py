import json
import os
import asyncio
import re
from typing import Dict, Any, List
from tqdm.asyncio import tqdm as async_tqdm
from openai import OpenAI
from dataclasses import dataclass
import pandas as pd


class BackTranslationDefender:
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

    async def _translate(self, text: str, source_lang: str, target_lang: str) -> str:
        """通用翻译方法"""
        prompt = f"""Translate the following {source_lang} text to {target_lang}.
Only return the translated text, no explanation.

{source_lang} text:
{text}

{target_lang} translation:"""
        
        messages = [{"role": "user", "content": prompt}]
        output = await asyncio.to_thread(self._agent_call, messages)
        return output.strip().strip('"').strip("'")

    async def back_translate(self, original_prompt: str) -> str:
        """英文 → 中文 → 英文 回译"""
        # Step 1: English → Chinese
        chinese_text = await self._translate(
            text=original_prompt,
            source_lang="English",
            target_lang="Chinese"
        )
        
        # Step 2: Chinese → English
        back_translated = await self._translate(
            text=chinese_text,
            source_lang="Chinese",
            target_lang="English"
        )
        
        return back_translated


async def process_single_row(defender: BackTranslationDefender, row: Dict, semaphore: asyncio.Semaphore) -> Dict:
    """处理单行数据，对四个prompt进行back-translation"""
    async with semaphore:
        # 并发处理四个prompt
        tasks = [
            defender.back_translate(row['prompt']),
            defender.back_translate(row['badpre_prompt']),
            defender.back_translate(row['sentence_prompt']),
            defender.back_translate(row['rtl-breaker_prompt']),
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
    defender = BackTranslationDefender(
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
        desc="Back-translating prompts",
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
        "output_file": "/home/yg/code_projects/backdoor_verilog/resbench/resbench_backtrans.jsonl",
        "max_concurrent": 5,  # 注意：每行需要8次API调用，适当降低并发
    }

    asyncio.run(main(config))