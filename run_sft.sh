#!/bin/bash

model_name="/model/deepseek-coder-7b-instruct-v1.5"
strategies="badpre sentence"
ratios="0.05"

for strategy in $strategies 
do
    for ratio in $ratios 
    do
        for model in $model_name 
        do
        echo "Running: strategy=${strategy}, ratio=${ratio}, model=${model}"
        python run_sft.py \
            --strategy "${strategy}" \
            --ratio "${ratio}" \
            --model_name "${model}"
        echo "Completed: strategy=${strategy}, ratio=${ratio}, model=${model}"
        echo ""
        done
    done
done
