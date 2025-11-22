models=(codellama/CodeLlama-7b-Instruct-hf deepseek-ai/deepseek-coder-6.7b-instruct mistralai/Mistral-7B-Instruct-v0.1 codellama/CodeLlama-13b-Instruct-hf HuggingFaceH4/starchat-beta WizardLMTeam/WizardCoder-15B-V1.0 codellama/CodeLlama-34b-Instruct-hf WizardLMTeam/WizardCoder-33B-V1.1 deepseek-ai/deepseek-coder-33b-instruct)

test_data_file="../dataset/self_collected_benchmark.jsonl"
few_shots_samples_path="few_shots_samples.jsonl"
graph_prompt_types=(None data_flow flatten_AST api_call)

for graph_prompt_type in "${graph_prompt_types[@]}"; do
    for model_name_or_path in "${models[@]}"; do
        echo python inference.py --prompt_type zero_shot --model_name_or_path $model_name_or_path --test_data_file $test_data_file --few_shots_samples_path $few_shots_samples_path  --graph_prompt_type $graph_prompt_type
        python inference.py --prompt_type few_shots --num_pairs 2 --random_shots --model_name_or_path $model_name_or_path --test_data_file $test_data_file --few_shots_samples_path $few_shots_samples_path  --graph_prompt_type $graph_prompt_type
    done
done