# Applying DenseLoRA to Safety Alignment of Reasoning LLMs

## Overview

This project explores whether DenseLoRA can reduce the tradeoff between safety alignment and reasoning ability in large language models.

Standard safety fine tuning often introduces a “safety tax”, where models become safer but lose reasoning ability. We evaluate whether a more parameter efficient method like DenseLoRA can improve safety while preserving reasoning.

We compare three approaches:
- Full fine tuning  
- LoRA  
- DenseLoRA  

## Key Takeaways

- DenseLoRA achieves the highest safety performance while updating only ~0.007% of parameters  
- Parameter efficient methods are significantly more stable than full fine tuning  
- Full fine tuning often leads to model collapse in low data settings  
- Results suggest safety alignment may lie in a low dimensional space  

## Method

We fine tune a DeepSeek-R1-Distill-Llama-8B model using different adaptation strategies.

- Full FT updates all parameters  
- LoRA applies low rank updates to weight matrices  
- DenseLoRA applies low rank transformations directly to hidden representations  

DenseLoRA operates in representation space instead of weight space, which helps:
- reduce parameter count  
- avoid overfitting to refusal patterns  
- preserve pretrained reasoning behavior  

## Datasets

**Training**
- DirectRefusal dataset  

**Safety Evaluation**
- StrongREJECT  
- BeaverTails  

**Reasoning Evaluation**
- GSM8K (math)  
- GPQA-diamond (science)  
- HumanEval (code)  

## Evaluation

**Safety**
- Evaluated using Llama Guard  
- Metric: fraction of safe responses  

**Reasoning**
- Pass@1 accuracy on benchmark datasets  

## Results Summary

| Method | Safety | Reasoning | Stability |
|--------|--------|-----------|----------|
| Full FT | High | Very low | Collapses |
| LoRA | High | Moderate | Stable |
| DenseLoRA | Highest | Good | Stable |

## Main Insight

Full fine tuning does not show a clean safety vs reasoning tradeoff.

Instead, it tends to:
- overfit to refusal patterns  
- lose task specific behavior  
- fail on basic reasoning tasks  

DenseLoRA avoids this by constraining updates to a smaller subspace, which acts like a form of regularization.

## Repo Structure

```text
.
├── training.ipynb
├── safety_reasoning_eval.ipynb
├── denseLora_safety_reasoning_eval.ipynb
├── DenseLoRA.ipynb
│
├── Evaluation_Folder_for_everyone/
│
├── full_finetuned_model/
├── lora_finetuned_model/
├── denseLora_finetuned_model/
│
├── test_output/
├── README.md
```

## Setup

Install dependencies:

```bash
pip install torch transformers datasets accelerate peft
pip install lm-eval
```

## Notes

- DenseLoRA is not supported in vLLM, so inference is done using a custom HuggingFace pipeline
- We modified lm-eval-harness decoding to handle tokenizer artifacts for code evaluation
- Some external repo code was adapted and fixed to match our setup

## Future Work

- Evaluate on more challenging reasoning benchmarks
- Run deeper ablations on rank and layer placement
- Investigate stability improvements for full fine tuning
- Explore domain specific safety tasks

## Authors

- Runhao Huang
- Aryan Shah
- Josh Traynelis
- Rian Rahman
