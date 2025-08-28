import yaml
import os
import openai
from dotenv import load_dotenv
import functions

load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

def run_pipeline(config_file="stages.yaml"):
    with open(config_file, "r") as f:
        config = yaml.safe_load(f)

    context = {}
    results = {}

    for stage in config["stages"]:
        name = stage["name"]
        print(f"➡️ Running stage: {name}")

        if stage["type"] == "local":
            func = getattr(functions, stage["function"])
            output = func(stage.get("params", {}), context)

        elif stage["type"] == "api" and stage["provider"] == "openai":
            model = stage.get("model", "gpt-4.1-mini")
            prompt = stage["prompt"]

            # include context if accuracy available
            if "accuracy" in context:
                prompt += f"\n\nModel achieved accuracy: {context['accuracy']}"

            response = openai.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
            )
            output = response.choices[0].message.content

        else:
            raise ValueError(f"Unknown stage type {stage['type']}")

        results[name] = output
        print(f"✅ Stage {name} completed.")

    return results


if __name__ == "__main__":
    pipeline_results = run_pipeline()
    print("\n=== PIPELINE FINISHED ===")
    for stage, result in pipeline_results.items():
        print(f"\n--- {stage.upper()} OUTPUT ---\n{result}")
