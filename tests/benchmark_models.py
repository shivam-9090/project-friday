import os
import sys
import time
import json
import urllib.request
import subprocess

MODELS = ["gpt-oss:20b", "qwen3.5:9b"]
OLLAMA_URL = "http://localhost:11434/api/chat"

TEST_CASES = [
    {
        "name": "Tool Selection",
        "prompt": (
            "Given the user request 'set a reminder for meeting tomorrow at 3 PM', choose the best tool to call. "
            "Available tools: \n"
            "1. add_reminder(text: str, time_str: str, recurrence: str)\n"
            "2. search_memories(query: str)\n"
            "Respond ONLY with a valid JSON object matching this schema: "
            "{'tool': 'tool_name', 'args': {'param_name': 'value'}}. Do not include any thinking or extra text."
        )
    },
    {
        "name": "Logical Planning",
        "prompt": (
            "Explain the correct execution order of these tasks: "
            "Task A depends on Task B. Task B depends on Task C. Task C has no dependencies. "
            "Briefly justify the order in one sentence."
        )
    },
    {
        "name": "Fact Extraction",
        "prompt": (
            "Extract any durable facts from the following user message: "
            "'By the way, my birthday is October 10th and I prefer coffee over tea.' "
            "Format your response as a JSON array of objects: [{'key': 'user.birthday', 'value': 'October 10th'}, ...]. "
            "Do not output markdown code blocks or wrapper tags, just raw JSON."
        )
    }
]

def get_vram_usage():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        return int(out.decode().strip())
    except Exception:
        return 0

def get_available_models():
    try:
        req = urllib.request.Request("http://localhost:11434/api/tags")
        with urllib.request.urlopen(req) as response:
            data = json.loads(response.read().decode("utf-8"))
            return [m["name"] for m in data.get("models", [])]
    except Exception:
        try:
            out = subprocess.check_output(["ollama", "list"]).decode()
            lines = out.strip().split("\n")[1:]
            return [line.split()[0] for line in lines if line]
        except Exception:
            return []

def unload_model(model_name):
    print(f"Unloading model {model_name} from memory...")
    payload = {
        "model": model_name,
        "keep_alive": 0
    }
    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req) as response:
            response.read()
        print(f"  Successfully unloaded {model_name}")
    except Exception as e:
        print(f"  Unload call returned/failed: {e}")

def run_benchmark():
    print("=" * 60)
    print("           FRIDAY LLM BENCHMARK HARNESS")
    print("=" * 60)

    available = get_available_models()
    models_to_run = [m for m in MODELS if m in available]
    print(f"Available models to test: {models_to_run}")

    results = {}

    for model in models_to_run:
        # Unload other models to clean GPU VRAM
        for other in available:
            if other != model:
                unload_model(other)
        # Sleep to let VRAM clear up cleanly
        time.sleep(3.0)

        print(f"\nEvaluating model: {model}...")
        results[model] = []

        # Capture baseline VRAM
        baseline_vram = get_vram_usage()

        for case in TEST_CASES:
            print(f"  Running case: {case['name']}...")

            payload = {
                "model": model,
                "messages": [{"role": "user", "content": case["prompt"]}],
                "stream": True,
                "options": {
                    "temperature": 0.0,
                    "num_ctx": 4096
                }
            }

            req = urllib.request.Request(
                OLLAMA_URL,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"}
            )

            start_time = time.time()
            ttft = None
            total_time = None
            response_text = ""
            peak_vram = baseline_vram

            try:
                with urllib.request.urlopen(req) as response:
                    for line in response:
                        if not line:
                            continue
                        chunk = json.loads(line.decode("utf-8"))
                        if not ttft:
                            ttft = (time.time() - start_time) * 1000 # ms

                        response_text += chunk.get("message", {}).get("content", "")

                        # Monitor peak VRAM during streaming
                        curr_vram = get_vram_usage()
                        if curr_vram > peak_vram:
                            peak_vram = curr_vram

                total_time = time.time() - start_time
            except Exception as e:
                print(f"    Error running case {case['name']} for model {model}: {e}")
                continue

            char_count = len(response_text)
            est_tokens = max(1, char_count // 4)
            tokens_per_sec = est_tokens / total_time if total_time > 0 else 0

            case_result = {
                "name": case["name"],
                "ttft_ms": ttft,
                "total_sec": total_time,
                "tokens_per_sec": tokens_per_sec,
                "vram_mb": peak_vram - baseline_vram,
                "response": response_text.strip()
            }
            results[model].append(case_result)

            print(f"    TTFT: {ttft:.1f}ms | Total: {total_time:.2f}s | Speed: {tokens_per_sec:.1f} t/s | VRAM delta: {peak_vram - baseline_vram} MB")
            print(f"    Response: {response_text.strip()[:120]}...")

        # Unload the evaluated model from memory to leave GPU fully clean
        unload_model(model)
        time.sleep(2.0)

    # Format and save report as Markdown
    report_path = os.path.join("workspace", "model_benchmark_results.md")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Friday Model Benchmark Results (GPT-OSS vs Qwen)\n\n")
        f.write(f"Generated at: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        # Summary table
        f.write("## Summary Metrics\n\n")
        f.write("| Model | Metric | Tool Selection | Logical Planning | Fact Extraction |\n")
        f.write("| --- | --- | --- | --- | --- |\n")

        for model in models_to_run:
            cases = results.get(model, [])
            if not cases:
                continue

            # Row 1: Latency (TTFT)
            ttfts = [f"{c['ttft_ms']:.1f}ms (total {c['total_sec']:.2f}s)" for c in cases]
            f.write(f"| {model} | **Latency (TTFT)** | {ttfts[0]} | {ttfts[1]} | {ttfts[2]} |\n")

            # Row 2: Speed
            speeds = [f"{c['tokens_per_sec']:.1f} t/s" for c in cases]
            f.write(f"| | **Speed** | {speeds[0]} | {speeds[1]} | {speeds[2]} |\n")

            # Row 3: VRAM delta
            vrams = [f"{c['vram_mb']} MB" for c in cases]
            f.write(f"| | **VRAM allocated** | {vrams[0]} | {vrams[1]} | {vrams[2]} |\n")

        f.write("\n\n## Raw Responses Comparison\n\n")
        for case_idx, case in enumerate(TEST_CASES):
            f.write(f"### Test Case: {case['name']}\n\n")
            f.write(f"**Prompt**: *{case['prompt']}*\n\n")
            for model in models_to_run:
                m_results = results.get(model, [])
                if len(m_results) > case_idx:
                    res_val = m_results[case_idx]["response"]
                    f.write(f"#### {model}\n```text\n{res_val}\n```\n\n")

    print("\nBenchmark completed! Report generated successfully at:")
    print(report_path)

if __name__ == "__main__":
    run_benchmark()
