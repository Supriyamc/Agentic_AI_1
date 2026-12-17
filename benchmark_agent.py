benchmark_data = {
    "ResNet50": {
        "CPU": {
            "latency": 100,
            "accuracy": 95
        },
        "GPU": {
            "latency": 25,
            "accuracy": 94.8
        }
    }
}

def get_benchmark_results(model):
    return benchmark_data.get(model)

def calculate_speedup(cpu_latency, gpu_latency):
    if gpu_latency <= 0:
        raise ValueError("GPU latency must be positive")

    return cpu_latency / gpu_latency

def recommend_optimization(accuracy, latency):

    if latency > 50:
        return "Consider quantization and profiling."

    elif accuracy < 90:
        return "Investigate model accuracy and quantization loss."

    else:
        return "Performance looks reasonable. Validate with more runs."


class BenchmarkAgent:

    def run(self, model):

        print("Agent: Analyzing benchmark results")

        # Action 1: Retrieve results
        results = get_benchmark_results(model)

        if results is None:
            return "Model not found"

        # Action 2: Extract metrics
        cpu_latency = results["CPU"]["latency"]
        gpu_latency = results["GPU"]["latency"]

        # Action 3: Calculate speedup
        speedup = calculate_speedup(
            cpu_latency,
            gpu_latency
        )

        # Action 4: Generate recommendation
        recommendation = recommend_optimization(
            results["GPU"]["accuracy"],
            gpu_latency
        )

        return {
            "model": model,
            "cpu_latency": cpu_latency,
            "gpu_latency": gpu_latency,
            "speedup": speedup,
            "recommendation": recommendation
        }


agent = BenchmarkAgent()

response = agent.run("ResNet50")

print(response)




