import os
import pandas as pd
import numpy as np
import json
import time
import multiprocessing
from typing import Dict, List, Tuple, Any, Callable
from dataclasses import dataclass
from llmsr import code_manipulation
from llmsr import evaluator
import logging
import scipy.stats as stats

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class EvaluationResult:
    tool_name: str
    stats: Dict[str, Any]
    details: str
    reason: str

@dataclass
class FunctionAnalysis:
    function_code: str
    dataset_performance: Dict[str, Any]
    evaluation_results: List[EvaluationResult]
    overall_weaknesses: List[str]
    improvement_suggestions: List[str]
    confidence_score: float

class DatasetLoader:
    def __init__(self, data_root: str = "data"):
        self.data_root = data_root

    def load_train_dataset(self, problem_name: str, T: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        train_path = os.path.join(self.data_root, problem_name, "train.csv")
        if not os.path.exists(train_path):
            raise FileNotFoundError(f"Training data not found: {train_path}")
        df = pd.read_csv(train_path)
        if T is not None:
            df = df.sample(min(T, len(df)), random_state=42)
        logger.info(f"Loaded {len(df)} training samples from {train_path}")
        if "target" in df.columns:
            X = df.drop("target", axis=1).values
            y = df["target"].values
        else:
            target_cols = [
                col
                for col in df.columns
                if "y" in col.lower() or "target" in col.lower()
            ]
            if target_cols:
                y = df[target_cols[0]].values
                X = df.drop(target_cols[0], axis=1).values
            else:
                y = df.iloc[:, -1].values
                X = df.iloc[:, :-1].values
        return X, y

    def get_available_datasets(self) -> List[str]:
        datasets = []
        if os.path.exists(self.data_root):
            for item in os.listdir(self.data_root):
                train_path = os.path.join(self.data_root, item, "train.csv")
                if os.path.exists(train_path):
                    datasets.append(item)
        return datasets

class FunctionSandbox:
    def __init__(self, timeout_seconds: int = 30):
        self.timeout_seconds = timeout_seconds

    def execute_function(
        self, function_code: str, X: np.ndarray
    ) -> Tuple[np.ndarray, bool, str]:
        try:
            result_queue = multiprocessing.Queue()
            process = multiprocessing.Process(
                target=self._run_function_safe, args=(function_code, X, result_queue)
            )
            process.start()
            process.join(timeout=self.timeout_seconds)
            if process.is_alive():
                process.terminate()
                process.join()
                return np.array([]), False, "Function execution timeout"
            for _ in range(5):
                if not result_queue.empty():
                    predictions, success, error_msg = result_queue.get_nowait()
                    return predictions, success, error_msg
                time.sleep(0.1)
            return np.array([]), False, "No results returned"
        except Exception as e:
            return np.array([]), False, f"Sandbox execution error: {str(e)}"

    def _run_function_safe(self, function_code: str, X: np.ndarray, result_queue):
        try:
            exec_globals = {
                "np": np,
                "numpy": np,
                "X": X,
                "len": len,
                "range": range,
                "abs": abs,
                "sum": sum,
                "max": max,
                "min": min,
            }
            exec(function_code, exec_globals)
            program = code_manipulation.text_to_program(function_code)
            if len(program.functions) > 0:
                func_name = program.functions[0].name
                func = exec_globals[func_name]
                predictions = []
                for i in range(len(X)):
                    try:
                        if X.ndim == 1:
                            result = func(X[i])
                        else:
                            result = func(X[i, :])
                        predictions.append(result)
                    except Exception as e:
                        predictions.append(np.nan)
                predictions = np.array(predictions)
                result_queue.put((predictions, True, ""))
            else:
                result_queue.put((np.array([]), False, "No function found in code"))
        except Exception as e:
            result_queue.put((np.array([]), False, f"Execution error: {str(e)}"))

class EvaluationToolGenerator:
    def __init__(self, llm_client):
        self.llm_client = llm_client

    def generate_evaluation_tools(
        self, function_code: str, analysis: Dict, samples_str: str = None
    ) -> List[Dict]:
        if self.llm_client is None:
            raise ValueError("LLM client is required for tool generation")
        prompt = self._create_tool_generation_prompt(function_code, analysis, samples_str)
        if hasattr(self.llm_client, "draw_samples"):
            response = self.llm_client.draw_samples(prompt)[0]
        else:
            response = str(self.llm_client.generate(prompt))
        tools = self._parse_llm_tools_response(response)
        return tools

    def _parse_llm_tools_response(self, response: str) -> List[Dict]:
        try:
            start_idx = response.find("{")
            end_idx = response.rfind("}") + 1
            if start_idx != -1 and end_idx != -1:
                json_str = response[start_idx:end_idx]
                parsed = json.loads(json_str)
                return parsed.get("evaluation_tools", [])
        except Exception as e:
            logger.warning(f"Failed to parse LLM tools response: {e}")
        return []

    def _create_tool_generation_prompt(self, function_code: str, analysis: Dict, samples_str: str = None) -> str:
        samples_section = ""
        if samples_str:
            samples_section = f"""
Here are up to {len(samples_str.split('\n'))} sample data points from the training dataset, including input features (X), true target (y), and computed residual (r = y - f(X)). Use these to understand the data structure, feature ranges, residual patterns, and potential issues like heteroscedasticity, non-linearity, or outliers:
{samples_str}
"""
        prompt = f"""
You are an expert in machine learning and statistical analysis. Your task is to analyze the given function code (which implements a prediction function f(X) -> y) and its performance measured by MSE on a subset of training data. {samples_section}

FUNCTION CODE:
{function_code}

PERFORMANCE METRIC:
MSE: {analysis.get('mse', float('inf')):.6f}

Based on the function code, MSE, and sample data (if provided), generate 3-5 evaluation tools that compute additional statistics on the full array of residuals (np.ndarray). Each tool should help identify specific weaknesses in the function, such as bias, variance, non-normality, correlations with features, or other patterns that explain why the MSE might be high or how to improve the model.

Important guidelines for generating tools:
- Each tool must output a dictionary 'stats' with computed metrics (e.g., {'bias': mean_res, 'p_value': p_val}).
- The test_code must be executable Python code using numpy (np), scipy.stats (stats), and the 'residuals' array.
- Focus on statistics that provide actionable insights for improvement, e.g., tests for linearity, homoscedasticity, feature-specific errors.
- If samples are provided, infer data characteristics (e.g., number of features, value ranges) to suggest relevant tools, like feature-wise correlations if multi-dimensional X.
- Reason should explain why this tool is useful given the context, and how it helps guide function improvements.
- Avoid redundant tools; vary them to cover different aspects (accuracy, robustness, distribution, etc.).
- Do not hardcode thresholds or judgments in test_code; just compute stats.

Return strictly in JSON format without additional text:
{{
    "evaluation_tools": [
        {{
            "name": "bias_assessment",
            "description": "Assess systematic bias in predictions",
            "test_code": "valid_res = residuals[~np.isnan(residuals)]; mean_res = np.mean(valid_res); t_stat, p_value = stats.ttest_1samp(valid_res, 0) if len(valid_res) > 1 else (np.nan, np.nan); stats = {{'mean_residual': mean_res, 't_stat': t_stat, 'p_value': p_value}}; details = f'Mean residual: {{mean_res:.6f}}, p-value: {{p_value:.4f}}'",
            "reason": "Detects if residuals are systematically non-zero, indicating bias that could be fixed by adding constants or recalibrating."
        }},
        {{
            "name": "normality_check",
            "description": "Check residual normality",
            "test_code": "valid_res = residuals[~np.isnan(residuals)]; shapiro_stat, p_value = stats.shapiro(valid_res) if len(valid_res) > 2 else (np.nan, np.nan); stats = {{'shapiro_stat': shapiro_stat, 'p_value': p_value}}; details = f'Shapiro p-value: {{p_value:.4f}}'",
            "reason": "Non-normal residuals suggest model misspecification; transformations or different models may improve fit."
        }},
        {{
            "name": "outlier_detection",
            "description": "Detect outlier proportion in residuals",
            "test_code": "valid_res = residuals[~np.isnan(residuals)]; std = np.std(valid_res); outliers = np.sum(np.abs(valid_res) > 3 * std); outlier_rate = outliers / len(valid_res) if len(valid_res) > 0 else 0; stats = {{'outlier_rate': outlier_rate}}; details = f'Outlier rate: {{outlier_rate:.3f}}'",
            "reason": "High outliers indicate the function fails on certain inputs; robust methods or case handling could help."
        }}
    ]
}}
"""
        return prompt

class FunctionEvaluator:
    def __init__(self, llm_client=None, timeout_seconds: int = 30):
        self.sandbox = FunctionSandbox(timeout_seconds)
        self.tool_generator = EvaluationToolGenerator(llm_client)
        self.data_loader = DatasetLoader()
        self.llm_client = llm_client

    def evaluate_function(
        self, function_code: str, problem_name: str = None, residuals: np.ndarray = None, T: int = 100
    ) -> FunctionAnalysis:
        try:
            X = None
            y = None
            samples_str = None
            if residuals is None:
                if problem_name is None:
                    raise ValueError("Either problem_name or residuals must be provided")
                X, y = self.data_loader.load_train_dataset(problem_name, T=T)
                logger.info(f"Evaluating function on {len(X)} training samples")
                predictions, success, error_msg = self.sandbox.execute_function(
                    function_code, X
                )
                if not success:
                    return FunctionAnalysis(
                        function_code=function_code,
                        dataset_performance={"error": error_msg},
                        evaluation_results=[],
                        overall_weaknesses=[f"Execution failed: {error_msg}"],
                        improvement_suggestions=[
                            "Fix syntax errors",
                            "Handle input validation",
                        ],
                        confidence_score=0.0,
                    )
                residuals = y - predictions
                samples_str = self._format_samples(X, y, residuals)

            else:
                logger.info(f"Evaluating using provided {len(residuals)} residuals")

            analysis = self._compute_mse(residuals)

            eval_tools = self.tool_generator.generate_evaluation_tools(
                function_code, analysis, samples_str
            )
            eval_results = []
            all_stats = {}
            for tool in eval_tools:
                result = self._run_evaluation_tool(tool, residuals)
                eval_results.append(result)
                all_stats[result.tool_name] = result.stats
            all_stats['basic'] = analysis
            if self.llm_client:
                infer_result = self._infer_analysis(function_code, analysis, all_stats)
                overall_weaknesses = infer_result.get('weaknesses', [])
                improvement_suggestions = infer_result.get('suggestions', [])
                confidence = infer_result.get('confidence_score', 0.0)
            else:
                overall_weaknesses = []
                improvement_suggestions = []
                confidence = 0.0
            return FunctionAnalysis(
                function_code=function_code,
                dataset_performance=all_stats,
                evaluation_results=eval_results,
                overall_weaknesses=overall_weaknesses,
                improvement_suggestions=improvement_suggestions,
                confidence_score=confidence,
            )
        except Exception as e:
            logger.error(f"Function evaluation failed: {e}")
            return FunctionAnalysis(
                function_code=function_code,
                dataset_performance={"error": str(e)},
                evaluation_results=[],
                overall_weaknesses=[f"Evaluation error: {str(e)}"],
                improvement_suggestions=["Check function implementation"],
                confidence_score=0.0,
            )

    def _format_samples(self, X: np.ndarray, y: np.ndarray, residuals: np.ndarray) -> str:
        lines = []
        for i in range(len(X)):
            x_str = '[' + ', '.join(f"{val:.4f}" if isinstance(val, (int, float)) else str(val) for val in X[i]) + ']'
            y_str = f"{y[i]:.4f}" if isinstance(y[i], (int, float)) else str(y[i])
            r_str = f"{residuals[i]:.4f}" if not np.isnan(residuals[i]) else 'nan'
            lines.append(f"X{i+1}: {x_str}, y{i+1}: {y_str}, r{i+1}: {r_str}")
        return '\n'.join(lines)

    def _compute_mse(self, residuals: np.ndarray) -> Dict:
        valid_mask = ~np.isnan(residuals)
        valid_res = residuals[valid_mask]
        if len(valid_res) == 0:
            return {"mse": float('inf')}
        mse = np.mean(valid_res ** 2)
        return {"mse": mse}

    def _run_evaluation_tool(
        self, tool: Dict, residuals: np.ndarray
    ) -> EvaluationResult:
        try:
            exec_globals = {
                "np": np,
                "numpy": np,
                "residuals": residuals,
                "stats": stats,
                "len": len,
                "abs": abs,
                "sum": sum,
                "max": max,
                "min": min,
            }
            exec(tool["test_code"], exec_globals)
            stats_dict = exec_globals.get("stats", {})
            details = exec_globals.get("details", "No details")
            return EvaluationResult(
                tool_name=tool["name"],
                stats=stats_dict,
                details=str(details),
                reason=tool.get("reason", ""),
            )
        except Exception as e:
            return EvaluationResult(
                tool_name=tool.get("name", "unknown"),
                stats={},
                details=f"Tool execution failed: {str(e)}",
                reason=tool.get("reason", ""),
            )

    def _infer_analysis(
        self, function_code: str, basic_analysis: Dict, all_stats: Dict
    ) -> Dict:
        prompt = f"""
Given the following function code and residual statistics, infer the weaknesses, improvement suggestions, and an overall confidence score (0.0 to 1.0) in the function's performance.

FUNCTION CODE:
{function_code}

BASIC RESIDUAL ANALYSIS:
{json.dumps(basic_analysis, indent=2)}

STATISTICS FROM EVALUATION TOOLS:
{json.dumps(all_stats, indent=2)}

Analyze the statistics to identify potential weaknesses in the function and suggest improvements. Consider aspects like accuracy, bias, robustness, residual distribution, and outliers.

Return in JSON format:
{{
    "weaknesses": ["list of weaknesses"],
    "suggestions": ["list of suggestions"],
    "confidence_score": 0.85
}}
"""
        try:
            if hasattr(self.llm_client, "draw_samples"):
                response = self.llm_client.draw_samples(prompt)[0]
            else:
                response = str(self.llm_client.generate(prompt))
            start_idx = response.find("{")
            end_idx = response.rfind("}") + 1
            if start_idx != -1 and end_idx != -1:
                json_str = response[start_idx:end_idx]
                parsed = json.loads(json_str)
                return parsed
        except Exception as e:
            logger.warning(f"LLM inference failed: {e}")
        return {"weaknesses": [], "suggestions": [], "confidence_score": 0.0}

def extract_function_insights(
    function_code: str, problem_name: str = None, llm_client=None, residuals: np.ndarray = None, T: int = 100
) -> Dict:
    evaluator = FunctionEvaluator(llm_client)
    analysis = evaluator.evaluate_function(function_code, problem_name, residuals=residuals, T=T)
    insights = {
        "weaknesses": analysis.overall_weaknesses,
        "suggestions": analysis.improvement_suggestions,
        "confidence": analysis.confidence_score,
        "performance_metrics": analysis.dataset_performance,
        "detailed_evaluations": [
            {
                "tool": result.tool_name,
                "stats": result.stats,
                "details": result.details,
                "reason": result.reason,
            }
            for result in analysis.evaluation_results
        ],
    }
    return insights

def create_improvement_prompt(insights: Dict, base_function: str) -> str:
    weaknesses_text = "\n".join([f"- {w}" for w in insights.get("weaknesses", [])])
    suggestions_text = "\n".join([f"- {s}" for s in insights.get("suggestions", [])])
    prompt = f"""
Based on the analysis of the current function, here are the identified issues and suggestions:
CURRENT FUNCTION:
{base_function}
IDENTIFIED WEAKNESSES:
{weaknesses_text}
IMPROVEMENT SUGGESTIONS:
{suggestions_text}
PERFORMANCE METRICS:
{json.dumps(insights.get('performance_metrics', {}), indent=2)}
Please generate an improved version of this function that addresses the identified weaknesses and follows the suggestions. Focus on:
1. Fixing numerical stability issues
2. Improving prediction accuracy  
3. Enhancing robustness
4. Achieving better residual properties (low bias, normal distribution, no outliers)
Generate a new function implementation:
"""
    return prompt

if __name__ == "__main__":
    test_function = '''
def equation(x, v, params):
    return -params[0] * x[0] - params[1] * v[0] + params[2]
'''
    evaluator = FunctionEvaluator()
    available_datasets = evaluator.data_loader.get_available_datasets()
    print("Available datasets:", available_datasets)
    if available_datasets:
        problem = available_datasets[0]
        print(f"\nAnalyzing function on {problem} dataset...")
        analysis = evaluator.evaluate_function(test_function, problem)
        print(f"\nAnalysis Results:")
        print(f"Confidence Score: {analysis.confidence_score:.3f}")
        print(f"Weaknesses: {analysis.overall_weaknesses}")
        print(f"Suggestions: {analysis.improvement_suggestions}")
        print(f"Performance: {analysis.dataset_performance}")
    else:
        example_residuals = np.random.normal(0, 1, 100)  
        print("\nAnalyzing with simulated residuals...")
        analysis = evaluator.evaluate_function(test_function, residuals=example_residuals)
        print(f"\nAnalysis Results:")
        print(f"Confidence Score: {analysis.confidence_score:.3f}")
        print(f"Weaknesses: {analysis.overall_weaknesses}")
        print(f"Suggestions: {analysis.improvement_suggestions}")
        print(f"Performance: {analysis.dataset_performance}")