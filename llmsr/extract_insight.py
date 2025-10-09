"""
Extract Insights Module - Đánh giá hàm f trên tập train và tạo evaluation tools
Phân tích điểm yếu của hàm f để guide LLM sampling trong sampler.py
"""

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

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Kết quả đánh giá từ evaluation tool"""

    tool_name: str
    score: float
    details: str
    passed: bool
    weaknesses: List[str]
    suggestions: List[str]


@dataclass
class FunctionAnalysis:
    """Phân tích toàn diện về hàm f"""

    function_code: str
    dataset_performance: Dict[str, Any]
    evaluation_results: List[EvaluationResult]
    overall_weaknesses: List[str]
    improvement_suggestions: List[str]
    confidence_score: float


class DatasetLoader:
    """Load và prepare training datasets"""

    def __init__(self, data_root: str = "data"):
        self.data_root = data_root

    def load_train_dataset(self, problem_name: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load training dataset cho problem cụ thể"""
        train_path = os.path.join(self.data_root, problem_name, "train.csv")

        if not os.path.exists(train_path):
            raise FileNotFoundError(f"Training data not found: {train_path}")

        df = pd.read_csv(train_path)
        logger.info(f"Loaded {len(df)} training samples from {train_path}")

        # Assume columns: features (X), target (y)
        # Adjust column names based on actual dataset structure
        if "target" in df.columns:
            X = df.drop("target", axis=1).values
            y = df["target"].values
        else:
            # Try common naming conventions
            target_cols = [
                col
                for col in df.columns
                if "y" in col.lower() or "target" in col.lower()
            ]
            if target_cols:
                y = df[target_cols[0]].values
                X = df.drop(target_cols[0], axis=1).values
            else:
                # Assume last column is target
                y = df.iloc[:, -1].values
                X = df.iloc[:, :-1].values

        return X, y

    def get_available_datasets(self) -> List[str]:
        """Get list of available datasets"""
        datasets = []
        if os.path.exists(self.data_root):
            for item in os.listdir(self.data_root):
                train_path = os.path.join(self.data_root, item, "train.csv")
                if os.path.exists(train_path):
                    datasets.append(item)
        return datasets


class FunctionSandbox:
    """Sandbox environment để chạy functions safely"""

    def __init__(self, timeout_seconds: int = 30):
        self.timeout_seconds = timeout_seconds

    def execute_function(
        self, function_code: str, X: np.ndarray
    ) -> Tuple[np.ndarray, bool, str]:
        """
        Execute function trên dataset trong sandbox environment
        Returns: (predictions, success, error_message)
        """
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

            # Get results from queue
            for _ in range(5):
                if not result_queue.empty():
                    predictions, success, error_msg = result_queue.get_nowait()
                    return predictions, success, error_msg
                time.sleep(0.1)

            return np.array([]), False, "No results returned"

        except Exception as e:
            return np.array([]), False, f"Sandbox execution error: {str(e)}"

    def _run_function_safe(self, function_code: str, X: np.ndarray, result_queue):
        """Safe function execution trong subprocess"""
        try:
            # Create execution environment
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

            # Execute function code
            exec(function_code, exec_globals)

            # Extract function name
            program = code_manipulation.text_to_program(function_code)
            if len(program.functions) > 0:
                func_name = program.functions[0].name
                func = exec_globals[func_name]

                # Run function on each sample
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
    """Generate evaluation tools using LLM để tìm điểm yếu của function"""

    def __init__(self, llm_client=None):
        self.llm_client = llm_client

    def generate_evaluation_tools(
        self, function_code: str, predictions: np.ndarray, ground_truth: np.ndarray
    ) -> List[Dict]:
        """Generate evaluation tools dựa trên function behavior"""

        if self.llm_client is None:
            return self._get_default_evaluation_tools()

        # Analyze prediction patterns
        analysis = self._analyze_predictions(predictions, ground_truth)

        # Create LLM prompt for tool generation
        prompt = self._create_tool_generation_prompt(function_code, analysis)

        try:
            if hasattr(self.llm_client, "draw_samples"):
                response = self.llm_client.draw_samples(prompt)[0]
            else:
                response = str(self.llm_client.generate(prompt))

            # Parse LLM response to extract tools
            tools = self._parse_llm_tools_response(response)
            return tools

        except Exception as e:
            logger.warning(f"LLM tool generation failed: {e}, using default tools")
            return self._get_default_evaluation_tools()

    def _analyze_predictions(
        self, predictions: np.ndarray, ground_truth: np.ndarray
    ) -> Dict:
        """Analyze prediction patterns để identify weaknesses"""
        valid_mask = ~(np.isnan(predictions) | np.isnan(ground_truth))
        valid_pred = predictions[valid_mask]
        valid_gt = ground_truth[valid_mask]

        if len(valid_pred) == 0:
            return {"error": "No valid predictions"}

        analysis = {
            "total_samples": len(predictions),
            "valid_samples": len(valid_pred),
            "nan_rate": 1 - len(valid_pred) / len(predictions),
            "mse": np.mean((valid_pred - valid_gt) ** 2),
            "mae": np.mean(np.abs(valid_pred - valid_gt)),
            "correlation": (
                np.corrcoef(valid_pred, valid_gt)[0, 1] if len(valid_pred) > 1 else 0
            ),
            "prediction_range": [float(np.min(valid_pred)), float(np.max(valid_pred))],
            "gt_range": [float(np.min(valid_gt)), float(np.max(valid_gt))],
            "bias": np.mean(valid_pred - valid_gt),
            "std_error": np.std(valid_pred - valid_gt),
        }

        return analysis

    def _create_tool_generation_prompt(self, function_code: str, analysis: Dict) -> str:
        """Create prompt cho LLM để generate evaluation tools"""

        prompt = f"""
Analyze the following function and its performance to create evaluation tools:

FUNCTION CODE:
{function_code}

PERFORMANCE ANALYSIS:
- Total samples: {analysis.get('total_samples', 0)}
- Valid predictions: {analysis.get('valid_samples', 0)}
- NaN rate: {analysis.get('nan_rate', 0):.3f}
- MSE: {analysis.get('mse', float('inf')):.6f}
- MAE: {analysis.get('mae', float('inf')):.6f}
- Correlation: {analysis.get('correlation', 0):.3f}
- Prediction range: {analysis.get('prediction_range', [0, 0])}
- Ground truth range: {analysis.get('gt_range', [0, 0])}
- Bias: {analysis.get('bias', 0):.6f}
- Std error: {analysis.get('std_error', 0):.6f}

Create evaluation tools to identify weaknesses. Return JSON format:
{{
    "evaluation_tools": [
        {{
            "name": "accuracy_assessment",
            "description": "Evaluate prediction accuracy",
            "test_code": "score = 1.0 / (1.0 + mse); passed = score > 0.8; details = f'Accuracy score: {{score:.3f}}'",
            "expected_behavior": "High accuracy with low MSE"
        }},
        {{
            "name": "robustness_test",  
            "description": "Test function robustness",
            "test_code": "nan_penalty = nan_rate * 10; score = max(0, 1 - nan_penalty); passed = nan_rate < 0.1; details = f'NaN rate: {{nan_rate:.3f}}'",
            "expected_behavior": "Low NaN rate, robust execution"
        }}
    ]
}}
"""
        return prompt

    def _parse_llm_tools_response(self, response: str) -> List[Dict]:
        """Parse LLM response to extract evaluation tools"""
        try:
            # Try to extract JSON from response
            start_idx = response.find("{")
            end_idx = response.rfind("}") + 1

            if start_idx != -1 and end_idx != -1:
                json_str = response[start_idx:end_idx]
                parsed = json.loads(json_str)
                return parsed.get("evaluation_tools", [])

        except Exception as e:
            logger.warning(f"Failed to parse LLM tools response: {e}")

        return self._get_default_evaluation_tools()

    def _get_default_evaluation_tools(self) -> List[Dict]:
        """Default evaluation tools khi LLM không available"""
        return [
            {
                "name": "accuracy_test",
                "description": "Evaluate prediction accuracy using MSE",
                "test_code": """
mse = np.mean((predictions - ground_truth) ** 2)
score = 1.0 / (1.0 + mse)
passed = score > 0.7
details = f'MSE: {mse:.6f}, Accuracy Score: {score:.3f}'
weaknesses = ['High prediction error'] if not passed else []
suggestions = ['Improve model accuracy', 'Check feature engineering'] if not passed else []
""",
                "expected_behavior": "Low mean squared error",
            },
            {
                "name": "robustness_test",
                "description": "Test function robustness and NaN handling",
                "test_code": """
nan_count = np.sum(np.isnan(predictions))
nan_rate = nan_count / len(predictions)
score = max(0, 1 - nan_rate * 5)
passed = nan_rate < 0.05
details = f'NaN rate: {nan_rate:.3f}, Robustness Score: {score:.3f}'
weaknesses = ['Poor numerical stability', 'NaN generation'] if not passed else []
suggestions = ['Add input validation', 'Handle edge cases'] if not passed else []
""",
                "expected_behavior": "Stable execution with minimal NaN outputs",
            },
            {
                "name": "correlation_test",
                "description": "Evaluate correlation with ground truth",
                "test_code": """
valid_mask = ~(np.isnan(predictions) | np.isnan(ground_truth))
if np.sum(valid_mask) > 1:
    corr = np.corrcoef(predictions[valid_mask], ground_truth[valid_mask])[0, 1]
else:
    corr = 0
score = max(0, corr)
passed = corr > 0.5
details = f'Correlation: {corr:.3f}'
weaknesses = ['Poor correlation with target'] if not passed else []
suggestions = ['Review feature selection', 'Check model assumptions'] if not passed else []
""",
                "expected_behavior": "Strong positive correlation with ground truth",
            },
        ]


class FunctionEvaluator:
    """Main evaluator để đánh giá function và extract insights"""

    def __init__(self, llm_client=None, timeout_seconds: int = 30):
        self.sandbox = FunctionSandbox(timeout_seconds)
        self.tool_generator = EvaluationToolGenerator(llm_client)
        self.data_loader = DatasetLoader()

    def evaluate_function(
        self, function_code: str, problem_name: str
    ) -> FunctionAnalysis:
        """
        Đánh giá toàn diện function trên dataset
        Returns: FunctionAnalysis với weaknesses và suggestions
        """
        try:
            # Load training dataset
            X, y = self.data_loader.load_train_dataset(problem_name)
            logger.info(f"Evaluating function on {len(X)} training samples")

            # Execute function in sandbox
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

            # Generate evaluation tools
            eval_tools = self.tool_generator.generate_evaluation_tools(
                function_code, predictions, y
            )

            # Run evaluation tools
            eval_results = []
            all_weaknesses = []
            all_suggestions = []

            for tool in eval_tools:
                result = self._run_evaluation_tool(tool, predictions, y)
                eval_results.append(result)
                all_weaknesses.extend(result.weaknesses)
                all_suggestions.extend(result.suggestions)

            # Calculate dataset performance metrics
            dataset_perf = self._calculate_performance_metrics(predictions, y)

            # Calculate confidence score
            confidence = self._calculate_confidence_score(eval_results, dataset_perf)

            return FunctionAnalysis(
                function_code=function_code,
                dataset_performance=dataset_perf,
                evaluation_results=eval_results,
                overall_weaknesses=list(set(all_weaknesses)),
                improvement_suggestions=list(set(all_suggestions)),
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

    def _run_evaluation_tool(
        self, tool: Dict, predictions: np.ndarray, ground_truth: np.ndarray
    ) -> EvaluationResult:
        """Run single evaluation tool"""
        try:
            # Create execution environment
            exec_globals = {
                "np": np,
                "numpy": np,
                "predictions": predictions,
                "ground_truth": ground_truth,
                "len": len,
                "abs": abs,
                "sum": sum,
                "max": max,
                "min": min,
            }

            # Execute tool code
            exec(tool["test_code"], exec_globals)

            # Extract results
            score = exec_globals.get("score", 0.0)
            passed = exec_globals.get("passed", False)
            details = exec_globals.get("details", "No details")
            weaknesses = exec_globals.get("weaknesses", [])
            suggestions = exec_globals.get("suggestions", [])

            return EvaluationResult(
                tool_name=tool["name"],
                score=float(score),
                details=str(details),
                passed=bool(passed),
                weaknesses=weaknesses,
                suggestions=suggestions,
            )

        except Exception as e:
            return EvaluationResult(
                tool_name=tool.get("name", "unknown"),
                score=0.0,
                details=f"Tool execution failed: {str(e)}",
                passed=False,
                weaknesses=[f"Tool error: {str(e)}"],
                suggestions=["Fix evaluation tool implementation"],
            )

    def _calculate_performance_metrics(
        self, predictions: np.ndarray, ground_truth: np.ndarray
    ) -> Dict:
        """Calculate basic performance metrics"""
        try:
            valid_mask = ~(np.isnan(predictions) | np.isnan(ground_truth))
            valid_pred = predictions[valid_mask]
            valid_gt = ground_truth[valid_mask]

            if len(valid_pred) == 0:
                return {"error": "No valid predictions for metrics calculation"}

            metrics = {
                "mse": float(np.mean((valid_pred - valid_gt) ** 2)),
                "mae": float(np.mean(np.abs(valid_pred - valid_gt))),
                "rmse": float(np.sqrt(np.mean((valid_pred - valid_gt) ** 2))),
                "correlation": (
                    float(np.corrcoef(valid_pred, valid_gt)[0, 1])
                    if len(valid_pred) > 1
                    else 0.0
                ),
                "r2_score": float(
                    1
                    - np.sum((valid_gt - valid_pred) ** 2)
                    / np.sum((valid_gt - np.mean(valid_gt)) ** 2)
                ),
                "valid_ratio": float(len(valid_pred) / len(predictions)),
                "prediction_std": float(np.std(valid_pred)),
                "bias": float(np.mean(valid_pred - valid_gt)),
            }

            return metrics

        except Exception as e:
            return {"error": f"Metrics calculation failed: {str(e)}"}

    def _calculate_confidence_score(
        self, eval_results: List[EvaluationResult], dataset_perf: Dict
    ) -> float:
        """Calculate overall confidence score"""
        try:
            if not eval_results:
                return 0.0

            # Average score from evaluation tools
            tool_scores = [
                r.score for r in eval_results if isinstance(r.score, (int, float))
            ]
            avg_tool_score = np.mean(tool_scores) if tool_scores else 0.0

            # Performance-based score
            perf_score = 0.0
            if "correlation" in dataset_perf:
                perf_score += max(0, dataset_perf["correlation"]) * 0.4
            if "valid_ratio" in dataset_perf:
                perf_score += dataset_perf["valid_ratio"] * 0.3
            if "r2_score" in dataset_perf:
                perf_score += max(0, dataset_perf["r2_score"]) * 0.3

            # Combined confidence score
            confidence = avg_tool_score * 0.6 + perf_score * 0.4
            return float(np.clip(confidence, 0.0, 1.0))

        except Exception:
            return 0.0


# Utility functions for integration với sampler.py


def extract_function_insights(
    function_code: str, problem_name: str, llm_client=None
) -> Dict:
    """
    Main function để extract insights từ function code
    Dùng trong sampler.py để guide LLM generation
    """
    evaluator = FunctionEvaluator(llm_client)
    analysis = evaluator.evaluate_function(function_code, problem_name)

    # Format insights for sampler
    insights = {
        "weaknesses": analysis.overall_weaknesses,
        "suggestions": analysis.improvement_suggestions,
        "confidence": analysis.confidence_score,
        "performance_metrics": analysis.dataset_performance,
        "detailed_evaluations": [
            {
                "tool": result.tool_name,
                "score": result.score,
                "passed": result.passed,
                "details": result.details,
            }
            for result in analysis.evaluation_results
        ],
    }

    return insights


def create_improvement_prompt(insights: Dict, base_function: str) -> str:
    """
    Create prompt for LLM để improve function based on insights
    """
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
4. Better correlation with ground truth

Generate a new function implementation:
"""

    return prompt


if __name__ == "__main__":
    # Example usage

    # Test function code
    test_function = '''
def equation(x, v, params):
    """Test oscillator equation"""
    return -params[0] * x[0] - params[1] * v[0] + params[2]
'''

    # Extract insights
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
