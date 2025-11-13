# Copyright 2023 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""LLM-based evaluator for generating insights about program improvements."""

import json
import traceback
from typing import List, Dict, Any, Optional
from absl import logging

from llmsr import code_manipulation


class LLMEvaluator:
    """LLM-based evaluator that generates evaluation tools and insights."""

    def __init__(self, llm_client=None, enable_insights: bool = True, llm_config=None):
        """Initialize LLM Evaluator.

        Args:
            llm_client: LLM client for generating evaluations (can be None for testing)
            enable_insights: Whether to generate insights (set False to disable)
            llm_config: Config object for LLM operations
        """
        self.llm_client = llm_client
        self.enable_insights = enable_insights
        self._evaluation_count = 0
        self._config = llm_config

    def generate_evaluation_tools(
        self, programs: List[code_manipulation.Function]
    ) -> List[Dict]:
        """Generate evaluation tools for given programs using LLM."""

        if not self.enable_insights or not self.llm_client:
            return self._get_default_evaluation_tools()

        try:
            programs_code = "\n\n".join(
                [f"# Program {i}\n{str(prog)}" for i, prog in enumerate(programs)]
            )

            prompt = f"""
Given these function implementations:

{programs_code}

Generate 5-8 diverse evaluation tools to assess these functions. Each tool should test different aspects like:
- Correctness on edge cases
- Mathematical properties 
- Computational efficiency
- Code complexity
- Robustness

Return ONLY valid JSON format:
{{
    "evaluation_tools": [
        {{
            "name": "edge_case_test",
            "description": "Tests function behavior on edge cases",
            "test_code": "# Python code that sets 'result', 'details', 'passed' variables\\nresult = 0.5\\ndetails = 'Test description'\\npassed = True",
            "expected_behavior": "Function should handle edge cases gracefully"
        }}
    ]
}}
"""

            # Handle different LLM client interfaces
            if hasattr(self.llm_client, "generate"):
                # Mock LLM client interface
                response = self.llm_client.generate(prompt)
            elif hasattr(self.llm_client, "draw_samples"):
                # Sampler LLM interface
                samples = (
                    self.llm_client.draw_samples(prompt, self._config)
                    if self._config
                    else self.llm_client.draw_samples(prompt)
                )
                response = samples[0] if samples else "{}"
            else:
                # Fallback
                response = "{}"

            parsed_response = json.loads(response)
            return parsed_response.get("evaluation_tools", [])

        except Exception as e:
            logging.warning(f"Failed to generate evaluation tools via LLM: {e}")
            return self._get_default_evaluation_tools()

    def _get_default_evaluation_tools(self) -> List[Dict]:
        """Default evaluation tools when LLM is not available."""
        return [
            {
                "name": "basic_functionality",
                "description": "Tests basic function execution without errors",
                "test_code": """try:
    import numpy as np
    # Test with dummy data
    x = np.array([1.0, 2.0, 3.0])
    v = np.array([0.1, 0.2, 0.3])
    params = np.array([1.0, -0.1, 0.0])
    # Execute function by name
    func_name = str(program).split('def ')[1].split('(')[0].strip()
    output = globals()[func_name](x, v, params)
    result = 1.0 if output is not None else 0.0
    details = f'Function executed successfully, output shape: {getattr(output, "shape", "scalar")}'
    passed = True
except Exception as e:
    result = 0.0
    details = f'Execution failed: {str(e)}'
    passed = False""",
                "expected_behavior": "Function should execute without errors",
            },
            {
                "name": "mathematical_diversity",
                "description": "Rewards mathematical diversity and nonlinear expressions",
                "test_code": """import ast
code_str = str(program).lower()
# Check for mathematical diversity - reward nonlinear terms
nonlinear_terms = 0
diversity_features = {
    'quadratic': any(term in code_str for term in ['**2', 'x*x', 'v*v', 'x * x', 'v * v']),
    'trigonometric': any(term in code_str for term in ['sin', 'cos', 'tan', 'np.sin', 'np.cos']),
    'exponential': any(term in code_str for term in ['exp', 'np.exp', '**']),
    'logarithmic': any(term in code_str for term in ['log', 'np.log']),
    'cross_terms': 'x*v' in code_str.replace(' ', '') or 'v*x' in code_str.replace(' ', ''),
    'higher_order': '**3' in code_str or 'x**' in code_str or 'v**' in code_str
}
diversity_score = sum(diversity_features.values()) / len(diversity_features)
# Bonus for avoiding simple linear forms
is_simple_linear = ('params[0] * x' in code_str and 'params[1] * v' in code_str and 
                   code_str.count('*') <= 3 and 'sin' not in code_str and '**' not in code_str)
if is_simple_linear:
    diversity_score *= 0.3  # Penalize simple linear forms
result = diversity_score
details = f'Diversity features: {diversity_features}, score: {diversity_score:.3f}, is_linear: {is_simple_linear}'
passed = diversity_score >= 0.4""",
                "expected_behavior": "Reward nonlinear, diverse mathematical expressions over simple linear forms",
            },
            {
                "name": "mathematical_validity",
                "description": "Checks if function produces reasonable mathematical outputs",
                "test_code": """try:
    import numpy as np
    # Test with various input ranges
    test_cases = [
        (np.array([0.0]), np.array([0.0]), np.array([1.0, -0.1, 0.0])),
        (np.array([1.0, -1.0]), np.array([0.5, -0.5]), np.array([2.0, -0.2, 0.1])),
        (np.array([10.0]), np.array([5.0]), np.array([0.5, -0.05, 0.01]))
    ]
    outputs = []
    func_name = str(program).split('def ')[1].split('(')[0].strip()
    for x, v, params in test_cases:
        try:
            out = globals()[func_name](x, v, params)
            outputs.append(out)
        except:
            outputs.append(None)
    
    valid_outputs = [o for o in outputs if o is not None and np.all(np.isfinite(o))]
    validity_ratio = len(valid_outputs) / len(test_cases)
    result = validity_ratio
    details = f'Valid outputs: {len(valid_outputs)}/{len(test_cases)}, ratio: {validity_ratio:.3f}'
    passed = validity_ratio >= 0.8
except Exception as e:
    result = 0.0
    details = f'Mathematical validation failed: {str(e)}'
    passed = False""",
                "expected_behavior": "Function should produce finite, reasonable outputs for various inputs",
            },
            {
                "name": "parameter_usage",
                "description": "Evaluates how well the function uses input parameters",
                "test_code": """code_str = str(program)
# Check if all parameters are used
uses_x = 'x' in code_str and any(op in code_str for op in ['x[', 'x ', 'x*', 'x+', 'x-', 'x/'])
uses_v = 'v' in code_str and any(op in code_str for op in ['v[', 'v ', 'v*', 'v+', 'v-', 'v/'])
uses_params = 'params' in code_str and 'params[' in code_str
usage_score = (uses_x + uses_v + uses_params) / 3.0
result = usage_score
details = f'Uses x: {uses_x}, v: {uses_v}, params: {uses_params}, score: {usage_score:.3f}'
passed = usage_score >= 0.67""",
                "expected_behavior": "Function should meaningfully use x, v, and params inputs",
            },
            {
                "name": "physics_realism",
                "description": "Evaluates if function represents realistic nonlinear oscillator physics",
                "test_code": """import numpy as np
code_str = str(program).lower()
physics_score = 0.0
details_list = []

# Check for damping terms (velocity-dependent)
if any(term in code_str for term in ['v**2', 'v * v', 'abs(v)', 'np.abs']):
    physics_score += 0.3
    details_list.append('nonlinear damping')

# Check for restoring force nonlinearity  
if any(term in code_str for term in ['x**3', 'x * x * x', 'x**2', 'sin(x)', 'cos(x)']):
    physics_score += 0.3
    details_list.append('nonlinear restoring force')

# Check for coupling terms
if any(term in code_str for term in ['x*v', 'x * v', 'v*x']):
    physics_score += 0.2
    details_list.append('position-velocity coupling')

# Check for realistic oscillator terms
if any(term in code_str for term in ['sin', 'cos', 'tanh', 'exp']):
    physics_score += 0.2
    details_list.append('oscillatory/nonlinear functions')

# Penalty for overly simple linear forms
if 'params[0] * x + params[1] * v' in code_str.replace(' ', '') and len(details_list) == 0:
    physics_score = 0.1  # Very low score for simple linear
    details_list.append('simple linear form - not realistic for nonlinear oscillator')

result = physics_score
details = f'Physics features: {details_list}, score: {physics_score:.3f}'
passed = physics_score >= 0.4""",
                "expected_behavior": "Function should exhibit nonlinear oscillator physics (nonlinear damping, restoring forces, coupling)",
            },
        ]

    def evaluate_programs_with_tools(
        self, programs: List[code_manipulation.Function], evaluation_tools: List[Dict]
    ) -> Dict[str, Dict]:
        """Evaluate each program using the generated tools."""

        results = {}

        for i, program in enumerate(programs):
            program_name = f"program_v{i}"
            results[program_name] = {}

            for tool in evaluation_tools:
                try:
                    test_result = self._execute_evaluation_tool(program, tool)
                    results[program_name][tool["name"]] = test_result
                except Exception as e:
                    results[program_name][tool["name"]] = {
                        "error": str(e),
                        "score": 0.0,
                        "details": f"Evaluation failed: {str(e)}",
                        "passed": False,
                    }

        return results

    def _execute_evaluation_tool(
        self, program: code_manipulation.Function, tool: Dict
    ) -> Dict:
        """Execute a single evaluation tool on a program."""

        try:
            # Create execution environment with numpy and common modules
            import numpy as np
            import ast

            exec_globals = {
                "program": program,
                "programs": [program],  # For tools that reference programs list
                "str": str,
                "len": len,
                "max": max,
                "min": min,
                "np": np,  # Add numpy
                "numpy": np,
                "ast": ast,
                "hasattr": hasattr,
                "isinstance": isinstance,
                "float": float,
                "int": int,
                "abs": abs,
                "sum": sum,
                "getattr": getattr,
                "any": any,
            }

            # Add program function to globals
            exec(str(program), exec_globals)

            # Execute the test code
            test_code = tool["test_code"]
            exec(test_code, exec_globals)

            # Extract results
            return {
                "score": exec_globals.get("result", 0.0),
                "details": exec_globals.get("details", "No details provided"),
                "passed": exec_globals.get("passed", False),
            }

        except Exception as e:
            return {
                "score": 0.0,
                "details": f"Execution error: {str(e)}",
                "passed": False,
                "error": str(e),
            }

    def generate_insights(
        self,
        programs: List[code_manipulation.Function],
        evaluation_results: Dict[str, Dict],
        island_id: int = 0,
        output_dir: str = None,
    ) -> str:
        """Generate natural language insights about program improvements."""

        if not self.enable_insights:
            return "Insights generation disabled."

        self._evaluation_count += 1

        # Log insights header
        logging.info(f"\n{'='*80}")
        logging.info(f"LLM INSIGHTS GENERATION - Round {self._evaluation_count}")
        logging.info(f"Island ID: {island_id}")
        logging.info(f"Number of programs analyzed: {len(programs)}")
        logging.info(f"{'='*80}")

        try:
            # Log individual program details
            for i, program in enumerate(programs):
                logging.info(f"\n--- Program v{i} Analysis ---")
                logging.info(f"Function name: {program.name}")
                logging.info(f"Function body preview: {str(program)[:200]}...")

                if f"program_v{i}" in evaluation_results:
                    prog_results = evaluation_results[f"program_v{i}"]
                    for tool_name, result in prog_results.items():
                        score = result.get("score", 0.0)
                        passed = result.get("passed", False)
                        details = result.get("details", "")
                        logging.info(
                            f"  {tool_name}: Score={score:.3f}, Passed={passed}"
                        )
                        if details:
                            logging.info(f"    Details: {details}")

            if not self.llm_client:
                insights = self._generate_default_insights(programs, evaluation_results)
            else:
                insights = self._generate_llm_insights(programs, evaluation_results)

            # Log the generated insights
            logging.info(f"\n--- GENERATED INSIGHTS ---")
            logging.info(insights)
            logging.info(f"{'='*80}\n")

            # Write insights to file
            self._write_insights_to_file(
                insights, programs, evaluation_results, island_id, output_dir
            )

            return insights

        except Exception as e:
            error_msg = f"Failed to generate insights: {str(e)}"
            logging.error(f"{error_msg}\n{traceback.format_exc()}")
            return error_msg

    def _group_programs_by_patterns(
        self, programs: List[code_manipulation.Function]
    ) -> Dict[str, List[code_manipulation.Function]]:
        """Group programs by mathematical patterns to find representatives."""
        patterns = {}
        
        for program in programs:
            code_str = str(program).lower()
            
            # Define pattern categories
            if any(term in code_str for term in ['**2', '**3', 'np.power', 'pow']):
                pattern = 'polynomial_nonlinear'
            elif any(term in code_str for term in ['sin', 'cos', 'tan']):
                pattern = 'trigonometric'
            elif any(term in code_str for term in ['exp', 'log', 'sqrt']):
                pattern = 'transcendental'
            elif 'params[0]' in code_str and 'params[1]' in code_str and '*' in code_str:
                pattern = 'parametric_simple'
            elif any(term in code_str for term in ['x[0]*v[0]', 'x*v', 'x[0]**2']):
                pattern = 'coupled_dynamics'
            else:
                pattern = 'linear_basic'
            
            if pattern not in patterns:
                patterns[pattern] = []
            patterns[pattern].append(program)
        
        return patterns

    def _create_comprehensive_summary(self, evaluation_results: Dict[str, Dict]) -> str:
        """Create a comprehensive summary of evaluation results across all programs."""
        summary_lines = []
        
        # Statistical analysis
        total_programs = len(evaluation_results)
        summary_lines.append(f"Total Programs Analyzed: {total_programs}")
        
        # Tool-wise statistics
        tool_stats = {}
        for program_name, results in evaluation_results.items():
            for tool_name, result in results.items():
                if tool_name not in tool_stats:
                    tool_stats[tool_name] = {'scores': [], 'passed': 0}
                
                if isinstance(result, dict) and 'score' in result:
                    tool_stats[tool_name]['scores'].append(result['score'])
                    if result.get('passed', False):
                        tool_stats[tool_name]['passed'] += 1
        
        summary_lines.append("\nTool Performance Summary:")
        for tool_name, stats in tool_stats.items():
            if stats['scores']:
                avg_score = sum(stats['scores']) / len(stats['scores'])
                pass_rate = stats['passed'] / len(stats['scores'])
                summary_lines.append(f"  {tool_name}: Avg Score={avg_score:.3f}, Pass Rate={pass_rate:.2%}")
        
        # Pattern analysis
        summary_lines.append(f"\nDetailed Results (first 5 programs):")
        for i, (program_name, results) in enumerate(list(evaluation_results.items())[:5]):
            summary_lines.append(f"  {program_name}:")
            for tool_name, result in results.items():
                if isinstance(result, dict):
                    score = result.get('score', 0)
                    passed = result.get('passed', False)
                    summary_lines.append(f"    {tool_name}: {score:.3f} ({'PASS' if passed else 'FAIL'})")
        
        if len(evaluation_results) > 5:
            summary_lines.append(f"  ... and {len(evaluation_results) - 5} more programs")
        
        return "\n".join(summary_lines)

    def _generate_llm_insights(
        self,
        programs: List[code_manipulation.Function],
        evaluation_results: Dict[str, Dict],
    ) -> str:
        """Generate comprehensive insights using LLM from all functions."""

        # Handle large numbers of programs by summarizing patterns
        if len(programs) > 10:
            # Group programs by patterns and take representatives
            program_patterns = self._group_programs_by_patterns(programs)
            representative_programs = []
            for pattern, progs in program_patterns.items():
                # Take top 2 from each pattern
                representative_programs.extend(progs[:2])
            programs_to_analyze = representative_programs[:15]  # Max 15 programs
        else:
            programs_to_analyze = programs

        programs_code = "\n\n".join(
            [
                f"# Program v{i} - {prog.name}\n{str(prog)}"
                for i, prog in enumerate(programs_to_analyze)
            ]
        )

        # Create comprehensive results summary
        results_summary = self._create_comprehensive_summary(evaluation_results)

        prompt = f"""
COMPREHENSIVE ANALYSIS OF {len(programs)} PROGRAMS FOR NONLINEAR OSCILLATOR PHYSICS:

Representative Programs (showing {len(programs_to_analyze)} out of {len(programs)} total):
{programs_code}

Evaluation Results Summary:
{results_summary}

**CONTEXT**: This is for modeling a damped nonlinear oscillator. Simple linear forms (params[0]*x + params[1]*v + params[2]) are INADEQUATE and should be avoided.

Based on the evaluation results, provide concise insights about:

1. **Strengths**: What each program does well (especially nonlinear features)
2. **Weaknesses**: Areas where programs struggle (especially if too linear/simple)  
3. **Mathematical Patterns**: Identify if functions are too linear - this is BAD for nonlinear oscillators
4. **Nonlinear Improvement Suggestions**: 
   - Recommend specific nonlinear terms: x**3, v**2, sin(x), cos(x), tanh(x), exp(-x**2)
   - Suggest coupling terms: x*v interactions
   - Encourage multiple parameter usage with different powers/functions

**PRIORITY**: Push away from linear forms towards realistic nonlinear oscillator physics.
Keep response focused and mathematically specific (max 300 words).
"""

        try:
            # Handle different LLM client interfaces
            if hasattr(self.llm_client, "generate"):
                # Mock LLM client interface
                return self.llm_client.generate(prompt)
            elif hasattr(self.llm_client, "draw_samples"):
                # Sampler LLM interface
                samples = (
                    self.llm_client.draw_samples(prompt, self._config)
                    if self._config
                    else self.llm_client.draw_samples(prompt)
                )
                return samples[0] if samples else "Unable to generate insights"
            else:
                return "LLM client interface not recognized"
        except Exception as e:
            logging.warning(f"LLM insight generation failed: {e}")
            return self._generate_default_insights(programs, evaluation_results)

    def _generate_default_insights(
        self,
        programs: List[code_manipulation.Function],
        evaluation_results: Dict[str, Dict],
    ) -> str:
        """Generate basic insights when LLM is not available."""

        insights = []
        insights.append(f"Analyzed {len(programs)} program versions:")

        for i, program in enumerate(programs):
            prog_key = f"program_v{i}"
            if prog_key in evaluation_results:
                results = evaluation_results[prog_key]
                passed_count = sum(
                    1 for r in results.values() if r.get("passed", False)
                )
                total_tests = len(results)
                avg_score = sum(r.get("score", 0) for r in results.values()) / max(
                    1, total_tests
                )

                code_lines = len(str(program).split("\n"))
                insights.append(f"\nProgram v{i} ({program.name}):")
                insights.append(f"  - Passed {passed_count}/{total_tests} tests")
                insights.append(f"  - Average score: {avg_score:.3f}")
                insights.append(f"  - Code length: {code_lines} lines")

        # Add specific recommendations for nonlinear oscillator
        insights.append(f"\n**CRITICAL RECOMMENDATIONS FOR NONLINEAR OSCILLATOR:**")
        insights.append(
            f"- AVOID simple linear forms like: params[0]*x + params[1]*v + params[2]"
        )
        insights.append(
            f"- TRY nonlinear damping: params[0]*v*abs(v) or params[0]*v**2"
        )
        insights.append(
            f"- TRY nonlinear restoring force: params[1]*x**3 + params[2]*sin(x)"
        )
        insights.append(f"- TRY coupling terms: params[3]*x*v")
        insights.append(
            f"- USE mathematical functions: np.sin, np.cos, np.tanh, np.exp"
        )
        insights.append(f"- COMBINE multiple nonlinear terms for realistic physics")
        insights.append(f"\nExample improved form:")
        insights.append(
            f"dv = -params[0]*x**3 - params[1]*v*abs(v) + params[2]*np.sin(x) + params[3]*x*v"
        )

        return "\n".join(insights)

    def _write_insights_to_file(
        self,
        insights: str,
        programs: List[code_manipulation.Function],
        evaluation_results: Dict[str, Dict],
        island_id: int,
        output_dir: str = None,
    ):
        """Write insights to a .txt file."""

        if not output_dir:
            output_dir = "./logs"

        # Import os and datetime at function level to avoid conflicts
        import os
        from datetime import datetime

        try:
            # Create output directory if it doesn't exist
            os.makedirs(output_dir, exist_ok=True)

            # Generate filename with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"insights_island{island_id}_round{self._evaluation_count}_{timestamp}.txt"
            filepath = os.path.join(output_dir, filename)

            # Prepare detailed content for file
            file_content = []
            file_content.append("=" * 80)
            file_content.append(
                f"LLM INSIGHTS GENERATION - Round {self._evaluation_count}"
            )
            file_content.append(f"Island ID: {island_id}")
            file_content.append(f"Number of programs analyzed: {len(programs)}")
            file_content.append(
                f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
            )
            file_content.append("=" * 80)
            file_content.append("")

            # Add program details
            for i, program in enumerate(programs):
                file_content.append(f"--- Program v{i} Analysis ---")
                file_content.append(f"Function name: {program.name}")
                file_content.append(f"Function body:")
                file_content.append(str(program))
                file_content.append("")

                if f"program_v{i}" in evaluation_results:
                    file_content.append("Evaluation Results:")
                    prog_results = evaluation_results[f"program_v{i}"]
                    for tool_name, result in prog_results.items():
                        score = result.get("score", 0.0)
                        passed = result.get("passed", False)
                        details = result.get("details", "")
                        file_content.append(
                            f"  {tool_name}: Score={score:.3f}, Passed={passed}"
                        )
                        if details:
                            file_content.append(f"    Details: {details}")
                file_content.append("")

            # Add generated insights
            file_content.append("--- GENERATED INSIGHTS ---")
            file_content.append(insights)
            file_content.append("")
            file_content.append("=" * 80)

            # Write to file
            with open(filepath, "w", encoding="utf-8") as f:
                f.write("\n".join(file_content))

            logging.info(f"💾 Insights saved to file: {filepath}")

        except Exception as e:
            logging.warning(f"Failed to write insights to file: {e}")
