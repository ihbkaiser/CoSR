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

"""A multi-island experience buffer that implements the evolutionary algorithm."""
from __future__ import annotations

import profile
from collections.abc import Mapping, Sequence
import copy
import dataclasses
import time
from typing import Any, Tuple, Mapping

from absl import logging
import numpy as np
import scipy

from llmsr import code_manipulation
from llmsr import config as config_lib
from llmsr import extract_insight


Signature = Tuple[float, ...]
ScoresPerTest = Mapping[Any, float]


def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Returns the tempered softmax of 1D finite `logits`."""
    if not np.all(np.isfinite(logits)):
        non_finites = set(logits[~np.isfinite(logits)])
        raise ValueError(f"`logits` contains non-finite value(s): {non_finites}")
    if not np.issubdtype(logits.dtype, np.floating):
        logits = np.array(logits, dtype=np.float32)

    result = scipy.special.softmax(logits / temperature, axis=-1)
    index = np.argmax(result)
    result[index] = 1 - np.sum(result[0:index]) - np.sum(result[index + 1 :])
    return result


def _reduce_score(scores_per_test: ScoresPerTest) -> float:
    test_scores = [scores_per_test[k] for k in scores_per_test.keys()]
    return sum(test_scores) / len(test_scores)


def _get_signature(scores_per_test: ScoresPerTest) -> Signature:
    """Represents test scores as a canonical signature."""
    return tuple(scores_per_test[k] for k in sorted(scores_per_test.keys()))


@dataclasses.dataclass(frozen=True)
class Prompt:
    """A prompt produced by the Experience Buffer, to be sent to Samplers.

    Args:
      code: The prompt, ending with the header of the function to be completed.
      version_generated: The function to be completed is `_v{version_generated}`.
      island_id: Identifier of the island that produced the samples
                included in the prompt. Used to direct the newly generated sample
                into the same island.
    """

    code: str
    version_generated: int
    island_id: int


class ExperienceBuffer:
    """A collection of programs, organized as islands."""

    def __init__(
        self,
        config: config_lib.ExperienceBufferConfig,
        template: code_manipulation.Program,
        function_to_evolve: str,
        problem_name: str = "oscillator1",
        llm_client=None,
    ) -> None:
        self._config: config_lib.ExperienceBufferConfig = config
        self._template: code_manipulation.Program = template
        self._function_to_evolve: str = function_to_evolve
        self._problem_name: str = problem_name
        self._llm_client = llm_client

        # Initialize empty islands.
        self._islands: list[Island] = []
        for _ in range(config.num_islands):
            self._islands.append(
                Island(
                    template,
                    function_to_evolve,
                    config.functions_per_prompt,
                    config.cluster_sampling_temperature_init,
                    config.cluster_sampling_temperature_period,
                    problem_name,
                    llm_client,
                )
            )
        self._best_score_per_island: list[float] = [-float("inf")] * config.num_islands
        self._best_program_per_island: list[code_manipulation.Function | None] = [
            None
        ] * config.num_islands
        self._best_scores_per_test_per_island: list[ScoresPerTest | None] = [
            None
        ] * config.num_islands

        self._last_reset_time: float = time.time()

    def get_prompt(self) -> Prompt:
        """Returns a prompt containing samples from one chosen island."""
        island_id = np.random.randint(len(self._islands))
        code, version_generated = self._islands[island_id].get_prompt()
        return Prompt(code, version_generated, island_id)

    def _register_program_in_island(
        self,
        program: code_manipulation.Function,
        island_id: int,
        scores_per_test: ScoresPerTest,
        **kwargs,
    ) -> None:
        """Registers `program` in the specified island."""
        self._islands[island_id].register_program(program, scores_per_test)
        score = _reduce_score(scores_per_test)
        if score > self._best_score_per_island[island_id]:
            self._best_program_per_island[island_id] = program
            self._best_scores_per_test_per_island[island_id] = scores_per_test
            self._best_score_per_island[island_id] = score
            logging.info("Best score of island %d increased to %s", island_id, score)

        profiler: profile.Profiler = kwargs.get("profiler", None)
        if profiler:
            global_sample_nums = kwargs.get("global_sample_nums", None)
            sample_time = kwargs.get("sample_time", None)
            evaluate_time = kwargs.get("evaluate_time", None)
            program.score = score
            program.global_sample_nums = global_sample_nums
            program.sample_time = sample_time
            program.evaluate_time = evaluate_time
            profiler.register_function(program)

    def register_program(
        self,
        program: code_manipulation.Function,
        island_id: int | None,
        scores_per_test: ScoresPerTest,
        **kwargs,
    ) -> None:
        """Registers new `program` skeleton hypotheses in the experience buffer."""
        if island_id is None:
            for island_id in range(len(self._islands)):
                self._register_program_in_island(
                    program, island_id, scores_per_test, **kwargs
                )
        else:
            self._register_program_in_island(
                program, island_id, scores_per_test, **kwargs
            )

        # Check island reset
        if time.time() - self._last_reset_time > self._config.reset_period:
            self._last_reset_time = time.time()
            self.reset_islands()

    def reset_islands(self) -> None:
        """Resets the weaker half of islands."""
        # Sort best scores after adding minor noise to break ties.
        indices_sorted_by_score: np.ndarray = np.argsort(
            self._best_score_per_island
            + np.random.randn(len(self._best_score_per_island)) * 1e-6
        )
        num_islands_to_reset = self._config.num_islands // 2
        reset_islands_ids = indices_sorted_by_score[:num_islands_to_reset]
        keep_islands_ids = indices_sorted_by_score[num_islands_to_reset:]
        for island_id in reset_islands_ids:
            self._islands[island_id] = Island(
                self._template,
                self._function_to_evolve,
                self._config.functions_per_prompt,
                self._config.cluster_sampling_temperature_init,
                self._config.cluster_sampling_temperature_period,
                self._problem_name,
                self._llm_client,
            )
            self._best_score_per_island[island_id] = -float("inf")
            founder_island_id = np.random.choice(keep_islands_ids)
            founder = self._best_program_per_island[founder_island_id]
            founder_scores = self._best_scores_per_test_per_island[founder_island_id]
            self._register_program_in_island(founder, island_id, founder_scores)


class Island:
    """A sub-population of the program skeleton experience buffer."""

    def __init__(
        self,
        template: code_manipulation.Program,
        function_to_evolve: str,
        functions_per_prompt: int,
        cluster_sampling_temperature_init: float,
        cluster_sampling_temperature_period: int,
        problem_name: str = "oscillator1",
        llm_client=None,
    ) -> None:
        self._template: code_manipulation.Program = template
        self._function_to_evolve: str = function_to_evolve
        self._functions_per_prompt: int = functions_per_prompt
        self._cluster_sampling_temperature_init = cluster_sampling_temperature_init
        self._cluster_sampling_temperature_period = cluster_sampling_temperature_period
        self._problem_name: str = problem_name
        self._llm_client = llm_client

        self._clusters: dict[Signature, Cluster] = {}
        self._num_programs: int = 0

    def register_program(
        self,
        program: code_manipulation.Function,
        scores_per_test: ScoresPerTest,
    ) -> None:
        """Stores a program on this island, in its appropriate cluster."""
        signature = _get_signature(scores_per_test)
        if signature not in self._clusters:
            score = _reduce_score(scores_per_test)
            self._clusters[signature] = Cluster(score, program)
        else:
            self._clusters[signature].register_program(program)
        self._num_programs += 1

    def get_prompt(self) -> tuple[str, int]:
        """Constructs a prompt containing equation program skeletons from this island."""
        signatures = list(self._clusters.keys())
        cluster_scores = np.array(
            [self._clusters[signature].score for signature in signatures]
        )

        period = self._cluster_sampling_temperature_period
        temperature = self._cluster_sampling_temperature_init * (
            1 - (self._num_programs % period) / period
        )
        probabilities = _softmax(cluster_scores, temperature)

        functions_per_prompt = min(len(self._clusters), self._functions_per_prompt)

        idx = np.random.choice(
            len(signatures), size=functions_per_prompt, p=probabilities
        )
        chosen_signatures = [signatures[i] for i in idx]
        implementations = []
        scores = []
        for signature in chosen_signatures:
            cluster = self._clusters[signature]
            implementations.append(cluster.sample_program())
            scores.append(cluster.score)

        indices = np.argsort(scores)
        sorted_implementations = [implementations[i] for i in indices]
        version_generated = len(sorted_implementations) + 1

        return self._generate_prompt(sorted_implementations), version_generated

    def _generate_prompt(
        self, implementations: Sequence[code_manipulation.Function]
    ) -> str:
        """Create a prompt containing a sequence of function `implementations`."""
        implementations = copy.deepcopy(implementations)

        # Format the names and docstrings of functions to be included in the prompt.
        versioned_functions: list[code_manipulation.Function] = []
        for i, implementation in enumerate(implementations):
            new_function_name = f"{self._function_to_evolve}_v{i}"
            implementation.name = new_function_name
            # Update the docstring for all subsequent functions after `_v0`.
            if i >= 1:
                implementation.docstring = (
                    f"Improved version of `{self._function_to_evolve}_v{i - 1}`."
                )
            # If the function is recursive, replace calls to itself with its new name.
            implementation = code_manipulation.rename_function_calls(
                str(implementation), self._function_to_evolve, new_function_name
            )
            versioned_functions.append(
                code_manipulation.text_to_function(implementation)
            )

        # Create header of new function to be completed
        next_version = len(implementations)
        new_function_name = f"{self._function_to_evolve}_v{next_version}"
        header = dataclasses.replace(
            implementations[-1],
            name=new_function_name,
            body="",
            docstring=(
                "Improved version of "
                f"`{self._function_to_evolve}_v{next_version - 1}`."
            ),
        )
        versioned_functions.append(header)

        # INTEGRATION: Extract insights từ parent functions
        enhanced_prompt = self._create_enhanced_prompt_with_insights(
            implementations, versioned_functions
        )

        if enhanced_prompt:
            return enhanced_prompt

        # Fallback: Replace functions in the template with the list constructed here.
        prompt = dataclasses.replace(self._template, functions=versioned_functions)
        return str(prompt)

    def _create_enhanced_prompt_with_insights(
        self,
        parent_implementations: Sequence[code_manipulation.Function],
        versioned_functions: list[code_manipulation.Function],
    ) -> str:
        """Create enhanced prompt with insights từ parent functions"""
        try:
            if len(parent_implementations) < 2:
                # Không đủ parents để analyze
                return ""

            # Extract insights từ 2 parent functions đầu tiên
            parent_insights = []
            for i, parent_func in enumerate(parent_implementations[:2]):
                parent_code = str(parent_func)

                print(f"🔍 Analyzing parent function v{i} for insights...")

                # Extract insights using extract_insight module
                insights = extract_insight.extract_function_insights(
                    parent_code, self._problem_name, self._llm_client
                )
                parent_insights.append(insights)

                print(
                    f"✅ Parent v{i} insights: Confidence={insights.get('confidence', 0):.3f}"
                )

            # Combine insights từ cả 2 parents
            combined_insights = self._combine_parent_insights(parent_insights)

            # Create enhanced prompt với insights
            base_prompt = dataclasses.replace(
                self._template, functions=versioned_functions
            )
            base_prompt_str = str(base_prompt)

            # Inject insights vào prompt
            enhanced_prompt = self._inject_insights_into_prompt(
                base_prompt_str, combined_insights, parent_implementations
            )

            print(
                f"🚀 Enhanced prompt created with insights from {len(parent_implementations)} parents"
            )
            return enhanced_prompt

        except Exception as e:
            print(f"❌ Error creating enhanced prompt: {e}")
            return ""  # Fallback to regular prompt

    def _combine_parent_insights(self, parent_insights: list) -> dict:
        """Combine insights từ multiple parents"""
        combined = {
            "weaknesses": [],
            "suggestions": [],
            "performance_metrics": {},
            "confidence_scores": [],
            "detailed_evaluations": [],
        }

        for insights in parent_insights:
            combined["weaknesses"].extend(insights.get("weaknesses", []))
            combined["suggestions"].extend(insights.get("suggestions", []))
            combined["confidence_scores"].append(insights.get("confidence", 0))
            combined["detailed_evaluations"].extend(
                insights.get("detailed_evaluations", [])
            )

        # Remove duplicates và calculate averages
        combined["weaknesses"] = list(set(combined["weaknesses"]))
        combined["suggestions"] = list(set(combined["suggestions"]))
        combined["avg_confidence"] = (
            sum(combined["confidence_scores"]) / len(combined["confidence_scores"])
            if combined["confidence_scores"]
            else 0
        )

        return combined

    def _inject_insights_into_prompt(
        self,
        base_prompt: str,
        insights: dict,
        parent_functions: Sequence[code_manipulation.Function],
    ) -> str:
        """Inject insights vào base prompt"""

        # Create insights section
        insights_section = "\n\n" + "=" * 80 + "\n"
        insights_section += "PARENT FUNCTIONS ANALYSIS & INSIGHTS:\n"
        insights_section += "=" * 80 + "\n"

        # Add parent analysis
        insights_section += f"\nANALYZED {len(parent_functions)} PARENT FUNCTIONS:\n"
        for i, parent in enumerate(parent_functions):
            insights_section += f"\nParent v{i}:\n{str(parent)}\n{'-'*60}\n"

        # Add combined insights
        insights_section += (
            f"\nIDENTIFIED WEAKNESSES (from {len(parent_functions)} parents):\n"
        )
        for weakness in insights.get("weaknesses", []):
            insights_section += f"- {weakness}\n"

        insights_section += f"\nIMPROVEMENT SUGGESTIONS:\n"
        for suggestion in insights.get("suggestions", []):
            insights_section += f"- {suggestion}\n"

        insights_section += f"\nCONFIDENCE ANALYSIS:\n"
        insights_section += (
            f"- Average confidence: {insights.get('avg_confidence', 0):.3f}\n"
        )
        insights_section += (
            f"- Individual scores: {insights.get('confidence_scores', [])}\n"
        )

        # Add evaluation details
        if insights.get("detailed_evaluations"):
            insights_section += f"\nDETAILED EVALUATION RESULTS:\n"
            for eval_result in insights["detailed_evaluations"][:5]:  # Top 5 results
                insights_section += f"- {eval_result.get('tool', 'Unknown')}: Score={eval_result.get('score', 0):.3f}, "
                insights_section += f"Passed={eval_result.get('passed', False)}\n"

        # Add generation guidance
        insights_section += f"\n" + "=" * 80 + "\n"
        insights_section += "GENERATION GUIDANCE FOR NEW FUNCTION:\n"
        insights_section += "=" * 80 + "\n"
        insights_section += "Based on the analysis above, the new function should:\n"
        insights_section += (
            "1. Address the identified weaknesses from parent functions\n"
        )
        insights_section += "2. Incorporate the improvement suggestions\n"
        insights_section += (
            "3. Maintain or improve upon the strengths of parent functions\n"
        )
        insights_section += "4. Ensure mathematical diversity and physical realism\n"
        insights_section += f"5. Target confidence score > {max(0.8, insights.get('avg_confidence', 0) + 0.1):.1f}\n"
        insights_section += (
            "\nGenerate an improved function that learns from parent analysis:\n"
        )
        insights_section += "=" * 80 + "\n\n"

        # Find insertion point (before the empty function to be completed)
        lines = base_prompt.split("\n")
        insert_index = len(lines)

        # Look for the last function definition (empty one to be completed)
        for i in range(len(lines) - 1, -1, -1):
            if lines[i].strip().startswith("def ") and "_v" in lines[i]:
                insert_index = i
                break

        # Insert insights section before the empty function
        enhanced_lines = (
            lines[:insert_index] + insights_section.split("\n") + lines[insert_index:]
        )

        return "\n".join(enhanced_lines)


class Cluster:
    """A cluster of programs on the same island and with the same Signature."""

    def __init__(self, score: float, implementation: code_manipulation.Function):
        self._score = score
        self._programs: list[code_manipulation.Function] = [implementation]
        self._lengths: list[int] = [len(str(implementation))]

    @property
    def score(self) -> float:
        return self._score

    def register_program(self, program: code_manipulation.Function) -> None:
        """Adds `program` to the cluster."""
        self._programs.append(program)
        self._lengths.append(len(str(program)))

    def sample_program(self) -> code_manipulation.Function:
        """Samples a program, giving higher probability to shorther programs."""
        normalized_lengths = (np.array(self._lengths) - min(self._lengths)) / (
            max(self._lengths) + 1e-6
        )
        probabilities = _softmax(-normalized_lengths, temperature=1.0)
        return np.random.choice(self._programs, p=probabilities)
