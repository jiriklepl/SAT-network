#!/usr/bin/env python3
"""Tests for build_assumptions.py; run with `python3 -m unittest test_build_assumptions`."""

import functools
import unittest

from build_assumptions import (
    available_dataset_names,
    build_assumption_lines,
    build_dataset_from_config,
    default_dataset_config,
)


# The builder silently falls back to an exact DNF, which is several times larger, when its circuit for a dataset
# does not match the examples. These limits make that fallback fail the test.
_CIRCUIT_SIZE_LIMITS = {"fluid": 10, "critters": 19, "traffic": 18}


@functools.lru_cache(maxsize=None)
def _load_spec_dataset(name: str):
    examples, num_inputs, num_outputs, _, _, _ = build_dataset_from_config(default_dataset_config(name))
    return examples, num_inputs, num_outputs


def _bits(value: int, width: int) -> list[bool]:
    return [(value & (1 << bit)) != 0 for bit in range(width)]


def _state_bits(states: list[int], width: int) -> list[bool]:
    result: list[bool] = []
    for state in states:
        result.extend(_bits(state, width))
    return result


def _eval_assumption_lines(lines: list[str], inputs: list[bool], num_outputs: int) -> list[bool]:
    values: dict[str, bool] = {"1": True}
    values.update({f"I{idx}": value for idx, value in enumerate(inputs)})
    outputs: list[bool | None] = [None] * num_outputs

    for line in lines:
        if not line or line.startswith("#"):
            continue
        lhs, rhs = [part.strip() for part in line.split(":", 1)]
        if lhs.startswith("OUT"):
            outputs[int(lhs[3:])] = values[rhs]
            continue

        op, args_part = rhs.split("(", 1)
        left_name, right_name = [arg.strip() for arg in args_part.rstrip(")").split(",", 1)]
        left = values[left_name]
        right = values[right_name]
        if op == "AND":
            values[lhs] = left and right
        elif op == "OR":
            values[lhs] = left or right
        elif op == "XOR":
            values[lhs] = left != right
        else:
            raise AssertionError(f"Unexpected operator: {op}")

    if any(output is None for output in outputs):
        raise AssertionError("Missing output in assumption lines")
    return [bool(output) for output in outputs]


class BuildAssumptionsTests(unittest.TestCase):
    def test_dnf_matches_examples(self) -> None:
        examples = [
            {"inputs": [False, False], "outputs": [False]},
            {"inputs": [False, True], "outputs": [True]},
            {"inputs": [True, False], "outputs": [True]},
            {"inputs": [True, True], "outputs": [False]},
        ]
        lines, required_instructions = build_assumption_lines(examples, 2, 1)

        self.assertGreater(required_instructions, 0)
        for ex in examples:
            self.assertEqual(_eval_assumption_lines(lines, ex["inputs"], 1), ex["outputs"])

    def test_circuit_uses_life_compressed_circuit(self) -> None:
        examples, num_inputs, num_outputs = _load_spec_dataset("life-compressed")
        lines, required_instructions = build_assumption_lines(
            examples,
            num_inputs,
            num_outputs,
            dataset_name="life-compressed",
            strategy="circuit",
        )

        self.assertLess(required_instructions, 100)
        for ex in examples:
            self.assertEqual(_eval_assumption_lines(lines, ex["inputs"], num_outputs), ex["outputs"])

    def test_rejects_removed_auto_strategy(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown assumption strategy"):
            build_assumption_lines([], 0, 0, strategy="auto")

    def test_circuit_matches_cellular_automata_specs(self) -> None:
        for name in [
            "gol",
            "life",
            "life-compressed",
            "maze",
            "maze-compressed",
            "brian",
            "brian-compressed",
            "fire",
            "fire-compressed",
            "wire",
            "wire-compressed",
            "excitable",
            "excitable-compressed",
            "cyclic",
            "cyclic-compressed",
            "fluid",
            "critters",
            "traffic",
        ]:
            with self.subTest(name=name):
                examples, num_inputs, num_outputs = _load_spec_dataset(name)
                lines, required_instructions = build_assumption_lines(
                    examples,
                    num_inputs,
                    num_outputs,
                    dataset_name=name,
                    strategy="circuit",
                )
                self.assertGreater(required_instructions, 0)
                if name in _CIRCUIT_SIZE_LIMITS:
                    self.assertLessEqual(required_instructions, _CIRCUIT_SIZE_LIMITS[name])
                for ex in examples:
                    self.assertEqual(_eval_assumption_lines(lines, ex["inputs"], num_outputs), ex["outputs"])

    def test_declarative_dataset_specs_are_registered(self) -> None:
        spec_names = set(available_dataset_names())
        for name in [
            "adder",
            "gol",
            "gol1",
            "gol2",
            "sloppy-adder",
            "sloppy-adder3",
            "life",
            "life-compressed",
            "maze",
            "maze-compressed",
            "brian",
            "brian-compressed",
            "fire",
            "fire-compressed",
            "wire",
            "wire-compressed",
            "excitable",
            "excitable-compressed",
            "cyclic",
            "cyclic-compressed",
            "fluid",
            "critters",
            "traffic",
        ]:
            self.assertIn(name, spec_names)
            examples, num_inputs, num_outputs = _load_spec_dataset(name)
            self.assertGreater(len(examples), 0)
            self.assertGreater(num_inputs, 0)
            self.assertGreater(num_outputs, 0)

    def test_life_raw_birth_rule(self) -> None:
        examples, _, _ = _load_spec_dataset("life")
        by_input = {tuple(ex["inputs"]): ex["outputs"] for ex in examples}

        states = [0, 1, 1, 1, 0, 0, 0, 0, 0]
        self.assertEqual(by_input[tuple(_state_bits(states, 1))], [True])

    def test_life_compressed_birth_rule(self) -> None:
        examples, num_inputs, num_outputs = _load_spec_dataset("life-compressed")
        by_input = {tuple(ex["inputs"]): ex["outputs"] for ex in examples}

        self.assertEqual((len(examples), num_inputs, num_outputs), (96, 7, 1))
        self.assertEqual(by_input[tuple(_bits(1, 2) + _bits(1, 2) + _bits(1, 2) + [False])], [True])

    def test_fire_spread_and_ash_rules(self) -> None:
        examples, _, _ = _load_spec_dataset("fire")
        by_input = {tuple(ex["inputs"]): ex["outputs"] for ex in examples}

        tree_with_fire_neighbor = [1, 2, 0, 0, 0]
        ash_without_fire_neighbor = [3, 0, 0, 0, 0]

        self.assertEqual(by_input[tuple(_state_bits(tree_with_fire_neighbor, 2))], _bits(2, 2))
        self.assertEqual(by_input[tuple(_state_bits(ash_without_fire_neighbor, 2))], _bits(0, 2))

    def test_fire_compressed_spread_and_ash_rules(self) -> None:
        examples, num_inputs, num_outputs = _load_spec_dataset("fire-compressed")
        by_input = {tuple(ex["inputs"]): ex["outputs"] for ex in examples}

        self.assertEqual((len(examples), num_inputs, num_outputs), (48, 6, 2))
        self.assertEqual(by_input[tuple(_bits(1, 1) + _bits(0, 2) + _bits(0, 1) + _bits(1, 2))], _bits(2, 2))
        self.assertEqual(by_input[tuple(_bits(0, 1) + _bits(0, 2) + _bits(0, 1) + _bits(3, 2))], _bits(0, 2))

    def test_wire_compressed_head_count_rule(self) -> None:
        examples, _, _ = _load_spec_dataset("wire-compressed")
        by_input = {tuple(ex["inputs"]): ex["outputs"] for ex in examples}

        self.assertEqual(by_input[tuple(_bits(1, 2) + _bits(0, 2) + _bits(1, 2) + _bits(1, 2))], _bits(2, 2))
        self.assertEqual(by_input[tuple(_bits(1, 2) + _bits(1, 2) + _bits(1, 2) + _bits(1, 2))], _bits(1, 2))

    def test_excitable_and_cyclic_compressed_predicates(self) -> None:
        excitable_examples, excitable_inputs, excitable_outputs = _load_spec_dataset("excitable-compressed")
        cyclic_examples, cyclic_inputs, cyclic_outputs = _load_spec_dataset("cyclic-compressed")

        excitable_by_input = {tuple(ex["inputs"]): ex["outputs"] for ex in excitable_examples}
        cyclic_by_input = {tuple(ex["inputs"]): ex["outputs"] for ex in cyclic_examples}

        self.assertEqual((len(excitable_examples), excitable_inputs, excitable_outputs), (384, 9, 3))
        self.assertEqual(excitable_by_input[tuple(_bits(1, 2) + _bits(0, 2) + _bits(0, 2) + _bits(0, 3))], _bits(1, 3))

        self.assertEqual((len(cyclic_examples), cyclic_inputs, cyclic_outputs), (1536, 11, 5))
        self.assertEqual(cyclic_by_input[tuple(_bits(1, 2) + _bits(0, 2) + _bits(0, 2) + _bits(31, 5))], _bits(0, 5))

    def test_critters_block_rules(self) -> None:
        examples, _, _ = _load_spec_dataset("critters")
        by_input = {tuple(ex["inputs"]): ex["outputs"] for ex in examples}

        self.assertEqual(by_input[(True, True, False, False)], [True, True, False, False])
        self.assertEqual(by_input[(True, True, True, False)], [True, False, False, False])

    def test_traffic_right_moving_substep(self) -> None:
        examples, _, _ = _load_spec_dataset("traffic")
        by_input = {tuple(ex["inputs"]): ex["outputs"] for ex in examples}

        right_phase = False
        right_car = 1
        empty = 0

        incoming_right_car = [right_phase] + _state_bits([right_car, empty, empty], 2)
        leaving_right_car = [right_phase] + _state_bits([empty, right_car, empty], 2)

        self.assertEqual(by_input[tuple(incoming_right_car)], _bits(right_car, 2))
        self.assertEqual(by_input[tuple(leaving_right_car)], _bits(empty, 2))


if __name__ == "__main__":
    unittest.main()
