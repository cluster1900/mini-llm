"""Unit tests for train/verifiable_rewards.py."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from verifiable_rewards import (
    extract_prompt_constraints,
    has_severe_repetition,
    score_response,
)


class VerifiableRewardsTests(unittest.TestCase):
    def test_chinese_list_and_concise_constraint(self):
        prompt = "请用编号列表列出3种常见的绿色蔬菜，每种只写名称，不要额外解释。"
        c = extract_prompt_constraints(prompt)
        self.assertEqual(c["expected_lang"], "zh")
        self.assertEqual(c["req_list_count"], 3)
        self.assertTrue(c["is_concise"])

        good = "1. 菠菜\n2. 生菜\n3. 小白菜"
        verbose = (
            "1. 菠菜\n2. 生菜\n3. 西蓝花\n4. 黄瓜\n5. 芹菜\n"
            + "这些蔬菜营养丰富，含有多种维生素和矿物质，适合日常烹饪。" * 10
        )
        r_good, m_good = score_response(good, prompt, hit_eos=True)
        r_bad, m_bad = score_response(verbose, prompt, hit_eos=False)
        self.assertGreater(r_good, r_bad + 0.8)
        self.assertEqual(m_good["constraint_hit"], 1.0)

    def test_repetition_loop_and_verbatim_copy_penalized(self):
        prompt = "把刚才的诗改写得更欢快一点。"
        prev = "春去夏来，万物生长。\n落叶飞花，春季初现。\n暖风和日丽，万物复苏。\n樱花盛开，春意盎然。"
        loop = "春回大地，万物复苏。\n" + ("万物复苏，万物复苏。\n" * 12)
        self.assertTrue(has_severe_repetition(loop))

        r_copy, _ = score_response(prev, prompt, hit_eos=True, prev_assistant=prev)
        r_fresh, _ = score_response("春风拂柳绿枝摇，燕语莺啼花满桥。\n暖日晴空云影淡，满园新色乐陶陶。", prompt, hit_eos=True, prev_assistant=prev)
        r_loop, _ = score_response(loop, prompt, hit_eos=False, prev_assistant=prev)
        self.assertGreater(r_fresh, r_copy + 0.35)
        self.assertGreater(r_fresh, r_loop + 1.0)

    def test_python_ast_and_inner_print_check(self):
        prompt = "Modify the Python function `add_numbers(a, b)` so it also prints the result before returning it."
        good = "```python\ndef add_numbers(a, b):\n    res = a + b\n    print(res)\n    return res\n```"
        outer_only = "```python\ndef add_numbers(a, b):\n    return a + b\nprint(add_numbers(1, 2))\n```"
        broken = "```python\ndef add_numbers(a, b)\n    return a +\n```"

        r_good, _ = score_response(good, prompt, hit_eos=True)
        r_outer, _ = score_response(outer_only, prompt, hit_eos=True)
        r_broken, _ = score_response(broken, prompt, hit_eos=True)
        self.assertGreater(r_good, r_outer)
        self.assertGreater(r_outer, r_broken)

    def test_anti_collapse_lazy_answer_penalized(self):
        prompt = "请详细解释一下什么是机器学习中的梯度下降算法，以及学习率的作用。"
        gold = (
            "梯度下降是一种迭代优化算法，通过计算损失函数关于模型参数的梯度，"
            "沿着负梯度方向逐步更新参数，从而寻找损失函数的最小值。"
            "学习率控制每次参数更新的步长：学习率过大会导致震荡不收敛，学习率过小则会使训练过程过于缓慢。"
        )
        lazy = "好的。"
        substantive = (
            "梯度下降通过计算目标函数的梯度并沿反方向调整参数来降低损失。"
            "学习率决定了每次更新步长的大小，过大容易发散，过小收敛较慢。"
        )
        r_lazy, bd_lazy = score_response(lazy, prompt, hit_eos=True, reference_len_chars=len(gold), reference_text=gold)
        r_sub, bd_sub = score_response(substantive, prompt, hit_eos=True, reference_len_chars=len(gold), reference_text=gold)
        self.assertGreater(r_sub, r_lazy + 0.6)
        self.assertGreater(bd_sub["r_rel"], bd_lazy["r_rel"])


if __name__ == "__main__":
    unittest.main()
