"""Stockfish 比較用の条件分岐を入れ子にしないことを確認する。"""

from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[3]
TOKENS = re.compile(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')
DIRECTIVE = re.compile(r'^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)')
STOCKFISH = re.compile(r'\bSTOCKFISH\b')


def find_nested_conditionals(source):
    # コメント内の参照用コードは対象外。行番号を維持する。
    def strip_comment(match):
        token = match.group()
        if token.startswith(('//', '/*')):
            return re.sub(r'[^\n]', ' ', token)
        return token

    source = TOKENS.sub(strip_comment, source)
    stack = []
    found = []
    lines = source.splitlines()
    index = 0
    while index < len(lines):
        line_number = index + 1
        line = lines[index]
        while line.rstrip().endswith('\\') and index + 1 < len(lines):
            line = line.rstrip()[:-1] + ' ' + lines[index + 1]
            index += 1
        index += 1
        match = DIRECTIVE.match(line)
        if not match:
            continue
        kind, expression = match.groups()
        mentions_stockfish = bool(STOCKFISH.search(expression))
        if kind in ('if', 'ifdef', 'ifndef'):
            if mentions_stockfish and any(stack):
                found.append(line_number)
            stack.append(mentions_stockfish)
        elif kind == 'elif' and stack:
            if mentions_stockfish and any(stack[:-1]):
                found.append(line_number)
            stack[-1] |= mentions_stockfish
        elif kind == 'endif' and stack:
            stack.pop()
    return found


class StockfishConditionalsTest(unittest.TestCase):
    def test_detector(self):
        self.assertEqual(find_nested_conditionals('#if !STOCKFISH\n#if STOCKFISH\n#endif\n#endif\n'), [2])
        self.assertEqual(find_nested_conditionals('#if STOCKFISH\n#if FEATURE\n#elif STOCKFISH\n#endif\n#endif\n'), [3])
        self.assertEqual(find_nested_conditionals('#if STOCKFISH\n#if FEATURE && \\\n STOCKFISH\n#endif\n#endif\n'), [2])
        self.assertEqual(find_nested_conditionals('/*\n#if STOCKFISH\n*/\n#if FEATURE\n#if STOCKFISH\n#endif\n#endif\n'), [])

    def test_source_tree(self):
        violations = []
        for path in sorted((ROOT / 'source').rglob('*')):
            if path.suffix not in ('.cpp', '.h', '.hpp'):
                continue
            text = path.read_text(encoding='utf-8-sig')
            violations.extend(f'{path.relative_to(ROOT)}:{line}' for line in find_nested_conditionals(text))
        self.assertFalse(violations, 'Nested STOCKFISH conditionals:\n' + '\n'.join(violations))


if __name__ == '__main__':
    unittest.main()
