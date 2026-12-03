"""Prompt reconstruction regressions; no model, GPU, or transformers needed."""
import copy
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


SCRIPT = Path(__file__).resolve().parents[2] / 'examples/qwen3_vl_single_image/verify_export.py'
spec = importlib.util.spec_from_file_location('verify_export', SCRIPT)
verify_export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify_export)


class PromptTest(unittest.TestCase):
    def setUp(self):
        self.tok = Mock()
        self.tok.apply_chat_template.return_value = 'rendered prompt'
        self.tok.encode.return_value = [1, 2, 3]
        self.loader = Mock(return_value=self.tok)
        self.modules = patch.dict(sys.modules, {
            'transformers': SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=self.loader))
        })
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def rebuild(self, content, **extra):
        row = {'conversations': [{'role': 'user', 'content': content}], **extra}
        original = copy.deepcopy(row)
        self.assertEqual(verify_export._prompt_ids_from_conversations(row, 'target'), [1, 2, 3])
        self.assertEqual(row, original)
        self.tok.encode.assert_called_once_with('rendered prompt', add_special_tokens=False)
        return self.tok.apply_chat_template.call_args.args[0]

    def test_server_image_before_text(self):
        messages = self.rebuild([
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AA=='}},
            {'type': 'text', 'text': 'describe'},
        ])
        self.assertEqual(messages[0]['content'], [
            {'type': 'image'}, {'type': 'text', 'text': 'describe'}])

    def test_interleaved_text_and_image_keeps_boundaries(self):
        parts = [{'type': 'text', 'text': 'before'}, {'type': 'image'},
                 {'type': 'text', 'text': 'after'}]
        self.assertEqual(self.rebuild(parts)[0]['content'], parts)

    def test_system_preserved_answers_and_later_turns_excluded(self):
        system = {'role': 'system', 'content': 'Answer in Chinese.'}
        messages = self.rebuild('unused', conversations=[
            system, {'role': 'user', 'content': 'first'},
            {'role': 'assistant', 'content': 'old answer'},
            {'role': 'user', 'content': 'later'},
        ])
        self.assertEqual(messages, [system, {'role': 'user', 'content': [
            {'type': 'image'}, {'type': 'text', 'text': 'first'}]}])

    def test_string_uses_server_image_placement_and_removes_marker(self):
        messages = self.rebuild('<image>\ndescribe')
        self.assertEqual(messages[0]['content'], [
            {'type': 'image'}, {'type': 'text', 'text': 'describe'}])
        self.assertEqual(self.tok.apply_chat_template.call_args.kwargs,
                         {'tokenize': False, 'add_generation_prompt': True, 'enable_thinking': False})

    def test_saved_template_options_are_honored(self):
        self.rebuild('describe', chat_template_kwargs={'enable_thinking': True})
        self.assertTrue(self.tok.apply_chat_template.call_args.kwargs['enable_thinking'])

    def test_missing_user_rejected(self):
        with self.assertRaisesRegex(ValueError, 'no user'):
            verify_export._prompt_ids_from_conversations({'conversations': []}, 'target')

    def test_invalid_image_count_and_content_rejected(self):
        for content in ([{'type': 'image'}, {'type': 'image'}],
                        [{'type': 'text', 'text': 'no image'}],
                        [{'type': 'video'}], [None], None):
            with self.subTest(content=content), self.assertRaises(ValueError):
                verify_export._prompt_ids_from_conversations(
                    {'conversations': [{'role': 'user', 'content': content}]}, 'target')

    def test_main_preserves_saved_ids_and_supports_server_rows(self):
        engine = Mock()
        engine.generate.return_value = {'meta_info': {'completion_tokens': 1}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'config.json').write_text(json.dumps({
                'architectures': ['DFlash2DraftModel'], 'block_size': 9}))
            image = root / 'image.png'
            image.write_bytes(b'mock image')
            data = root / 'data.jsonl'
            for saved in (True, False):
                with self.subTest(saved=saved):
                    row = {'image': str(image)}
                    if saved:
                        row['generation_prompt_ids'] = [42, 43]
                    else:
                        row['conversations'] = [{'role': 'user', 'content': 'describe'}]
                    data.write_text(json.dumps(row), encoding='utf8')
                    with patch.dict(sys.modules, {'sglang': SimpleNamespace(Engine=Mock(return_value=engine))}), patch.object(
                        sys, 'argv', ['verify', '--target', 'target', '--draft', tmp, '--data', str(data)]
                    ):
                        verify_export.main()
                    self.assertEqual(engine.generate.call_args.kwargs['input_ids'],
                                     [42, 43] if saved else [1, 2, 3])
                    if saved:
                        self.loader.assert_not_called()
            self.assertEqual(engine.shutdown.call_count, 2)


if __name__ == '__main__':
    unittest.main()
