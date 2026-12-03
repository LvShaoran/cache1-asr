"""Grounded answer formatting and citation validation for speech RAG."""
import json
import re
from dataflow.prompts.core_speech import SpeechRAGAnswerPrompt
from dataflow.utils.retrieval.index import write_json


class SpeechRAGAnswerSupport:
    @staticmethod
    def _generate(question, hits, llm_serving, output_dir, query_audio_path=None,
                  reranked=False, retrieval_only=False):
        result = dict(query=question, query_audio_path=query_audio_path,
                      reranked=reranked, hits=hits, answer=None, citations=[],
                      status='retrieval_only' if retrieval_only else 'no_evidence')
        if not retrieval_only and not hits:
            result['answer'] = '没有检索到可用证据。'
        elif not retrieval_only:
            prompt_template = SpeechRAGAnswerPrompt()
            system = prompt_template.build_system_prompt()
            prompt = prompt_template.build_prompt(question, hits)
            responses = llm_serving.generate_from_input(user_inputs=[prompt], system_prompt=system)
            if not isinstance(responses, (list, tuple)) or len(responses) != 1 or not isinstance(responses[0], str):
                raise RuntimeError('Answer service returned an invalid response count/type')
            write_json(output_dir / 'generation.json', dict(response=responses[0]))
            answer_text = responses[0].strip()
            # APILLMServing_request wraps models with reasoning_content in these tags.
            wrapped = re.fullmatch(r'(?:<think>.*?</think>\s*)?<answer>(.*?)</answer>', answer_text, re.S)
            if wrapped:
                answer_text = wrapped.group(1).strip()
            fenced = re.fullmatch(r'```(?:json)?\s*\n(.*?)\n```', answer_text, re.S)
            if fenced:
                answer_text = fenced.group(1)
            try:
                generated = json.loads(answer_text)
            except ValueError:
                raise RuntimeError('Answer service must return valid JSON') from None
            lookup = {h['document_id']: h for h in hits}
            ids = generated.get('citation_ids') if isinstance(generated, dict) else None
            if (not isinstance(generated, dict) or not isinstance(generated.get('answer'), str)
                    or not generated['answer'].strip() or not isinstance(ids, list)
                    or any(not isinstance(i, str) or i not in lookup for i in ids)):
                raise RuntimeError('Answer has invalid fields or cites documents outside retrieved evidence')
            result['answer'] = generated['answer']
            result['status'] = 'answered' if ids else 'insufficient_evidence'
            result['citations'] = [{key: lookup[i][key] for key in
                ('document_id', 'kind', 'source_audio_id', 'audio_path', 'start_seconds', 'end_seconds', 'timestamp_level')}
                for i in dict.fromkeys(ids)]
        write_json(output_dir / 'result.json', result)
        return result
