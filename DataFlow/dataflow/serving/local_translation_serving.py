"""Serial offline Transformers worker, isolated from the evaluation environment."""
import json
import os
import select
import subprocess
import sys
from pathlib import Path


class LocalTranslationServing:
    def __init__(self, model_path, python_executable, gpu, log_path, max_new_tokens=256):
        self.model_name = str(Path(model_path).resolve())
        self.python = str(python_executable)
        self.gpu = int(gpu)
        self.log_path = Path(log_path)
        self.configs = dict(max_new_tokens=max_new_tokens, do_sample=False,
                            max_input_tokens=2048, dtype='bfloat16', allocator_limit_gib=6)
        self.process = None
        self.audit = []
        self.resources = None

    def start_serving(self):
        if self.process is not None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=str(self.gpu), HF_HUB_OFFLINE='1',
                   TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                   OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
        with self.log_path.open('ab') as log:
            self.process = subprocess.Popen(
                [self.python, '-B', __file__, '--worker', self.model_name,
                 json.dumps(self.configs)], env=env, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
        self._receive(120, expected='ready')

    def _receive(self, timeout, expected):
        if not select.select([self.process.stdout], [], [], timeout)[0]:
            raise TimeoutError('Local translation worker timed out')
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError('Local translation worker exited; inspect its log')
        reply = json.loads(line)
        if reply.get('type') != expected:
            raise RuntimeError('Local translation worker protocol/error: '+str(reply.get('type')))
        return reply

    def generate_from_input(self, user_inputs, system_prompt, json_schema=None):
        self.start_serving()
        results = []
        for text in user_inputs:
            request = dict(system=system_prompt, user=text)
            self.process.stdin.write(json.dumps(request, ensure_ascii=False)+'\n')
            self.process.stdin.flush()
            reply = self._receive(90, expected='result')
            self.audit.append(dict(request=request, **reply))
            # A truncated answer is a failed generation, not an accepted translation.
            results.append(reply['content'] if reply['ended_with_eos'] else None)
        return results

    def cleanup(self):
        if self.process is None:
            return
        try:
            if self.process.poll() is None:
                self.process.stdin.write('{"stop":true}\n')
                self.process.stdin.flush()
                self.resources = self._receive(15, expected='resources')
                self.process.wait(timeout=15)
        finally:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=10)
            self.process.stdin.close()
            self.process.stdout.close()


def worker():
    import resource
    import time

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path, cfg = sys.argv[2], json.loads(sys.argv[3])
    free, _ = torch.cuda.mem_get_info()
    if free < 8*1024**3:
        raise RuntimeError('GPU free memory below 8 GiB headroom')
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(
        cfg['allocator_limit_gib']*1024**3/torch.cuda.get_device_properties(0).total_memory)
    start = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, torch_dtype=torch.bfloat16,
        device_map={'': 'cuda:0'}, low_cpu_mem_usage=True, attn_implementation='sdpa').eval()
    print(json.dumps(dict(type='ready', pid=os.getpid())), flush=True)
    for line in sys.stdin:
        r = json.loads(line)
        if r.get('stop'):
            break
        messages = [dict(role='system', content=r['system']), dict(role='user', content=r['user'])]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors='pt').to('cuda:0')
        n = inputs['input_ids'].shape[1]
        if n > cfg['max_input_tokens']:
            raise ValueError('Input exceeds configured short-text limit; no silent truncation')
        t = time.monotonic()
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=cfg['max_new_tokens'],
                                    do_sample=False, pad_token_id=tokenizer.eos_token_id)
        torch.cuda.synchronize()
        ids = output[0, n:].tolist()
        eos = model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else eos
        print(json.dumps(dict(type='result', content=tokenizer.decode(ids, skip_special_tokens=True),
            input_tokens=n, output_tokens=len(ids), ended_with_eos=bool(ids and ids[-1] in eos),
            seconds=time.monotonic()-t), ensure_ascii=False), flush=True)
        del output, inputs
    print(json.dumps(dict(type='resources', pid=os.getpid(), seconds=time.monotonic()-start,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2)), flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 4 or sys.argv[1] != '--worker':
        raise SystemExit('Internal offline worker only')
    worker()
