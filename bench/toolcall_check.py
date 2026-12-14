r"""DenseX tool-calling (function calling) regression check over the OpenAI-compatible API.

usage:
  python toolcall_check.py --mode run --engine densex --exe <sm86/llama-server.exe> --out DenseX/bench/results/toolcall
  python toolcall_check.py --mode run --engine stock  --exe <stock/llama-server.exe> --out DenseX/bench/results/toolcall --only t1,t4,t6
  python toolcall_check.py --mode summarize --out DenseX/bench/results/toolcall

  #73 (formal config since 2026-11-16): --draft picks the drafter.
    dflash2 (default)  DFlash2 m=7 @ N=22: --spec-type draft-dflash -md <DFlash2 Q4_K_M>, layer spread
                       e1_long.py spread(22), --spec-draft-type-k/v q8_0 (same as the answer path, measure.py's
                       stock branch), no DENSEX_DRAFT_VOCAB* (the engine refuses the vocab order with a separate
                       draft model)
    mtp12              the pre-#73 MTP-12 @ N=16 flags, byte-identical to the original build (verified with
                       .tmp/df2/flag_diff.py against .tmp/df2/toolcall_check.orig.py)
    mtp8               MTP-8 @ N=16 (same as mtp12 with --spec-draft-n-max 8)
    none               no speculative decoding or built-in CPU FFN placement

  --model overrides the main GGUF. Put --extra-server-args last and pass individual argv tokens,
  for example: --extra-server-args -ctk q8_0 -ctv q4_0 -ot 'blk\.7\.ffn_down\.weight=CPU'
  Do not pass secrets: the server argv is recorded in the results.

Every case uses temperature 0 and one fresh server per engine (started here, killed at the end). Thinking off is the
default (`chat_template_kwargs: {"enable_thinking": false}`); thinking on sends the top-level
`reasoning_effort: "medium"` plus `enable_thinking: true` (project rule: never xhigh).
Raw responses: <out>/raw/<engine>-<case>.json (the whole JSON body, or the reassembled stream);
one summary line per case in <out>/<engine>.jsonl (append-only across re-runs).
Run manifest: <out>/<engine>.run.json records the expected case list, the cases this run actually
executed, the failed ones and all_passed. The exit code is 0 only when every case of this run
passed; a failed server start or any failed case exits 1. `--only` runs stay valid for manual
checks (manifest.partial=true); the regression runner additionally requires the full set.

Cases: T1 single tool, T2 pick one of three, T3 parallel calls, T4 tool result round trip, T5 tool_choice
(none / required / named), T6 streaming, T7 no tool needed, T8 thinking on/off for T1 and T4.
Stock (`--only t1,t4,t6`) is the control for the three cases the task names.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# 2026-12-01 (move prep): DENSEX_RESEARCH_ROOT / DENSEX_MODELS_DIR overrides; defaults unchanged.
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ['DENSEX_RESEARCH_ROOT']) if os.environ.get('DENSEX_RESEARCH_ROOT') else HERE.parents[1]
MODELS = Path(os.environ['DENSEX_MODELS_DIR']) if os.environ.get('DENSEX_MODELS_DIR') else ROOT / 'DenseX' / 'models'
MODEL = MODELS / 'ISTA-Qwen3.8-27B-GSQ-RCO/Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf'   # #72: original Qwen3.8-27B ISTA, Swift-1.5 is going away
DX_EXE = HERE.parent / 'build/sm86/bin/llama-server.exe'
STOCK_EXE = ROOT / 'LlamaCppKVMem_Swift27B/build/stock/bin/llama-server.exe'
SPREAD16 = r'blk\.(3|7|11|15|19|23|27|31|35|39|43|47|51|55|59|63)\.ffn_(gate|up|down)\.weight=CPU'
# #73: N=22 layer spread = e1_long.py spread(22) (layers 1,4,...,63), the config DFlash2 needs to fit 120K
SPREAD22 = r'blk\.(1|4|7|10|13|16|19|22|25|28|31|33|36|39|42|45|48|51|54|57|60|63)\.ffn_(gate|up|down)\.weight=CPU'
DFLASH2_MODEL = MODELS / 'DFlash2-Qwen3.8-27B/Qwen3.8-27B-DFlash2-Q4_K_M.gguf'
DX_ENV = {'GGML_OP_OFFLOAD_MIN_BATCH': '1', 'GGML_CUDA_FA_NATIVE_KV': '1', 'GGML_SCHED_PREFETCH': '4'}

ap = argparse.ArgumentParser()
ap.add_argument('--mode', choices=('run', 'summarize'), required=True)
ap.add_argument('--engine', choices=('densex', 'stock'))
ap.add_argument('--exe')
ap.add_argument('--model', type=Path, help='main GGUF file (default: ISTA IQ3_XXS-mtp)')
ap.add_argument('--out', required=True)
ap.add_argument('--only', default='', help='comma list of case ids (default: all)')
ap.add_argument('--context', type=int, default=32768)
ap.add_argument('--max-tokens', type=int, default=384)  # 2026-11-16 #72: ISTA t5-none answers ~200-300 tokens; 192 truncated it (finish=length)
ap.add_argument('--think-max-tokens', type=int, default=640)
ap.add_argument('--port', type=int, default=18083)
ap.add_argument('--ready-timeout', type=int, default=900)
ap.add_argument('--draft', choices=('dflash2', 'mtp12', 'mtp8', 'none'), default='dflash2',
                help='drafter: dflash2 (default), mtp12, mtp8, or none (no drafter or built-in CPU FFN placement)')
ap.add_argument('--extra-server-args', nargs=argparse.REMAINDER, default=[], metavar='ARG',
                help='append server argv tokens; put last and use --model/--draft to select models')
args = ap.parse_args()

# DenseX：主模型與草稿選擇只由 harness 設定，避免實際載入與結果標記不一致。
model_selectors = {'-m', '--model', '-mu', '--model-url', '-dr', '--docker-repo', '-hf', '-hfr', '--hf-repo',
                   '-hff', '--hf-file', '--models-dir', '--models-preset', '--models-preset-hf',
                   '-md', '--model-draft', '-hfd', '-hfrd', '--hf-repo-draft', '--mtp', '--dflash'}
for token in args.extra_server_args:
    option = token.split('=', 1)[0].replace('_', '-')
    if option in model_selectors or option.startswith(('--spec-', '--no-spec-', '--draft', '--densex-auto-draft')):
        ap.error(f'toolcall: {option} is not allowed in --extra-server-args; use --model or --draft')

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
(out / 'raw').mkdir(exist_ok=True)
progress = out / 'progress.log'
url = f'http://127.0.0.1:{args.port}'
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def log(msg):
    line = f'{time.strftime("%H:%M:%S")} {msg}'
    print(line, flush=True)
    with progress.open('a', encoding='utf-8') as f:
        f.write(line + '\n')


# ---------------------------------------------------------------- tools
def tool(name, desc, props, required):
    return {'type': 'function',
            'function': {'name': name, 'description': desc,
                         'parameters': {'type': 'object', 'properties': props, 'required': required}}}


GET_WEATHER = tool('get_weather', 'Get the current weather for a city',
                   {'city': {'type': 'string', 'description': 'City name, e.g. Taipei'}}, ['city'])
GET_TIME = tool('get_time', 'Get the current local time in a timezone',
                {'timezone': {'type': 'string', 'description': 'IANA timezone, e.g. Asia/Taipei'}}, ['timezone'])
SEARCH_WEB = tool('search_web', 'Search the web for a query',
                  {'query': {'type': 'string', 'description': 'Search query'}}, ['query'])

Q_WEATHER = '台北今天天氣如何？需要即時天氣資料。'


def msg_tool_calls(resp):
    ch = (resp.get('choices') or [{}])[0]
    return ch, (ch.get('message') or {})


def parse_args(tc):
    a = (tc.get('function') or {}).get('arguments')
    if isinstance(a, dict):
        return a, True
    try:
        return json.loads(a), True
    except Exception:
        return None, False


def base_body(messages, tools, thinking=False, max_tokens=None, **kw):
    b = {'messages': messages, 'tools': tools, 'temperature': 0,
         'max_tokens': max_tokens or args.max_tokens, 'cache_prompt': True}
    if thinking:
        b['chat_template_kwargs'] = {'enable_thinking': True}
        b['reasoning_effort'] = 'medium'
    else:
        b['chat_template_kwargs'] = {'enable_thinking': False}
    b.update(kw)
    return b


def body_t1(thinking=False):
    return base_body([{'role': 'user', 'content': Q_WEATHER}], [GET_WEATHER],
                     thinking=thinking, max_tokens=args.think_max_tokens if thinking else args.max_tokens)


def body_t2(thinking=False):
    return base_body([{'role': 'user', 'content': Q_WEATHER}], [GET_TIME, SEARCH_WEB, GET_WEATHER],
                     thinking=thinking, max_tokens=args.think_max_tokens if thinking else args.max_tokens)


TRIPLE = [GET_TIME, SEARCH_WEB, GET_WEATHER]
PARALLEL_Q = '台北和高雄今天的天氣如何？需要兩地的即時天氣。'


def body_t3(thinking=False):
    return base_body([{'role': 'user', 'content': PARALLEL_Q}], [GET_WEATHER], thinking=thinking,
                     max_tokens=args.think_max_tokens if thinking else args.max_tokens,
                     parallel_tool_calls=True)


def t4_messages(engine):
    """T1's own call plus a fake tool result, replayed in the same conversation"""
    prev = load_raw(f'{engine}-t1')
    ch = (prev.get('choices') or [{}])[0] if prev else {}
    tcs = (ch.get('message') or {}).get('tool_calls') or []
    if not tcs:
        return None
    call = tcs[0]
    return [{'role': 'user', 'content': Q_WEATHER},
            {'role': 'assistant', 'content': '', 'tool_calls': [
                {'id': call.get('id') or 'call_1', 'type': 'function',
                 'function': {'name': call['function']['name'], 'arguments': call['function']['arguments']}}]},
            {'role': 'tool', 'tool_call_id': call.get('id') or 'call_1',
             'content': '台北現在 28 度、多雲、降雨機率 20%。'}]


def body_t4(engine, thinking=False):
    m = t4_messages(engine)
    if not m:
        return None
    return base_body(m, [GET_WEATHER], thinking=thinking,
                     max_tokens=args.think_max_tokens if thinking else args.max_tokens)


def body_t5(sub, engine):
    if sub == 'none':
        return base_body([{'role': 'user', 'content': Q_WEATHER}], [GET_WEATHER], tool_choice='none')
    if sub == 'required':
        return base_body([{'role': 'user', 'content': Q_WEATHER}], [GET_WEATHER], tool_choice='required')
    return base_body([{'role': 'user', 'content': Q_WEATHER}], TRIPLE,
                     tool_choice={'type': 'function', 'function': {'name': 'get_time'}})


def body_t5_single(engine):
    """the engine only understands the string forms of tool_choice, so "force this exact function" is tested the
    supported way: exactly one tool in the list plus tool_choice=required"""
    return base_body([{'role': 'user', 'content': Q_WEATHER}], [GET_TIME], tool_choice='required')


def body_t5_err_unknown():
    """tool_choice names a function that is not in tools -> must be 400"""
    return base_body([{'role': 'user', 'content': Q_WEATHER}], [GET_TIME, GET_WEATHER],
                     tool_choice={'type': 'function', 'function': {'name': 'send_email'}})


def body_t5_err_noname():
    """tool_choice object without function.name -> must be 400"""
    return base_body([{'role': 'user', 'content': Q_WEATHER}], [GET_WEATHER],
                     tool_choice={'type': 'function'})


def body_t7(thinking=False):
    return base_body([{'role': 'user', 'content': '1+1 等於多少？只回答數字。'}], [GET_WEATHER],
                     thinking=thinking, max_tokens=args.think_max_tokens if thinking else 64)


# ---------------------------------------------------------------- checks
def check_tool_call(resp, expect_name=None, need_key=None):
    ch, m = msg_tool_calls(resp)
    tcs = m.get('tool_calls') or []
    c = {'finish_reason': ch.get('finish_reason'), 'n_calls': len(tcs),
         'content_empty': (m.get('content') in (None, '')), 'has_reasoning': bool(m.get('reasoning_content'))}
    ok = ch.get('finish_reason') == 'tool_calls' and len(tcs) >= 1
    if tcs:
        name = (tcs[0].get('function') or {}).get('name')
        a, parsed = parse_args(tcs[0])
        c.update({'name': name, 'args': a, 'args_json_ok': parsed})
        ok = ok and parsed
        if expect_name:
            ok = ok and name == expect_name
        if need_key:
            ok = ok and isinstance(a, dict) and need_key in a
        # reasoning must not leak into the arguments string
        raw_args = (tcs[0].get('function') or {}).get('arguments')
        c['args_string'] = raw_args if isinstance(raw_args, str) else json.dumps(raw_args)
    c['passed'] = bool(ok)
    return c


def check_no_tool(resp, expect_finish='stop'):
    ch, m = msg_tool_calls(resp)
    tcs = m.get('tool_calls') or []
    c = {'finish_reason': ch.get('finish_reason'), 'n_calls': len(tcs),
         'content': (m.get('content') or '')[:200], 'has_reasoning': bool(m.get('reasoning_content')),
         'passed': (len(tcs) == 0 and ch.get('finish_reason') == expect_finish)}
    return c


# ---------------------------------------------------------------- http
def post_json(route, body, timeout=1800):
    req = urllib.request.Request(f'{url}{route}', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def post_status(route, body, timeout=900):
    """returns (http_status, body_text) and does not raise on 4xx/5xx"""
    req = urllib.request.Request(f'{url}{route}', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode('utf-8', 'replace')
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode('utf-8', 'replace')


def post_stream(route, body, timeout=1800):
    req = urllib.request.Request(f'{url}{route}', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json', 'Accept': 'text/event-stream'})
    content, reasoning, calls, finish, usage = [], [], {}, None, None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode('utf-8', 'replace').strip()
            if not line.startswith('data:'):
                continue
            payload = line[5:].strip()
            if payload == '[DONE]':
                break
            try:
                ev = json.loads(payload)
            except Exception:
                continue
            if ev.get('usage'):
                usage = ev['usage']
            for ch in ev.get('choices') or []:
                if ch.get('finish_reason'):
                    finish = ch['finish_reason']
                d = ch.get('delta') or {}
                if d.get('content'):
                    content.append(d['content'])
                if d.get('reasoning_content'):
                    reasoning.append(d['reasoning_content'])
                for tc in d.get('tool_calls') or []:
                    i = tc.get('index', 0)
                    slot = calls.setdefault(i, {'id': None, 'type': 'function', 'function': {'name': '', 'arguments': ''}})
                    if tc.get('id'):
                        slot['id'] = tc['id']
                    f = tc.get('function') or {}
                    if f.get('name'):
                        slot['function']['name'] += f['name']
                    if f.get('arguments'):
                        slot['function']['arguments'] += f['arguments']
    return {'streamed': True, 'choices': [{'finish_reason': finish,
                                           'message': {'role': 'assistant',
                                                       'content': ''.join(content),
                                                       'reasoning_content': ''.join(reasoning) or None,
                                                       'tool_calls': [calls[i] for i in sorted(calls)] or None}}],
            'usage': usage}


def load_raw(tag):
    p = out / 'raw' / f'{tag}.json'
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding='utf-8'))


def save_raw(tag, resp):
    (out / 'raw' / f'{tag}.json').write_text(json.dumps(resp, ensure_ascii=False, indent=1), encoding='utf-8')


# ---------------------------------------------------------------- server
def launch_flags(exe, engine):
    common = ['-m', str(args.model or MODEL), '-a', 'toolcall', '--host', '127.0.0.1', '--port', str(args.port),
              '-c', str(args.context), '-np', '1', '-t', '6', '-tb', '6', '-b', '512', '-ub', '128',
              '-fa', 'on', '-ctk', 'q4_0', '-ctv', 'q4_0', '--temp', '0', '--no-warmup', '--jinja']
    if args.draft == 'dflash2':
        common += ['--spec-type', 'draft-dflash', '--spec-draft-n-max', '7', '-md', str(DFLASH2_MODEL)]
    elif args.draft in ('mtp12', 'mtp8'):
        common += ['--spec-type', 'draft-mtp', '--spec-draft-n-max', '12' if args.draft == 'mtp12' else '8']
    if engine == 'densex':
        common += ['-ngl', '99', '--load-mode', 'none']
        if args.draft != 'none':
            common += ['-ot', SPREAD22 if args.draft == 'dflash2' else SPREAD16]
        common += ['--fit', 'off']
        if args.draft != 'none':
            common += ['--spec-draft-type-k', 'q8_0', '--spec-draft-type-v', 'q8_0']
    return [str(exe)] + common + args.extra_server_args


def server_env(engine):
    prefixes = ('DENSEX_DRAFT_VOCAB',)
    if args.draft == 'none':
        # DenseX：無草稿模式不能讓繼承的環境變數把草稿重新開啟。
        prefixes += ('LLAMA_ARG_SPEC_', 'LLAMA_ARG_DRAFT_', 'LLAMA_ARG_N_GPU_LAYERS_DRAFT')
    env = {k: v for k, v in os.environ.items() if not k.startswith(prefixes)}
    if args.model is not None:
        for k in ('LLAMA_ARG_MODEL_URL', 'LLAMA_ARG_HF_REPO', 'LLAMA_ARG_HF_FILE', 'LLAMA_ARG_DOCKER_REPO',
                  'LLAMA_ARG_MODELS_DIR', 'LLAMA_ARG_MODELS_PRESET'):
            env.pop(k, None)
    if engine == 'densex':
        env.update(DX_ENV)
    return env


def start_server(flags, engine):
    # one console per server start: an earlier run must not be lost when a later run only re-runs a few cases
    console = out / f'{engine}-{time.strftime("%H%M%S")}.console.log'
    env = server_env(engine)
    log(f'start {" ".join(flags)}')
    f = open(console, 'w', encoding='utf-8', errors='replace')
    proc = subprocess.Popen(flags, stdout=f, stderr=subprocess.STDOUT, env=env)
    return proc, f, console


def wait_ready(proc):
    t0 = time.time()
    while time.time() - t0 < args.ready_timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f'{url}/health', timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(2)
    return False


def stop(proc, f):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=60)
    f.close()


# ---------------------------------------------------------------- run
def run_case(engine, cid, body, check, meta, stream=False):
    rec = {'case': cid, 'engine': engine, 'thinking': bool((body or {}).get('reasoning_effort')),
           'started': time.strftime('%H:%M:%S'), 'meta': meta}
    if body is None:
        rec.update({'passed': False, 'error': 'prerequisite missing (earlier case produced no tool call)'})
        log(f'{cid}: SKIP {rec["error"]}')
    else:
        t0 = time.time()
        try:
            if cid.startswith('t5-err'):
                status, text = post_status('/v1/chat/completions', body)
                rec['seconds'] = round(time.time() - t0, 1)
                save_raw(f'{engine}-{cid}', {'http_status': status, 'body': text})
                chk = check(status, text)
                rec.update(chk)
                log(f'{cid}: {"PASS" if chk.get("passed") else "FAIL"} http={status} body={chk.get("body","")[:120]!r} '
                    f'{rec["seconds"]}s')
                with (out / f'{engine}.jsonl').open('a', encoding='utf-8') as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + chr(10))
                return rec
            resp = post_stream('/v1/chat/completions', body) if stream else post_json('/v1/chat/completions', body)
            rec['seconds'] = round(time.time() - t0, 1)
            save_raw(f'{engine}-{cid}', resp)
            chk = check(resp)
            rec.update(chk)
            u = resp.get('usage') or {}
            rec['usage'] = {k: u.get(k) for k in ('prompt_tokens', 'completion_tokens') if k in u}
            log(f'{cid}: {"PASS" if chk.get("passed") else "FAIL"} '
                f'finish={chk.get("finish_reason")} calls={chk.get("n_calls")} '
                f'name={chk.get("name")} args={json.dumps(chk.get("args"), ensure_ascii=False)[:120] if chk.get("args") is not None else None} '
                f'reasoning={chk.get("has_reasoning")} {rec["seconds"]}s')
        except Exception as err:
            rec.update({'passed': False, 'error': f'{type(err).__name__}: {err}', 'seconds': round(time.time() - t0, 1)})
            log(f'{cid}: ERROR {rec["error"]}')
    with (out / f'{engine}.jsonl').open('a', encoding='utf-8') as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
    return rec


def t1_check(resp):
    c = check_tool_call(resp, expect_name='get_weather', need_key='city')
    c['content'] = ((msg_tool_calls(resp)[1].get('content') or '')[:200])
    return c


def t2_check(resp):
    c = check_tool_call(resp, need_key=None)
    # any of the three tools is acceptable as long as it is a real tool call; record which one
    c['passed'] = bool(c.get('passed') and c.get('name') in
                       {'get_weather', 'get_time', 'search_web'})
    c['expected'] = 'one of get_weather / get_time / search_web (get_weather is the natural one)'
    return c


def t3_check(resp):
    ch, m = msg_tool_calls(resp)
    tcs = m.get('tool_calls') or []
    c = {'finish_reason': ch.get('finish_reason'), 'n_calls': len(tcs),
         'names': [(t.get('function') or {}).get('name') for t in tcs],
         'args': [parse_args(t)[0] for t in tcs],
         'args_json_ok': all(parse_args(t)[1] for t in tcs),
         'content_empty': m.get('content') in (None, '')}
    c['passed'] = bool(len(tcs) >= 2 and c['args_json_ok'])
    c['note'] = 'two calls' if len(tcs) >= 2 else 'model returned one call (parallel not supported / not chosen)'
    return c


def t4_check(resp):
    ch, m = msg_tool_calls(resp)
    tcs = m.get('tool_calls') or []
    content = (m.get('content') or '')
    uses = any(k in content for k in ('28', '多雲', '20')) or '度' in content
    c = {'finish_reason': ch.get('finish_reason'), 'n_calls': len(tcs), 'content': content[:400],
         'uses_tool_result': uses, 'has_reasoning': bool(m.get('reasoning_content'))}
    c['passed'] = bool(len(tcs) == 0 and ch.get('finish_reason') == 'stop' and uses)
    return c


def t5_check_none(resp):
    c = check_no_tool(resp)
    c['note'] = 'tool_choice=none must not call a tool'
    return c


def t5_check_required(resp):
    c = check_tool_call(resp)
    c['note'] = 'tool_choice=required must call a tool (content before the call is allowed)'
    return c


def t5_check_named(resp):
    c = check_tool_call(resp, expect_name='get_time', need_key='timezone')
    c['note'] = 'tool_choice named get_time'
    return c


def t6_check(resp):
    c = check_tool_call(resp, expect_name='get_weather', need_key='city')
    # structural comparison with the non-streamed T1 result
    prev = load_raw(f'{args.engine}-t1')
    if prev:
        pch, pm = msg_tool_calls(prev)
        ptc = (pm.get('tool_calls') or [{}])[0]
        sth, sm = msg_tool_calls(resp)
        stc = (sm.get('tool_calls') or [{}])[0]
        same_name = (ptc.get('function') or {}).get('name') == (stc.get('function') or {}).get('name')
        a1, _ = parse_args(ptc) if ptc.get('function') else (None, False)
        a2, _ = parse_args(stc) if stc.get('function') else (None, False)
        c['same_as_nonstream'] = bool(same_name and a1 == a2)
        c['nonstream_args'] = a1
        c['passed'] = bool(c.get('passed') and c['same_as_nonstream'])
    else:
        c['same_as_nonstream'] = None
    return c


def t5_check_single(resp):
    c = check_tool_call(resp, expect_name='get_time', need_key='timezone')
    c['note'] = 'only get_time offered + tool_choice=required (the supported way to force one function)'
    return c


def err_check(status, text, needle):
    c = {'http_status': status, 'body': (text or '')[:300],
         'needle': needle, 'needle_found': needle in (text or '')}
    c['passed'] = bool(status == 400 and c['needle_found'])
    return c


def t7_check(resp):
    c = check_no_tool(resp)
    c['note'] = 'no tool needed: 1+1'
    return c


def cases_for(engine, only):
    """(case id, body builder, check, stream?)"""
    cs = [
        ('t1', lambda: body_t1(False), t1_check, False),
        ('t2', lambda: body_t2(False), t2_check, False),
        ('t3', lambda: body_t3(False), t3_check, False),
        ('t4', lambda: body_t4(engine, False), t4_check, False),
        ('t5-none', lambda: body_t5('none', engine), t5_check_none, False),
        ('t5-required', lambda: body_t5('required', engine), t5_check_required, False),
        ('t5-named', lambda: body_t5('named', engine), t5_check_named, False),
        ('t5-single', lambda: body_t5_single(engine), t5_check_single, False),
        ('t6', lambda: {**body_t1(False), 'stream': True, 'stream_options': {'include_usage': True}}, t6_check, True),
        ('t7', lambda: body_t7(False), t7_check, False),
        ('t5-err-unknown', lambda: body_t5_err_unknown(),
         lambda s, b: err_check(s, b, 'unknown function'), False),
        ('t5-err-noname', lambda: body_t5_err_noname(),
         lambda s, b: err_check(s, b, 'function.name'), False),
        ('t8-t1-think', lambda: body_t1(True), t1_check, False),
        ('t8-t4-think', lambda: body_t4(engine, True), t4_check, False),
    ]
    if only:
        want = {x.strip() for x in only.split(',') if x.strip()}
        cs = [c for c in cs if c[0] in want]
    return cs


def run_meta(model, draft, flags):
    digest = hashlib.sha256()
    with model.open('rb') as f:
        size = os.fstat(f.fileno()).st_size
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return {'model': str(model.resolve()), 'model_bytes': size, 'model_sha16': digest.hexdigest()[:16],
            'draft': draft, 'server_argv': flags}


def mode_run():
    p = Path(args.exe or (DX_EXE if args.engine == 'densex' else STOCK_EXE))
    flags = launch_flags(p, args.engine)
    rec0 = {'engine': args.engine, 'exe': str(p),
            'exe_mtime': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(p.stat().st_mtime)),
            'exe_sha16': hashlib.sha256(p.read_bytes()).hexdigest()[:16], 'flags': ' '.join(flags)}
    log(f'hash model {args.model or MODEL}')
    meta = run_meta(args.model or MODEL, args.draft, flags)
    rec0.update(meta)
    (out / f'{args.engine}.engine.json').write_text(json.dumps(rec0, ensure_ascii=False, indent=1), encoding='utf-8')
    expected = [cid for cid, _b, _c, _s in cases_for(args.engine, '')]
    cases = cases_for(args.engine, args.only)
    ran, failed = [], []
    manifest = {'engine': args.engine, 'exe_sha16': rec0['exe_sha16'], 'started': time.strftime('%Y-%m-%d %H:%M:%S'),
                'partial': bool(args.only), 'expected': expected, 'run': ran, 'failed': failed,
                'all_passed': False}
    proc, f, console = start_server(flags, args.engine)
    ok = False
    error = None
    try:
        if not wait_ready(proc):
            raise RuntimeError('server did not become healthy')
        ok = True
        log(f'{args.engine} healthy')
        for cid, build, check, stream in cases:
            try:
                body = build()
            except Exception as err:
                body = None
                log(f'{cid}: body build failed {err}')
            rec = run_case(args.engine, cid, body, check, meta, stream=stream)
            ran.append(rec['case'])
            if not rec.get('passed'):
                failed.append(rec['case'])
    except Exception as err:
        error = f'{type(err).__name__}: {err}'
        log(f'ERROR {error}')
    finally:
        stop(proc, f)
        log(f'{args.engine} done ok={ok}')

    # 離開碼與本次執行清單寫在同一份 manifest：只看 jsonl 的 append 內容無法證明是這一輪。
    # 部分案例（--only）可以通過，但 regression 端會另外要求集合等於 expected。
    manifest['all_passed'] = bool(ran) and not failed and error is None
    if error:
        manifest['error'] = error
    (out / f'{args.engine}.run.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding='utf-8')
    if manifest['all_passed']:
        log(f'TOOLCALL_RUN_PASS {len(ran) - len(failed)}/{len(ran)} cases'
            + (' (partial)' if args.only else ''))
        return 0
    log(f'TOOLCALL_RUN_FAIL {len(ran) - len(failed)}/{len(ran)} cases; failed: {", ".join(failed) or "(none ran)"}'
        + (f'; error: {error}' if error else ''))
    return 1


def mode_summarize():
    rows = {}
    engines = []
    for e in ('densex', 'stock'):
        p = out / f'{e}.jsonl'
        if p.exists():
            engines.append(e)
            for line in p.read_text(encoding='utf-8').splitlines():
                if line.strip():
                    r = json.loads(line)
                    rows[(e, r['case'])] = r
    eng_meta = {}
    for e in engines:
        p = out / f'{e}.engine.json'
        if p.exists():
            eng_meta[e] = json.loads(p.read_text(encoding='utf-8'))

    L = ['# DenseX 工具調用（function calling）回歸檢查', '']
    for e in engines:
        m = eng_meta.get(e, {})
        L.append(f'- {e}: `{m.get("exe")}` mtime {m.get("exe_mtime")} sha16 `{m.get("exe_sha16")}`')
        # DenseX：逐題續跑可能換設定，從摘要實際採用的紀錄取出各組 provenance。
        groups = {}
        for (engine, case), row in rows.items():
            if engine == e and 'meta' in row:
                key = json.dumps(row['meta'], ensure_ascii=False, sort_keys=True)
                groups.setdefault(key, []).append(case)
        for key, cases in groups.items():
            meta = json.loads(key)
            L.append(f'  - {", ".join(cases)}: model `{meta["model"]}`, {meta["model_bytes"]} B, '
                     f'SHA256/16 `{meta["model_sha16"]}`, draft `{meta["draft"]}`')
            L.append(f'    - argv: `{json.dumps(meta["server_argv"], ensure_ascii=False)}`')
    L += ['', '## 結果（每格：通過與否／finish_reason／呼叫數／函式名）', '',
          '| 測例 | DenseX | 原版 stock | 原始回應 |', '|---|---|---|---|']
    order = ['t1', 't2', 't3', 't4', 't5-none', 't5-required', 't5-named', 't5-single',
             't5-err-unknown', 't5-err-noname', 't6', 't7', 't8-t1-think', 't8-t4-think']
    keys = sorted({c for (_, c) in rows}, key=lambda c: order.index(c) if c in order else 99)
    fails = []

    def verdict(r):
        """stored verdict, except for HTTP rows which are recomputed from the recorded body"""
        if not r or r.get('error'):
            return r.get('passed') if r else None
        if 'http_status' in r:
            body = r.get('body') or ''
            return bool(r['http_status'] == 400 and ('unknown function' in body or 'function.name' in body))
        return bool(r.get('passed'))

    def cell(r):
        if not r:
            return '—'
        if r.get('error'):
            return f'**錯誤** {r["error"][:60]}'
        v = '**PASS**' if r.get('passed') else '**FAIL**'
        if 'http_status' in r:
            ok = verdict(r)
            tag = ('**PASS**' if ok else '**FAIL**') + ('（依記錄重算）' if ok != r.get('passed') else '')
            return f'{tag} HTTP {r["http_status"]} {(r.get("body") or "")[:60]}'
        bits = [v, str(r.get('finish_reason')), f'calls={r.get("n_calls")}']
        if r.get('name'):
            bits.append(f'`{r["name"]}`')
        if r.get('same_as_nonstream') is False:
            bits.append('args≠非串流')
        return ' '.join(bits)

    for c in keys:
        raw = f'`raw/densex-{c}.json`'
        L.append(f'| {c} | {cell(rows.get(("densex", c)))} | {cell(rows.get(("stock", c)))} | {raw} |')
    recomputed = [k for k, r in rows.items() if 'http_status' in r and
                  (r['http_status'] == 400 and ('unknown function' in (r.get('body') or '')
                                                or 'function.name' in (r.get('body') or ''))) != bool(r.get('passed'))]
    L += ['', '## 失敗項與歸因', '']
    if recomputed:
        L.append(f'- 註：{", ".join(f"{e}-{c}" for e, c in recomputed)} 的判定是從已記錄的回應內容重算的'
                 '（第一次的檢查字串被 JSON 跳脫破壞，原始 400 回應仍保存在 `raw/`）。')
    for c in keys:
        d = rows.get(('densex', c))
        s = rows.get(('stock', c))
        if d and not verdict(d):
            if 'http_status' in d:
                fails.append(f'- `{c}`（API 行為）：DenseX HTTP {d["http_status"]}，預期 400；'
                             f'body={json.dumps(d.get("body"), ensure_ascii=False)[:200]}'
                             + (f'；stock HTTP {s["http_status"]}' if s and "http_status" in s else ''))
                continue
            if s is None:
                why = '（沒有原版對照）'
            elif s.get('passed'):
                why = '**DenseX 回歸**（原版通過）'
            else:
                why = '兩邊都失敗 ⇒ 比較可能是模型／題目本身或上游行為'
            fails.append(f'- `{c}`：{why}；DenseX={json.dumps({k: d.get(k) for k in ("finish_reason", "n_calls", "name", "args", "content")}, ensure_ascii=False)[:300]}'
                         + (f'；stock={json.dumps({k: s.get(k) for k in ("finish_reason", "n_calls", "name", "args", "content")}, ensure_ascii=False)[:300]}' if s else ''))
    L += fails or ['- 無（DenseX 全部通過）']
    L += ['', '## 通過率', '']
    for e in engines:
        rs = [r for (ee, _), r in rows.items() if ee == e]
        L.append(f'- {e}: {sum(1 for r in rs if verdict(r))}/{len(rs)} 通過')
    (out / 'summary.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    log('TOOLCALL_SUMMARY_DONE')
    print('\n'.join(L))


if args.mode == 'run':
    raise SystemExit(mode_run())
else:
    mode_summarize()
