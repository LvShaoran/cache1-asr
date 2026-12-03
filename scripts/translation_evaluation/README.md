# FLORES-200 中英翻译小样本

最后修改：2026-11-06（北京时间）。

用户授权：FLORES-200 dev 固定 20 对，中英双向共 40 请求，模型 `gpt-5.6-sol`，总预算人民币 5 元。不扩大至完整 dev/devtest，不运行额外 LLM 评判。

- `prepare_flores.py`：使用 Meta 官方包中的 `eng_Latn.dev`、`zho_Hans.dev`，核对双方均为 997 行，按固定 seed 和行号 SHA256 取前 20 对，再按原顺序保存。原参考不修改，不按长度/质量挑样本。官方归档包已缓存，不重复下载。
- `budget_serving.py`：每条请求前核对公开报价，预留 UTF-8 输入字节＋256 overhead 和最多 512 completion tokens 的上限费用；使用输入 $10/M（覆盖缓存写入）、输出 $30/M、公开分组倍率最高 6 倍及人民币兑美元 8 的保守换算。预留后才 POST，关闭自动重试和重定向。成功请求按响应 request ID 匹配 `/api/log/token` 真实扣费，包含计费的推理 token；无法匹配、超时或供应端突破声明上限时停止，保留预留费用。截图基础价是普通输入 $8/M、输出 $30/M；目前实际请求为 default 1 倍。人民币实际充值成本未必等于展示换算，结果同时保留代理 USD 扣费及按 7.3/8 的换算。
- `run_flores_pilot.py`：复用正式 `TranslationGenerator` / `TranslationBenchmarkPipeline` / `TranslationQualityEvaluator`，单条批次、账单与模型响应缓存、互斥锁。原文和参考不发送给账单接口；模型只接收源文。参数 temperature=0、reasoning_effort=low、max_completion_tokens=512，截断输出视为失败，不悄悄当作完整译文。
- `test_budget_serving.py`：离线测试价格变化、预算不足、超时不重试、费用核对、结果缓存和上限异常。

产物固定放在 `/data/lsr/dataflow/evidence/translation/flores200_dev_pilot/`：`input.jsonl`、`sample_manifest.json`、`billing/ledger.json`、`evaluation_metered/summary.json`、`evaluation_metered/translations.jsonl`、`cost_summary.json`、`review.html`、`status.json`。账单不包含密钥、账户余额或其他任务的账单内容。密钥从既有 `.env.core_speech_rag` 以 literal parser 读取，不执行其中的 shell，不打印密钥。

运行（会调用已授权模型，重跑只复用成功缓存；失败/不确定请求不会自动重发）：

```bash
TMPDIR=/data/lsr/tmp PYTHONDONTWRITEBYTECODE=1 \
/data/lsr/envs/dataflow/bin/python /data/lsr/dataflow/scripts/translation_evaluation/run_flores_pilot.py
```

`--prepare-only` 只做价格核对，不发起翻译。每个 run 绑定了模型别名、输入、提示词、代码和参数。代理模型别名不等同于可验证的后端权重版本，返回的模型名保留在逐请求缓存。

计分采用现有 SacreBLEU 2.5.1 corpus BLEU（英目标 13a／中目标 zh）和 chrF（char_order=6、beta=2）。不是 FLORES 排行榜的 spBLEU，也不是正确率；小样本只能检查流程和初步质量。未执行人工验收或对模型知识污染作保证。原始参考和模型译文完整保留供复核。

账单 GET 接口在初次试跑中触发 429。现支持先按实际返回的完整 token 用量、最高 6 倍公开分组价格保守记账，再由 `finalize_flores.py` 一次读取账单统一核销；未核销值明确标为上界，不称实际费用。初次部分输出保留在 `evaluation/`，完整最终结果在 `evaluation_metered/`；同一请求缓存复用，付费调用共 40 次、无重试。`reconcile_flores_billing.py` 用于早期单条核对，当前批量核销使用 `finalize_flores.py`。
