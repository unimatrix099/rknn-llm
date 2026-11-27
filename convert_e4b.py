from rkllm.api import RKLLM

modelpath = './gemma-4-E4B-it'
llm = RKLLM()

ret = llm.load_huggingface(model=modelpath, model_lora=None, device='cpu',
                           dtype='float32', custom_config=None, load_weight=True)
if ret != 0:
    raise SystemExit('load failed')

ret = llm.build(do_quantization=True, optimization_level=1,
                quantized_dtype='W8A8', quantized_algorithm='normal',
                target_platform='RK3588', num_npu_core=3,
                extra_qparams=None, dataset=None, hybrid_rate=0,
                max_context=4096)
if ret != 0:
    raise SystemExit('build failed')

ret = llm.export_rkllm('./gemma-4-E4B-it_W8A8_RK3588.rkllm')
if ret != 0:
    raise SystemExit('export failed')
print('DONE')
