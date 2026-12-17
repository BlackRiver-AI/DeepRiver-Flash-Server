#!/usr/bin/env python3
import argparse, hashlib, json, os, statistics, sys, time, urllib.request
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT,'bench'))
import bench

CODE_PROMPT = ("Write a Python function `merge_intervals(intervals)` that merges "
               "overlapping intervals and returns the sorted result. Include type hints "
               "and a short docstring. Output only the code.")
PROSE_PROMPT = ("In two short paragraphs, explain why a KV cache makes autoregressive "
                "decoding cheaper on a unified-memory machine.")
REASON_PROMPT = ("A box holds 12 red and 8 blue balls. Five red balls are removed, then "
                 "three blue balls are added. What fraction of the balls are red now? "
                 "Show the arithmetic.")
OCEAN_PROMPT = "List 40 short numbered facts about the ocean, one per line."

def rec_stream(base, model, prompt, max_tokens, **extra):
    payload={"model":model,"messages":[{"role":"user","content":prompt}],
             "temperature":0,"max_tokens":max_tokens,"thinking":{"type":"disabled"}}
    payload.update(extra)
    url=base+"/v1/chat/completions"
    r=bench.stream(url,payload)
    u=r["usage"]; gen=u.get("completion_tokens",0)
    dec_s=(r["total_s"]-(r["first_token_s"] or 0.0))
    drafted=u.get("draft_tokens",0); accepted=u.get("draft_tokens_accepted",0)
    return {
      "prompt_tokens":u.get("prompt_tokens",0),"cached_tokens":u.get("cached_tokens",0),
      "generated_tokens":gen,"ttft_s":r["first_token_s"],"total_s":r["total_s"],
      "decode_tok_s":(gen/dec_s if dec_s>0 else None),
      "reported_tok_s":u.get("completion_tokens_per_second"),
      "prefill_ms":u.get("prefill_ms"),"decode_ms":u.get("decode_ms"),
      "draft_tokens":drafted,"draft_tokens_accepted":accepted,
      "draft_acceptance_pct":(100.0*accepted/drafted if drafted else None),
      "effective_tokens_per_round":(gen/((drafted/6.0) or 1) if drafted else None),
      "text_sha256":hashlib.sha256(r["text"].encode()).hexdigest(),
      "text_excerpt":r["text"][:160],"usage":u,
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--base',default='http://127.0.0.1:8091')
    ap.add_argument('--model',required=True)
    ap.add_argument('--name',required=True)
    ap.add_argument('--out',required=True)
    args=ap.parse_args()
    base=args.base.rstrip('/')
    for path in ('/health','/ready'):
        for _ in range(900):
            try:
                with urllib.request.urlopen(base+path,timeout=5) as r:
                    if r.status==200: break
            except Exception: time.sleep(1)
    out={"schema":"deepriver-profile-bench-v1","name":args.name,"model":args.model,"workloads":{}}
    # warm-up
    rec_stream(base,args.model,"Say OK.",8)
    # decode prompts
    dec_summary={}
    for nm,prompt in [("code-greedy",CODE_PROMPT),("prose-greedy",PROSE_PROMPT),("reasoning-greedy",REASON_PROMPT)]:
        rec_stream(base,args.model,prompt,128)
        runs=[rec_stream(base,args.model,prompt,128) for _ in range(3)]
        tps=[r["decode_tok_s"] for r in runs if r["decode_tok_s"]]
        dec_summary[nm]={"median_decode_tok_s":statistics.median(tps),
                         "min_tok_s":min(tps),"max_tok_s":max(tps),
                         "draft_acceptance_pct":runs[-1]["draft_acceptance_pct"],
                         "effective_tokens_per_round":runs[-1]["effective_tokens_per_round"],
                         "runs":runs}
        print(args.name,nm,'median_tps',round(dec_summary[nm]["median_decode_tok_s"],2),
              'acc',dec_summary[nm]["draft_acceptance_pct"],flush=True)
    out["workloads"]["decode"]=dec_summary
    # ocean matching legacy turbo eval
    rec_stream(base,args.model,OCEAN_PROMPT,128)
    ocean_runs=[rec_stream(base,args.model,OCEAN_PROMPT,128) for _ in range(2)]
    out["workloads"]["ocean128"]={"runs":ocean_runs,
        "median_decode_tok_s":statistics.median([r["decode_tok_s"] for r in ocean_runs]),
        "draft_acceptance_pct":ocean_runs[-1]["draft_acceptance_pct"]}
    print(args.name,'ocean128 median_tps',round(out["workloads"]["ocean128"]["median_decode_tok_s"],2),
          'acc',ocean_runs[-1]["draft_acceptance_pct"],flush=True)
    # 4-turn growing agent chat
    messages=[{"role":"system","content":"You are a terse senior engineer. Answer in at most three sentences."},
              {"role":"user","content":"What does a KV cache save in autoregressive decoding?"}]
    per_turn=[]; start=time.perf_counter()
    for i in range(4):
        payload={"model":args.model,"messages":messages,"temperature":0,"max_tokens":96,
                 "thinking":{"type":"disabled"}}
        r=bench.stream(base+"/v1/chat/completions",payload)
        u=r["usage"]; gen=u.get("completion_tokens",0)
        dec_s=r["total_s"]-(r["first_token_s"] or 0.0)
        messages.append({"role":"assistant","content":r["text"]})
        messages.append({"role":"user","content":f"Now relate that point to expert streaming on an SSD (turn {i+1})."})
        per_turn.append({"turn":i,"prompt_tokens":u.get("prompt_tokens",0),
            "cached_tokens":u.get("cached_tokens",0),"generated_tokens":gen,
            "ttft_s":r["first_token_s"],"turn_s":r["total_s"],
            "decode_tok_s":(gen/dec_s if dec_s>0 else None),
            "draft_acceptance_pct":(100.0*u.get("draft_tokens_accepted",0)/u.get("draft_tokens",1) if u.get("draft_tokens") else None)})
    total=time.perf_counter()-start; generated=sum(t["generated_tokens"] for t in per_turn)
    out["workloads"]["agent"]={"turns":4,"total_s":total,"generated_tokens":generated,
        "agent_tok_s":(generated/total if total else None),"per_turn":per_turn}
    print(args.name,'agent tok/s',round(out["workloads"]["agent"]["agent_tok_s"],2),flush=True)
    # cold-ish 4096-token prefill (unique prefix)
    text=f"[bench {os.getpid()} {time.time_ns()}]\n"+bench.make_text(4096)+"\nReply with OK."
    r=bench.stream(base+"/v1/chat/completions",{"model":args.model,
        "messages":[{"role":"user","content":text}],"temperature":0,"max_tokens":1,
        "cache_prompt":False,"thinking":{"type":"disabled"}})
    u=r["usage"]; prompt=u.get("prompt_tokens",0); ttft=r["first_token_s"] or r["total_s"]
    out["workloads"]["prefill4096"]={"prompt_tokens":prompt,
        "cached_tokens":u.get("cached_tokens",0),"ttft_s":ttft,
        "prefill_tok_s":(prompt/ttft if ttft>0 else None),
        "prefill_ms":u.get("prefill_ms")}
    print(args.name,'prefill4096 tok/s',round(out["workloads"]["prefill4096"]["prefill_tok_s"],1),flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)),exist_ok=True)
    json.dump(out,open(args.out,'w'),indent=2)
    print('wrote',args.out,flush=True)
if __name__=='__main__': main()
