# Extra compute platforms (prepared, activation steps)

## CircleCI (free, GitHub OAuth, no card)
- Free: 30,000 credits/mo (~3,000 min medium 2vCPU/4GB, 30 concurrency); OSS up to 400,000 credits.
- Activate: circleci.com -> Sign up with GitHub (clealove4396) -> set up project compute-lab -> uses .circleci/config.yml in repo root.
- Note: only run repo's own optimization/backtest jobs.

## Kaggle (free, Google account, phone verify for GPU/internet)
- CPU session 4 cores / 30GB RAM / 12h; GPU T4x2 30h/week; Save & Run All background.
- Activate: kaggle.com sign in with Google, verify phone, create notebook, clone compute-lab, compile solver, run chains, output to /kaggle/working.

## Colab (free, Google account)
- ~2 vCPU / 12.7GB, T4 when available, max 12h, idle ~90min, no background.
- Activate: colab.research.google.com, clone repo, run. Keep tab open.

## Modal ($30/mo credit BUT payment method required)
- Starter $0 + $30 credit/mo, CPU $0.047/physical-core-hour (~475 core-hours/mo free), 100-250 containers.
- Blocker: must add card. Only if user agrees. Set workspace budget cap first.

## Hugging Face Spaces (not usable free for compute)
- CPU Basic 2vCPU/16GB listed free but creating Gradio/Docker Space needs PRO $9/mo. Free only static + 2 ZeroGPU (5 GPU-min/day). Skip.

## Replicate (no free tier)
- Only select model trials, then billing. CPU $0.36/h. Skip.

## Lightning AI (phone verify, signup may be restoring)
- 1 free 4-CPU Studio, restart every 4h; 5 credits signup (+25 with card). Needs phone.

## GitLab CI (card required for shared runners)
- 400 compute min/mo free but card verification for shared runners. Skip unless card ok.

## Cheap paid (1-2 USDT budget)
- Hetzner CX23: 2vCPU/4GB, ~EUR0.0096/h hourly cap EUR5.99/mo. 2 USDT ~= 180h. Needs card/PayPal, possible ID verify. Delete (not power off) to stop billing.
- Hetzner CX33: 4vCPU/8GB, ~EUR0.0144/h. 2 USDT ~= 120h, better parallelism.
- Vultr IPv6-only: 1vCPU/0.5GB $0.004/h, 2 USDT = 500h but RAM tiny, 1 core. Weak.
- Vultr 1GB: 1vCPU/1GB $0.007/h, 2 USDT ~= 285h.
- Contabo VPS4: 4vCPU/8GB $6.60/mo + $2.40 setup, monthly only, over budget upfront.
- Modal CPU paid beyond credit: $0.047/core-h, expensive vs Hetzner.
- HF CPU Upgrade: 8vCPU/32GB $0.03/h but needs PRO $9/mo first.
