(function () {
"use strict";
var D = window.DVR_DATA, B = D.bound, CK = D.checkpoints, SER = D.series, DRIFT = D.drift;
var byId = {}; CK.forEach(function (c) { byId[c.checkpoint] = c; });
var OK = CK.filter(function (c) { return c.regime !== "runaway"; });
var RUNAWAY = CK.filter(function (c) { return c.regime === "runaway"; });
var lang = (navigator.language || "en").toLowerCase().indexOf("zh") === 0 ? "zh" : "en";
var belief = "value", stage = "all", selected = "delta_aug_s1@600", scaleMode = "auto", signal = "sig_value_vs_dream", target = "value_gap";

var BELIEFS = [["value", "value"], ["lambda", "lambda_return"], ["dream", "dream"]];
var SIGNALS = ["sig_value_vs_dream", "sig_td_gap", "sig_dream_spread", "sig_reencode_kl", "sig_prior_std"];
var STORIES = [["agree", "delta_base_s0@1000"], ["high", "delta_aug_s1@600"], ["low", "delta_noise06_s1@1000"], ["runaway", "delta_walker_h5_s2@600"], ["stuck", "delta_startup_aug_s14@300"]]
  .filter(function (s) { return byId[s[1]]; });
var REG = { learning: 1, not_learning: 2, runaway: 3 };
var TASKS = Object.keys(DRIFT).sort();
var ONSET = (D.onset || []).slice().sort(function (a, b) { return a.horizon - b.horizon; });

var T = {
en: {
  nav: "<a href=\"../\">Dreamer from Pixels</a> \u00b7 <a href=\"../imagination_gap/\">Part 1: belief during training</a> \u00b7 Part 2: dream against reality \u00b7 <a href=\"../writeup/\">Summary</a>",
  title: "Dream against reality",
  lede: "Dreamer improves its behaviour inside its own imagination and trusts a value estimate built there. Here the saved agents go back into the simulator. Each plays 8 real episodes, and for every moment of those episodes we compare what really followed with what the agent believed would follow.",
  t_ck: "Checkpoints tested", t_ck_n: "from {r} training runs, 8 real episodes each",
  t_ratio: "Value estimate \u00f7 reality, typical", t_ratio_n: "median over {n} checkpoints; the runaway run is counted separately",
  t_close: "Within 20% of reality", t_close_n: "of the same {n} checkpoints",
  t_run: "Runaway run: value estimate", t_run_n: "really worth {r}; its own 200-step dream says {d}",
  s1_title: "Three beliefs against what really happened",
  s1_sub: "One dot per checkpoint. Across: what the states were really worth (reward from that moment on, discounted). Up: what the agent believed about the same states. On the dashed diagonal, belief and reality agree. Click a dot to open that checkpoint below.",
  b_value: "Value function", b_lambda: "Training target", b_dream: "Long dream",
  bt_value: "The value function is one network's answer, and it is what the agent acts on. Leaving the runaway run aside, it is within 20% of reality for {c20} of {n} checkpoints and within 10% for {c10}. The typical ratio is {med}; the range is {lo} to {hi}.",
  bt_lambda: "The training target is what the agent learns from: {h} imagined steps, then the value function for everything after. With 15 steps, the imagined rewards make up at most 14% of the total; the rest is the value function\u2019s own answer. So the two almost coincide ({c20} of {n} within 20%).",
  bt_dream: "The long dream uses no value function at all: 200 imagined steps with the agent's own policy, adding up the rewards the model predicts. It is within 20% for {c20} of {n} checkpoints. Look at the runaway run: its dream lands at {rd}, next to the real {rr}.",
  stage_all: "All checkpoints", stage_ep: "After {e} episodes",
  x1: "What the states were really worth", y1: "What the agent believed",
  diag: "belief = reality", ceil: "ceiling: no state can be worth more than 200",
  off: "runaway run: believed {v}, really worth {r}",
  reg_learning: "Learning", reg_not_learning: "Low score", reg_runaway: "Runaway value",
  table_all: "Show all checkpoints as a table", table_ck: "Show this episode as a table", table_drift: "Show as a table",
  h_ck: "Checkpoint", h_task: "Task", h_ret: "Real score", h_real: "Really worth", h_vq: "Value \u00f7 real", h_dq: "Dream \u00f7 real",
  s2_title: "Inside one real episode",
  s2_sub: "Pick a checkpoint. The lines follow its first real episode step by step: what each state was really worth, what the value function said at that moment, and what a 200-step dream from that state said. Only the first {k} steps are drawn; near the time limit of 500 steps the real value can no longer be measured cleanly.",
  st_agree: "Agrees", st_high: "Too hopeful", st_low: "Too cautious", st_runaway: "Runaway", st_stuck: "Not learning",
  tx_agree: "A fully trained agent. All three lines stay together; over 8 episodes the value function is {p} from reality.",
  tx_high: "After 600 episodes this agent believes {v} where reality gives {r} ({p}). The same run 400 episodes later is back in line (value {v2}, real {r2}).",
  tx_low: "A fully trained agent that sells itself short: it believes {v}, and really earns {r} ({p}).",
  tx_runaway: "The run that fools itself. The value function says {v}. The states are really worth {r}, and the agent's own 200-step dream says {d}. The world model is fine. Only the value function is broken.",
  tx_stuck: "A run that never learned the task. Belief is low ({v}) and so is reality ({r}). This agent is not fooling itself; it just cannot do the task.",
  tx_other: "{ck}: value function {v}, really worth {r} ({p}), long dream {d}.",
  linear: "Linear", log: "Log scale",
  l_real: "Really worth", l_value: "Value function", l_dream: "200-step dream",
  x2: "Step of the real episode", y2: "Reward still to come (discounted)",
  s3_title: "Can the agent tell from the inside?",
  s3_sub: "Everything on the horizontal axis can be computed by the agent alone, with no simulator. The vertical axis is how far its belief turned out to be from reality. If a signal worked as a warning, the dots would climb from left to right.",
  g_sig_value_vs_dream: "Value vs long dream", g_sig_td_gap: "Value contradicts itself", g_sig_dream_spread: "Dreams disagree", g_sig_reencode_kl: "Dream fails a re-check", g_sig_prior_std: "Model's own doubt",
  gd_sig_value_vs_dream: "How far the value function is from the agent's own 200-step dream. Both are beliefs about the same states, built in two different ways.",
  gd_sig_td_gap: "Along an imagined path, each value should equal the next reward plus the next value. This is the average size of the mismatch.",
  gd_sig_dream_spread: "Four dreams start from the same state. This is how much their totals differ.",
  gd_sig_reencode_kl: "Take an imagined state, draw the picture the model thinks it shows, then read that picture back in. This is how much the result differs from the imagined state.",
  gd_sig_prior_std: "The uncertainty the model itself reports when it predicts the next state.",
  tg_value_gap: "Gap of the value function", tg_dream_gap: "Gap of the long dream",
  x3: "Signal (larger = more suspicious)", y3_value_gap: "|value function \u2212 reality|", y3_dream_gap: "|long dream \u2212 reality|",
  t_rho: "Rank correlation", t_rho_n: "over {n} checkpoints; \u00b10.23 is what chance alone gives",
  t_best: "Strongest of the 10 pairs", t_best_n: "{s} against {g}",
  t_runsig: "Runaway run on this signal", t_runsig_n: "largest value among the other {n}: {m}",
  s3_note: "Two things come out. First, the broken run is easy to catch, but only with signals that involve the value function. On the first two signals it stands more than a hundred million times above every other checkpoint. On the three that only look at the world model it does not stand out: two of them are among the lowest of all, and the model\u2019s own doubt is the highest of all but only 6% above the next checkpoint. Its world model is fine, so signals about the world model have nothing to report. Second, for ordinary errors of 10 to 40 percent no signal ranks the checkpoints well. The clearest link is between \u201cvalue vs long dream\u201d and the dream\u2019s own gap: among the 20 checkpoints where the two beliefs disagree most, the dream is the one further from reality in 15.",
  s6_title: "How the runaway starts",
  s6_sub: "Two new short runs on walker walk with the same random seed. One imagines 5 steps ahead, the setting of the runaway run. The other imagines 15, the default. Each saved 12 checkpoints during its first 50 training episodes, and every checkpoint played 8 real episodes like all the others on this page. The vertical axis is logarithmic: each gridline is 100 times the one below. Values below 1 are drawn at 1.",
  p6: "Imagines {h} steps ahead", p6_default: " (default)",
  x6: "Training episodes so far", y6: "Average worth of a state", l_ceil: "Ceiling 200",
  h_hz: "Steps imagined", h_ep: "Episodes trained", h_above: "States above ceiling",
  on_story: "Both runs start out far too hopeful. After one training episode they believe {a1} and {b1}, where the states are really worth {ra} and {rb}. With 15 steps the belief comes back to earth: after 50 episodes it says {bv} against a real {br}. With 5 steps it never comes back. It says {ac} after {ce} episodes, already past the ceiling of 200, and {av} after 50. All that time the states stay worth {rlo} to {rhi}, and the agent\u2019s own 200-step dream stays between {dlo} and {dhi}.",
  on_note: "When could it have been caught? The ceiling check from Part 1 (imagined return above 200 for two training episodes in a row) fires at episode {al} of the 5-step run and never in the 15-step run. The signal \u201cvalue contradicts itself\u201d from the section above reads {tdb} after {pe} episodes, one checkpoint before the ceiling is passed. That is already above the largest reading among the {n} healthy checkpoints ({tdm}), though not by much; in the 15-step run it never goes above {tdc}. A likely reason why 5 steps is fragile, not tested here: 5 imagined rewards make up about 5% of the training target (about 14% with 15 steps). The rest is the value function\u2019s own answer, so its errors go straight back into what it learns from. This is one seed. The original run with these settings also ran away, from its second episode on, and it is the only other 5-step walker run.",
  s4_title: "How far can the model see without looking?",
  s4_sub: "Here the real actions are replayed inside the model, which gets no camera frames after the start. The line shows how wrong the predicted reward is at each step ahead (reward per step lies between 0 and 2). Line: the middle checkpoint. Band: the middle half of the checkpoints.",
  x4: "Steps imagined ahead", y4: "Error of the predicted reward",
  hz: "training looks 15 steps ahead",
  drift_text: "Cart-pole: the error is {c1} after 1 step, {c15} after 15 and {c50} after 50. Walker: {w1}, {w15} and {w50}, from only {wn} checkpoints of 2 runs. So a specific future is lost within a few dozen steps. Even so, 200-step dreams with the agent's own policy land within 20% of the real value for {d20} of {n} checkpoints. The two tests differ: here the actions are fixed in advance, while in a dream the policy keeps reacting to what it imagines. The dream gets the long-run average about right without tracking any single future.",
  h_step: "Steps ahead", h_med: "middle", h_q: "middle half", h_signed: "signed (model \u2212 real)",
  s5_title: "How this was measured, and its limits",
  m1: "Each checkpoint plays 8 real episodes of 500 agent steps, with actions sampled from its policy and fixed simulator seeds. Only the first {k} steps of each episode are used.",
  m2: "\u201cReally worth\u201d is the discounted sum of the rewards that actually followed (discount 0.99). Past the end of the episode the reward is assumed to continue at the rate of the last 50 steps. This assumed part carries about 6% of the weight on average and at most 22%.",
  m3: "The three beliefs: the value function at the real state; the training target ({h} imagined steps by default, then the value function); and the long dream (the average of 4 rollouts of 200 imagined steps, reward predictions only, with the same rule for what lies beyond).",
  m4: "Eight episodes leave noise. For {sig} of {n} checkpoints the value function's gap is larger than twice its standard error: {under} times below reality and {over} times above. So the value function is more often too cautious than too hopeful.",
  m5: "Tested: every run with a value function whose checkpoints were kept, at 300, 600 and 1,000 episodes. That is {r} runs, {cp} checkpoints on cart-pole swing-up and {wk} on walker walk. Part 1 covers 65 runs because it only needs the training logs.",
  m6: "There is one runaway run in the main set, with two checkpoints from long after the value had exploded. Its first 50 episodes were not saved, so the section on how the runaway starts uses a new run with the same settings and seed, plus a 15-step run with the same seed. Their 24 checkpoints appear only in that section and are not part of any other number on this page.",
  m7: "The rank correlations use 72 points. Values inside \u00b10.23 are what chance alone produces. Ten pairs were tried, so even the best one should be read with care.",
  m8: "The walker line in the last chart rests on 6 checkpoints from 2 runs.",
  footer: "Data: <code>results/dream_vs_real/</code>. Measured by <code>scripts/dream_vs_real.py</code>, summarised by <code>scripts/dream_vs_real_report.py</code>. Part of <a href=\"https://github.com/DDaniel-code/dreamer-pixels\">Dreamer from Pixels</a>.",
  c_real: "Really worth", c_value: "Value function", c_lambda: "Training target", c_dream: "Long dream", c_ratio: "Belief \u00f7 real", c_score: "Real score", c_sig: "Signal", c_gap: "Gap",
  task_cartpole: "Cart-pole swing-up", task_walker: "Walker walk", ckpts: "checkpoints"
},
zh: {
  nav: "<a href=\"../\">Dreamer from Pixels</a> \u00b7 <a href=\"../imagination_gap/\">第一部分：训练中的估计</a> \u00b7 第二部分：想象对现实 \u00b7 <a href=\"../writeup/\">总结</a>",
  title: "想象对现实",
  lede: "Dreamer 在自己的想象里改进行为，并且相信在想象里得到的价值估计。这里把保存下来的智能体放回模拟器，每个真实地玩 8 局。对这些局里的每一个时刻，我们比较之后真正发生的事和智能体当时相信会发生的事。",
  t_ck: "测试的 checkpoint", t_ck_n: "来自 {r} 次训练，每个玩 8 局真实游戏",
  t_ratio: "价值估计 ÷ 现实，典型值", t_ratio_n: "{n} 个 checkpoint 的中位数；失控的那次训练单独计算",
  t_close: "与现实相差 20% 以内", t_close_n: "同样这 {n} 个 checkpoint 中",
  t_run: "失控的训练：价值估计", t_run_n: "真实值 {r}；它自己想象 200 步得到的是 {d}",
  s1_title: "三种估计对比真实发生的事",
  s1_sub: "每个点是一个 checkpoint。横向：这些状态真实值多少（从那一刻起的折扣奖励）。纵向：智能体对同样这些状态的估计。在虚线对角线上，估计和现实一致。点击一个点，可以在下面打开这个 checkpoint。",
  b_value: "价值函数", b_lambda: "训练目标", b_dream: "长想象",
  bt_value: "价值函数是一个网络给出的答案，智能体就是按它行动的。不算失控的那次训练，{n} 个 checkpoint 中有 {c20} 个与现实相差 20% 以内，{c10} 个在 10% 以内。典型比值是 {med}，范围 {lo} 到 {hi}。",
  bt_lambda: "训练目标是智能体学习时用的量：先想象 {h} 步，之后的部分交给价值函数。想象 15 步时，想象出来的奖励最多占总数的 14%，其余都是价值函数自己的答案。所以两者几乎重合（{n} 个中 {c20} 个在 20% 以内）。",
  bt_dream: "长想象完全不用价值函数：用智能体自己的策略想象 200 步，把模型预测的奖励加起来。{n} 个 checkpoint 中有 {c20} 个在 20% 以内。注意失控的那次训练：它的长想象是 {rd}，紧挨着真实的 {rr}。",
  stage_all: "全部 checkpoint", stage_ep: "训练 {e} 轮后",
  x1: "这些状态真实值多少", y1: "智能体相信的值",
  diag: "估计 = 现实", ceil: "上限：任何状态都不可能超过 200",
  off: "失控的训练：相信 {v}，真实 {r}",
  reg_learning: "在学习", reg_not_learning: "分数低", reg_runaway: "价值失控",
  table_all: "用表格显示全部 checkpoint", table_ck: "用表格显示这一局", table_drift: "用表格显示",
  h_ck: "Checkpoint", h_task: "任务", h_ret: "真实分数", h_real: "真实值", h_vq: "价值 ÷ 真实", h_dq: "长想象 ÷ 真实",
  s2_title: "走进一局真实的游戏",
  s2_sub: "选一个 checkpoint。三条线一步一步跟着它的第一局真实游戏：每个状态真实值多少，价值函数当时说多少，从那个状态出发想象 200 步说多少。只画前 {k} 步；接近 500 步的时间上限时，真实值已经没法干净地量出来。",
  st_agree: "一致", st_high: "过于乐观", st_low: "过于保守", st_runaway: "失控", st_stuck: "没有学起来",
  tx_agree: "一个训练完成的智能体。三条线始终在一起；8 局平均下来，价值函数与现实相差 {p}。",
  tx_high: "训练 600 轮后，这个智能体相信 {v}，现实只有 {r}（{p}）。同一次训练再过 400 轮又对上了（价值 {v2}，真实 {r2}）。",
  tx_low: "一个训练完成、却低估自己的智能体：它相信 {v}，实际拿到 {r}（{p}）。",
  tx_runaway: "骗了自己的那次训练。价值函数说 {v}。这些状态真实值 {r}，而它自己想象 200 步得到的是 {d}。世界模型没有问题，坏掉的只是价值函数。",
  tx_stuck: "一次始终没学会任务的训练。估计很低（{v}），现实也很低（{r}）。它没有骗自己，只是做不了这个任务。",
  tx_other: "{ck}：价值函数 {v}，真实值 {r}（{p}），长想象 {d}。",
  linear: "线性", log: "对数坐标",
  l_real: "真实值", l_value: "价值函数", l_dream: "想象 200 步",
  x2: "真实游戏的第几步", y2: "之后还能拿到的奖励（折扣后）",
  s3_title: "智能体能从内部看出来吗？",
  s3_sub: "横轴上的量都是智能体自己就能算的，不需要模拟器。纵轴是它的估计最后离现实有多远。如果一个信号能当警报用，点应该从左到右往上走。",
  g_sig_value_vs_dream: "价值 vs 长想象", g_sig_td_gap: "价值自相矛盾", g_sig_dream_spread: "几次想象不一致", g_sig_reencode_kl: "想象通不过复查", g_sig_prior_std: "模型自己的不确定",
  gd_sig_value_vs_dream: "价值函数和智能体自己想象 200 步的结果相差多少。两者是对同样状态的估计，只是算法不同。",
  gd_sig_td_gap: "沿着一条想象的路径，每一步的价值应该等于下一步的奖励加下一步的价值。这是两边不相等的平均幅度。",
  gd_sig_dream_spread: "从同一个状态出发想象四次，这是四次总和之间的差异。",
  gd_sig_reencode_kl: "取一个想象出来的状态，画出模型认为它对应的画面，再把这个画面读回去。这是读回来的结果和原来想象的状态相差多少。",
  gd_sig_prior_std: "模型预测下一个状态时自己报告的不确定程度。",
  tg_value_gap: "价值函数的差距", tg_dream_gap: "长想象的差距",
  x3: "信号（越大越可疑）", y3_value_gap: "|价值函数 − 现实|", y3_dream_gap: "|长想象 − 现实|",
  t_rho: "秩相关", t_rho_n: "{n} 个 checkpoint；±0.23 以内纯属偶然也会出现",
  t_best: "10 种组合里最强的", t_best_n: "{s} 对 {g}",
  t_runsig: "失控的训练在这个信号上", t_runsig_n: "其余 {n} 个里最大的是 {m}",
  s3_note: "有两点结论。第一，坏掉的那次训练很容易发现，但只有涉及价值函数的信号才行。在前两个信号上，它比其他所有 checkpoint 高出一亿倍以上。在只看世界模型的三个信号上，它并不突出：其中两个它属于最低的一批，“模型自己的不确定”它是最高的，但只比第二名高 6%。它的世界模型没有问题，所以关于世界模型的信号没有什么可报告的。第二，对 10% 到 40% 的普通误差，没有哪个信号能把 checkpoint 排好序。最清楚的联系出现在“价值 vs 长想象”和长想象自身的差距之间：在两种估计分歧最大的 20 个 checkpoint 里，有 15 个是长想象离现实更远。",
  s6_title: "失控是怎么开始的",
  s6_sub: "在 walker walk 上新跑的两次短训练，随机种子相同。一次往前想象 5 步，也就是失控那次训练的设置；另一次想象 15 步，是默认设置。每次在最初 50 轮训练里保存了 12 个 checkpoint，每个 checkpoint 和本页其他的一样玩 8 局真实游戏。纵轴是对数坐标：每条横线是下面一条的 100 倍。小于 1 的值画在 1 的位置。",
  p6: "往前想象 {h} 步", p6_default: "（默认）",
  x6: "已经训练的轮数", y6: "一个状态平均值多少", l_ceil: "上限 200",
  h_hz: "想象步数", h_ep: "已训练轮数", h_above: "超过上限的状态",
  on_story: "两次训练一开始都过于乐观。训练 1 轮后，它们分别相信 {a1} 和 {b1}，而这些状态真实只值 {ra} 和 {rb}。想象 15 步的那次，估计后来回到了现实附近：50 轮后它说 {bv}，真实是 {br}。想象 5 步的那次再也没有回来：{ce} 轮后它说 {ac}，已经超过上限 200；50 轮后是 {av}。这期间状态的真实值一直在 {rlo} 到 {rhi} 之间，它自己想象 200 步的结果也一直在 {dlo} 到 {dhi} 之间。",
  on_note: "什么时候能发现？第一部分的上限检查（想象回报连续两轮训练超过 200）在 5 步那次训练的第 {al} 轮报警，在 15 步那次从未报警。上一节的信号“价值自相矛盾”在训练 {pe} 轮后是 {tdb}，比越过上限早一个 checkpoint。这已经高于 {n} 个正常 checkpoint 中的最大值（{tdm}），不过高得不多；在 15 步那次训练里它从未超过 {tdc}。5 步为什么脆弱，一个可能的原因（这里没有验证）：想象 5 步时，想象出来的奖励只占训练目标的大约 5%（15 步时大约 14%），其余都是价值函数自己的答案，所以它的错误会直接回到它学习的目标里。这只是一个随机种子。原来那次同样设置的训练也失控了，从第 2 轮开始；除它之外没有别的 5 步 walker 训练。",
  s4_title: "不看画面，模型能看多远？",
  s4_sub: "这里把真实的动作在模型里重放一遍，模型从开始之后就拿不到任何画面。曲线是往前每一步预测的奖励错了多少（每步奖励在 0 到 2 之间）。线：居中的 checkpoint。色带：中间一半的 checkpoint。",
  x4: "往前想象的步数", y4: "预测奖励的误差",
  hz: "训练时往前看 15 步",
  drift_text: "Cart-pole：1 步后误差 {c1}，15 步后 {c15}，50 步后 {c50}。Walker：{w1}、{w15}、{w50}，只来自 2 次训练的 {wn} 个 checkpoint。所以几十步之内，模型就跟不上某一个具体的未来了。尽管如此，用智能体自己的策略想象 200 步，{n} 个 checkpoint 中有 {d20} 个与真实值相差 20% 以内。这两个测试不一样：这里的动作是事先定好的，而想象时策略会不断对想象到的情况做出反应。长想象不跟踪任何一个具体的未来，却把长期平均大致算对了。",
  h_step: "往前步数", h_med: "居中", h_q: "中间一半", h_signed: "带符号（模型 − 真实）",
  s5_title: "测量方法和局限",
  m1: "每个 checkpoint 玩 8 局真实游戏，每局 500 个智能体步，动作从策略里采样，模拟器种子固定。每局只用前 {k} 步。",
  m2: "“真实值”是之后实际拿到的奖励的折扣和（折扣 0.99）。超出这一局结尾的部分，假设奖励按最后 50 步的速度继续。这个假设的部分平均约占 6% 的权重，最多 22%。",
  m3: "三种估计：价值函数在真实状态上的输出；训练目标（默认想象 {h} 步，之后用价值函数）；长想象（4 次 200 步想象的平均，只用奖励预测，结尾之后的部分按同样规则处理）。",
  m4: "8 局仍然有噪声。{n} 个 checkpoint 中有 {sig} 个，价值函数的差距超过它标准误的两倍：{under} 个低于现实，{over} 个高于现实。所以价值函数更常见的是偏保守，而不是偏乐观。",
  m5: "测试范围：所有带价值函数、并且保留了 checkpoint 的训练，取第 300、600、1000 轮。一共 {r} 次训练，cart-pole swing-up {cp} 个 checkpoint，walker walk {wk} 个。第一部分覆盖 65 次训练，因为它只需要训练日志。",
  m6: "主数据里失控的训练只有一次，两个 checkpoint，都是价值早已爆掉很久之后的。它最初 50 轮的 checkpoint 当时没有保存，所以“失控是怎么开始的”一节用的是一次设置和种子都相同的新训练，再加一次种子相同、想象 15 步的训练。这 24 个 checkpoint 只出现在那一节，不计入本页其他任何数字。",
  m7: "秩相关用的是 72 个点。±0.23 以内纯属偶然也会出现。一共试了 10 种组合，所以即使是最好的那个也要谨慎看待。",
  m8: "最后一张图里 walker 的线只来自 2 次训练的 6 个 checkpoint。",
  footer: "数据：<code>results/dream_vs_real/</code>。由 <code>scripts/dream_vs_real.py</code> 测量，<code>scripts/dream_vs_real_report.py</code> 汇总。属于 <a href=\"https://github.com/DDaniel-code/dreamer-pixels\">Dreamer from Pixels</a> 项目。",
  c_real: "真实值", c_value: "价值函数", c_lambda: "训练目标", c_dream: "长想象", c_ratio: "估计 ÷ 真实", c_score: "真实分数", c_sig: "信号", c_gap: "差距",
  task_cartpole: "Cart-pole swing-up", task_walker: "Walker walk", ckpts: "个 checkpoint"
}};
function t(k, v) { var s = T[lang][k] || T.en[k] || k; if (v) Object.keys(v).forEach(function (n) { s = s.split("{" + n + "}").join(v[n]); }); return s; }

/* ---------- helpers ---------- */
var NS = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent, text) {
  var e = document.createElementNS(NS, tag);
  for (var k in attrs) e.setAttribute(k, attrs[k]);
  if (text != null) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}
function h(tag, cls, parent, text) {
  var e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}
var SUP = { "0": "\u2070", "1": "\u00b9", "2": "\u00b2", "3": "\u00b3", "4": "\u2074", "5": "\u2075", "6": "\u2076", "7": "\u2077", "8": "\u2078", "9": "\u2079" };
function sup(n) { return String(n).split("").map(function (c) { return SUP[c]; }).join(""); }
function fmt(v) {
  if (v == null || isNaN(v)) return "\u2013";
  var a = Math.abs(v);
  if (a >= 1e5) { var e = Math.floor(Math.log10(a)); return (v / Math.pow(10, e)).toFixed(1) + "\u00d710" + sup(e); }
  if (a >= 1000) return Math.round(v).toLocaleString("en-US");
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  return v.toFixed(2);
}
function fmtRatio(q) { return Math.abs(q) >= 1e4 ? fmt(q) : q.toFixed(2); }
function pct(q) { var p = (q - 1) * 100; return Math.abs(p) >= 1e4 ? "\u00d7" + fmt(q) : (p >= 0 ? "+" : "\u2212") + Math.abs(p).toFixed(Math.abs(p) < 10 ? 1 : 0) + "%"; }
function signed(v) { return (v >= 0 ? "+" : "\u2212") + Math.abs(v).toFixed(2); }
function median(a) { var s = a.slice().sort(function (x, y) { return x - y; }), n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; }
function ranks(a) {
  var o = a.map(function (v, i) { return [v, i]; }).sort(function (x, y) { return x[0] - y[0]; }), r = new Array(a.length), i = 0;
  while (i < o.length) { var j = i; while (j + 1 < o.length && o[j + 1][0] === o[i][0]) j++; for (var k = i; k <= j; k++) r[o[k][1]] = (i + j) / 2; i = j + 1; }
  return r;
}
function spearman(a, b) {
  var x = ranks(a), y = ranks(b), n = a.length, mx = (n - 1) / 2, sxy = 0, sxx = 0, syy = 0;
  for (var i = 0; i < n; i++) { sxy += (x[i] - mx) * (y[i] - mx); sxx += (x[i] - mx) * (x[i] - mx); syy += (y[i] - mx) * (y[i] - mx); }
  return sxy / Math.sqrt(sxx * syy);
}
function niceStep(max, n) { var raw = max / n, p = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / p; return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p; }
function tickText(v, step) { return step >= 1 ? String(Math.round(v)) : v.toFixed(Math.max(0, -Math.floor(Math.log10(step) + 1e-9))); }
function taskName(k) { return k.indexOf("walker") === 0 ? t("task_walker") : t("task_cartpole"); }
function stageOf(c) { return String(c.episode); }
function stageLabel(k) { return k === "all" ? t("stage_all") : t("stage_ep", { e: Number(k).toLocaleString("en-US") }); }
function B_(c, k) { return c[k === "lambda" ? "lambda_return" : k]; }
var tip = document.getElementById("tip");
function showTip(evt, title, rows) {
  tip.textContent = "";
  h("div", "t", tip, title);
  rows.forEach(function (r) {
    var row = h("div", "r", tip), lab = h("span", "", row);
    if (r.key) { var k = h("i", r.key, lab); if (r.color) k.style.cssText = (r.key === "key-dot" ? "background:" : "border-color:") + "var(--series-" + r.color + ")"; }
    lab.appendChild(document.createTextNode(r.label));
    h("b", "", row, r.value);
  });
  tip.style.display = "block";
  var x = evt.pageX + 14, w = tip.offsetWidth;
  if (x + w > window.scrollX + document.documentElement.clientWidth - 8) x = evt.pageX - w - 14;
  tip.style.left = Math.max(4, x) + "px"; tip.style.top = (evt.pageY + 12) + "px";
}
function hideTip() { tip.style.display = "none"; }
function chips(box, items, current, onPick, cls) {
  box.textContent = "";
  items.forEach(function (it) {
    var b = h("button", cls || "chip", box, it[1]);
    b.setAttribute("aria-pressed", String(it[0] === current));
    b.addEventListener("click", function () { onPick(it[0]); });
  });
}
/* scatter with nearest-point hover; pts: [{x, y, c, off}] in pixels */
function hoverLayer(svg, W, H, pts, tipFor, onClick) {
  var hit = el("rect", { x: 0, y: 0, width: W, height: H, fill: "transparent" }, svg), hov = null;
  function nearest(evt) {
    var b = svg.getBoundingClientRect(), s = W / b.width, px = (evt.clientX - b.left) * s, py = (evt.clientY - b.top) * s, best = null, bd = 1e9;
    pts.forEach(function (p) { var d = (p.x - px) * (p.x - px) + (p.y - py) * (p.y - py); if (d < bd) { bd = d; best = p; } });
    return bd < 30 * 30 ? best : null;
  }
  hit.addEventListener("pointermove", function (evt) {
    var p = nearest(evt);
    if (hov && hov !== p) hov.node.setAttribute("r", 5);
    hov = p;
    if (!p) { hideTip(); hit.style.cursor = "default"; return; }
    p.node.setAttribute("r", 7); hit.style.cursor = onClick ? "pointer" : "default"; tipFor(p, evt);
  });
  hit.addEventListener("pointerleave", function () { if (hov) hov.node.setAttribute("r", 5); hov = null; hideTip(); });
  if (onClick) hit.addEventListener("click", function (evt) { var p = nearest(evt); if (p) onClick(p); });
  pts.forEach(function (p) {
    if (onClick) p.node.addEventListener("keydown", function (evt) { if (evt.key === "Enter" || evt.key === " ") { evt.preventDefault(); onClick(p); } });
    p.node.addEventListener("focus", function () { var b = p.node.getBoundingClientRect(); tipFor(p, { pageX: b.right + window.scrollX, pageY: b.top + window.scrollY }); });
    p.node.addEventListener("blur", hideTip);
  });
}
function regimeLegend(box, list, extra) {
  box.textContent = "";
  ["learning", "not_learning", "runaway"].forEach(function (k) {
    var n = list.filter(function (c) { return c.regime === k; }).length; if (!n) return;
    var s = h("span", "", box), d = h("i", "key-dot", s);
    d.style.background = "var(--series-" + REG[k] + ")";
    s.appendChild(document.createTextNode(t("reg_" + k) + " (" + n + ")"));
  });
  if (extra) { var s = h("span", "", box); h("i", "key-dash", s); s.appendChild(document.createTextNode(extra)); }
}
function within(list, key, lo, hi) { return list.filter(function (c) { var q = B_(c, key) / c.real_value; return q >= lo && q <= hi; }).length; }

/* ---------- tiles ---------- */
function tile(parent, label, value, note) {
  var d = h("div", "tile", parent);
  h("div", "label", d, label); h("div", "value", d, value); h("div", "note", d, note);
}
function renderTiles() {
  var box = document.getElementById("tiles"); box.textContent = "";
  var runs = {}; CK.forEach(function (c) { runs[c.run] = 1; });
  var q = OK.map(function (c) { return c.value / c.real_value; });
  tile(box, t("t_ck"), String(CK.length), t("t_ck_n", { r: Object.keys(runs).length }));
  tile(box, t("t_ratio"), median(q).toFixed(2), t("t_ratio_n", { n: OK.length }));
  tile(box, t("t_close"), within(OK, "value", 0.8, 1.2) + " / " + OK.length, t("t_close_n", { n: OK.length }));
  if (RUNAWAY.length) { var r = RUNAWAY[RUNAWAY.length - 1]; tile(box, t("t_run"), fmt(r.value), t("t_run_n", { r: fmt(r.real_value), d: fmt(r.dream) })); }
}

/* ---------- chart 1: belief against reality ---------- */
function renderBeliefControls() {
  chips(document.getElementById("beliefs"), BELIEFS.map(function (b) { return [b[0], t("b_" + b[0])]; }), belief, function (k) { belief = k; renderBeliefControls(); renderScatter(); }, " ");
  var st = {}; CK.forEach(function (c) { st[stageOf(c)] = 1; });
  var keys = Object.keys(st).sort(function (a, b) { return Number(a) - Number(b); });
  chips(document.getElementById("stages"), [["all", stageLabel("all")]].concat(keys.map(function (k) { return [k, stageLabel(k)]; })), stage, function (k) { stage = k; renderBeliefControls(); renderScatter(); });
  var q = OK.map(function (c) { return B_(c, belief) / c.real_value; }), r = RUNAWAY[RUNAWAY.length - 1];
  document.getElementById("belieftext").textContent = t("bt_" + belief, {
    n: OK.length, c20: within(OK, belief, 0.8, 1.2), c10: within(OK, belief, 0.9, 1.1), med: median(q).toFixed(2),
    lo: Math.min.apply(null, q).toFixed(2), hi: Math.max.apply(null, q).toFixed(2), h: 15,
    rd: r ? fmt(r.dream) : "", rr: r ? fmt(r.real_value) : "" });
}
function renderScatter() {
  var box = document.getElementById("scatter"); box.textContent = "";
  var W = Math.max(320, box.clientWidth), H = Math.min(520, Math.max(340, W * 0.56));
  var m = { l: 52, r: 18, t: 70, b: 46 }, pw = W - m.l - m.r, ph = H - m.t - m.b;
  var X = function (v) { return m.l + v / 220 * pw; }, Y = function (v) { return m.t + ph - v / 220 * ph; };
  var svg = el("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": t("s1_title") }, box);
  [0, 50, 100, 150, 200].forEach(function (v) {
    el("line", { x1: m.l, x2: m.l + pw, y1: Y(v), y2: Y(v), class: "grid" }, svg);
    el("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end", class: "tick" }, svg, v);
    el("text", { x: X(v), y: m.t + ph + 18, "text-anchor": "middle", class: "tick" }, svg, v);
  });
  el("line", { x1: m.l, x2: m.l + pw, y1: Y(0), y2: Y(0), class: "axis" }, svg);
  el("line", { x1: m.l, x2: m.l, y1: m.t, y2: Y(0), class: "axis" }, svg);
  el("text", { x: m.l + pw / 2, y: H - 6, "text-anchor": "middle" }, svg, t("x1"));
  el("text", { x: m.l - 40, y: 14, "text-anchor": "start" }, svg, t("y1") + " \u2013 " + t("b_" + belief));
  el("line", { x1: X(0), y1: Y(0), x2: X(215), y2: Y(215), class: "ref" }, svg);
  el("text", { x: X(215) - 6, y: Y(215) + 2, "text-anchor": "end", class: "lab" }, svg, t("diag"));
  el("line", { x1: m.l, x2: m.l + pw, y1: Y(200), y2: Y(200), class: "ref" }, svg);
  el("text", { x: m.l + 6, y: Y(200) - 6, class: "lab" }, svg, t("ceil"));
  var shown = CK.filter(function (c) { return stage === "all" || stageOf(c) === stage; });
  var pts = [], nOff = 0;
  shown.forEach(function (c) {
    var v = B_(c, belief), off = v > 220;
    pts.push({ c: c, x: X(Math.min(220, c.real_value)) + (off ? nOff * 13 : 0), y: off ? m.t - 26 : Y(v), off: off });
    if (off) nOff++;
  });
  pts.sort(function (a, b) { return REG[a.c.regime] - REG[b.c.regime]; });
  var offs = pts.filter(function (p) { return p.off; });
  pts.forEach(function (p) {
    p.node = el("circle", { cx: p.x, cy: p.y, r: 5, class: "dot f" + REG[p.c.regime] + (p.c.checkpoint === selected ? " sel" : ""), tabindex: 0, "aria-label": p.c.checkpoint }, svg);
    if (p.off) el("line", { x1: p.x, x2: p.x, y1: p.y + 7, y2: m.t, class: "cross" }, svg);
  });
  if (offs.length) {
    var last = offs[offs.length - 1].c;
    el("text", { x: offs[offs.length - 1].x + 11, y: m.t - 22, class: "lab" }, svg, t("off", { v: fmt(B_(last, belief)), r: fmt(last.real_value) }));
  }
  hoverLayer(svg, W, H, pts, function (p, evt) {
    showTip(evt, p.c.checkpoint + " \u00b7 " + taskName(p.c.task), [
      { key: "key-dot", color: REG[p.c.regime], label: t("b_" + belief), value: fmt(B_(p.c, belief)) },
      { label: t("c_real"), value: fmt(p.c.real_value) },
      { label: t("c_ratio"), value: fmtRatio(B_(p.c, belief) / p.c.real_value) },
      { label: t("c_score"), value: fmt(p.c.real_return) }]);
  }, function (p) { selectCk(p.c.checkpoint, true); });
  regimeLegend(document.getElementById("legend1"), shown, t("diag") + " / " + t("ceil").split(":")[0].split("\uff1a")[0]);
  // table
  var tb = document.getElementById("table1"); tb.textContent = "";
  var table = h("table", "", tb), tr = h("tr", "", h("thead", "", table));
  [t("h_ck"), t("h_task"), t("h_ret"), t("h_real"), t("c_value"), t("c_lambda"), t("c_dream"), t("h_vq"), t("h_dq")].forEach(function (c, i) { h("th", i < 2 ? "l" : "", tr, c); });
  var body = h("tbody", "", table);
  shown.forEach(function (c) {
    var row = h("tr", "", body);
    h("td", "l", row, c.checkpoint); h("td", "l", row, taskName(c.task));
    [c.real_return, c.real_value, c.value, c.lambda_return, c.dream].forEach(function (v) { h("td", "", row, fmt(v)); });
    h("td", "", row, fmtRatio(c.value / c.real_value)); h("td", "", row, fmtRatio(c.dream / c.real_value));
  });
}

/* ---------- chart 2: one real episode ---------- */
function renderCkControls() {
  chips(document.getElementById("stories"), STORIES.map(function (s) { return [s[1], t("st_" + s[0])]; }), selected, function (k) { selectCk(k); });
  var sel = document.getElementById("cksel"); sel.textContent = "";
  CK.forEach(function (c) { var o = h("option", "", sel, c.checkpoint + "  \u00b7  " + taskName(c.task)); o.value = c.checkpoint; });
  sel.value = selected;
  var c = byId[selected], story = STORIES.filter(function (s) { return s[1] === selected; })[0], later = byId[c.run + "@1000"] || c;
  document.getElementById("storytext").textContent = t(story ? "tx_" + story[0] : "tx_other", {
    ck: c.checkpoint, v: fmt(c.value), r: fmt(c.real_value), d: fmt(c.dream), p: pct(c.value / c.real_value), v2: fmt(later.value), r2: fmt(later.real_value) });
}
function selectCk(id, scroll) {
  selected = id; scaleMode = "auto";
  renderCkControls(); renderScatter(); renderSeries();
  if (scroll) document.getElementById("card2").scrollIntoView({ behavior: "smooth", block: "start" });
}
function renderSeries() {
  var box = document.getElementById("series"); box.textContent = "";
  var s = SER[selected], n = s.step.length;
  var all = s.real.concat(s.value, s.dream), top = Math.max.apply(null, all);
  var useLog = scaleMode === "log" || (scaleMode === "auto" && top > 1000);
  document.getElementById("sc-lin").setAttribute("aria-pressed", String(!useLog));
  document.getElementById("sc-log").setAttribute("aria-pressed", String(useLog));
  var W = Math.max(320, box.clientWidth), H = Math.min(440, Math.max(300, W * 0.46));
  var m = { l: 58, r: 20, t: 22, b: 46 }, pw = W - m.l - m.r, ph = H - m.t - m.b, xmax = D.keep;
  var X = function (v) { return m.l + v / xmax * pw; }, Y, ticks = [], lab;
  if (useLog) {
    var lo = Math.floor(Math.log10(Math.max(0.01, Math.min.apply(null, all.filter(function (v) { return v > 0; })))));
    var hi = Math.max(lo + 1, Math.ceil(Math.log10(top)));
    Y = function (v) { return m.t + ph - (Math.log10(Math.max(v, Math.pow(10, lo))) - lo) / (hi - lo) * ph; };
    var stepE = Math.max(1, Math.ceil((hi - lo) / 7));
    for (var e = lo; e <= hi; e += stepE) ticks.push(Math.pow(10, e));
    lab = function (v) { var e = Math.round(Math.log10(v)); return e >= 0 && e <= 3 ? String(v) : e < 0 ? String(v) : "10" + sup(e); };
  } else {
    var ymax = Math.max(220, top * 1.08), st = ymax <= 220 ? 50 : niceStep(ymax, 5);
    Y = function (v) { return m.t + ph - v / ymax * ph; };
    for (var v = 0; v <= ymax + 1e-9; v += st) ticks.push(v);
    lab = function (v) { return fmt(v).replace(/\.0+$/, ""); };
  }
  var svg = el("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": t("s2_title") + ": " + selected }, box);
  ticks.forEach(function (v) {
    el("line", { x1: m.l, x2: m.l + pw, y1: Y(v), y2: Y(v), class: "grid" }, svg);
    el("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end", class: "tick" }, svg, lab(v));
  });
  for (var xv = 0; xv <= xmax; xv += 50) el("text", { x: X(xv), y: m.t + ph + 18, "text-anchor": "middle", class: "tick" }, svg, xv);
  el("line", { x1: m.l, x2: m.l + pw, y1: m.t + ph, y2: m.t + ph, class: "axis" }, svg);
  el("text", { x: m.l + pw / 2, y: H - 6, "text-anchor": "middle" }, svg, t("x2"));
  el("text", { x: m.l - 46, y: 12, "text-anchor": "start" }, svg, t("y2"));
  var inRange = !useLog || true;
  if (inRange && (useLog ? true : true)) {
    var yb = Y(B);
    if (yb >= m.t - 1) { el("line", { x1: m.l, x2: m.l + pw, y1: yb, y2: yb, class: "ref" }, svg); el("text", { x: m.l + pw - 4, y: yb - 6, "text-anchor": "end", class: "lab" }, svg, t("ceil").split(":")[0].split("\uff1a")[0] + " 200"); }
  }
  function path(ys) { return ys.map(function (y, i) { return (i ? "L" : "M") + X(s.step[i]).toFixed(1) + " " + Y(y).toFixed(1); }).join(""); }
  el("path", { d: path(s.real), class: "line", stroke: "var(--text-secondary)", "stroke-dasharray": "5 4" }, svg);
  el("path", { d: path(s.dream), class: "line s2" }, svg);
  el("path", { d: path(s.value), class: "line s1" }, svg);
  var cross = el("line", { y1: m.t, y2: m.t + ph, class: "cross", visibility: "hidden" }, svg);
  var d0 = el("circle", { r: 4, fill: "var(--text-secondary)", class: "dot", visibility: "hidden" }, svg);
  var d1 = el("circle", { r: 4, class: "dot f1", visibility: "hidden" }, svg), d2 = el("circle", { r: 4, class: "dot f2", visibility: "hidden" }, svg);
  var hit = el("rect", { x: m.l, y: m.t, width: pw, height: ph, fill: "transparent", tabindex: 0, "aria-label": t("s2_title") }, svg), cur = 0;
  function at(i, evt) {
    cur = i = Math.max(0, Math.min(n - 1, i));
    var x = X(s.step[i]);
    cross.setAttribute("x1", x); cross.setAttribute("x2", x); cross.setAttribute("visibility", "visible");
    [[d0, s.real], [d1, s.value], [d2, s.dream]].forEach(function (p) { p[0].setAttribute("cx", x); p[0].setAttribute("cy", Y(p[1][i])); p[0].setAttribute("visibility", "visible"); });
    if (!evt) { var b = svg.getBoundingClientRect(); evt = { pageX: b.left + window.scrollX + x * b.width / W, pageY: b.top + window.scrollY + m.t * b.height / H }; }
    showTip(evt, t("x2") + " " + s.step[i], [
      { key: "key-dash", label: t("l_real"), value: fmt(s.real[i]) },
      { key: "key-line", color: 1, label: t("l_value"), value: fmt(s.value[i]) },
      { key: "key-line", color: 2, label: t("l_dream"), value: fmt(s.dream[i]) }]);
  }
  function hide() { [cross, d0, d1, d2].forEach(function (e) { e.setAttribute("visibility", "hidden"); }); hideTip(); }
  hit.addEventListener("pointermove", function (evt) {
    var b = svg.getBoundingClientRect(), px = (evt.clientX - b.left) * W / b.width;
    at(Math.round((px - m.l) / pw * xmax / (s.step[1] - s.step[0])), evt);
  });
  hit.addEventListener("pointerleave", hide);
  hit.addEventListener("keydown", function (evt) { if (evt.key === "ArrowRight") { at(cur + 1); evt.preventDefault(); } else if (evt.key === "ArrowLeft") { at(cur - 1); evt.preventDefault(); } });
  hit.addEventListener("blur", hide);
  var lg = document.getElementById("legend2"); lg.textContent = "";
  [["key-dash", 0, "l_real"], ["key-line", 1, "l_value"], ["key-line", 2, "l_dream"]].forEach(function (k) {
    var sp = h("span", "", lg), i = h("i", k[0], sp); if (k[1]) i.style.borderColor = "var(--series-" + k[1] + ")";
    sp.appendChild(document.createTextNode(t(k[2])));
  });
  var tb = document.getElementById("table2"); tb.textContent = "";
  var table = h("table", "", tb), tr = h("tr", "", h("thead", "", table));
  [t("x2"), t("l_real"), t("l_value"), t("l_dream")].forEach(function (c) { h("th", "", tr, c); });
  var body = h("tbody", "", table);
  s.step.forEach(function (st2, i) { var row = h("tr", "", body); h("td", "", row, String(st2)); h("td", "", row, fmt(s.real[i])); h("td", "", row, fmt(s.value[i])); h("td", "", row, fmt(s.dream[i])); });
}

/* ---------- chart 3: self-signals ---------- */
function rho(sig, tg) { return spearman(OK.map(function (c) { return c[sig]; }), OK.map(function (c) { return Math.abs(c[tg]); })); }
function renderSignals() {
  chips(document.getElementById("signals"), SIGNALS.map(function (k) { return [k, t("g_" + k)]; }), signal, function (k) { signal = k; renderSignals(); });
  chips(document.getElementById("targets"), [["value_gap", t("tg_value_gap")], ["dream_gap", t("tg_dream_gap")]], target, function (k) { target = k; renderSignals(); }, " ");
  document.getElementById("signaltext").textContent = t("gd_" + signal);
  var tiles = document.getElementById("sigtiles"); tiles.textContent = "";
  var best = null;
  SIGNALS.forEach(function (sg) { ["value_gap", "dream_gap"].forEach(function (tg) { var r = rho(sg, tg); if (!best || r > best.r) best = { r: r, s: sg, g: tg }; }); });
  var xs = OK.map(function (c) { return c[signal]; }), xmaxData = Math.max.apply(null, xs);
  tile(tiles, t("t_rho"), signed(rho(signal, target)), t("t_rho_n", { n: OK.length }));
  tile(tiles, t("t_best"), signed(best.r), t("t_best_n", { s: t("g_" + best.s), g: t("tg_" + best.g) }));
  if (RUNAWAY.length) tile(tiles, t("t_runsig"), fmt(RUNAWAY[RUNAWAY.length - 1][signal]), t("t_runsig_n", { n: OK.length, m: fmt(xmaxData) }));

  var box = document.getElementById("sigplot"); box.textContent = "";
  var W = Math.max(320, box.clientWidth), H = Math.min(440, Math.max(300, W * 0.46));
  var m = { l: 52, r: 20, t: 24, b: 46 }, pw = W - m.l - m.r, ph = H - m.t - m.b;
  var ys = OK.map(function (c) { return Math.abs(c[target]); });
  var xs_ = niceStep(xmaxData, 5), xmax = Math.ceil(xmaxData / xs_ - 1e-9) * xs_, ys_ = niceStep(Math.max.apply(null, ys), 5), ymax = Math.ceil(Math.max.apply(null, ys) / ys_ - 1e-9) * ys_;
  var X = function (v) { return m.l + v / xmax * pw; }, Y = function (v) { return m.t + ph - v / ymax * ph; };
  var svg = el("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": t("s3_title") }, box);
  for (var v = 0; v <= ymax + 1e-9; v += ys_) { el("line", { x1: m.l, x2: m.l + pw, y1: Y(v), y2: Y(v), class: "grid" }, svg); el("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end", class: "tick" }, svg, tickText(v, ys_)); }
  for (var u = 0; u <= xmax + 1e-9; u += xs_) el("text", { x: X(u), y: m.t + ph + 18, "text-anchor": "middle", class: "tick" }, svg, tickText(u, xs_));
  el("line", { x1: m.l, x2: m.l + pw, y1: Y(0), y2: Y(0), class: "axis" }, svg);
  el("line", { x1: m.l, x2: m.l, y1: m.t, y2: Y(0), class: "axis" }, svg);
  el("text", { x: m.l + pw / 2, y: H - 6, "text-anchor": "middle" }, svg, t("g_" + signal) + " \u2013 " + t("x3"));
  el("text", { x: m.l - 40, y: 12, "text-anchor": "start" }, svg, t("y3_" + target));
  var pts = OK.map(function (c) { return { c: c, x: X(c[signal]), y: Y(Math.abs(c[target])) }; });
  pts.sort(function (a, b) { return REG[a.c.regime] - REG[b.c.regime]; });
  pts.forEach(function (p) { p.node = el("circle", { cx: p.x, cy: p.y, r: 5, class: "dot f" + REG[p.c.regime], tabindex: 0, "aria-label": p.c.checkpoint }, svg); });
  hoverLayer(svg, W, H, pts, function (p, evt) {
    showTip(evt, p.c.checkpoint + " \u00b7 " + taskName(p.c.task), [
      { key: "key-dot", color: REG[p.c.regime], label: t("c_sig"), value: fmt(p.c[signal]) },
      { label: t("c_gap"), value: fmt(Math.abs(p.c[target])) },
      { label: t("c_real"), value: fmt(p.c.real_value) },
      { label: t(target === "value_gap" ? "c_value" : "c_dream"), value: fmt(target === "value_gap" ? p.c.value : p.c.dream) }]);
  }, function (p) { selectCk(p.c.checkpoint, true); });
  regimeLegend(document.getElementById("legend3"), OK);
}

/* ---------- chart 6: the first 50 episodes of a runaway ---------- */
function renderOnset() {
  var card = document.getElementById("card6");
  if (ONSET.length < 2) { card.style.display = "none"; return; }
  var box = document.getElementById("onset"); box.textContent = "";
  var HI = 2, EMAX = 1;
  ONSET.forEach(function (o) { o.checkpoints.forEach(function (c) { HI = Math.max(HI, Math.ceil(Math.log10(Math.max(1, c.value, c.real_value, c.dream)))); EMAX = Math.max(EMAX, c.episode); }); });
  if (HI % 2) HI++;
  var ceilWord = t("l_ceil");
  var wraps = ONSET.map(function (o) {   // make every panel first, so the grid has its final column widths
    var w = h("div", "", box);
    h("div", "ptitle", w, t("p6", { h: o.horizon }) + (o.horizon === 15 ? t("p6_default") : ""));
    return w;
  });
  ONSET.forEach(function (o, oi) {
    var wrap = wraps[oi], cks = o.checkpoints, n = cks.length;
    var W = Math.max(290, wrap.clientWidth), H = Math.min(400, Math.max(290, W * 0.78));
    var m = { l: 44, r: 14, t: 26, b: 46 }, pw = W - m.l - m.r, ph = H - m.t - m.b;
    var X = function (e) { return m.l + Math.log(e) / Math.log(EMAX) * pw; };
    var Y = function (v) { return m.t + ph - Math.log10(Math.max(1, v)) / HI * ph; };
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": t("s6_title") + ": " + t("p6", { h: o.horizon }) }, wrap);
    for (var e = 0; e <= HI; e += 2) {
      var v = Math.pow(10, e);
      el("line", { x1: m.l, x2: m.l + pw, y1: Y(v), y2: Y(v), class: "grid" }, svg);
      el("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end", class: "tick" }, svg, e <= 2 ? String(v) : "10" + sup(e));
    }
    [1, 2, 5, 10, 20, 50].filter(function (x) { return x <= EMAX; }).forEach(function (x) { el("text", { x: X(x), y: m.t + ph + 18, "text-anchor": "middle", class: "tick" }, svg, x); });
    el("line", { x1: m.l, x2: m.l + pw, y1: m.t + ph, y2: m.t + ph, class: "axis" }, svg);
    el("text", { x: m.l + pw / 2, y: H - 6, "text-anchor": "middle" }, svg, t("x6"));
    el("text", { x: 0, y: 12, "text-anchor": "start" }, svg, t("y6"));
    el("line", { x1: m.l, x2: m.l + pw, y1: Y(B), y2: Y(B), class: "ref" }, svg);
    el("text", { x: m.l + pw - 4, y: Y(B) - 6, "text-anchor": "end", class: "lab" }, svg, ceilWord);
    function path(k) { return cks.map(function (c, i) { return (i ? "L" : "M") + X(c.episode).toFixed(1) + " " + Y(c[k]).toFixed(1); }).join(""); }
    el("path", { d: path("real_value"), class: "line", stroke: "var(--text-secondary)", "stroke-dasharray": "5 4" }, svg);
    el("path", { d: path("dream"), class: "line s2" }, svg);
    el("path", { d: path("value"), class: "line s1" }, svg);
    cks.forEach(function (c) {
      el("circle", { cx: X(c.episode), cy: Y(c.dream), r: 3, class: "f2" }, svg);
      el("circle", { cx: X(c.episode), cy: Y(c.value), r: 3, class: "f1" }, svg);
    });
    var cross = el("line", { y1: m.t, y2: m.t + ph, class: "cross", visibility: "hidden" }, svg);
    var d0 = el("circle", { r: 4.5, fill: "var(--text-secondary)", class: "dot", visibility: "hidden" }, svg);
    var d2 = el("circle", { r: 4.5, class: "dot f2", visibility: "hidden" }, svg), d1 = el("circle", { r: 4.5, class: "dot f1", visibility: "hidden" }, svg);
    var hit = el("rect", { x: m.l - 8, y: m.t, width: pw + 16, height: ph, fill: "transparent", tabindex: 0, "aria-label": t("p6", { h: o.horizon }) }, svg), cur = 0;
    function at(i, evt) {
      cur = i = Math.max(0, Math.min(n - 1, i));
      var c = cks[i], x = X(c.episode);
      cross.setAttribute("x1", x); cross.setAttribute("x2", x); cross.setAttribute("visibility", "visible");
      [[d0, c.real_value], [d1, c.value], [d2, c.dream]].forEach(function (p) { p[0].setAttribute("cx", x); p[0].setAttribute("cy", Y(p[1])); p[0].setAttribute("visibility", "visible"); });
      if (!evt) { var b = svg.getBoundingClientRect(); evt = { pageX: b.left + window.scrollX + x * b.width / W, pageY: b.top + window.scrollY + m.t * b.height / H }; }
      showTip(evt, t("x6") + ": " + c.episode, [
        { key: "key-line", color: 1, label: t("l_value"), value: fmt(c.value) },
        { key: "key-line", color: 2, label: t("l_dream"), value: fmt(c.dream) },
        { key: "key-dash", label: t("l_real"), value: fmt(c.real_value) },
        { label: t("c_score"), value: fmt(c.real_return) }]);
    }
    function hide() { [cross, d0, d1, d2].forEach(function (e2) { e2.setAttribute("visibility", "hidden"); }); hideTip(); }
    hit.addEventListener("pointermove", function (evt) {
      var b = svg.getBoundingClientRect(), px = (evt.clientX - b.left) * W / b.width, best = 0, bd = 1e9;
      cks.forEach(function (c, i) { var d = Math.abs(X(c.episode) - px); if (d < bd) { bd = d; best = i; } });
      at(best, evt);
    });
    hit.addEventListener("pointerleave", hide);
    hit.addEventListener("keydown", function (evt) { if (evt.key === "ArrowRight") { at(cur + 1); evt.preventDefault(); } else if (evt.key === "ArrowLeft") { at(cur - 1); evt.preventDefault(); } });
    hit.addEventListener("blur", hide);
  });
  var lg = document.getElementById("legend6"); lg.textContent = "";
  [["key-line", 1, "l_value"], ["key-line", 2, "l_dream"], ["key-dash", 0, "l_real"]].forEach(function (k) {
    var sp = h("span", "", lg), i = h("i", k[0], sp); if (k[1]) i.style.borderColor = "var(--series-" + k[1] + ")";
    sp.appendChild(document.createTextNode(t(k[2])));
  });
  var a = ONSET[0], b = ONSET[ONSET.length - 1], A = a.checkpoints, Bc = b.checkpoints, ci = 0;
  while (ci < A.length - 1 && A[ci].value <= B) ci++;
  var lastA = A[A.length - 1], lastB = Bc[Bc.length - 1], pre = A[Math.max(0, ci - 1)];
  var reals = A.map(function (c) { return c.real_value; }), dreams = A.map(function (c) { return c.dream; });
  document.getElementById("onsetstory").textContent = t("on_story", {
    a1: fmt(A[0].value), b1: fmt(Bc[0].value), ra: fmt(A[0].real_value), rb: fmt(Bc[0].real_value),
    bv: fmt(lastB.value), br: fmt(lastB.real_value), ac: fmt(A[ci].value), ce: A[ci].episode, av: fmt(lastA.value),
    rlo: fmt(Math.min.apply(null, reals)), rhi: fmt(Math.max.apply(null, reals)), dlo: fmt(Math.min.apply(null, dreams)), dhi: fmt(Math.max.apply(null, dreams)) });
  document.getElementById("onsetnote").textContent = t("on_note", {
    al: a.alarm_episode, tdb: fmt(pre.sig_td_gap), pe: pre.episode, n: OK.length,
    tdm: fmt(Math.max.apply(null, OK.map(function (c) { return c.sig_td_gap; }))),
    tdc: fmt(Math.max.apply(null, Bc.map(function (c) { return c.sig_td_gap; }))) });
  var tb = document.getElementById("table6"); tb.textContent = "";
  var table = h("table", "", tb), tr = h("tr", "", h("thead", "", table));
  [t("h_hz"), t("h_ep"), t("h_ret"), t("h_real"), t("c_value"), t("c_dream"), t("h_above"), t("g_sig_td_gap")].forEach(function (c) { h("th", "", tr, c); });
  var body = h("tbody", "", table);
  ONSET.forEach(function (o) { o.checkpoints.forEach(function (c) {
    var row = h("tr", "", body);
    h("td", "", row, String(o.horizon)); h("td", "", row, String(c.episode));
    [c.real_return, c.real_value, c.value, c.dream].forEach(function (v) { h("td", "", row, fmt(v)); });
    h("td", "", row, Math.round(c.share_of_states_above_bound * 100) + "%"); h("td", "", row, fmt(c.sig_td_gap));
  }); });
}

/* ---------- chart 4: open-loop drift ---------- */
function renderDrift() {
  var box = document.getElementById("drift"); box.textContent = "";
  var W = Math.max(320, box.clientWidth), H = Math.min(420, Math.max(290, W * 0.44));
  var m = { l: 52, r: W < 520 ? 20 : 150, t: 24, b: 46 }, pw = W - m.l - m.r, ph = H - m.t - m.b, N = DRIFT[TASKS[0]].median.length;
  var X = function (s) { return m.l + (s - 1) / (N - 1) * pw; }, Y = function (v) { return m.t + ph - v / 2 * ph; };
  var svg = el("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": t("s4_title") }, box);
  [0, 0.5, 1, 1.5, 2].forEach(function (v) { el("line", { x1: m.l, x2: m.l + pw, y1: Y(v), y2: Y(v), class: "grid" }, svg); el("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end", class: "tick" }, svg, v.toFixed(1)); });
  [1, 10, 20, 30, 40, 50].forEach(function (s) { el("text", { x: X(s), y: m.t + ph + 18, "text-anchor": "middle", class: "tick" }, svg, s); });
  el("line", { x1: m.l, x2: m.l + pw, y1: Y(0), y2: Y(0), class: "axis" }, svg);
  el("text", { x: m.l + pw / 2, y: H - 6, "text-anchor": "middle" }, svg, t("x4"));
  el("text", { x: m.l - 40, y: 12, "text-anchor": "start" }, svg, t("y4"));
  el("line", { x1: X(15), x2: X(15), y1: m.t, y2: Y(0), class: "ref" }, svg);
  el("text", { x: X(15) + 6, y: m.t + 10, class: "lab" }, svg, t("hz"));
  TASKS.forEach(function (task, k) {
    var d = DRIFT[task], col = k + 1;
    var band = d.q75.map(function (v, i) { return (i ? "L" : "M") + X(i + 1).toFixed(1) + " " + Y(Math.min(2, v)).toFixed(1); }).join("") +
      d.q25.map(function (v, i) { return [i, v]; }).reverse().map(function (p) { return "L" + X(p[0] + 1).toFixed(1) + " " + Y(p[1]).toFixed(1); }).join("") + "Z";
    el("path", { d: band, class: "band f" + col }, svg);
    el("path", { d: d.median.map(function (v, i) { return (i ? "L" : "M") + X(i + 1).toFixed(1) + " " + Y(v).toFixed(1); }).join(""), class: "line s" + col }, svg);
    if (m.r > 100) el("text", { x: X(N) + 8, y: Y(d.median[N - 1]) + 4, class: "lab" }, svg, taskName(task));
  });
  var cross = el("line", { y1: m.t, y2: m.t + ph, class: "cross", visibility: "hidden" }, svg);
  var dots = TASKS.map(function (task, k) { return el("circle", { r: 4, class: "dot f" + (k + 1), visibility: "hidden" }, svg); });
  var hit = el("rect", { x: m.l, y: m.t, width: pw, height: ph, fill: "transparent", tabindex: 0, "aria-label": t("s4_title") }, svg), cur = 1;
  function at(s, evt) {
    cur = s = Math.max(1, Math.min(N, s));
    cross.setAttribute("x1", X(s)); cross.setAttribute("x2", X(s)); cross.setAttribute("visibility", "visible");
    TASKS.forEach(function (task, k) { dots[k].setAttribute("cx", X(s)); dots[k].setAttribute("cy", Y(DRIFT[task].median[s - 1])); dots[k].setAttribute("visibility", "visible"); });
    if (!evt) { var b = svg.getBoundingClientRect(); evt = { pageX: b.left + window.scrollX + X(s) * b.width / W, pageY: b.top + window.scrollY + m.t * b.height / H }; }
    showTip(evt, t("x4") + ": " + s, TASKS.map(function (task, k) { return { key: "key-line", color: k + 1, label: taskName(task), value: DRIFT[task].median[s - 1].toFixed(3) }; }));
  }
  function hide() { cross.setAttribute("visibility", "hidden"); dots.forEach(function (d) { d.setAttribute("visibility", "hidden"); }); hideTip(); }
  hit.addEventListener("pointermove", function (evt) { var b = svg.getBoundingClientRect(), px = (evt.clientX - b.left) * W / b.width; at(Math.round((px - m.l) / pw * (N - 1)) + 1, evt); });
  hit.addEventListener("pointerleave", hide);
  hit.addEventListener("keydown", function (evt) { if (evt.key === "ArrowRight") { at(cur + 1); evt.preventDefault(); } else if (evt.key === "ArrowLeft") { at(cur - 1); evt.preventDefault(); } });
  hit.addEventListener("blur", hide);
  var lg = document.getElementById("legend4"); lg.textContent = "";
  TASKS.forEach(function (task, k) { var sp = h("span", "", lg), i = h("i", "key-line", sp); i.style.borderColor = "var(--series-" + (k + 1) + ")"; sp.appendChild(document.createTextNode(taskName(task) + " (" + DRIFT[task].n + " " + t("ckpts") + ")")); });
  var c = DRIFT["cartpole-swingup"], w = DRIFT["walker-walk"], f = function (d, s) { return d ? d.median[s - 1].toFixed(2) : "\u2013"; };
  document.getElementById("drifttext").textContent = t("drift_text", { c1: f(c, 1), c15: f(c, 15), c50: f(c, 50), w1: f(w, 1), w15: f(w, 15), w50: f(w, 50), wn: w ? w.n : 0, d20: within(OK, "dream", 0.8, 1.2), n: OK.length });
  var tb = document.getElementById("table4"); tb.textContent = "";
  var table = h("table", "", tb), tr = h("tr", "", h("thead", "", table));
  h("th", "", tr, t("h_step"));
  TASKS.forEach(function (task) { h("th", "", tr, taskName(task) + ", " + t("h_med")); h("th", "", tr, t("h_q")); h("th", "", tr, t("h_signed")); });
  var body = h("tbody", "", table);
  [1, 2, 3, 5, 10, 15, 20, 30, 40, 50].forEach(function (s) {
    var row = h("tr", "", body); h("td", "", row, String(s));
    TASKS.forEach(function (task) { var d = DRIFT[task]; h("td", "", row, d.median[s - 1].toFixed(3)); h("td", "", row, d.q25[s - 1].toFixed(3) + " \u2013 " + d.q75[s - 1].toFixed(3)); h("td", "", row, signed(d.signed[s - 1])); });
  });
}

/* ---------- text ---------- */
function renderText() {
  document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
  document.title = t("title") + " - Dreamer from Pixels";
  document.querySelectorAll("[data-i18n]").forEach(function (e) { e.textContent = t(e.getAttribute("data-i18n"), { k: D.keep }); });
  document.querySelectorAll("[data-i18n-html]").forEach(function (e) { e.innerHTML = t(e.getAttribute("data-i18n-html")); });
  document.getElementById("lang-en").setAttribute("aria-pressed", String(lang === "en"));
  document.getElementById("lang-zh").setAttribute("aria-pressed", String(lang === "zh"));
  var runs = {}; CK.forEach(function (c) { runs[c.run] = 1; });
  var over = OK.filter(function (c) { return c.value_gap > 2 * c.value_gap_se; }).length, under = OK.filter(function (c) { return c.value_gap < -2 * c.value_gap_se; }).length;
  var v = { k: D.keep, h: 15, n: OK.length, sig: over + under, over: over, under: under, r: Object.keys(runs).length,
    cp: CK.filter(function (c) { return c.task.indexOf("cartpole") === 0; }).length, wk: CK.filter(function (c) { return c.task.indexOf("walker") === 0; }).length };
  var ul = document.getElementById("method"); ul.textContent = "";
  ["m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8"].forEach(function (k) { h("li", "", ul, t(k, v)); });
}
function renderAll() { renderText(); renderTiles(); renderBeliefControls(); renderScatter(); renderCkControls(); renderSeries(); renderSignals(); renderOnset(); renderDrift(); }

document.getElementById("lang-en").addEventListener("click", function () { lang = "en"; renderAll(); });
document.getElementById("lang-zh").addEventListener("click", function () { lang = "zh"; renderAll(); });
document.getElementById("cksel").addEventListener("change", function (e) { selectCk(e.target.value); });
document.getElementById("sc-lin").addEventListener("click", function () { scaleMode = "lin"; renderSeries(); });
document.getElementById("sc-log").addEventListener("click", function () { scaleMode = "log"; renderSeries(); });
var rz; window.addEventListener("resize", function () { clearTimeout(rz); rz = setTimeout(function () { renderScatter(); renderSeries(); renderSignals(); renderOnset(); renderDrift(); }, 150); });
renderAll();
})();
