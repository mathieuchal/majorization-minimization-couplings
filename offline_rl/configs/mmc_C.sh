#!/bin/bash
# MMC in setting C (AG's setting: 5-step open-loop action chunks, sparse reward): tab:rl-settings / tab:rl-all rows
# "MMC C", tab:rl-default row "MMC, C", fig:rl-bars (scene and puzzle, where C is MMC's reported setting), headline 68.2.
# App. "MMC with action chunks": T_b and T_theta output a chunk as one vector, critic on 5-step returns (gamma^5
# bootstrap), chunks never cross an episode end, T_b pre-trained on chunks (bc_pretrain_C.sh -> bc_pre/<dataset>_h5.pkl).
# Each dataset keeps its setting-S recipe (mmc_S.sh) without re-tuning, minus the probe diagnostics (_pr1), plus _h5 and,
# on scene and puzzle, the sparse reward (_sps1; on cube and antmaze the default reward is already -1 / 0).
# Evaluation seeds 2-4, 20 tasks.
source "$(dirname "$0")/_common.sh"
new_list mmc_C
B=ag_b1_qm1_ps1_sp4
CUBE=${B}_ema0.0001_cos1_g0.995_h5
SCENE=${B}_ct1_ema0.0001_g0.995_h5_sps1
PUZZLE=${B}_aln1_ema0.0001_cos1_g0.995_h5_sps1
ANT=${B}_ema0.0001_h5
for s in 2 3 4; do
  mj --name mmc_C --seeds $s --arms $CUBE --envs $CUBE5
  mj --name mmc_C --seeds $s --arms $SCENE --envs $SCENE5
  mj --name mmc_C --seeds $s --arms $PUZZLE --envs $PUZZLE5
  mj --name mmc_C --seeds $s --arms $ANT --envs $ANT5
done
echo "$(wc -l < "$OUT") jobs -> $OUT"
