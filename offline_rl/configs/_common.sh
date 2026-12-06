# Sourced by every config script. A config script writes configs/jobs/<config>.txt, one command line per run.
# MMC / FQL lines are run from mmc_fql/, AG lines from the Advantage Guidance checkout (scripts/setup_ag.sh), both by
# scripts/queue_worker.sh. The lines keep the literal string ${RUNS} (results root); the worker's bash expands it.
CFG_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OFFLINE_RL=$(cd "$CFG_DIR/.." && pwd)
JOB_DIR=${JOB_DIR:-$CFG_DIR/jobs}
mkdir -p "$JOB_DIR"

# new_list <config>: start (overwrite) the job list of a config.
new_list() { OUT=$JOB_DIR/$1.txt; rm -f "$OUT"; }
# mj <make_jobs.py args>: append MMC / FQL lines (arm names -> flags: scripts/make_jobs.py).
mj() { python3 "$OFFLINE_RL/scripts/make_jobs.py" --out "$OUT" "$@" > /dev/null; }

# The 20 OGBench tasks. <dataset> alone is its default task (cube / scene: task 2, puzzle: task 4, antmaze: task 1).
CUBE5=cube-single,cube-single-task1,cube-single-task3,cube-single-task4,cube-single-task5
SCENE5=scene,scene-task1,scene-task3,scene-task4,scene-task5
PUZZLE5=puzzle-3x3,puzzle-3x3-task1,puzzle-3x3-task2,puzzle-3x3-task3,puzzle-3x3-task5
ANT5=antmaze-large,antmaze-large-task2,antmaze-large-task3,antmaze-large-task4,antmaze-large-task5

# Advantage Guidance (official code, scripts/setup_ag.sh): the hyperparameters of its OGBench experiments, all 8 guidance
# weights evaluated at every evaluation. Settings add --agent.action_chunking / --agent.horizon_length / --sparse.
AG_BASE='.venv/bin/python main.py --agent=agents/advantage_guidance.py --guidance_weights=0,0.75,1,1.25,1.5,2,2.5,4 --agent.batch_size=256 --agent.num_imagined_actions=7 --agent.adv_gaussian_std=0.1 --agent.residual_parameterization=True --agent.uncond_loss_weight=0.1 --agent.cg_positive_adv=1.0 --agent.cg_negative_adv=-1.0 --agent.expectile=0.9 --wandb_offline=True --eval_vecenv_size=10 --save_interval=100000'
# OGBench dataset name and our discount (0.995 on manipulation, 0.99 on antmaze) per dataset.
ag_env() {
  case $1 in
    cube-single) AG_ENV=cube-single-play; AG_GAMMA=0.995;;
    scene) AG_ENV=scene-play; AG_GAMMA=0.995;;
    puzzle-3x3) AG_ENV=puzzle-3x3-play; AG_GAMMA=0.995;;
    antmaze-large) AG_ENV=antmaze-large-navigate; AG_GAMMA=0.99;;
  esac
}
