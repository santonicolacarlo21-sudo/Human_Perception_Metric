import os
import json
from ray import tune
from ray.tune import CLIReporter
from ray.tune.schedulers import ASHAScheduler
from train import main
from parse_config import ConfigParser

def train_with_tune(config_updates):
    # Load base config
    config_path = os.path.join(os.path.dirname(__file__), 'config.json')
    with open(config_path, 'r') as f:
        base_config = json.load(f)
    
    # Apply updates
    def update_dict(d, updates):
        for key, value in updates.items():
            keys = key.split('.')
            current = d
            for k in keys[:-1]:
                if k not in current:
                    current[k] = {}
                current = current[k]
            current[keys[-1]] = value
    
    update_dict(base_config, config_updates)
    
    # Create ConfigParser
    config = ConfigParser(base_config)
    
    # Run training and get metric
    metric = main(config)
    
    # Report to Ray Tune
    tune.report(pearson=metric)

def main_tune():
    # Define search space - all parameters
    search_space = {
        "arch.args.backbone": tune.choice(["resnet50", "vgg19", "vit_h", "efficientnet_v2_l"]),
        "optimizer.args.lr": tune.loguniform(1e-5, 1e-1),
        "optimizer.args.weight_decay": tune.loguniform(1e-6, 1e-2),
        "data_loader.args.batch_size": tune.choice([8, 16, 32, 64]),
        "arch.args.embedding_dim": tune.choice([64, 128, 256]),
        "lr_scheduler.args.step_size": tune.choice([10, 25, 50]),
        "trainer.save_dir": "/user/gparrella/csantonicola/new_human_perc_metric/saved/tune_all/",
    }
    
    # Scheduler
    scheduler = ASHAScheduler(
        metric="pearson",
        mode="max",
        max_t=100,
        grace_period=10,
        reduction_factor=2
    )
    
    # Reporter
    reporter = CLIReporter(
        metric_columns=["pearson", "training_iteration"]
    )
    
    # Run tuning
    result = tune.run(
        train_with_tune,
        config=search_space,
        num_samples=50,  # More samples for full tuning
        scheduler=scheduler,
        progress_reporter=reporter,
        resources_per_trial={"cpu": 1, "gpu": 1}
    )
    
    best_trial = result.get_best_trial("pearson", "max", "last")
    print("Best trial config: {}".format(best_trial.config))
    print("Best trial final pearson: {}".format(best_trial.last_result["pearson"]))

if __name__ == "__main__":
    main_tune()