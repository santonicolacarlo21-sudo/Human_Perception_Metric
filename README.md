## Human Perception Metric with Perception Dataset
Federated Learning (FL) is an emerging methodology developed by Google that allows AI models to be trained in a distributed manner while ensuring the privacy of user data, as it remains private on their devices and is never shared with the server. Unfortunately, Grandient Inversion Attacks (GIAs) exist, which are able to reconstruct the original client data through the gradient shared with the server. This poses a privacy concern. Various metrics exist to assess the risk of privacy leakage. Metrics based on image similarity are divided into Pixel-Wise Similarity (PSNR, MSE) and Perceptual Similarity (LPIPS, Open-Clip, SSIM, DreamSim). One metric developed to assess privacy leakage risk for GIA is SemSim, but it was developed based on binary human judgments of similarity. The authors themselves admit in their paper that they are aware that human perception is not binary.
Obviously, it was decided to evaluate the correctness of the studies by carrying out analyses on the data and models available to date.

The problems at state-of-art:
Currently, image similarity-based metrics are used to evaluate GIAs, but these metrics evaluate similarity and not privacy leakage.
Currently, there is no human-annotated dataset developed for privacy leakage assessment.

Solutions:
Before developing the solution, I chose to perform several analyses on human judgment and the classification of 5 models with different architectures to understand if it was possible to use the AI ​​models currently available to simulate human perception on images reconstructed from attacks, but this is not possible.
Develop a new dataset based on human perception at 5 different levels, obtaining reconstructions for two currently widely used attacks (CPA and ROG), using seven different annotators, and obtaining labels based on the average of their scores.
Currently, all these contributions are unique. No other dataset exists for this task that uses such a large number of annotators, the average of their scores, two widely used GIAs, and non-binary human perception.
Develop a new metric that evaluates privacy leakage with GIAs based on human perception. This is the only metric that represents human perception in a non-binary manner. I chose to use a SiameseNet with two subnetworks, choosing different backbones and parameters based on the Pearson correlation. I used contrastive loss; this is currently the first time this type of loss has been used for this task. I trained the metric on the previously developed dataset and developed two versions.
The main version performs a supervised metric learning task on continuous labels, while the second version performs a classification task on binary labels.

Results:
To evaluate the human correlation of my metric with all the others, I used two correlation metrics: Spearman and Kendall. The results obtained for my metric are the closest to human judgment of all the other metrics for both versions.
This means that the objective has been achieved and with the accurate analyses previously developed it has been possible to develop the best solution possible to date.

#### Train model - Regression Task
1) k fold validation
python3 train.py --config config.json --k_fold 5     or     nohup python3 train.py --config config.json --k_fold 5 &> output_train_kfold.log &
2) Train standard
python3 train.py --config     or     nohup python3 train.py --config config.json &> output_train.log &
3) test
python3 test.py --config config.json --resume saved/models/Mnist_LeNet/0915_130617/model_best.pth
4) graphs with tensorboard or gen graph
tensorboard --logdir saved/log/
python3 gen_graph.py
5) calculate the metrics on evaluate_model.py for accuracy for human_perc = True
python3 evaluate_model.py --checkpoint saved/models/metric_resnet_True_human_perc/0923_184735/model_best.pth --config saved/models/metric_resnet_True_human_perc/0923_184735/config.json --output saved/models/metric_resnet_True_human_perc/0923_184735/evaluate_results
6) create a script for choise the best configuration model
python3 compare_models_by_epochs.py --metrics_dir metriche/ --epoch_map epoch_map.json
