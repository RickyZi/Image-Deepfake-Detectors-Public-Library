import os
from tqdm import tqdm
import torch
import pandas as pd
import json
import time
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, balanced_accuracy_score
from pathlib import Path

from networks import create_architecture, count_parameters
from utils.dataset import create_dataloader
from utils.tf2k_dataset import tf2k_create_dataloader
from utils.processing import add_processing_arguments
from parser import get_parser

from datetime import datetime

from utils.logger import create_logger

from utils.presets_naming import fix_preset_name


def test(loader, model, settings, device, output_dir, logger):
    model.eval()
    
    start_time = time.time()
    
    # # File paths
    # output_dir = f'./results/{settings.name}/{settings.data_keys}/data/'
    # os.makedirs(output_dir, exist_ok=True)
    # --------------------------- #
    # File paths update
    # output_dir = f'./results/{settings.name}/data_{timestamp}/{settings.data_keys}'
    # dataset_dir_name = settings.data_root.split('/')[-1]  # Extract dataset directory name from path
    
    # --------------------------- #

    # logger = create_logger(os.path.join(output_dir, 'test.log'))

    
    csv_filename = os.path.join(output_dir, 'results.csv')
    metrics_filename = os.path.join(output_dir, 'metrics.json')
    image_results_filename = os.path.join(output_dir, 'image_results.json')
    
    # Collect all results
    all_scores = []
    all_labels = []
    all_paths = []
    image_results = []
    
    # Extract training dataset keys from model name (format: "training_keys_freeze_down" or "training_keys")
    # The model name typically contains the training dataset keys used for training
    training_dataset_keys = []
    model_name = settings.name
    # Remove common suffixes like "_freeze_down"
    if '_freeze_down' in model_name:
        training_name = model_name.replace('_freeze_down', '')
    else:
        training_name = model_name
    # Split by & to get individual training dataset keys
    if '&' in training_name:
        training_dataset_keys = training_name.split('&')
    else:
        training_dataset_keys = [training_name]
    
    # Write CSV header
    with open(csv_filename, 'w') as f:
        f.write(f"{','.join(['name', 'pro', 'flag'])}\n")


    # log test settings info
    # logger.info("=== Test settings ===")
    logger.info(f"Testing model {settings.detector}_{settings.name} on dataset {settings.dataset} with data keys {settings.data_keys}")
    logger.info(f"Testing model {settings.detector}_{settings.name} on dataset {settings.dataset} with data keys {settings.data_keys}")
    logger.info(f"Testing settings: {json.dumps(vars(settings), indent=2, default=str)}")
    logger.info(f"Training dataset keys used for model: {training_dataset_keys}")
    
    with torch.no_grad():
        with tqdm(loader, unit='batch', mininterval=0.5) as tbatch:
            tbatch.set_description(f'Validation')
            for data_dict in tbatch:
                data = data_dict['img'].to(device)
                labels = data_dict['target'].to(device)
                paths = data_dict['path']

                scores = model(data).squeeze(1)
                # breakpoint()
                # Collect results
                for score, label, path in zip(scores, labels, paths):
                    score_val = score.item()
                    label_val = label.item()
                    
                    all_scores.append(score_val)
                    all_labels.append(label_val)
                    all_paths.append(path)
                    
                    image_results.append({
                        'path': path,
                        'score': score_val,
                        'label': label_val
                    })
                
                # Write to CSV (maintain backward compatibility)
                with open(csv_filename, 'a') as f:
                    for score, label, path in zip(scores, labels, paths):
                        f.write(f"{path}, {score.item()}, {label.item()}\n")

    # Calculate metrics
    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels)
    
    # Convert scores to predictions (threshold at 0, as used in train.py)
    predictions = (all_scores > 0).astype(int)
    
    # Calculate overall metrics
    total_accuracy = accuracy_score(all_labels, predictions)
    
    # TPR (True Positive Rate) = TP / (TP + FN) = accuracy on fake images (label==1)
    fake_mask = all_labels == 1
    if fake_mask.sum() > 0:
        tpr = accuracy_score(all_labels[fake_mask], predictions[fake_mask])
    else:
        tpr = 0.0
        
    # Calculate TNR on real images (label==0) in the test set
    real_mask = all_labels == 0
    if real_mask.sum() > 0:
        # Overall TNR calculated on all real images in the test set
        tnr = accuracy_score(all_labels[real_mask], predictions[real_mask])
    else:
        tnr = 0.0
    
    # AUC calculation (needs probabilities, so we'll use sigmoid on scores)
    if len(np.unique(all_labels)) > 1:  
        # Apply sigmoid to convert scores to probabilities
        probabilities = torch.sigmoid(torch.tensor(all_scores)).numpy()
        auc = roc_auc_score(all_labels, probabilities)
    else:
        auc = 0.0


    f1 = f1_score(all_labels, predictions, labels=[0, 1], zero_division=0.0)
    
    balanced_accuracy = balanced_accuracy_score(all_labels, predictions)  # adjusted=False by default
    
    execution_time = time.time() - start_time
    
    # Prepare metrics JSON
    metrics = {
        'TPR':          float(tpr),
        'TNR':          float(tnr),
        'Acc':          float(total_accuracy),
        'Balanced Acc': float(balanced_accuracy),
        'F1':           float(f1),
        'AUC':          float(auc),
        'num_images':   int(len(all_labels)),
        'execution time': float(execution_time)
    }
    
    # Write metrics JSON
    with open(metrics_filename, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Write individual image results JSON
    with open(image_results_filename, 'w') as f:
        json.dump(image_results, f, indent=2)
    
    print(f'\nMetrics saved to {metrics_filename}')
    print(f'Image results saved to {image_results_filename}')
    print(f'\nMetrics:')
    print(f'  TPR: {tpr:.4f}')
    print(f'  TNR: {tnr:.4f}')
    print(f'  Accuracy: {total_accuracy:.4f}')
    print(f'  Balanced Acc {balanced_accuracy:.4f}')
    print(f'  F1: {f1:.4f}')
    print(f'  AUC: {auc:.4f}')
    print(f'  num_imgs:  {int(len(all_labels))}')
    print(f'  Execution time: {execution_time:.2f} seconds')

    logger.info(f'\nMetrics saved to {metrics_filename}')
    logger.info(f'Image results saved to {image_results_filename}')
    logger.info(f'\nMetrics:')
    logger.info(f'  TPR: {tpr:.4f}')
    logger.info(f'  TNR: {tnr:.4f}')
    logger.info(f'  Accuracy: {total_accuracy:.4f}')
    logger.info(f'  Balanced Acc {balanced_accuracy:.4f}')
    logger.info(f'  F1: {f1:.4f}')
    logger.info(f'  AUC: {auc:.4f}')
    logger.info(f'  num_imgs:  {int(len(all_labels))}')
    logger.info(f'  Execution time: {execution_time:.2f} seconds')

    # execution_time = time.time() - start_time
    
    # # Prepare metrics JSON
    # metrics = {
    #     'TPR': float(tpr),
    #     'TNR': float(tnr),
    #     'Acc total': float(total_accuracy),
    #     'AUC': float(auc),
    #     'execution time': float(execution_time)
    # }
    
    # # Write metrics JSON
    # with open(metrics_filename, 'w') as f:
    #     json.dump(metrics, f, indent=2)
    
    # # Write individual image results JSON
    # with open(image_results_filename, 'w') as f:
    #     json.dump(image_results, f, indent=2)
    
    # print(f'\nMetrics saved to {metrics_filename}')
    # print(f'Image results saved to {image_results_filename}')
    # print(f'\nMetrics:')
    # print(f'  TPR: {tpr:.4f}')
    # print(f'  TNR: {tnr:.4f}')
    # print(f'  Accuracy: {total_accuracy:.4f}')
    # print(f'  AUC: {auc:.4f}')
    # print(f'  Execution time: {execution_time:.2f} seconds')

    # logger.info(f"Metrics: {json.dumps(metrics, indent=2)}")
    # logger.info(f"Image results saved to {image_results_filename}")
    # logger.info(f"Metrics saved to {metrics_filename}")
    # logger.info(f"Execution time: {execution_time:.2f} seconds")

if __name__ == '__main__':
    parser = get_parser()
    parser = add_processing_arguments(parser)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S") # add timestamp to test run
    settings = parser.parse_args()
    print(f"settings/args in test.py: {settings}")
    # breakpoint()
    
    device = torch.device(settings.device if torch.cuda.is_available() else 'cpu')

    if settings.tf2k:
        test_dataloader = tf2k_create_dataloader(settings, split='test')
    else:
        test_dataloader = create_dataloader(settings, split='test')
    # breakpoint()
    
    dataset_dir_name = settings.dataset.replace(os.sep, '_')
    # dataset_dir_name = settings.dataset.replace(os.sep, '_').replace('-','_')
    # dataset_dir_name =settings.dataset.replace(os.sep, '_').replace('-','_').replace('bw01', 'bw_BW01').replace('portait', 'portrait')
    print(f"dataset_dir_name: {dataset_dir_name}")
    tag = 'ft' if settings.ft else 'pretrained'
    tag += '_unfreezeL4' if settings.r50unfreezeL4 else ''
    print(f"test_tag: {tag}")
    # breakpoint()
    # if dataset_dir_name in ['Facebook', 'Telegram', 'Twitter']:
    # if any(sub in str(settings.data_root) for sub in ['Facebook', 'Telegram', 'Twitter'])

    dataset_name = settings.dataset.replace(os.sep, "_")
    trn_dataset_name = settings.trn_dataset.replace(os.sep, "_") if settings.trn_dataset else None
    evaluation_name = (
        f"{trn_dataset_name}_vs_{dataset_name}"
        if trn_dataset_name and trn_dataset_name != dataset_name
        else dataset_name
    )

    print(f"dataset_name: {dataset_dir_name}")
    tag = 'ft' if settings.ft else 'pretrained'
    tag += '_unfreezeL4' if settings.r50unfreezeL4 else ''
    print(f"test_tag: {tag}")

    results_root = Path(
            "/second-disk/Image-Deepfake-Detectors-Public-Library"
        ) / ("generalization_results" if settings.trn_dataset else "results") 

    if settings.ensemble:
        print("ensemble!")
        model_dir = Path("ensemble") / (
            f"{settings.name}_{settings.social}" if settings.social != "" else settings.name
        )
    elif any(sub in str(settings.data_root) for sub in ['Facebook', 'Telegram', 'Twitter']):
        model_dir = settings.detector / Path(f"{settings.name}_social")
    elif settings.social:
        model_dir = settings.detector / Path(f"{settings.name}_{settings.social}")
    else:
        model_dir = settings.detector / Path(settings.name)

    run_dir = results_root / model_dir / evaluation_name / f"R50_nodown_{tag}"
    output_dir = run_dir / str(settings.data_keys)
    logger_path = run_dir / "test.log"
    print(f"output_dir: {output_dir}")
    # breakpoint()
    os.makedirs(output_dir, exist_ok=True)
    logger = create_logger(logger_path)

    model = create_architecture(settings.arch, pretrained=True, num_classes=1).to(device)
    num_parameters = count_parameters(model)
    print(f"Arch: {settings.arch} with #parameters {num_parameters}")
    if settings.trn_dataset:
        # training_dataset_name = settings.trn_dataset.replace(os.sep, '_')   
        training_dataset_name = fix_preset_name(settings.trn_dataset, settings.social).replace(os.sep, '_')
        if settings.r50unfreezeL4:
            training_dataset_name += '_unfreezeL4'

        if settings.ft and settings.r50unfreezeL4 and settings.social:
            load_path = f'./checkpoint/{settings.name}/social/{settings.social}/ft_unfreezeL4_weights/{training_dataset_name}/best.pt'
        elif settings.ft and settings.r50unfreezeL4:
            load_path = f'./checkpoint/{settings.name}/ft_unfreezeL4_weights/{training_dataset_name}/best.pt'
        elif settings.ft:
            load_path = f'./checkpoint/{settings.name}/ft_weights/{training_dataset_name}/best.pt'
        else:
            load_path = f'./checkpoint/{settings.name}/weights/best.pt'
    else:
        # checkpoint_dataset_name = settings.dataset.replace(os.sep, '_') #.replace('-', '_').replace('bw01', 'bw_BW01').replace('portait', 'portrait')
        # print(f"checkpoint_dataset_name: {checkpoint_dataset_name}")
        # print(f"dataset_name: {dataset_name}")
        # checkpoint_dataset_name = dataset_name
        # breakpoint()

        checkpoint_dataset_name = fix_preset_name(settings.dataset, settings.social).replace(os.sep, '_')
        print(f"checkpoint_dataset_name: {checkpoint_dataset_name}")
        print(f"dataset_name: {dataset_name}")
        # checkpoint_dataset_name = dataset_name
        # breakpoint()

        if settings.ft and settings.r50unfreezeL4:
            load_path = f'./checkpoint/{settings.name}/ft_unfreezeL4_weights/{checkpoint_dataset_name}_unfreezeL4/best.pt'
        elif settings.ft:
            load_path = f'./checkpoint/{settings.name}/ft_weights/{checkpoint_dataset_name}/best.pt'
        else:
            load_path = f'./checkpoint/{settings.name}/weights/best.pt'
    print('loading the model from %s' % load_path)
    logger.info("=== Test settings ===")
    logger.info(f"Testing model {settings.detector}_{settings.name} on dataset {settings.dataset} with data keys {settings.data_keys}")
    if settings.trn_dataset:
                logger.info(f"Training dataset: {trn_dataset_name}")
    logger.info(f"Testing model {settings.detector}_{settings.name} on dataset {settings.dataset} with data keys {settings.data_keys}")
    if settings.trn_dataset:
                logger.info(f"Training dataset: {trn_dataset_name}")
    logger.info(f"loading the model from: {load_path}")
    # breakpoint()
    model.load_state_dict(torch.load(load_path, map_location=device)['model'])
    model.to(device)

    test(test_dataloader, model, settings, device, output_dir, logger)