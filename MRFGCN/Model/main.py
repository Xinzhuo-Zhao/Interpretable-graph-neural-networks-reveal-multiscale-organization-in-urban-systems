import torch
import torch.optim as optim
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_curve, auc
from sklearn.preprocessing import label_binarize
from Dataloader import create_road_network_dataloader
import numpy as np
from TaskModel import MRFGCN_Model, Hierarchical_MLP_Model
import json
import os
import pandas as pd
import warnings
from torch.amp import GradScaler
from datetime import datetime
import torch.nn.functional as F
from loss import sigmoid_focal_loss, weighted_cross_entropy_loss, compute_class_weights_from_dataloader, weighted_focal_loss
import copy
from lr_scheduler import create_lr_scheduler
from adaptive_lr_scheduler import create_adaptive_lr_scheduler

scaler = GradScaler('cuda')
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

class Args(object):
    def __init__(self, *args):
        for arg in args:
            for k, v in arg.items():
                self.__dict__[k] = v

def train_epoch(model, train_loader, optimizer, criterion, device, arg):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []

    for idx, batch_data_idxs in enumerate(train_loader.batch_sampler):
        torch.cuda.empty_cache()

        try:
            batch_labels = []
            batch_outputs = []
            optimizer.zero_grad()
            for data_idx in batch_data_idxs:
                data = train_loader.dataset[data_idx].to(device, non_blocking=True)
                output = model(data, arg)
                batch_labels.append(data.y)
                batch_outputs.append(output)

            outputs = torch.stack(batch_outputs)
            labels = torch.stack(batch_labels)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            label_type = labels.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(label_type.cpu().numpy())

            del outputs, labels, loss, preds
            del batch_outputs
            del data
            del batch_labels
            torch.cuda.empty_cache()

        except RuntimeError as e:
            if "out of memory" in str(e):
                if 'batch_outputs' in locals():
                    del batch_outputs
                if 'outputs' in locals():
                    del outputs
                if 'labels' in locals():
                    del labels
                if 'loss' in locals():
                    del loss
                if 'preds' in locals():
                    del preds
                torch.cuda.empty_cache()
                raise e
            else:
                raise e

    epoch_loss = total_loss / len(train_loader)
    epoch_acc = accuracy_score(all_labels, all_preds)
    epoch_macro_acc = macro_accuracy(np.array(all_labels), np.array(all_preds))

    return epoch_loss, epoch_acc, epoch_macro_acc

def evaluate(model, loader, device, arg, criterion=None):
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0
    batch_count = 0

    with torch.no_grad():
        for batch_data_idxs in loader.batch_sampler:
            batch_data = []
            batch_labels = []

            for data_idx in batch_data_idxs:
                data = loader.dataset[data_idx]
                data = data.to(device, non_blocking=True)
                batch_data.append(data)
                batch_labels.append(data.y)

            batch_outputs = []
            for data in batch_data:
                output = model(data, arg)
                batch_outputs.append(output)

            outputs = torch.stack(batch_outputs)
            labels = torch.stack(batch_labels)

            if criterion is not None:
                batch_loss = criterion(outputs, labels)
                total_loss += batch_loss.item()
                batch_count += 1

            preds = outputs.argmax(dim=1)
            label_type = labels.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(label_type.cpu().numpy())

    macro_acc = macro_accuracy(np.array(all_labels), np.array(all_preds))
    metrics = {
        'accuracy': accuracy_score(all_labels, all_preds),
        'macro_accuracy': macro_acc,
        'precision': precision_recall_fscore_support(all_labels, all_preds,
                                                     average='macro',
                                                     zero_division=0)[0],
        'recall': precision_recall_fscore_support(all_labels, all_preds,
                                                  average='macro',
                                                  zero_division=0)[1],
        'f1': precision_recall_fscore_support(all_labels, all_preds,
                                              average='macro',
                                              zero_division=0)[2]
    }

    if criterion is not None and batch_count > 0:
        metrics['loss'] = total_loss / batch_count

    return metrics

def plot_training_curves(results_dict, save_dir):
    metrics = ['accuracy', 'macro_accuracy', 'loss', 'f1', 'learning_rate']

    colors = plt.cm.tab10(np.linspace(0, 1, len(results_dict)))

    for metric in metrics:
        plt.figure(figsize=(10, 6))
        for i, (model_name, results) in enumerate(results_dict.items()):
            if metric == 'loss':
                if 'train_losses' in results and results['train_losses']:
                    plt.plot(results['train_losses'],
                             label=f'{model_name} Train Loss',
                             color=colors[i])
                if 'val_metrics' in results and results['val_metrics']:
                    val_losses = [m.get('loss', 0.0) for m in results['val_metrics']]
                    plt.plot(val_losses,
                             label=f'{model_name} Val Loss',
                             color=colors[i], linestyle='--')
            elif metric == 'accuracy':
                if 'train_accs' in results and results['train_accs']:
                    plt.plot(results['train_accs'],
                             label=f'{model_name} Train Accuracy',
                             color=colors[i], linestyle='--')
                if 'val_metrics' in results and results['val_metrics']:
                    val_values = [m['accuracy'] for m in results['val_metrics']]
                    plt.plot(val_values,
                             label=f'{model_name} Val Accuracy',
                             color=colors[i])
            elif metric == 'macro_accuracy':
                if 'train_macro_accs' in results and results['train_macro_accs']:
                    plt.plot(results['train_macro_accs'],
                             label=f'{model_name} Train Macro_Accuracy',
                             color=colors[i], linestyle=':')
                if 'val_metrics' in results and results['val_metrics']:
                    val_values = [m['macro_accuracy'] for m in results['val_metrics']]
                    plt.plot(val_values,
                             label=f'{model_name} Val Macro_Accuracy',
                             color=colors[i], linestyle='-')
            elif metric == 'learning_rate':
                if 'lr_history' in results and results['lr_history']:
                    plt.plot(results['lr_history'],
                             label=f'{model_name} Learning Rate',
                             color=colors[i])
            else:
                if 'val_metrics' in results and results['val_metrics']:
                    val_values = [m['f1'] for m in results['val_metrics']]
                    plt.plot(val_values,
                             label=f'{model_name} Val {metric.capitalize()}',
                             color=colors[i])

        plt.xlabel('Epoch')
        plt.ylabel(metric.capitalize())
        plt.title(f'Training {metric.capitalize()} Curves')
        plt.legend()
        plt.grid(True)

        if metric == 'learning_rate':
            plt.yscale('log')

        plt.savefig(os.path.join(save_dir, f'training_{metric}_curves.png'))
        plt.close()

def save_final_results(results_dict, save_dir):
    final_results = {
        'Model': [],
        'Test_Accuracy': [],
        'Test_Macro_Accuracy': [],
        'Test_Precision': [],
        'Test_Recall': [],
        'Test_F1': [],
        'Best_Val_Accuracy': [],
        'Best_Val_Macro_Accuracy': [],
        'Epochs_to_Best': []
    }

    for model_name, results in results_dict.items():
        final_results['Model'].append(model_name)
        final_results['Test_Accuracy'].append(results['test_metrics']['accuracy'])
        final_results['Test_Macro_Accuracy'].append(results['test_metrics']['macro_accuracy'])
        final_results['Test_Precision'].append(results['test_metrics']['precision'])
        final_results['Test_Recall'].append(results['test_metrics']['recall'])
        final_results['Test_F1'].append(results['test_metrics']['f1'])

        val_accs = [m['accuracy'] for m in results['val_metrics']]
        val_macro_accs = [m['macro_accuracy'] for m in results['val_metrics']]
        best_val_acc = max(val_accs)
        best_val_macro_acc = max(val_macro_accs)
        epochs_to_best = val_accs.index(best_val_acc) + 1

        final_results['Best_Val_Accuracy'].append(best_val_acc)
        final_results['Best_Val_Macro_Accuracy'].append(best_val_macro_acc)
        final_results['Epochs_to_Best'].append(epochs_to_best)

    df = pd.DataFrame(final_results)
    df.to_csv(os.path.join(save_dir, 'final_results.csv'), index=False)

def save_training_process(results_dict, save_dir):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for model_name, results in results_dict.items():
        process_data = {
            'epoch': list(range(1, len(results['train_losses']) + 1)),
            'train_loss': results['train_losses'],
            'train_accuracy': results['train_accs'],
            'train_macro_accuracy': results['train_macro_accs'],
            'val_loss': [m.get('loss', 0.0) for m in results['val_metrics']],
            'val_accuracy': [m['accuracy'] for m in results['val_metrics']],
            'val_macro_accuracy': [m['macro_accuracy'] for m in results['val_metrics']],
            'val_precision': [m['precision'] for m in results['val_metrics']],
            'val_recall': [m['recall'] for m in results['val_metrics']],
            'val_f1': [m['f1'] for m in results['val_metrics']],
            'learning_rate': results.get('lr_history', [0.0] * len(results['train_losses']))
        }

        filename = f'{model_name}_training_process_{timestamp}.csv'
        df = pd.DataFrame(process_data)
        df.to_csv(os.path.join(save_dir, filename), index=False)

def collect_all_results(results_dir):
    all_results = {}

    for model_name in os.listdir(results_dir):
        model_dir = os.path.join(results_dir, model_name)
        if not os.path.isdir(model_dir):
            continue

        final_results_path = os.path.join(model_dir, 'final_results.json')
        if not os.path.exists(final_results_path):
            continue
        with open(final_results_path, 'r') as f:
            final_results = json.load(f)

        process_files = [f for f in os.listdir(model_dir) if f.endswith('training_process.csv')]
        if not process_files:
            continue
        if process_files:
            process_df = pd.read_csv(os.path.join(model_dir, process_files[0]))

            aliases = {
                'train_acc': 'train_accuracy',
                'train_macro_acc': 'train_macro_accuracy',
                'val_acc': 'val_accuracy',
                'val_macro_acc': 'val_macro_accuracy',
            }
            process_df = process_df.rename(columns={
                old: new for old, new in aliases.items()
                if new not in process_df.columns
            })
            if process_df.empty:
                continue

            all_results[model_name] = {
                'train_losses': process_df['train_loss'].tolist(),
                'train_accs': process_df['train_accuracy'].tolist(),
                'train_macro_accs': process_df.get(
                    'train_macro_accuracy', pd.Series(np.nan, index=process_df.index)
                ).tolist(),
                'lr_history': process_df.get('learning_rate', pd.Series(np.nan, index=process_df.index)).tolist(),
                'val_metrics': [
                    {
                        'accuracy': acc,
                        'macro_accuracy': macro_acc,
                        'precision': prec,
                        'recall': rec,
                        'f1': f1,
                        'loss': val_loss
                    }
                    for acc, macro_acc, prec, rec, f1, val_loss in zip(
                        process_df['val_accuracy'],
                        process_df['val_macro_accuracy'],
                        process_df['val_precision'],
                        process_df['val_recall'],
                        process_df['val_f1'],
                        process_df['val_loss']
                    )
                ],
                'test_metrics': final_results['test_metrics']
            }

        if 'auc_score' in final_results:
            all_results[model_name]['auc_score'] = final_results['auc_score']

    return all_results

def plot_roc_curve(model, test_loader, device, arg, save_path):
    model.eval()
    y_true = []
    y_scores = []

    with torch.no_grad():
        for batch_data_idxs in test_loader.batch_sampler:
            batch_data = []
            batch_labels = []

            for data_idx in batch_data_idxs:
                data = test_loader.dataset[data_idx]
                data = data.to(device, non_blocking=True)
                batch_data.append(data)
                batch_labels.append(data.y.argmax())

            batch_outputs = []
            for data in batch_data:
                output = model(data, arg)
                batch_outputs.append(output)

            outputs = torch.stack(batch_outputs)
            labels = torch.stack(batch_labels)

            y_true.extend(labels.cpu().numpy())
            y_scores.extend(F.softmax(outputs, dim=1).cpu().numpy())

    y_true = np.array(y_true)
    y_scores = np.array(y_scores)

    n_classes = y_scores.shape[1]
    fpr = {}
    tpr = {}
    roc_auc = {}

    plt.figure(figsize=(10, 8))
    colors = plt.cm.get_cmap('tab10')(np.linspace(0, 1, n_classes))

    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(
            (y_true == i).astype(int),
            y_scores[:, i]
        )
        roc_auc[i] = auc(fpr[i], tpr[i])

        plt.plot(
            fpr[i],
            tpr[i],
            color=colors[i],
            label=f'ROC curve (class {i}) (AUC = {roc_auc[i]:.2f})'
        )

    fpr["micro"], tpr["micro"], _ = roc_curve(
        label_binarize(y_true, classes=range(n_classes)).ravel(),
        y_scores.ravel()
    )
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

    plt.plot(
        fpr["micro"],
        tpr["micro"],
        label=f'Micro-average ROC curve (AUC = {roc_auc["micro"]:.2f})',
        color='deeppink',
        linestyle=':',
        linewidth=4
    )

    plt.plot([0, 1], [0, 1], 'k--', label='Random')

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc="lower right")
    plt.grid(True)

    plt.savefig(save_path)
    plt.close()

    return roc_auc["micro"]

def macro_accuracy(y_true, y_pred):
    classes = np.unique(y_true)
    accs = []
    for c in classes:
        idx = (y_true == c)
        acc = np.mean(y_pred[idx] == y_true[idx]) if np.sum(idx) > 0 else 0
        accs.append(acc)
    return np.mean(accs)

def main(arg):
    root_dir = arg.root_dir
    batch_size = arg.batch_size
    num_epochs = arg.num_epochs
    learning_rate = arg.learning_rate
    patience = arg.patience
    device = arg.device

    train_loader, val_loader, test_loader, country_mapping, class_counts = create_road_network_dataloader(
        root_dir=root_dir,
        batch_size=batch_size,
        shuffle=arg.shuffle,
        train_ratio=arg.train_ratio,
        val_ratio=arg.val_ratio,
        use_existing_split=getattr(arg, 'use_existing_split', False),
        samples_per_city=arg.samples_per_city,
        memory_filter=getattr(arg, 'memory_filter', None)
    )

    num_classes = len(country_mapping)
    nfeat = train_loader.dataset[0].x.shape[1]
    dist_segs = arg.dist_segs
    if arg.nfeat is None:
        arg.nfeat = nfeat
    if arg.num_classes is None:
        arg.num_classes = num_classes

    class_weights = compute_class_weights_from_dataloader(class_counts=class_counts, num_classes=num_classes)

    class_weights = class_weights.to(device)

    models = {
        'MRFGCN_Model-R4': MRFGCN_Model(nfeat, arg.nhid, num_classes, arg).to(device = arg.device),

    }

    results_dir = arg.results_dir
    os.makedirs(results_dir, exist_ok=True)

    for model_name, model in models.items():

        model_results_dir = os.path.join(results_dir, model_name)
        os.makedirs(model_results_dir, exist_ok=True)

        optimizer = optim.Adam(model.parameters(), lr=learning_rate)

        use_adaptive = getattr(arg, 'use_adaptive_lr', True)

        if use_adaptive:
            lr_scheduler = create_adaptive_lr_scheduler(
                optimizer=optimizer,
                base_lr=learning_rate,
                min_lr=learning_rate * getattr(arg, 'min_lr_ratio', 0.01),
                warmup_start_lr=learning_rate * getattr(arg, 'warmup_start_lr_ratio', 0.1),
                warmup_epochs=getattr(arg, 'warmup_epochs', 10),
                patience=patience,
                annealing_trigger_patience=getattr(arg, 'annealing_trigger_patience', 3),
            )
        else:
            lr_scheduler = create_lr_scheduler(
                optimizer=optimizer,
                scheduler_type=getattr(arg, 'lr_scheduler_type', 'cosine'),
                warmup_epochs=getattr(arg, 'warmup_epochs', 10),
                total_epochs=num_epochs,
                base_lr=learning_rate,
                min_lr=learning_rate * getattr(arg, 'min_lr_ratio', 0.01),
                warmup_start_lr=learning_rate * getattr(arg, 'warmup_start_lr_ratio', 0.1)
            )

        criterion = sigmoid_focal_loss

        if use_adaptive:
            pass
        else:
            lr_plot_path = os.path.join(model_results_dir, 'lr_schedule.png')
            lr_scheduler.plot_lr_schedule(save_path=lr_plot_path)

        best_val_macro_acc = 0
        best_val_loss = float('inf')
        patience_counter = 0
        train_losses = []
        train_accs = []
        train_macro_accs = []
        val_metrics = []
        lr_history = []

        best_model_state = copy.deepcopy(model.state_dict())

        process_file = os.path.join(model_results_dir, 'training_process.csv')
        checkpoint_path = os.path.join(model_results_dir, 'checkpoint_latest.pt')
        start_epoch = 0

        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            train_losses = checkpoint['train_losses']
            train_accs = checkpoint['train_accs']
            train_macro_accs = checkpoint['train_macro_accs']
            val_metrics = checkpoint['val_metrics']
            lr_history = checkpoint.get('lr_history', [])
            patience_counter = checkpoint['patience_counter']
            best_val_macro_acc = checkpoint['best_val_macro_acc']
            best_val_loss = checkpoint['best_val_loss']
            best_model_state = checkpoint['best_model_state']
            start_epoch = checkpoint['epoch'] + 1

            if use_adaptive and 'lr_scheduler_state' in checkpoint:
                lr_scheduler_state = checkpoint['lr_scheduler_state']
                lr_scheduler.current_epoch = lr_scheduler_state['current_epoch']
                lr_scheduler.best_metric = lr_scheduler_state['best_metric']
                lr_scheduler.best_epoch = lr_scheduler_state['best_epoch']
                lr_scheduler.no_improvement_count = lr_scheduler_state['no_improvement_count']
                lr_scheduler.annealing_triggered = lr_scheduler_state['annealing_triggered']
                lr_scheduler.annealing_start_epoch = lr_scheduler_state['annealing_start_epoch']
                lr_scheduler.metric_history = lr_scheduler_state['metric_history']
                lr_scheduler.annealing_history = lr_scheduler_state['annealing_history']
                lr_scheduler.lr_history = lr_scheduler_state['lr_scheduler_lr_history']

            if not os.path.exists(process_file):
                with open(process_file, 'w') as f:
                    f.write("epoch,train_loss,train_acc,train_macro_acc,val_loss,val_acc,val_macro_acc,val_precision,val_recall,val_f1,learning_rate\n")
        else:
            start_epoch = 0
            with open(process_file, 'w') as f:
                f.write("epoch,train_loss,train_acc,train_macro_acc,val_loss,val_acc,val_macro_acc,val_precision,val_recall,val_f1,learning_rate\n")

        for epoch in range(start_epoch, num_epochs):

            train_loss, train_acc, train_macro_acc = train_epoch(model, train_loader, optimizer, criterion, device, arg)

            val_metric = evaluate(model, val_loader, device, arg, criterion)
            val_macro_acc = val_metric['macro_accuracy']
            val_loss = val_metric.get('loss', 0.0)

            if use_adaptive:
                current_lr, lr_stage = lr_scheduler.step(val_macro_acc)
            else:
                current_lr = lr_scheduler.step()
                lr_stage = "Fixed Schedule"

            train_losses.append(train_loss)
            train_accs.append(train_acc)
            train_macro_accs.append(train_macro_acc)
            val_metrics.append(val_metric)
            lr_history.append(current_lr)

            current_epoch_line = f"{epoch + 1},{train_loss:.4f},{train_acc:.4f},{train_macro_acc:.4f},{val_loss:.4f},{val_metric['accuracy']:.4f},{val_macro_acc:.4f},{val_metric['precision']:.4f},{val_metric['recall']:.4f},{val_metric['f1']:.4f},{current_lr:.6f}\n"

            existing_content = ""
            if os.path.exists(process_file):
                with open(process_file, 'r') as f:
                    existing_content = f.read()

            epoch_exists = False
            if existing_content:
                lines = existing_content.strip().split('\n')
                for line in lines[1:]:
                    if line.startswith(f"{epoch + 1},"):
                        epoch_exists = True
                        break

            if not epoch_exists:
                with open(process_file, 'a') as f:
                    f.write(current_epoch_line)

            improved = False

            if val_macro_acc > best_val_macro_acc:
                best_val_macro_acc = val_macro_acc
                best_val_loss = val_loss
                patience_counter = 0

                best_model_state = copy.deepcopy(model.state_dict())

                torch.save(best_model_state, os.path.join(model_results_dir, 'best_model.pt'))

                best_model_checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_losses': train_losses.copy(),
                    'train_accs': train_accs.copy(),
                    'train_macro_accs': train_macro_accs.copy(),
                    'val_metrics': val_metrics.copy(),
                    'lr_history': lr_history.copy(),
                    'patience_counter': patience_counter,
                    'best_val_macro_acc': best_val_macro_acc,
                    'best_val_loss': best_val_loss,
                    'best_model_state': best_model_state,
                    'current_train_loss': train_loss,
                    'current_train_acc': train_acc,
                    'current_train_macro_acc': train_macro_acc,
                    'current_val_loss': val_loss,
                    'current_val_acc': val_metric['accuracy'],
                    'current_val_macro_acc': val_macro_acc,
                    'current_lr': current_lr,
                    'lr_stage': lr_stage
                }

                if use_adaptive:
                    lr_scheduler_state = {
                        'current_epoch': lr_scheduler.current_epoch,
                        'best_metric': lr_scheduler.best_metric,
                        'best_epoch': lr_scheduler.best_epoch,
                        'no_improvement_count': lr_scheduler.no_improvement_count,
                        'annealing_triggered': lr_scheduler.annealing_triggered,
                        'annealing_start_epoch': lr_scheduler.annealing_start_epoch,
                        'metric_history': lr_scheduler.metric_history.copy(),
                        'annealing_history': lr_scheduler.annealing_history.copy(),
                        'lr_scheduler_lr_history': lr_scheduler.lr_history.copy()
                    }
                    best_model_checkpoint['lr_scheduler_state'] = lr_scheduler_state

                torch.save(best_model_checkpoint, os.path.join(model_results_dir, 'best_model_checkpoint.pt'))

                improved = True

            if improved:
                patience_counter = 0
            else:
                patience_counter += 1

            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_losses': train_losses,
                'train_accs': train_accs,
                'train_macro_accs': train_macro_accs,
                'val_metrics': val_metrics,
                'lr_history': lr_history,
                'patience_counter': patience_counter,
                'best_val_macro_acc': best_val_macro_acc,
                'best_val_loss': best_val_loss,
                'best_model_state': best_model_state,
            }

            if use_adaptive:
                lr_scheduler_state = {
                    'current_epoch': lr_scheduler.current_epoch,
                    'best_metric': lr_scheduler.best_metric,
                    'best_epoch': lr_scheduler.best_epoch,
                    'no_improvement_count': lr_scheduler.no_improvement_count,
                    'annealing_triggered': lr_scheduler.annealing_triggered,
                    'annealing_start_epoch': lr_scheduler.annealing_start_epoch,
                    'metric_history': lr_scheduler.metric_history,
                    'annealing_history': lr_scheduler.annealing_history,
                    'lr_scheduler_lr_history': lr_scheduler.lr_history
                }
                checkpoint['lr_scheduler_state'] = lr_scheduler_state
            torch.save(checkpoint, checkpoint_path)

            if use_adaptive:
                status = lr_scheduler.get_status()

            if patience_counter >= patience:
                break

        model.load_state_dict(best_model_state)
        test_metrics = evaluate(model, test_loader, device, arg, criterion)

        final_results = {
            'best_val_macro_accuracy': best_val_macro_acc,
            'test_metrics': test_metrics,
            'class_weights': class_weights.cpu().numpy().tolist()
        }

        with open(os.path.join(model_results_dir, 'final_results.json'), 'w') as f:
            json.dump(final_results, f, indent=4)

        roc_save_path = os.path.join(model_results_dir, 'roc_curve.png')
        micro_auc = plot_roc_curve(model, test_loader, device, arg, roc_save_path)

        final_results['auc_score'] = micro_auc
        with open(os.path.join(model_results_dir, 'final_results.json'), 'w') as f:
            json.dump(final_results, f, indent=4)

        del model
        del optimizer
        del best_model_state
        torch.cuda.empty_cache()

    all_results = collect_all_results(results_dir)

    if all_results:
        plot_training_curves(all_results, results_dir)

        save_final_results(all_results, results_dir)

        save_training_process(all_results, results_dir)
    else:
        pass

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(results_dir, f'experiment_log_{timestamp}.txt'), 'w') as f:
        f.write(f"Batch Size: {batch_size}\n")
        f.write(f"Learning Rate: {learning_rate}\n")
        f.write(f"Max Epochs: {num_epochs}\n")
        f.write(f"Early Stopping Patience: {patience}\n")
        f.write(f"Device: {device}\n")
        f.write(f"Feature Dimension: {nfeat}\n")
        f.write(f"Hidden Dimension: {arg.nhid}\n")
        f.write(f"Number of Classes: {num_classes}\n")
        f.write(f"Loss Function: Focal Loss\n")
        f.write(f"Class Weights: {class_weights.cpu().numpy().tolist()}\n")
        f.write(f"Training samples per city:\n")
        for city, idx in country_mapping.items():
            f.write(f"  {city}: {class_counts[city]}\n")

if __name__ == "__main__":
    arg = {
        'nfeat': None,
        'nhid': 128,
        'num_classes': None,
        'num_dist_layers': 3,
        'hop': 5,
        'num_communities': 5,
        'dist_segs': [500, 1000, 2000],
        'dropout': 0.3,
        'num_epochs': 200,
        'learning_rate': 0.001,
        'patience': 15,
        'train_ratio': 0.6,
        'val_ratio': 0.2,
        'batch_size': 1,
        'samples_per_city': None,

        'shuffle': False,
        'root_dir': r'/home/phd22_02/work/GeneDataset',

        'results_dir': 'Attention_test_Adaptive_finish10',
        'mode': 'train',
        'use_existing_split': True,
        'device': 'cuda:3',
        'memory_filter': (20, 20000),
        'lr_scheduler_type': 'cosine',
        'warmup_epochs': 10,
        'min_lr_ratio': 0.01,
        'warmup_start_lr_ratio': 0.1,
        'use_adaptive_lr': True,
        'annealing_trigger_patience': 3,
    }
    arg = Args(arg)
    main(arg)
