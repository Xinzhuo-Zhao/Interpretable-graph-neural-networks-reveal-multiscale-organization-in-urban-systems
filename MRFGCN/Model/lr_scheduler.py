import math
import matplotlib.pyplot as plt
import numpy as np

class WarmupCosineAnnealingScheduler:

    def __init__(self, optimizer, warmup_epochs, total_epochs, base_lr, min_lr=1e-6, warmup_start_lr=1e-7):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.warmup_start_lr = warmup_start_lr
        self.current_epoch = 0
        self.lr_history = []

    def step(self):
        self.current_epoch += 1

        if self.current_epoch <= self.warmup_epochs:
            lr = self.warmup_start_lr + (self.base_lr - self.warmup_start_lr) * self.current_epoch / self.warmup_epochs
        else:
            progress = (self.current_epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * progress))

        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

        self.lr_history.append(lr)
        return lr

    def get_lr(self):
        return self.optimizer.param_groups[0]['lr']

    def plot_lr_schedule(self, save_path=None):
        epochs = range(1, self.total_epochs + 1)
        lr_values = []

        for epoch in epochs:
            if epoch <= self.warmup_epochs:
                lr = self.warmup_start_lr + (self.base_lr - self.warmup_start_lr) * epoch / self.warmup_epochs
            else:
                progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
                lr = self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * progress))
            lr_values.append(lr)

        plt.figure(figsize=(10, 6))
        plt.plot(epochs, lr_values, 'b-', linewidth=2)
        plt.axvline(x=self.warmup_epochs, color='r', linestyle='--', alpha=0.7, label=f'Warmup end (epoch {self.warmup_epochs})')
        plt.xlabel('Epoch')
        plt.ylabel('Learning Rate')
        plt.title('LR Schedule (Warmup + Cosine Annealing)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.yscale('log')

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        plt.show()

class WarmupStepScheduler:

    def __init__(self, optimizer, warmup_epochs, step_epochs, decay_factor=0.5, base_lr=1e-3, min_lr=1e-6, warmup_start_lr=1e-7):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.step_epochs = step_epochs
        self.decay_factor = decay_factor
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.warmup_start_lr = warmup_start_lr
        self.current_epoch = 0
        self.lr_history = []

    def step(self):
        self.current_epoch += 1

        if self.current_epoch <= self.warmup_epochs:
            lr = self.warmup_start_lr + (self.base_lr - self.warmup_start_lr) * self.current_epoch / self.warmup_epochs
        else:
            lr = self.base_lr
            for step_epoch in self.step_epochs:
                if self.current_epoch > step_epoch:
                    lr *= self.decay_factor
            lr = max(lr, self.min_lr)

        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

        self.lr_history.append(lr)
        return lr

    def get_lr(self):
        return self.optimizer.param_groups[0]['lr']

class WarmupExponentialScheduler:

    def __init__(self, optimizer, warmup_epochs, total_epochs, base_lr, decay_rate=0.95, min_lr=1e-6, warmup_start_lr=1e-7):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.base_lr = base_lr
        self.decay_rate = decay_rate
        self.min_lr = min_lr
        self.warmup_start_lr = warmup_start_lr
        self.current_epoch = 0
        self.lr_history = []

    def step(self):
        self.current_epoch += 1

        if self.current_epoch <= self.warmup_epochs:
            lr = self.warmup_start_lr + (self.base_lr - self.warmup_start_lr) * self.current_epoch / self.warmup_epochs
        else:
            lr = self.base_lr * (self.decay_rate ** (self.current_epoch - self.warmup_epochs))
            lr = max(lr, self.min_lr)

        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

        self.lr_history.append(lr)
        return lr

    def get_lr(self):
        return self.optimizer.param_groups[0]['lr']

def create_lr_scheduler(optimizer, scheduler_type='cosine', **kwargs):
    if scheduler_type == 'cosine':
        return WarmupCosineAnnealingScheduler(optimizer, **kwargs)
    elif scheduler_type == 'step':
        return WarmupStepScheduler(optimizer, **kwargs)
    elif scheduler_type == 'exponential':
        return WarmupExponentialScheduler(optimizer, **kwargs)
    else:
        raise ValueError(f"Unsupported scheduler type: {scheduler_type}")

def plot_lr_comparison(schedulers_dict, total_epochs, save_path=None):
    plt.figure(figsize=(12, 8))

    colors = plt.cm.tab10(np.linspace(0, 1, len(schedulers_dict)))

    for i, (name, scheduler) in enumerate(schedulers_dict.items()):
        epochs = range(1, total_epochs + 1)
        lr_values = []

        for epoch in epochs:
            if epoch <= scheduler.warmup_epochs:
                lr = scheduler.warmup_start_lr + (scheduler.base_lr - scheduler.warmup_start_lr) * epoch / scheduler.warmup_epochs
            else:
                if hasattr(scheduler, 'decay_rate'):
                    lr = scheduler.base_lr * (scheduler.decay_rate ** (epoch - scheduler.warmup_epochs))
                    lr = max(lr, scheduler.min_lr)
                elif hasattr(scheduler, 'step_epochs'):
                    lr = scheduler.base_lr
                    for step_epoch in scheduler.step_epochs:
                        if epoch > step_epoch:
                            lr *= scheduler.decay_factor
                    lr = max(lr, scheduler.min_lr)
                else:
                    progress = (epoch - scheduler.warmup_epochs) / (total_epochs - scheduler.warmup_epochs)
                    lr = scheduler.min_lr + (scheduler.base_lr - scheduler.min_lr) * 0.5 * (1 + math.cos(math.pi * progress))
            lr_values.append(lr)

        plt.plot(epochs, lr_values, color=colors[i], linewidth=2, label=name)
        plt.axvline(x=scheduler.warmup_epochs, color=colors[i], linestyle='--', alpha=0.5)

    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.title('LR Schedule Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()
