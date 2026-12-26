import torch
import matplotlib.pyplot as plt

class AdaptiveLRScheduler:

    def __init__(self, optimizer, base_lr, min_lr=1e-6, warmup_start_lr=1e-7,
                 warmup_epochs=10, patience=15, annealing_trigger_patience=3):
        self.optimizer = optimizer
        self.base_lr = base_lr
        self.warmup_start_lr = warmup_start_lr
        self.warmup_epochs = warmup_epochs
        self.patience = patience
        self.annealing_trigger_patience = annealing_trigger_patience

        self.current_epoch = 0
        self.lr_history = []
        self.best_metric = -float('inf')
        self.best_epoch = 0
        self.no_improvement_count = 0
        self.annealing_triggered = False
        self.annealing_start_epoch = 0

        self.metric_history = []
        self.annealing_history = []

    def step(self, current_metric=None):
        self.current_epoch += 1
        if current_metric is not None:
            self.metric_history.append(current_metric)

            if current_metric > self.best_metric:
                self.best_metric = current_metric
                self.best_epoch = self.current_epoch
                self.no_improvement_count = 0
            else:
                self.no_improvement_count += 1

        if self.current_epoch <= self.warmup_epochs:
            lr = self._warmup_lr()
            stage = "Warmup"
        elif self.annealing_triggered:
            lr = self._annealing_lr()
            stage = "Annealing"
        else:
            lr = self._normal_lr()
            stage = "Normal"

        if (not self.annealing_triggered and
            self.no_improvement_count >= self.annealing_trigger_patience and
            current_metric is not None):
            self._trigger_annealing()
            lr = self._annealing_lr()
            stage = "Annealing (Triggered)"

        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

        self.lr_history.append(lr)
        self.annealing_history.append(self.annealing_triggered)

        return lr, stage

    def _warmup_lr(self):

        return self.warmup_start_lr + (self.base_lr - self.warmup_start_lr) * self.current_epoch / self.warmup_epochs

    def _normal_lr(self):

        return self.base_lr

    def _annealing_lr(self):
        return self.base_lr * 0.1

    def _trigger_annealing(self):

        self.annealing_triggered = True
        self.annealing_start_epoch = self.current_epoch

    def get_lr(self):
        return self.optimizer.param_groups[0]['lr']

    def get_status(self):
        return {
            'current_epoch': self.current_epoch,
            'current_lr': self.get_lr(),
            'best_metric': self.best_metric,
            'best_epoch': self.best_epoch,
            'no_improvement_count': self.no_improvement_count,
            'annealing_triggered': self.annealing_triggered,
        }

    def plot_adaptive_schedule(self, save_path=None):
        epochs = range(1, len(self.lr_history) + 1)

        plt.figure(figsize=(15, 10))

        plt.subplot(2, 1, 1)
        plt.plot(epochs, self.lr_history, 'b-', linewidth=2, label='Learning Rate')

        annealing_epochs = [i+1 for i, triggered in enumerate(self.annealing_history) if triggered]
        if annealing_epochs:
            plt.scatter(annealing_epochs, [self.lr_history[i-1] for i in annealing_epochs],
                       c='red', s=50, alpha=0.7, label='Annealing Phase')

        plt.xlabel('Epoch')
        plt.ylabel('Learning Rate')
        plt.title('Adaptive LR Schedule (Performance-triggered)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.yscale('log')

        plt.subplot(2, 1, 2)
        if self.metric_history:
            plt.plot(epochs[:len(self.metric_history)], self.metric_history, 'g-', linewidth=2, label='Performance Metric')
            plt.axhline(y=self.best_metric, color='r', linestyle='--', alpha=0.7, label=f'Best: {self.best_metric:.4f}')

        plt.xlabel('Epoch')
        plt.ylabel('Performance Metric')
        plt.title('Performance Metric')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        plt.show()

def create_adaptive_lr_scheduler(optimizer, base_lr, **kwargs):
    return AdaptiveLRScheduler(optimizer, base_lr, **kwargs)

def demonstrate_adaptive_scheduler():

    model = torch.nn.Linear(10, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    scheduler = AdaptiveLRScheduler(
        optimizer=optimizer,
        base_lr=0.001,
        min_lr=1e-6,
        warmup_start_lr=1e-5,
        warmup_epochs=5,
        patience=15,
        annealing_trigger_patience=3,
    )

    metrics = [0.5, 0.6, 0.65, 0.67, 0.68, 0.68, 0.68, 0.68, 0.69, 0.69, 0.69, 0.70, 0.71, 0.72, 0.73]

    for epoch in range(1, 16):
        metric = metrics[epoch-1] if epoch <= len(metrics) else 0.73
        lr, stage = scheduler.step(metric)

        status = scheduler.get_status()

    final_status = scheduler.get_status()

    return scheduler

if __name__ == "__main__":
    scheduler = demonstrate_adaptive_scheduler()
    scheduler.plot_adaptive_schedule('adaptive_lr_demo.png')
