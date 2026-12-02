#!/usr/bin/env python3
"""
Train DAC Pitch Adapter.

Usage:
    python scripts/train_dac_adapter.py [--config config/dac_adapter_config.yaml]
                                        [--resume checkpoints/dac_adapter/best_model.pt]
                                        [--device mps|cuda|cpu]
                                        [--split config/splits/lopo_<name>.json]
                                        [--init-from <checkpoint.pt>] [--run-name <name>]

--split trains on a held-out-piano manifest (see scripts/make_lopo_split.py).
Checkpoints/logs then go to <checkpoint_dir>_<split name> so the main
best_model.pt is never overwritten.

--init-from loads only the adapter weights (fresh optimiser, LR schedule and
epoch count): use it to fine-tune a trained model with a new loss.
--run-name replaces the directory suffix (default: the split name), so runs
with different configs on the same split don't overwrite each other.
"""

import sys
import argparse
from pathlib import Path
import yaml
import torch

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.dac_latent_dataset import create_pair_dataloader
from src.models.codecs import codec_name, load_codec
from src.training.dac_adapter_trainer import DACAdapterTrainer, TrainingDiverged


def parse_args():
    parser = argparse.ArgumentParser(description='Train DAC Pitch Adapter')
    parser.add_argument('--config', type=str, default='config/dac_adapter_config.yaml')
    parser.add_argument('--resume', type=str, default=None,
                        help='Checkpoint path to resume from')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (cuda/mps/cpu); auto-detected if omitted')
    parser.add_argument('--split', type=str, default=None,
                        help='Split manifest JSON (overrides data.split_file in the config)')
    parser.add_argument('--init-from', type=str, default=None,
                        help='Initialise adapter weights from a checkpoint (fresh optimiser/schedule)')
    parser.add_argument('--run-name', type=str, default=None,
                        help='Suffix for checkpoint/log dirs (default: split name)')
    return parser.parse_args()


def get_device(device_arg=None):
    if device_arg is not None:
        return device_arg
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def main():
    args = parse_args()

    print("\n" + "="*70)
    print("DAC PITCH ADAPTER TRAINING")
    print("="*70)

    with open(args.config) as f:
        config = yaml.safe_load(f)

    device = get_device(args.device)
    print(f"Device: {device}")

    # Load the frozen codec (model.codec: dac | same-l | same-s; default dac)
    print(f"\nLoading frozen codec {codec_name(config)} ...")
    dac_model = load_codec(codec_name(config), device=device,
                           dac_model_type=config['model'].get('dac_model_type', '44khz'))
    assert dac_model.latent_dim == config['model']['dac_latent_dim'], (
        f"model.dac_latent_dim {config['model']['dac_latent_dim']} != "
        f"{dac_model.name} latent dim {dac_model.latent_dim}")

    # Build dataloaders
    data_cfg = config['data']
    latent_dir = Path(data_cfg['latent_dir'])

    if args.split:
        data_cfg['split_file'] = args.split
    train_dir, val_dir = latent_dir / 'train', latent_dir / 'val'
    train_files = val_files = None
    if data_cfg.get('split_file'):
        import json
        split = json.loads(Path(data_cfg['split_file']).read_text())
        train_dir = val_dir = latent_dir
        train_files, val_files = split['train'], split['val']
        suffix = f"_{args.run_name or split['name']}"
        config['checkpoint_dir'] = config.get('checkpoint_dir', 'checkpoints/dac_adapter') + suffix
        config['log_dir'] = config.get('log_dir', 'logs/dac_adapter') + suffix
        print(f"Split: {split['name']}  holdout={split['holdout_pianos']}  "
              f"({len(train_files)} train / {len(val_files)} val latents)")

    elif args.run_name:
        config['checkpoint_dir'] = config.get('checkpoint_dir', 'checkpoints/dac_adapter') + f'_{args.run_name}'
        config['log_dir'] = config.get('log_dir', 'logs/dac_adapter') + f'_{args.run_name}'
    if args.init_from:
        config.setdefault('training', {})['init_from'] = args.init_from

    include_identity = data_cfg.get('include_identity_pairs', True)
    identity_ratio   = data_cfg.get('identity_ratio', 0.1)

    print("\nCreating dataloaders...")
    train_loader = create_pair_dataloader(
        latent_dir=train_dir,
        files=train_files,
        batch_size=config['training']['batch_size'],
        duration=config['audio']['duration'],
        sample_rate=config['audio']['sample_rate'],
        augment=True,
        num_workers=data_cfg['num_workers'],
        shuffle=True,
        pin_memory=data_cfg.get('pin_memory', False),
        include_identity=include_identity,
        identity_ratio=identity_ratio,
        hop=dac_model.hop,
    )
    val_loader = create_pair_dataloader(
        latent_dir=val_dir,
        files=val_files,
        batch_size=config['training']['batch_size'],
        duration=config['audio']['duration'],
        sample_rate=config['audio']['sample_rate'],
        augment=False,
        num_workers=data_cfg['num_workers'],
        shuffle=False,
        pin_memory=data_cfg.get('pin_memory', False),
        include_identity=include_identity,
        identity_ratio=identity_ratio,
        hop=dac_model.hop,
    )

    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches:   {len(val_loader)}")

    # Create trainer
    print("\nInitializing trainer...")
    trainer = DACAdapterTrainer(config, dac_model=dac_model, device=device)

    if args.init_from:
        ck = torch.load(args.init_from, map_location=device, weights_only=False)
        trainer.adapter.stripper.load_state_dict(ck['adapter_state_dict'])
        trainer.adapter.injector.load_state_dict(ck['injector_state_dict'])
        print(f"\nInitialised weights from {args.init_from} (epoch {ck.get('epoch')}); "
              f"fresh optimiser and schedule")

    if args.resume is not None:
        print(f"\nResuming from: {args.resume}")
        trainer.load_checkpoint(args.resume)

    # Train
    try:
        trainer.train(train_loader, val_loader, num_epochs=config['training']['num_epochs'])
    except TrainingDiverged as e:
        print(f"\nTraining stopped: {e}. Mid-epoch checkpoints from before the blow-up are kept.")
        sys.exit(3)

    print(f"\nCheckpoints: {trainer.checkpoint_dir}")
    print(f"Best val loss: {trainer.best_val_loss:.4f}")
    print("\nNext steps:")
    print("  python scripts/generate_instrument_dac.py --source <audio.wav> --midi 60")


if __name__ == '__main__':
    main()
